// One process per visible V100. Uses the measured native backend and the model's true router.
#include "llama.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <vector>
using json = nlohmann::json;
constexpr int steps=48, width=2304, experts=128, picks=8;
using Half=ggml_fp16_t;
using Clock=std::chrono::steady_clock;
static void require(bool ok,const std::string &why) { if (!ok) throw std::runtime_error(why); }
static double elapsed(Clock::time_point start) {return std::chrono::duration<double>(Clock::now()-start).count();}

struct Step {
    Half hidden[width], logits[experts];
    float scores[experts];
    uint8_t ids[picks];
};
struct Row {
    int32_t token;
    Half embedding[width];
    Step layer[steps];
};
static_assert(sizeof(Step)==5384 && sizeof(Row)==263044);
struct Capture {
    Row row{};
    std::array<int,steps> seen{};
    bool active=false, embedding=false;
    void begin(int token) { row.token=token; seen.fill(0); active=true; embedding=false; }
    void write(std::ofstream &out) {
        require(embedding,"missing normalized token embedding");
        for(int s=0;s<steps;++s) {
            require(seen[s]==7,"missing routing field for step "+std::to_string(s)+" flags "+std::to_string(seen[s]));
            auto &r=row.layer[s]; bool selected[experts]={};
            float least=INFINITY;
            for(auto id:r.ids) {
                require(id<experts && !selected[id],"invalid or duplicate expert");
                selected[id]=true; least=std::min(least,r.scores[id]);
            }
            for(int i=0;i<experts;++i) {
                require(std::isfinite(r.scores[i]) && (selected[i] || r.scores[i]<=least+1.e-6f),"router score/ID disagreement");
            }
        }
        out.write(reinterpret_cast<const char*>(&row),sizeof(row));
        out.flush(); require(out.good(),"trace write failed"); active=false;
    }
};
static void readf(ggml_tensor *t,float *dst,int n) {
    require(t && t->type==GGML_TYPE_F32 && ggml_nelements(t)==n && ggml_is_contiguous(t),
            std::string("unexpected feature shape/type: ")+(t?t->name:"null"));
    ggml_backend_tensor_get(t,dst,0,n*sizeof(float));
}
static void readhalf(ggml_tensor *t,Half *dst,int n) {
    std::array<float,width> buf; readf(t,buf.data(),n);
    ggml_fp32_to_fp16_row(buf.data(),dst,n);
}
static bool callback(ggml_tensor *t,bool ask,void *user) {
    auto &c=*static_cast<Capture*>(user);
    if (!c.active) return false;
    bool emb=t->op==GGML_OP_MUL && t->src[1] && !strcmp(t->src[1]->name,"token_embd_norm.weight");
    const char *prefix=nullptr;
    int bit=0;
    for (auto kv:{std::make_pair("ffn_moe_logits-",1),std::make_pair("ffn_moe_probs_biased-",2),std::make_pair("ffn_moe_gate_up-",4)}) {
        if (!strncmp(t->name,kv.first,strlen(kv.first))) {prefix=kv.first;bit=kv.second;break;}
    }
    if(ask) return emb || bit;
    if(emb) {readhalf(t,c.row.embedding,width); c.embedding=true;return true;}
    if(!bit) return true;
    int slot=std::stoi(t->name+strlen(prefix));
    require(slot>=0 && slot<steps,"invalid graph slot");
    int s=slot<18?slot:(slot<24?slot+24:slot-6);
    auto &r=c.row.layer[s]; require(!(c.seen[s]&bit),"duplicate routing field");
    if(bit==1) {
        require(t->op==GGML_OP_MUL_MAT,"unexpected router operation");
        readhalf(t->src[1],r.hidden,width); readhalf(t,r.logits,experts);
    } else if(bit==2) readf(t,r.scores,experts);
    else {
        int physical=s<6?s:(s<42?6+(s-6)%12:s-24);
        int bank=-1;
        require(t->op==GGML_OP_CUSTOM && sscanf(t->src[0]->name,"blk.%d.",&bank)==1 && bank==physical,"wrong physical expert bank");
        auto *ids=t->src[2];
        require(ids->type==GGML_TYPE_I32 && ggml_nelements(ids)==picks && ids->nb[0]==4,"invalid router IDs");
        int32_t raw[picks]; ggml_backend_tensor_get(ids,raw,0,sizeof(raw));
        for(int i=0;i<picks;++i) {require(raw[i]>=0 && raw[i]<experts,"invalid id");r.ids[i]=raw[i];}
    }
    c.seen[s]|=bit;return true;
}
static std::vector<llama_token> tokenize(const llama_vocab *v,const std::string &prompt) {
    std::vector<llama_token> ids(prompt.size()+32);
    int n=llama_tokenize(v,prompt.data(),prompt.size(),ids.data(),ids.size(),false,true);
    require(n>1,"tokenization failed");ids.resize(n);return ids;
}
static std::string piece(const llama_vocab *v,int token) {
    std::vector<char> buf(64);
    int n=llama_token_to_piece(v,token,buf.data(),buf.size(),0,true);
    if(n<0){buf.resize(-n);n=llama_token_to_piece(v,token,buf.data(),buf.size(),0,true);}
    require(n>=0,"piece conversion failed");return std::string(buf.data(),n);
}
static json task(llama_context *ctx,const llama_vocab *v,Capture &trace,const json &job) {
    const std::string dir=job.at("dir"),prompt=job.at("rendered");
    const std::string stop_file=job.at("stop_file"); const uint32_t seed=job.at("seed");
    auto pt=tokenize(v,prompt);
    require(pt.size()<llama_n_ctx(ctx),"prompt exceeds native context");
    const size_t remaining=llama_n_ctx(ctx)-pt.size();
    std::ofstream prompt_ids(dir+"/prompt_ids.json");
    prompt_ids << json(pt); prompt_ids.close(); require(prompt_ids.good(),"prompt checkpoint");
    std::ofstream journal(dir+"/tokens.jsonl");
    require(journal.good(),"token journal");
    llama_memory_clear(llama_get_memory(ctx),true);
    auto eval=[&](llama_token *p,int n) {
        auto b=llama_batch_get_one(p,n);
        require(llama_decode(ctx,b)==0,"llama_decode failed");
    };
    std::ofstream out(dir+"/trace.bin",std::ios::binary);
    require(out.good(),"cannot open trace");
    auto begin=Clock::now();
    for(size_t pos=0;pos<pt.size()-1;) {
        int n=std::min<size_t>(128,pt.size()-1-pos);eval(pt.data()+pos,n);pos+=n;
    }
    trace.begin(pt.back());eval(&pt.back(),1);trace.write(out);
    double prefill=elapsed(begin);
    auto chain=llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain,llama_sampler_init_top_k(40));
    llama_sampler_chain_add(chain,llama_sampler_init_top_p(0.95f,1));
    llama_sampler_chain_add(chain,llama_sampler_init_temp(0.65f));
    llama_sampler_chain_add(chain,llama_sampler_init_dist(seed));
    std::vector<int> generated; std::string answer,stop="context";
    begin=Clock::now();
    const auto limit=std::min(remaining,job.value("max_new",remaining));
    if(limit < remaining) stop="cap";
    for(size_t i=0;i<limit;++i) {
        if(access(stop_file.c_str(),F_OK)==0){ stop="collector_stop"; break; }
        int token=llama_sampler_sample(chain,ctx,-1);
        if(llama_vocab_is_eog(v,token)) {stop="eog";break;}
        auto fragment=piece(v,token);
        // Store raw piece bytes (some tokens are partial UTF-8) before committing the trace row.
        std::vector<unsigned char> bytes(fragment.begin(),fragment.end());
        journal<<json::array({token,bytes}).dump()<<'\n';
        journal.flush(); require(journal.good(),"token journal write");
        generated.push_back(token);answer+=fragment;
        trace.begin(token);eval(&token,1);trace.write(out);
    }
    llama_sampler_free(chain);out.close();require(out.good(),"trace close failed");
    json result={{"prompt_ids",pt},{"generated_ids",generated},{"response",answer},{"stop",stop},
                 {"prefill_seconds",prefill},{"decode_seconds",elapsed(begin)},{"row_bytes",sizeof(Row)}};
    std::ofstream meta(dir+"/response.json");
    meta<<result.dump(-1,' ',false,json::error_handler_t::replace);meta.close();require(meta.good(),"result write failed");
    return {{"tokens",generated.size()},{"prefill_seconds",prefill},{"decode_seconds",result["decode_seconds"]},{"stop",stop}};
}
int main(int argc,char **argv) try {
    require(argc==2,"usage: capture dense.gguf");
    llama_backend_init();ggml_backend_load_all();
    auto mp=llama_model_default_params();mp.n_gpu_layers=99;
    auto dev=ggml_backend_dev_by_name("CUDA0");require(dev,"CUDA0 missing");
    llama_model_tensor_buft_override overrides[]={{"^token_embd\\.weight$",ggml_backend_dev_buffer_type(dev)},{nullptr,nullptr}};
    mp.tensor_buft_overrides=overrides;
    auto model=llama_model_load_from_file(argv[1],mp);require(model,"model load failed");
    Capture c;auto cp=llama_context_default_params();cp.n_ctx=131072;cp.n_batch=512;cp.n_ubatch=128;
    cp.swa_full=false;cp.n_threads=4;cp.n_threads_batch=4;cp.n_seq_max=1;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k=cp.type_v=GGML_TYPE_F16;cp.cb_eval=callback;cp.cb_eval_user_data=&c;
    auto ctx=llama_init_from_model(model,cp);require(ctx,"context allocation failed");
    std::cout<<"READY"<<std::endl;
    std::string line;
    while(std::getline(std::cin,line)) {
        auto response=task(ctx,llama_model_get_vocab(model),c,json::parse(line));
        std::cout<<response.dump()<<std::endl;
    }
    llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;
} catch(const std::exception &e) {std::cerr<<"CAPTURE ERROR: "<<e.what()<<std::endl;return 1;}
