#include <cmath>
#include <cstring>
#include "llama.h"
#include <cuda_runtime_api.h>
#include "ggml-backend.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using json=nlohmann::json;
using Tokens=std::vector<llama_token>;
using Clock=std::chrono::steady_clock;
static void check(bool ok,const char *msg){if(!ok) throw std::runtime_error(msg);}
static double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
static Tokens tokenize(const llama_vocab *v,const std::string &s){
    Tokens ids(s.size()+16);
    int n=llama_tokenize(v,s.data(),s.size(),ids.data(),ids.size(),false,true);
    check(n>0,"tokenization");ids.resize(n);return ids;
}
static void decode(llama_context *ctx,llama_token *tokens,int n){
    auto batch=llama_batch_get_one(tokens,n);
    check(llama_decode(ctx,batch)==0,"decode failed");
}
static void save(const std::string &path,const json &j){
    std::ofstream out(path+".tmp");out<<j.dump(2)<<std::endl;out.close();check(out.good(),"json write");
    check(std::rename((path+".tmp").c_str(),path.c_str())==0,"rename");
}
int main(int argc,char **argv) try{
    check(argc==4,"eval MODEL MODE REFERENCE");
    const std::string mode=argv[2];
    llama_backend_init();ggml_backend_load_all();
    auto mp=llama_model_default_params();mp.n_gpu_layers=99;
    auto dev=ggml_backend_dev_by_name("CUDA0");check(dev,"CUDA0 unavailable");
    llama_model_tensor_buft_override overrides[]={{"^token_embd\\.weight$",ggml_backend_dev_buffer_type(dev)},{nullptr,nullptr}};
    mp.tensor_buft_overrides=overrides;
    auto *model=llama_model_load_from_file(argv[1],mp);check(model,"model load");
    auto cp=llama_context_default_params();cp.n_ctx=131072;cp.n_batch=512;cp.n_ubatch=128;cp.swa_full=false;
    cp.n_threads=8;cp.n_threads_batch=12;cp.n_seq_max=1;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;cp.type_k=cp.type_v=GGML_TYPE_F16;
    auto *ctx=llama_init_from_model(model,cp);check(ctx && llama_n_ctx(ctx)==131072,"128K context allocation");
    auto *v=llama_model_get_vocab(model);
    const int nv=llama_vocab_n_tokens(v);
    const bool exact=mode=="exact";
    auto prepare=[&](Tokens prompt){
        check(prompt.size()>1 && prompt.size()<512,"short prompt budget");
        llama_memory_clear(llama_get_memory(ctx),true);
        for(size_t offset=0;offset<prompt.size()-1;){
            size_t n=std::min<size_t>(128,prompt.size()-1-offset);
            decode(ctx,prompt.data()+offset,n); offset+=n;
        }
        decode(ctx,&prompt.back(),1);
        check(llama_memory_seq_pos_max(llama_get_memory(ctx),0)==int(prompt.size())-1,"position");
    };
    auto sync=[&](){
        llama_synchronize(ctx);
        check(cudaDeviceSynchronize()==cudaSuccess,"device sync");
    };
    auto greedy=[&](){
        const float *logits=llama_get_logits_ith(ctx,-1);
        return llama_token(std::max_element(logits,logits+nv)-logits);
    };
    json tasks;
    std::ifstream("suite.json")>>tasks;
    std::ofstream writer;std::ifstream reader;
    const std::string truth_path=argv[3];
    if(exact){
        writer.open(truth_path+".tmp",std::ios::binary);
        writer.write(reinterpret_cast<const char*>(&nv),sizeof(nv));
    }else{
        reader.open(truth_path,std::ios::binary);
        int width=0;reader.read(reinterpret_cast<char*>(&width),sizeof(width));
        check(reader.good() && width==nv,"reference vocabulary mismatch");
    }
    std::vector<float> stored(nv);
    json results=json::array();
    for(size_t task=0;task<tasks.size();++task){
        const auto &entry=tasks[task];
        const auto prompt=tokenize(v,entry.at("prompt")),truth=tokenize(v,entry.at("reference"));
        prepare(prompt);
        std::vector<double> losses,divergences;
        Tokens top;
        std::vector<float> rows(truth.size()*size_t(nv));
        sync();
        auto start=Clock::now();
        for(size_t i=0;i<truth.size();++i){
            auto id=truth[i];
            auto *dst=rows.data()+i*nv;
            const auto *src=llama_get_logits_ith(ctx,-1);
            std::memcpy(dst,src,nv*sizeof(float));
            top.push_back(std::max_element(dst,dst+nv)-dst);
            decode(ctx,&id,1);
        }
        sync();const double matched_seconds=seconds(start);
        for(size_t pos=0;pos<truth.size();++pos){
            auto id=truth[pos];const float *logits=rows.data()+pos*nv;
            const int key[3]={int(task),int(pos),id};
            if(exact){
                writer.write(reinterpret_cast<const char*>(key),sizeof(key));
                writer.write(reinterpret_cast<const char*>(logits),nv*sizeof(float));
                check(writer.good(),"reference write failed");
            }else{
                int actual[3];reader.read(reinterpret_cast<char*>(actual),sizeof(actual));
                reader.read(reinterpret_cast<char*>(stored.data()),nv*sizeof(float));
                check(reader.good() && std::equal(key,key+3,actual),"reference logit alignment");
            }
            auto *ref=exact?logits:stored.data();
            const int best=top[pos];
            const double m=logits[best],base=*std::max_element(ref,ref+nv);
            double sum=0,ref_sum=0,weighted_diff=0;
            for(int j=0;j<nv;++j){
                double relative=double(logits[j])-m,ref_relative=double(ref[j])-base;
                sum+=std::exp(relative);
                double w=std::exp(ref_relative);
                ref_sum+=w;weighted_diff+=w*(ref_relative-relative);
            }
            double nll=std::log(sum)+m-logits[id];
            double kl=weighted_diff/ref_sum+std::log(sum/ref_sum);
            check(std::isfinite(nll) && std::isfinite(kl) && kl>=-1e-10,"invalid distribution");
            losses.push_back(nll);divergences.push_back(std::max(0.,kl));
        }
        prepare(prompt);
        std::string body,reason="cap";Tokens generated;
        constexpr int cap=512;
        sync();start=Clock::now();int generated_forwards=0;
        for(int i=0;i<cap;++i){
            auto id=greedy();generated.push_back(id);
            if(llama_vocab_is_eog(v,id)){reason="eog";break;}
            char piece[8192];int n=llama_token_to_piece(v,id,piece,sizeof(piece),0,true);
            check(n>=0,"token piece");body.append(piece,n);
            decode(ctx,&id,1);++generated_forwards;
            if(body.find("```")!=std::string::npos){reason="fence";break;}
            if(body.find("<|end_message|>")!=std::string::npos){reason="message";break;}

        }
        sync();const double generated_seconds=seconds(start);
        results.push_back({{"matched_seconds",matched_seconds},{"generated_seconds",generated_seconds},{"generated_forwards",generated_forwards},{"name",entry.at("name")},{"prompt_tokens",prompt.size()},{"reference_ids",truth},
            {"greedy_reference_ids",top},{"nll",losses},{"kl",divergences},{"generated_ids",generated},
            {"body",body},{"cap",cap},{"finish",reason}});
        save(mode+"-quality.json",results);std::cerr<<"TASK_DONE "<<entry.at("name")<<std::endl;
    }
    if(exact){
        writer.close();check(writer.good(),"reference flush");
        check(std::rename((truth_path+".tmp").c_str(),truth_path.c_str())==0,"reference rename");
    }else check(reader.peek()==std::char_traits<char>::eof(),"extra reference logits");
    llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;
}catch(const std::exception &e){std::cerr<<"BENCH ERROR "<<e.what()<<std::endl;return 1;}
