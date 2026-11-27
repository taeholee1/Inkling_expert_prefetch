"""Fit one full-score classifier with the measured optimizer and validation criterion."""
import json
import math
import torch
from torch.nn import functional as F
from predictor import Predictor, restore_head

def save(path, value):
    path.write_text(json.dumps(value,indent=2)+"\n")

def soft_targets(raw,y):
    ranks=raw.sort(1,descending=True).values
    assert (raw.gather(1,y).amin(1)>=ranks[:,7]-1e-6).all()
    cutoff=(ranks[:,7:8]+ranks[:,8:9])/2
    width=((ranks[:,3:4]-ranks[:,15:16])/3).clamp_min(1e-6)
    soft=torch.sigmoid((raw-cutoff)/width)
    return soft/soft.sum(1,keepdim=True)

def moments(x):
    sums=torch.zeros(x.shape[1],device='cuda');sq=torch.zeros_like(sums)
    for v in x.split(2048):
        f=v.float();sums+=f.sum(0);sq+=f.square().sum(0)
    mean=sums/len(x);return mean,(sq/len(x)-mean.square()).clamp_min(1e-6).rsqrt()
def norm(x,mean,scale):
    for v in x.split(2048):
        v.copy_((v.float()-mean)*scale)
        if not v.isfinite().all():raise ValueError('nonfinite normalized feature')
@torch.inference_mode()
def hits(model,x,y):
    found=[]
    for a,b in zip(x.split(2048),y.split(2048)):
        with torch.autocast('cuda',dtype=torch.float16):logits=model(a)
        assert logits.isfinite().all()
        ids=logits.float().argsort(dim=1,descending=True,stable=True)[:,:8]
        found.append((ids[:,:,None]==b[:,None,:]).any(-1).sum(-1))
    return torch.cat(found)
def train_one(step,seed,recipe,x,y,teacher,w,vx,vy,mean,scale,counts,folder):
    torch.manual_seed(seed+step)
    model=Predictor().cuda()
    with torch.no_grad():
        prior=(counts.float()+1).log()
        model.project.bias.copy_(prior-prior.mean())
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256)
    folder.mkdir(parents=True,exist_ok=True)
    best=-1;history=[]
    for epoch in range(1,17):
        opt.param_groups[0]['lr']=.00015+.00085*(1+math.cos(math.pi*(epoch-1)/16))/2
        model.train()
        for ix in torch.randperm(len(x),device='cuda').split(1024):
            opt.zero_grad(set_to_none=True)
            # Volta's half-precision backward GEMM can reject very small tail batches.
            mixed = len(ix) >= 8
            batch = x[ix] if mixed else x[ix].float()
            with torch.autocast('cuda',dtype=torch.float16,enabled=mixed):
                logp=F.log_softmax(model(batch).float(),dim=1)
                per=-.5*(logp.gather(1,y[ix]).mean(1)+(teacher[ix]*logp).sum(1))
                loss=(per*w[ix]).mean() if recipe=='length_balanced' else per.mean()
            scaler.scale(loss).backward();scaler.step(opt);scaler.update()
        model.eval()
        score=int(hits(model,vx,vy).sum());history.append(score)
        if score>best:
            best=score;best_epoch=epoch
            weights={k:v.detach().half().cpu() for k,v in model.state_dict().items()}
        elif epoch-best_epoch>=4:break
    head=dict(step=step,weights=weights,mean=mean.cpu(),inverse_std=scale.cpu(),train_expert_counts=counts.cpu(),
        frequency_top8=counts.cpu().argsort(descending=True,stable=True)[:8],selected_epoch=best_epoch)
    score=int(hits(restore_head(head,'cuda'),vx,vy).sum())
    f=folder/f'step-{step:02}.pt'
    tmp=f.with_suffix('.partial');torch.save(head,tmp);tmp.replace(f)
    save(f.with_suffix('.json'),dict(validation_hits=score,validation_decisions=len(vy),epoch=best_epoch,
        training_tokens=len(x),seed=seed,recipe=recipe,history=history))
