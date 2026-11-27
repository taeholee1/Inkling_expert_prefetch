"""Fit the RAM-backed heads from independent exact-routing trajectories."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np
import torch
from fit import moments,norm,soft_targets,train_one
from trace_reader import read_task,lookahead_examples

STEPS = [s for s,p in enumerate([*range(6),*range(6,18),*range(6,18),*range(6,18),*range(18,24)])
         if s>=2 and p not in range(6,14)]

def split_data(tasks,step,training):
    parts=[];ids=[];scores=[];weights=[];sources=[]
    for folder,source in tasks:
        rows,info=read_task(folder)
        n=len(info['generated_ids'])
        if not n: continue
        emb,previous,early,chosen=lookahead_examples(rows,step)
        parts.append(np.concatenate((emb,previous,early),axis=1))
        ids.append(chosen.copy())
        if training:
            scores.append(rows['layer']['scores'][1:,step].copy())
            weights.append(np.full(n,1/np.sqrt(n),dtype=np.float32))
            sources.append(np.full(n,source,dtype=object))
    x=torch.from_numpy(np.concatenate(parts)).cuda()
    y=torch.from_numpy(np.concatenate(ids)).cuda().long()
    if not training: return x,y
    w=np.concatenate(weights);source=np.concatenate(sources)
    for group in set(source):
        sel=source==group
        w[sel]/=w[sel].mean(dtype=np.float64)
    raw=torch.from_numpy(np.concatenate(scores))
    teacher=torch.cat([soft_targets(chunk.cuda(),target) for chunk,target in zip(raw.split(8192),y.split(8192))])
    return x,y,teacher,torch.from_numpy(w).cuda()

def export(folder):
    file=folder/'predictor.bin'
    tmp=file.with_suffix('.tmp')
    with tmp.open('wb') as out:
        out.write(struct.pack('<4I',0x324B4E49,1,2304,128))
        for step in STEPS:
            head=torch.load(folder/f'step-{step:02}.pt',map_location='cpu',weights_only=True)
            assert head['step']==step
            out.write(struct.pack('<I',step))
            for value in [head['mean'],head['inverse_std']]:
                value.numpy().astype('<f4').tofile(out)
            for key in ['project.weight','project.bias','refine.weight','refine.bias']:
                head['weights'][key].numpy().astype('<f2').tofile(out)
    tmp.replace(file)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,default=11242026)
    args=p.parse_args()
    m=json.loads(args.manifest.read_text())
    def tasks(split):
        return [((args.manifest.parent/t['dir']).resolve(),t['source']) for t in m[split]]
    train,valid=tasks('train'),tasks('validation')
    if {p for p,_ in train} & {p for p,_ in valid}: raise ValueError('train/validation overlap')
    args.output.mkdir(parents=True,exist_ok=False)
    for step in STEPS:
        x,y,teacher,w=split_data(train,step,True)
        vx,vy=split_data(valid,step,False)
        mean,scale=moments(x);norm(x,mean,scale);norm(vx,mean,scale)
        counts=torch.bincount(y.flatten(),minlength=128)
        train_one(step,args.seed,'length_balanced',x,y,teacher,w,vx,vy,mean,scale,counts,args.output)
        print('Trained target execution',step,flush=True)
        del x,y,teacher,w,vx,vy,counts
    export(args.output)

if __name__=='__main__': main()
