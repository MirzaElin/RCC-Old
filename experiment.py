import argparse,json,time,itertools,statistics as st
from pathlib import Path
import numpy as np
import torch
from rcc import OperatorBank,MLPBank,Compiler
torch.set_num_threads(1)
N,K=32,8
def data(seed,kind,coverage):
    rng=np.random.default_rng(seed); t=np.stack([rng.permutation(N) if kind=='permutation' else rng.integers(0,N,N) for _ in range(K)])
    pairs=list(itertools.product(range(K),repeat=2)); rng.shuffle(pairs); seen,unseen=pairs[:32],pairs[32:]
    def examples(ps,num):
        x=np.concatenate([rng.choice(N,num,replace=False) for p in ps]); p=np.repeat(np.array(ps),num,axis=0); y=x.copy()
        for j in range(p.shape[1]): y=t[p[:,j],y]
        return tuple(torch.from_numpy(v.astype(np.int64)) for v in (x,p,y))
    train=[examples([(i,) for i in range(K)],coverage),examples(seen,8)]
    programs={2:unseen}
    for l in [4,8,16]: programs[l]=list(dict.fromkeys(tuple(p) for p in rng.integers(0,K,(48,l))))
    tests={str(l):examples(ps,N) for l,ps in programs.items()}
    return train,tests,programs
def fit(cls,seed,train,steps):
    torch.manual_seed(seed); m=cls(N,K); opt=torch.optim.Adam(m.parameters(),lr=.045); g=torch.Generator().manual_seed(seed+10000)
    for step in range(steps):
        opt.zero_grad(); loss=0
        for x,p,y in train:
            i=torch.randint(len(x),(min(96,len(x)),),generator=g); probs=m(x[i],p[i]); loss+=-probs[torch.arange(len(i)),y[i]].clamp_min(1e-12).log().mean()
        loss.backward(); opt.step()
    return m.eval()
@torch.no_grad()
def evaluate(m,tests): return {k:float((m(x,p).argmax(-1)==y).float().mean()) for k,(x,p,y) in tests.items()}
@torch.no_grad()
def compiled(m,tests,programs):
    c=Compiler(m); r={}; parity={}; gate={}
    for l,ps in programs.items():
        k=str(l); x,p,y=tests[k]; pred=torch.cat([c.run(x[i*N:(i+1)*N],pr) for i,pr in enumerate(ps)]); base=m(x,p).argmax(-1)
        r[k]=float((pred==y).float().mean()); parity[k]=float((pred==base).float().mean()); gate[k]=sum(c.prepare(pr) is not None for pr in ps)/len(ps)
    return r,parity,gate
def measure(fn):
    vals=[]
    for _ in range(7):
        start=time.perf_counter_ns(); fn(); vals.append((time.perf_counter_ns()-start)/1000)
    return st.median(vals)
@torch.no_grad()
def benchmark(m,programs):
    out={}; x=torch.randint(N,(64,),generator=torch.Generator().manual_seed(123))
    for l in [4,8,16]:
        c=Compiler(m); ps=[p for p in programs[l] if c.prepare(p) is not None][:24]
        if not ps: continue
        def hard():
            for p in ps: c.hard_run(x,p)
        def soft():
            for p in ps: c.soft_run(x,p)
        def warm():
            for p in ps: c.run(x,p)
        def cold():
            fresh=Compiler(m)
            for p in ps: fresh.run(x,p)
        for f in [hard,soft,warm,cold]: f()
        out[str(l)]={'programs':len(ps),'queries_per_program':len(x),**{k+'_us':measure(f)/len(ps) for k,f in [('hard',hard),('soft',soft),('warm',warm),('cold',cold)]}}
    return out
def main():
    a=argparse.ArgumentParser(); a.add_argument('--steps',type=int,default=200); a.add_argument('--seeds',type=int,default=5); args=a.parse_args(); rows=[]
    for kind in ['permutation','many_to_one']:
        for cov in [8,32]:
            for seed in range(args.seeds):
                train,tests,ps=data(seed,kind,cov); bank=fit(OperatorBank,seed,train,args.steps); mlp=fit(MLPBank,seed,train,args.steps); r,p,g=compiled(bank,tests,ps)
                row={'task':kind,'primitive_examples_per_op':cov,'seed':seed,'operator':evaluate(bank,tests),'mlp':evaluate(mlp,tests),'rcc':r,'parity':p,'gate':g,'params':{'operator':sum(v.numel() for v in bank.parameters()),'mlp':sum(v.numel() for v in mlp.parameters())}}
                if cov==32: row['timing']=benchmark(bank,ps)
                rows.append(row); Path('results.json').write_text(json.dumps(rows,indent=2)); print(kind,cov,seed,r,row['mlp'],g,flush=True)
if __name__=='__main__': main()
