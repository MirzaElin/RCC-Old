import torch
from torch import nn
import torch.nn.functional as F
class OperatorBank(nn.Module):
    def __init__(self,n=32,k=8):
        super().__init__(); self.n=n; self.logits=nn.Parameter(torch.randn(k,n,n)*.02)
    def matrices(self): return self.logits.softmax(-1)
    def forward(self,x,ops):
        z=F.one_hot(x,self.n).float(); m=self.matrices()
        for j in range(ops.shape[1]): z=torch.bmm(z[:,None,:],m[ops[:,j]]).squeeze(1)
        return z
class MLPBank(nn.Module):
    def __init__(self,n=32,k=8,h=16):
        super().__init__(); self.n=n
        self.a=nn.Parameter(torch.randn(k,n,h)*.2); self.b=nn.Parameter(torch.zeros(k,h)); self.c=nn.Parameter(torch.randn(k,h,n)*.2); self.d=nn.Parameter(torch.zeros(k,n))
    def forward(self,x,ops):
        z=F.one_hot(x,self.n).float()
        for j in range(ops.shape[1]):
            o=ops[:,j]; h=torch.bmm(z[:,None,:],self.a[o]).squeeze(1)+self.b[o]
            z=(torch.bmm(F.gelu(h)[:,None,:],self.c[o]).squeeze(1)+self.d[o]).softmax(-1)
        return z
class Compiler:
    """Frozen operator snapshot. Exhaustive finite-state parity gate; no labels."""
    def __init__(self,model):
        self.m=model.matrices().detach().clone(); self.hard=self.m.argmax(-1); self.n=model.n
        self.states=torch.arange(self.n); self.identity=torch.eye(self.n); self.prefix={():self.states}; self.verified={}
    def compose(self,p):
        if p not in self.prefix: self.prefix[p]=self.hard[p[-1],self.compose(p[:-1])]
        return self.prefix[p]
    def prepare(self,p):
        if p not in self.verified:
            z=self.identity
            for o in p: z=z@self.m[o]
            a=self.compose(p); self.verified[p]=a if torch.equal(a,z.argmax(-1)) else None
        return self.verified[p]
    def run(self,x,p):
        a=self.prepare(p); return a[x] if a is not None else self.soft_run(x,p)
    def hard_run(self,x,p):
        for o in p: x=self.hard[o,x]
        return x
    def soft_run(self,x,p):
        z=self.identity[x]
        for o in p: z=z@self.m[o]
        return z.argmax(-1)
