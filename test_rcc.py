import torch
from rcc import OperatorBank, MLPBank, Compiler
from experiment import data

def test_recursive_composition_order():
    m=OperatorBank(4,2)
    with torch.no_grad():
        m.logits.fill_(-30)
        for i in range(4):
            m.logits[0,i,(i+1)%4]=30
            m.logits[1,i,(-i)%4]=30
    c=Compiler(m); x=torch.arange(4)
    assert torch.equal(c.run(x,(0,1)), (-(x+1))%4)
    assert not torch.equal(c.run(x,(0,1)), c.run(x,(1,0)))
    assert c.prepare((0,1)) is not None
    assert (0,) in c.prefix

def test_fallback_parity():
    torch.manual_seed(44); m=OperatorBank(8,3); c=Compiler(m); x=torch.arange(8)
    rejected=0
    for p in [(0,1),(1,2,0),(2,1,0,2)]:
        rejected+=c.prepare(p) is None
        assert torch.equal(c.run(x,p),c.soft_run(x,p))
    assert rejected>0

def test_holdout():
    tr,te,ps=data(0,'permutation',8)
    assert set(map(tuple,tr[1][1].tolist())).isdisjoint(ps[2])
    assert set(len(p) for p in ps[16])=={16}

def test_parameter_match():
    a=sum(p.numel() for p in OperatorBank().parameters()); b=sum(p.numel() for p in MLPBank().parameters()); assert abs(a-b)/a<.05
