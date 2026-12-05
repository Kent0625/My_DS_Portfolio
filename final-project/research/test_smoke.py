"""Fast checks on the kernel, pairing and regression metrics. No private data required."""
import unittest
import numpy as np
import torch
from torch import nn
from experiments import OutputBranch,kernel
from verify import metrics

class Smoke(unittest.TestCase):
    def test_match_and_orientation(self):
        written=kernel("programmed",7);random=kernel("matched",7)
        for k in (written,random):
            self.assertAlmostEqual(k.norm().item(),1,places=6)
            self.assertAlmostEqual(k.mean().item(),0,places=6)
        self.assertTrue(torch.all(written[:128]==-1/16))
        self.assertTrue(torch.all(written[128:]==1/16))

    def test_branch_pair(self):
        torch.manual_seed(12)
        base=nn.Module();base.output=nn.Linear(64,1);base.scale=2;base.offset=1
        x=torch.randn(8,256);h=torch.randn(8,64);train=torch.arange(5)
        a=OutputBranch(base,"programmed",True,7,x,train)
        b=OutputBranch(base,"matched",True,7,x,train)
        self.assertTrue(torch.equal(a(h,x),b(h,x)))
        self.assertEqual(sum(v.numel() for v in a.parameters()),sum(v.numel() for v in b.parameters()))
        x[5:]+=100
        c=OutputBranch(base,"programmed",True,7,x,train)
        self.assertTrue(torch.equal(a.mu,c.mu) and torch.equal(a.sd,c.sd))

    def test_tolerance_is_inclusive(self):
        result=metrics(np.array([0.,1.]),np.array([.5,1.25]))
        self.assertEqual(result["within_50"],100)
        self.assertEqual(result["within_25"],50)
        self.assertEqual(result["bias"],.375)

if __name__=="__main__":unittest.main()
