"""Native CPU AdaptiveECELoss with independent right-closed bin assignment."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import torch
spec=importlib.util.spec_from_file_location('native_calibration_metrics',Path(__file__).resolve().parents[1]/'calibrate/evaluation/metrics.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def oracle(logits, labels, bins):
    c,p=torch.softmax(logits,dim=1).max(1)
    c=c.detach().numpy();ok=(p==labels).detach().numpy().astype(float)
    # Preserve the native quantile edge construction, but assign each item once.
    edges=np.interp(np.linspace(0,len(c),bins+1),np.arange(len(c)),np.sort(c))
    index=np.searchsorted(edges[1:],c,side='left')
    assert (index<bins).all()
    return sum(abs(c[index==i].sum()-ok[index==i].sum())/len(c) for i in range(bins))

class TestAdaptiveECE(unittest.TestCase):
    def check(self, logits, labels, bins):
        actual=float(m.AdaptiveECELoss(bins)(logits,labels).item())
        self.assertAlmostEqual(actual,oracle(logits,labels,bins),places=6)

    def test_all_tied_binary_wrong(self):
        for bins in (1,2,15):
            self.check(torch.zeros((2,2)),torch.ones(2,dtype=torch.long),bins)

    def test_all_tied_binary_correct(self):
        logits=torch.tensor([[1.0,0.0]]*5)
        for bins in (1,3,15):
            self.check(logits,torch.zeros(5,dtype=torch.long),bins)

    def test_all_tied_balanced(self):
        self.check(torch.zeros((4,2)),torch.tensor([0,1,0,1]),15)

    def test_mixed_minimum_and_permutations(self):
        logits=torch.tensor([[0.,0.],[0.,0.],[.5,0.],[.5,0.],[2.,0.],[3.,0.]])
        labels=torch.tensor([1,1,0,1,0,0])
        for bins in (1,2,3,15):
            self.check(logits,labels,bins)
            idx=torch.tensor([5,2,0,4,1,3])
            self.check(logits[idx],labels[idx],bins)

    def test_distinct_confidences(self):
        logits=torch.tensor([[.2,0.],[.8,0.],[1.5,0.],[3.,0.]])
        self.check(logits,torch.tensor([1,0,0,1]),3)

    def test_fixed_ece_control(self):
        self.assertAlmostEqual(float(m.ECELoss(15)(torch.zeros((2,2)),torch.ones(2,dtype=torch.long))),.5,places=6)

if __name__=='__main__': unittest.main()
