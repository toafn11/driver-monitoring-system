import unittest
import torch
from torch import nn
from training.dmd_train import freeze_batchnorm


class GazeV2Tests(unittest.TestCase):
    def test_bn_statistics_frozen_but_gradients_flow(self):
        model=nn.Sequential(nn.Conv2d(3,4,3),nn.BatchNorm2d(4),nn.Dropout(.2))
        model.train();freeze_batchnorm(model)
        before=model[1].running_mean.clone()
        model(torch.randn(4,3,16,16)).square().mean().backward()
        self.assertTrue(torch.equal(before,model[1].running_mean))
        self.assertIsNotNone(model[0].weight.grad)
        self.assertIsNotNone(model[1].weight.grad)
        self.assertTrue(model[2].training)

if __name__=='__main__':unittest.main()
