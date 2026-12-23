import unittest
import torch
from torch import nn
from training import compress


def model(view='rgb'):
    torch.manual_seed(0);classes={'gaze':['a','b','c']} if view=='face_eye' else {'eyes':['close','open'],'yawn':['x','y','z']}
    return compress.new_model(dict(classes=classes,input_view=view,dropout=.2)).eval(),classes


class CompressTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)

    def test_prune_shrinks_network_and_leaves_original(self):
        m,classes=model();before={k:v.clone() for k,v in m.state_dict().items()};p=compress.prune(m,.5)
        self.assertTrue(all(torch.equal(v,before[k]) for k,v in m.state_dict().items()))
        self.assertLess(compress.size_mb(p),.6*compress.size_mb(m))
        for a,b in zip(compress.blocks(compress.encoder_of(m)),compress.blocks(compress.encoder_of(p))):
            self.assertEqual(b.conv1.out_channels,a.conv1.out_channels//2);self.assertEqual(b.conv2.out_channels,a.conv2.out_channels)
        self.assertEqual(p(torch.zeros(1,3,224,224))['yawn'].shape,(1,3))
        with self.assertRaises(ValueError):compress.prune(m,1)

    def test_removing_dead_channels_keeps_predictions(self):
        m,_=model()
        with torch.no_grad():
            for b in compress.blocks(compress.encoder_of(m)):
                b.conv1.weight[::2]=0;b.bn1.bias[::2]=0  # these channels always output zero
            x=torch.randn(2,3,224,224);a,b=m(x),compress.prune(m,.5)(x)
        for h in a:torch.testing.assert_close(a[h],b[h],rtol=1e-3,atol=1e-3)

    def test_int8_runs_for_both_layouts_and_zeroes_missing_eye(self):
        for view,width in (('rgb',224),('face_eye',448)):
            m,_=model(view);x=torch.randn(2,3,224,width);q=compress.quantize(m,[(x,None)])
            self.assertLess(compress.size_mb(q),.3*compress.size_mb(m));self.assertEqual(q(x).keys(),m(x).keys())

    def test_calibration_uses_every_class_without_duplicates(self):
        rows=[dict(image=i,y=0 if i<90 else i%3) for i in range(100)]+[dict(image=-1,y=-1)]
        out=compress.calibration_rows(rows,'y',12)
        self.assertEqual({r['y'] for r in out},{0,1,2});self.assertEqual(len({r['image'] for r in out}),12)

    def test_batchnorm_recalibration_restores_eval_and_momentum(self):
        m,_=model();compress.recalibrate_batchnorm(m,[(torch.randn(4,3,224,224)*3+1,None)])
        bn=compress.encoder_of(m).bn1;self.assertFalse(bn.training);self.assertEqual(bn.momentum,.1);self.assertGreater(float(bn.running_var.mean()),0)


if __name__=='__main__':unittest.main()
