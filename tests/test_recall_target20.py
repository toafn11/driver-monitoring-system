import unittest
import numpy as np
from training.recall_target20 import target_threshold,curve


class RecallTargetTests(unittest.TestCase):
    def test_target_and_largest_threshold(self):
        y=np.array([1]*10+[0]*2);p=np.array([.9,.8,.7,.6,.5,.4,.3,.2,.1,.05,.8,.02])
        t=target_threshold(y,p,.9)
        self.assertEqual(t,.1)
        self.assertEqual(((p>=t)&(y==1)).sum(),9)
        self.assertLess(((p>t)&(y==1)).sum(),9)

    def test_ties_and_full_recall(self):
        y=np.array([1,1,1,0]);p=np.array([.5,.2,.2,.2])
        t=target_threshold(y,p,1.)
        self.assertEqual(t,.2)
        self.assertEqual(curve(y,p)[-1]['true_positive'],3)
        self.assertEqual(curve(y,p)[-1]['false_positive'],1)

    def test_curve_agrees_with_direct_counts(self):
        y=np.array([0,1,0,1]);p=np.array([.1,.9,.4,.4])
        for r in curve(y,p):
            mask=p>=r['threshold']
            self.assertEqual(r['true_positive'],int((mask&(y==1)).sum()))
            self.assertEqual(r['false_positive'],int((mask&(y==0)).sum()))

    def test_invalid_inputs(self):
        for target in (0,1.1,float('nan')):
            with self.assertRaises(ValueError):target_threshold([0,1],[.2,.3],target)
        with self.assertRaises(ValueError):target_threshold([0,1],[.2,float('nan')],.9)
        with self.assertRaises(ValueError):target_threshold([0,0],[.2,.3],.9)
