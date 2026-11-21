import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from training.dmd_data import prepare


class ExclusionTests(unittest.TestCase):
    def test_excluded_actions_are_not_relabelled_safe(self):
        class Capture:
            def __init__(self,*a):self.n=0
            def get(self,k):return 29.76 if k==cv2.CAP_PROP_FPS else 90
            def grab(self):self.n+=1;return self.n<=90
            def retrieve(self):return True,np.full((32,64,3),100,np.uint8)
            def release(self):pass
        doc={'actions':{str(i):{'type':'driver_actions/'+label,'frame_intervals':[{'frame_start':i*30,'frame_end':i*30+29}]} for i,label in enumerate(['safe_drive','standstill_or_waiting','drinking'])}}
        audit=dict(classes={'action':['drinking','safe_drive','standstill_or_waiting']},records=[dict(annotation='mock.json',video='mock.mp4',subject=1,split='train',camera='body',delay=0)],errors=[])
        with tempfile.TemporaryDirectory() as tmp,patch('training.dmd_data.inventory',return_value=audit),patch('training.dmd_data.read_annotation',return_value=doc),patch('cv2.VideoCapture',Capture):
            out=Path(tmp)/'prepared'
            m=prepare('ignored','distraction',out,max_frames_per_video=90,exclude_actions=('standstill_or_waiting',))
            with (out/'samples.csv').open(newline='') as f:rows=list(csv.DictReader(f))
            self.assertTrue(rows)
            self.assertFalse(any(30<=int(r['source_frame'])<=59 for r in rows))
            self.assertEqual(m['classes']['action'],['drinking','safe_drive'])
            for r in rows:
                self.assertEqual(m['classes']['action'][int(r['action'])],'safe_drive' if int(r['source_frame'])<30 else 'drinking')

if __name__=='__main__':unittest.main()
