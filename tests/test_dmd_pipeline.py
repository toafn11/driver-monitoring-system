import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn

from training.dmd_data import camera_delay, labels_at, head_label, split_for
from training.dmd_train import DMDNet, run


class DMDTests(unittest.TestCase):
    def test_shift_earliest_camera(self):
        doc={'streams':{k+'_camera':{'stream_properties':{'sync':{'frame_shift':v}}} for k,v in [('face',0),('body',7),('hands',16)]}}
        self.assertEqual(camera_delay(doc,'body'),7)
        doc['streams']['body_camera']['stream_properties']['sync']['frame_shift']=-5
        self.assertEqual(camera_delay(doc,'face'),5)
        self.assertEqual(camera_delay(doc,'body'),0)

    def test_inclusive_intervals_and_occlusion(self):
        a=lambda t,s,e:dict(type=t,frame_intervals=[dict(frame_start=s,frame_end=e)])
        doc={'actions':{'0':a('gaze_zone/front',3,5),'1':a('occlusion/face',4,4)}}
        self.assertEqual(labels_at(doc,'gaze',2,'face'),{})
        self.assertEqual(labels_at(doc,'gaze',3,'face'),{'gaze':'front'})
        self.assertEqual(labels_at(doc,'gaze',4,'face'),{})
        self.assertEqual(labels_at(doc,'gaze',5,'face'),{'gaze':'front'})
        self.assertEqual(labels_at(doc,'gaze',6,'face'),{})

    def test_unknowns_and_simultaneous_heads(self):
        self.assertIsNone(head_label('gaze','gaze_zone/not_valid'))
        self.assertIsNone(head_label('drowsiness','eyes_state/undefined'))
        self.assertIsNone(head_label('distraction','driver_actions/unclassified'))
        a=lambda t:dict(type=t,frame_intervals=[dict(frame_start=0,frame_end=1)])
        doc={'actions':{'0':a('eyes_state/close'),'1':a('yawning/Yawning with hand')}}
        self.assertEqual(labels_at(doc,'drowsiness',0,'face'),{'eyes':'close','yawn':'yawning_with_hand'})

    def test_split_shared_across_parts(self):
        self.assertEqual(split_for(5),'val');self.assertEqual(split_for(7),'test')
        with self.assertRaises(ValueError):split_for(99)

    def test_cpu_train_checkpoint_and_test_not_read(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=root/'data';data.mkdir();rows=[]
            for split,subject in [('train',1),('val',5),('test',7)]:
                for i in range(6):
                    name=f'{split}_{i}.jpg'
                    if split!='test': Image.fromarray(np.full((32,32,3),i*30,dtype=np.uint8)).save(data/name)
                    rows.append(dict(image=name,subject=subject,split=split,session=split,eyes=i%2,yawn=-1 if i==5 else i%2))
            with (data/'samples.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            meta=dict(format='dmd-rgb-v1',kind='drowsiness',classes={'eyes':['close','open'],'yawn':['no_yawn','yawn']},
                size=32,preprocessing='test',split_subjects={'train':[1],'val':[5],'test':[7]},
                samples_sha256=hashlib.sha256((data/'samples.csv').read_bytes()).hexdigest())
            (data/'metadata.json').write_text(json.dumps(meta));(data/'READY').touch()
            factory=lambda classes:DMDNet(classes,False,nn.Sequential(nn.Conv2d(3,8,3),nn.AdaptiveAvgPool2d(1),nn.Flatten()),8)
            report=run(data,root/'out','drowsiness',epochs=3,batch_size=3,workers=0,device='cpu',model_factory=factory)
            self.assertEqual(set(report),{'eyes','yawn'})
            complete=json.loads((root/'out'/'complete.json').read_text())
            self.assertFalse(complete['test_evaluated'])
            ckpt=torch.load(root/'out'/'best.pt',weights_only=True)
            self.assertTrue(ckpt['config']['smoke_model'])
            model=factory(meta['classes']);model.load_state_dict(ckpt['state_dict'])
            # Exercise the v2 policy through the actual train/evaluate/checkpoint path.
            bn_factory=lambda classes:DMDNet(classes,False,nn.Sequential(
                nn.Conv2d(3,8,3),nn.BatchNorm2d(8),nn.AdaptiveAvgPool2d(1),nn.Flatten()),8)
            run(data,root/'out_v2','drowsiness',epochs=3,batch_size=3,workers=0,
                device='cpu',model_factory=bn_factory,freeze_bn=True)
            ckpt2=torch.load(root/'out_v2'/'best.pt',weights_only=True)
            self.assertTrue(ckpt2['config']['freeze_bn'])
            self.assertTrue(torch.equal(ckpt2['state_dict']['backbone.1.running_mean'],torch.zeros(8)))
            # v3 retains transition frames for yawn, masks them only for eyes,
            # and must still train successfully with every test image absent.
            for r in rows:
                r['eyes']=[0,2,1,3,0,2][int(r['image'].split('_')[1].split('.')[0])]
            with (data/'samples.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            meta['classes']['eyes']=['close','closing','open','opening']
            meta['samples_sha256']=hashlib.sha256((data/'samples.csv').read_bytes()).hexdigest()
            (data/'metadata.json').write_text(json.dumps(meta))
            run(data,root/'out_v3','drowsiness',epochs=3,batch_size=3,workers=0,
                device='cpu',model_factory=bn_factory,freeze_bn=True,eye_policy='stable_binary_v1')
            ckpt3=torch.load(root/'out_v3'/'best.pt',weights_only=True)
            self.assertEqual(ckpt3['config']['classes']['eyes'],['close','open'])
            predictions=np.load(root/'out_v3'/'validation_predictions.npz')
            self.assertEqual(predictions['labels'][:,0].tolist(),[0,1,-1,-1,0,1])
            self.assertEqual(predictions['labels'][:,1].tolist(),[0,1,0,1,0,-1])
            self.assertEqual(predictions['eyes'].shape,(6,2))
            predictions.close()


if __name__=='__main__':unittest.main()
