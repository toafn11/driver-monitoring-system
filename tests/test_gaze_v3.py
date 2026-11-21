import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from PIL import Image
import torch
from torch import nn
from training.dmd_gaze_eyes import eye_box
from training.dmd_train import Images,FaceEyeBackbone,DMDNet,run


class GazeV3Tests(unittest.TestCase):
    def test_eye_box_bounds_and_invalid(self):
        self.assertIsNone(eye_box([],1280,720))
        points=[SimpleNamespace(x=.5,y=.5) for _ in range(478)]
        self.assertIsNone(eye_box(points,1280,720))
        points[33]=SimpleNamespace(x=.01,y=.02)
        box=eye_box(points,1280,720)
        self.assertTrue(0<=box[0]<box[2]<=1280 and 0<=box[1]<box[3]<=720)
        points[33]=SimpleNamespace(x=float('nan'),y=.02)
        self.assertIsNone(eye_box(points,1280,720))

    def test_missing_eye_mask_and_gradient(self):
        encoder=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(3,4))
        model=FaceEyeBackbone(encoder)
        x=torch.randn(2,3,224,448)
        x[0,:,:,224:]=torch.tensor([-.485/.229,-.456/.224,-.406/.225])[:,None,None]
        out=model(x)
        self.assertEqual(tuple(out.shape),(2,8))
        self.assertTrue(torch.equal(out[0,4:],torch.zeros(4)))
        out.square().mean().backward()
        self.assertIsNotNone(encoder[2].weight.grad)

    def test_paired_training_and_unread_test(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            data=Path(d)/'data';data.mkdir();rows=[]
            for split,subject in [('train',1),('val',5),('test',7)]:
                for i in range(4):
                    a=np.full((224,448,3),60+i*30,np.uint8)
                    if i%2==0:a[:,224:]=0
                    path=f'{split}_{i}.png'
                    if split!='test':Image.fromarray(a).save(data/path)
                    rows.append(dict(image=path,subject=subject,split=split,session=split,gaze=i%2))
            with (data/'samples.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            meta=dict(format='dmd-rgb-v1',kind='gaze',classes={'gaze':['front','right']},size=224,
                layout='face224_eye224_horizontal_v1',preprocessing='test',split_subjects={'train':[1],'val':[5],'test':[7]},
                samples_sha256=hashlib.sha256((data/'samples.csv').read_bytes()).hexdigest())
            (data/'metadata.json').write_text(json.dumps(meta));(data/'READY').touch()
            image,_=Images(data,rows,['gaze'],True,'face_eye')[0]
            black=torch.tensor([-.485/.229,-.456/.224,-.406/.225])[:,None,None]
            self.assertTrue(torch.allclose(image[:,:,224:],black.expand(3,224,224)))
            def factory(classes):
                encoder=nn.Sequential(nn.Conv2d(3,4,3,stride=8),nn.BatchNorm2d(4),nn.AdaptiveAvgPool2d(1),nn.Flatten())
                return DMDNet(classes,False,FaceEyeBackbone(encoder),8)
            out=Path(d)/'out'
            run(data,out,'gaze',epochs=3,batch_size=2,workers=0,device='cpu',model_factory=factory,
                architecture='resnet18_face_eyes',freeze_bn=True,input_view='face_eye')
            c=torch.load(out/'best.pt',weights_only=True)
            self.assertEqual(c['config']['input_view'],'face_eye')
            self.assertFalse(json.loads((out/'complete.json').read_text())['test_evaluated'])
            with self.assertRaisesRegex(ValueError,'layout'):
                run(data,Path(d)/'bad','gaze',device='cpu',model_factory=factory)


if __name__=='__main__':unittest.main()
