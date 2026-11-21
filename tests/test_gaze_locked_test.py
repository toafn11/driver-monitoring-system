import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from torch import nn
from training import gaze_locked_test as locked
from training.dmd_train import DMDNet,FaceEyeBackbone


class LockedGazeTests(unittest.TestCase):
    def test_split_and_count_rejected(self):
        rows=[dict(subject=s,split='test',session=str(s),image=f'{s}.png',gaze=0) for s in [7,23,36]]
        self.assertEqual(len(locked.validate_rows(rows,locked.SPLITS,3)),3)
        with self.assertRaisesRegex(ValueError,'count'):locked.validate_rows(rows,locked.SPLITS)
        rows[0]['subject']=5
        with self.assertRaisesRegex(ValueError,'Subject'):locked.validate_rows(rows,locked.SPLITS,3)

    def test_test_only_inference_and_hash_guard(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';bundle=root/'bundle';data.mkdir();bundle.mkdir()
            rows=[]
            for s,split in [(1,'train'),(5,'val'),(7,'test'),(23,'test'),(36,'test')]:
                name=f'{s}.png'
                # Train/val files intentionally absent: evaluator must never open them.
                if split=='test':Image.fromarray(np.full((224,448,3),70,np.uint8)).save(data/name)
                rows.append(dict(subject=s,split=split,session=str(s),image=name,gaze=0))
            with (data/'samples.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            meta=dict(layout='face224_eye224_horizontal_v1',classes={'gaze':locked.CLASSES},split_subjects=locked.SPLITS,samples_sha256=locked.sha(data/'samples.csv'))
            (data/'metadata.json').write_text(json.dumps(meta));(data/'READY').touch()
            def factory(classes,**kwargs):
                self.assertFalse(kwargs['pretrained'])
                encoder=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(3,4))
                return DMDNet(classes,False,FaceEyeBackbone(encoder),8)
            model=factory(meta['classes'],pretrained=False)
            config=dict(seed=43,architecture='resnet18_face_eyes_multihead',input_view='face_eye',classes=meta['classes'],
                data_metadata_sha256=locked.sha(data/'metadata.json'),mean=[.485,.456,.406],std=[.229,.224,.225],dropout=.2)
            torch.save(dict(epoch=7,config=config,state_dict=model.state_dict()),bundle/'best.pt')
            checkpoint_hash=locked.sha(bundle/'best.pt');metadata_hash=locked.sha(data/'metadata.json')
            (bundle/'gaze_lock.json').write_text(json.dumps(dict(checkpoint_sha256=checkpoint_hash,data_metadata_sha256=metadata_hash)))
            original=locked.validate_rows
            with patch.object(locked,'CHECKPOINT_SHA256',checkpoint_hash),patch.object(locked,'METADATA_SHA256',metadata_hash),patch.object(locked,'DMDNet',factory),patch.object(locked,'validate_rows',lambda rows,splits:original(rows,splits,3)):
                report=locked.run_locked_test(data,bundle,root/'out',device='cpu',workers=0)
                self.assertEqual(report['test_samples'],3)
                self.assertTrue((root/'out'/'COMPLETE.json').exists())
                self.assertEqual(set(report['by_subject']),{'7','23','36'})
                (bundle/'best.pt').write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'checkpoint'):
                    locked.run_locked_test(data,bundle,root/'bad',device='cpu',workers=0)


if __name__=='__main__':unittest.main()
