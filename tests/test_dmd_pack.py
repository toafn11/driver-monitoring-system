import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
import zipfile
from training.dmd_pack import package,safe_component


class PackTests(unittest.TestCase):
    def test_safe_distinct_names(self):
        self.assertNotEqual(safe_component('g;1'),safe_component('g+1'))
        for s in ['g;1','g+1','../bad','ảnh','valid_name']:
            self.assertRegex(safe_component(s),r'^[A-Za-z0-9_.-]+$')

    def test_repack_updates_manifest_hash_and_preserves_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'source';root.mkdir()
            name='images/1/gA_1_09;15+01;00/0000.jpg'
            image=root/name;image.parent.mkdir(parents=True);image.write_bytes(b'original image bytes')
            row=dict(image=name,session='gA_1_09;15+01;00',subject='1',split='train',gaze='2')
            with (root/'samples.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
            raw=(root/'samples.csv').read_bytes()
            (root/'metadata.json').write_text(json.dumps(dict(samples_sha256=hashlib.sha256(raw).hexdigest(),videos=[])))
            (root/'READY').touch()
            result=package(root,Path(tmp)/'safe.zip')
            with zipfile.ZipFile(result) as z:
                self.assertTrue(all(re.fullmatch(r'[A-Za-z0-9_./-]+',n) for n in z.namelist()))
                new=z.read('safe/samples.csv');r=next(csv.DictReader(io.StringIO(new.decode())))
                self.assertEqual(z.read('safe/'+r['image']),image.read_bytes())
                self.assertEqual(r['gaze'],'2');self.assertEqual(r['split'],'train')
                self.assertEqual(json.loads(z.read('safe/metadata.json'))['samples_sha256'],hashlib.sha256(new).hexdigest())
            self.assertEqual((root/'samples.csv').read_bytes(),raw)


if __name__=='__main__':unittest.main()
