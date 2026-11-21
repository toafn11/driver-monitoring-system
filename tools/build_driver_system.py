"""Assemble reproducible local bundle from the three already-locked checkpoints."""
import json,hashlib,shutil,zipfile
from pathlib import Path
from driver_system.policy import DEFAULT_POLICY
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'exports/driver_system_v1';out.mkdir(exist_ok=False)
models={}
for name,folder,expected in [
 ('gaze','gaze_v3_release_1','9c6e90e7a50ad7dd5bafe2c7021b75bf4c3cc1be5ec27087b86b1568a9505717'),
 ('drowsiness','drowsiness_v3_locked_seed43','01eb9e1288444b74bc9957fa9d4a40d13402ffddd4e0bf11fd0887471ca0b83f'),
 ('distraction','distraction11_locked_seed43','bab541c67d87b904fc15cb04e5042fe389e1d976a37d0f622b26ad4c264ec3fc')]:
 src=ROOT/'exports'/folder
 import torch
 path=src/'best.pt';assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
 c=torch.load(path,map_location='cpu',weights_only=True)
 shutil.copy2(path,out/(name+'.pt'))
 models[name]={'file':name+'.pt','sha256':expected,'classes':c['config']['classes'],'seed':c['config']['seed'],'epoch':c['epoch'],'preprocessing':c['config'].get('preprocessing'),'frame_test_completed':True}
 for lock in src.glob('*lock.json'):shutil.copy2(lock,out/(name+'_lock.json'))
shutil.copy2(ROOT/'models/face_landmarker.task',out/'face_landmarker.task')
shutil.copytree(ROOT/'driver_system',out/'driver_system',ignore=shutil.ignore_patterns('__pycache__'))
(out/'manifest.json').write_text(json.dumps({'version':'driver-system-v1','models':models,'policy':DEFAULT_POLICY,'alarm_policy_validated':False},indent=2))
(out/'requirements.txt').write_text('torch\nnumpy\nopencv-python\nmediapipe\nPillow\n')
shutil.copy2(ROOT/'HUONG_DAN_HE_THONG_VIDEO.md',out/'README.md')
with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
 for p in out.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(out.parent))
print(out.with_suffix('.zip'))
