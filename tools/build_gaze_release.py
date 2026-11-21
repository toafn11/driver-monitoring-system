"""Build a self-contained local inference handoff; never changes model weights."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'exports'/'gaze_v3_release_1'
OUT.mkdir(parents=True,exist_ok=False)
for name in ['best.pt','config.json','gaze_lock.json','validation.json','split_subjects.json']:
    shutil.copyfile(ROOT/'exports/gaze_v3_locked_seed43'/name,OUT/name)
shutil.copyfile(ROOT/'training/gaze_release_runtime.py',OUT/'gaze_runtime.py')
shutil.copyfile(ROOT/'models/face_landmarker.task',OUT/'face_landmarker.task')
shutil.copyfile(ROOT/'reports/gaze_final_test_verified.json',OUT/'test_report.json')
shutil.copyfile(ROOT/'reports/gaze_release_parity.json',OUT/'runtime_verification.json')

def function_text(file,names):
    source=file.read_text(encoding='utf-8');tree=ast.parse(source)
    return '\n\n'.join(ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names)

asset_hash=hashlib.sha256((OUT/'face_landmarker.task').read_bytes()).hexdigest()
pre='''"""Original RGB frame -> same face/eye pair as prepared DMD data. No webcam."""
from pathlib import Path
import hashlib
import cv2
import numpy as np
'''
pre+=function_text(ROOT/'training/dmd_gaze_crop.py',{'crop_box','letterbox'})+'\n\n'
pre+=function_text(ROOT/'training/dmd_gaze_eyes.py',{'eye_box'})+'\n\n'
pre+='''class PairPreprocessor:
    def __init__(self,model_path=None):
        import mediapipe as mp
        self.mp=mp
        path=Path(model_path) if model_path else Path(__file__).with_name('face_landmarker.task')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=ASSET_SHA256:raise ValueError('Landmarker asset hash mismatch')
        options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1,min_face_detection_confidence=.5,min_face_presence_confidence=.5)
        self.detector=mp.tasks.vision.FaceLandmarker.create_from_options(options)
    def process(self,rgb):
        if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:raise ValueError('Expected RGB uint8 image')
        detected=self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb)))
        points=detected.face_landmarks[0] if detected.face_landmarks else []
        h,w=rgb.shape[:2];face_box=crop_box(points,w,h) if points else None
        eyes=eye_box(points,w,h) if points else None
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        face=bgr
        if face_box:
            x0,y0,x1,y1=face_box;face=bgr[y0:y1,x0:x1]
        face=letterbox(face,224)
        # Training face pixels were decoded JPEG quality 90 before PNG pairing.
        ok,encoded=cv2.imencode('.jpg',face,[cv2.IMWRITE_JPEG_QUALITY,90])
        if not ok:raise ValueError('JPEG encoding failed')
        face=cv2.imdecode(encoded,cv2.IMREAD_COLOR)
        eye=np.zeros((224,224,3),np.uint8)
        if eyes:
            x0,y0,x1,y1=eyes;eye=letterbox(bgr[y0:y1,x0:x1],224)
        return cv2.cvtColor(np.concatenate([face,eye],1),cv2.COLOR_BGR2RGB),dict(face_available=bool(face_box),eye_available=bool(eyes))
    def close(self):self.detector.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
'''
pre+='\nASSET_SHA256='+repr(asset_hash)+'\n'
(OUT/'gaze_preprocess.py').write_text(pre,encoding='utf-8')
(OUT/'predict_raw.py').write_text('''"""Run on one still image, no webcam."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from gaze_preprocess import PairPreprocessor
from gaze_runtime import GazePredictor

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--device',default='cpu');p.add_argument('--save-pair')
    a=p.parse_args()
    with Image.open(a.image) as im:rgb=np.array(im.convert('RGB'))
    with PairPreprocessor() as prep:pair,quality=prep.process(rgb)
    if a.save_pair:Image.fromarray(pair).save(a.save_pair)
    result=GazePredictor(device=a.device).predict(pair);result.update(quality)
    print(json.dumps(result,indent=2))
''',encoding='utf-8')
(OUT/'requirements.txt').write_text('torch>=2.6\nnumpy\nPillow\n# For raw RGB preprocessing only:\nopencv-python\nmediapipe\n')
shutil.copyfile(ROOT/'GAZE_MODEL_CARD.md',OUT/'README.md')
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file()}
(OUT/'SHA256SUMS.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(OUT.with_suffix('.zip'),'x',compression=zipfile.ZIP_DEFLATED) as z:
    for p in OUT.iterdir():z.write(p,OUT.name+'/'+p.name)
print(OUT.with_suffix('.zip'))
