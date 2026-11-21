"""Face crops at 10 FPS for separate eye-state and yawn heads."""
import hashlib
import json
from pathlib import Path
import cv2
import mediapipe as mp
from training.dmd_data import prepare
from training.dmd_gaze_crop import crop_box
from training.dmd_pack import package

if __name__=='__main__':
    out=Path('E:/dmd_prepared/dmd_2_drowsiness_face_v1')
    asset=Path('models/face_landmarker.task').resolve()
    options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(asset)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1,min_face_detection_confidence=.5,min_face_presence_confidence=.5)
    stats=dict(samples=0,full_frame_fallback=0)
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        def transform(image):
            h,w=image.shape[:2]
            result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
            box=crop_box(result.face_landmarks[0],w,h) if result.face_landmarks else None
            stats['samples']+=1
            if stats['samples']%1000==0:print('Face crops:',stats,flush=True)
            if box:
                x0,y0,x1,y1=box;return image[y0:y1,x0:x1]
            stats['full_frame_fallback']+=1;return image
        meta=prepare('E:/dataset/2/dmd','drowsiness',out,sample_fps=10,image_transform=transform,
            preprocessing='RGB MediaPipe face square 1.4x max side; full-frame fallback; letterbox224; JPEG90; no flip')
    meta['crop']=dict(version='drowsiness-face-v1',model_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),**stats)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    package(out,out.with_suffix('.zip'))
