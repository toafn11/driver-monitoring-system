"""Paired face/eye images from original video, with unchanged sample identities."""
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from training.dmd_gaze_crop import letterbox
from training.dmd_pack import safe_component, package


def eye_box(points,w,h):
    # Both eye corners and upper/lower lids; same geometry for every class/person.
    ids=[33,133,159,145,362,263,386,374]
    if len(points)<=max(ids):return None
    xy=np.array([(points[i].x*w,points[i].y*h) for i in ids])
    if not np.isfinite(xy).all():return None
    lo,hi=xy.min(0),xy.max(0);width=(hi[0]-lo[0])*1.35
    height=max((hi[1]-lo[1])*2.0,width*.40)
    if width<16 or height<8:return None
    cx,cy=(lo+hi)/2
    box=(max(0,int(cx-width/2)),max(0,int(cy-height/2)),min(w,int(np.ceil(cx+width/2))),min(h,int(np.ceil(cy+height/2))))
    return box if box[2]>box[0] and box[3]>box[1] else None


def prepare(source,output,model):
    import mediapipe as mp
    src,out=Path(source),Path(output)
    meta=json.loads((src/'metadata.json').read_text())
    assert (src/'READY').exists() and meta['kind']=='gaze'
    assert hashlib.sha256((src/'samples.csv').read_bytes()).hexdigest()==meta['samples_sha256']
    with (src/'samples.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    audit=json.loads((src/'audit.json').read_text());lookup={}
    for r in audit['records']:
        stem=Path(r['video']).stem;lookup[stem]=r;lookup[safe_component(stem)]=r
    out.mkdir(parents=True,exist_ok=False);quality=[]
    options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(Path(model).resolve())),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1,min_face_detection_confidence=.5,min_face_presence_confidence=.5)
    sessions=list(dict.fromkeys(r['session'] for r in rows))
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for i,session in enumerate(sessions,1):
            targets={int(r['source_frame']):r for r in rows if r['session']==session}
            cap=cv2.VideoCapture(lookup[session]['video']);last=max(targets);frame=0;done=0;missing=0
            try:
                while frame<=last and cap.grab():
                    if frame in targets:
                        ok,im=cap.retrieve()
                        if not ok:raise ValueError('Decode failed')
                        r=targets[frame];h,w=im.shape[:2]
                        detected=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
                        box=eye_box(detected.face_landmarks[0],w,h) if detected.face_landmarks else None
                        eye=np.zeros((224,224,3),np.uint8)
                        if box:
                            x0,y0,x1,y1=box;eye=letterbox(im[y0:y1,x0:x1],224)
                        else:missing+=1
                        face=cv2.imread(str(src/r['image']))
                        if face is None or face.shape!=(224,224,3):raise ValueError('Missing source face')
                        rel=Path('images')/r['subject']/safe_component(session)/f'{frame:08d}.png'
                        dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True)
                        # PNG preserves decoded baseline face pixels exactly.
                        if not cv2.imwrite(str(dest),np.concatenate([face,eye],axis=1)):raise OSError('Write failed')
                        quality.append(dict(image=rel.as_posix(),split=r['split'],subject=r['subject'],eye_found=bool(box),eye_box=box))
                        r['image']=rel.as_posix();done+=1
                    frame+=1
            finally:cap.release()
            if done!=len(targets):raise ValueError('Incomplete video')
            print(f'EYES {i}/{len(sessions)}: {done} samples, {missing} missing',flush=True)
    with (out/'samples.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    meta['parent_samples_sha256']=meta['samples_sha256']
    meta['samples_sha256']=hashlib.sha256((out/'samples.csv').read_bytes()).hexdigest()
    meta['layout']='face224_eye224_horizontal_v1'
    meta['preprocessing']='PNG 448x224: unchanged decoded crop-v1 face at left; original-video eye band letterboxed at right; black eye tile if missing; no flip'
    meta['eye_extraction']=dict(model_sha256=hashlib.sha256(Path(model).read_bytes()).hexdigest(),missing=sum(not q['eye_found'] for q in quality),samples=len(rows))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    (out/'eye_quality.json').write_text(json.dumps(quality,indent=2))
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    (out/'READY').write_text('Paired face-eye data complete\n')
    package(out,out.with_suffix('.zip'))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--model',default='models/face_landmarker.task');a=p.parse_args();prepare(a.source,a.output,a.model)
