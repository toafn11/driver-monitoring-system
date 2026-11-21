"""Rebuild exactly the same Gaze samples from original video with face crops."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from training.dmd_pack import safe_component, package


def crop_box(landmarks,width,height):
    xy=np.array([(p.x*width,p.y*height) for p in landmarks])
    if not len(xy) or not np.isfinite(xy).all():return None
    lo,hi=xy.min(0),xy.max(0)
    side=min(int(np.ceil(max(hi-lo)*1.4)),width,height)
    if side<24:return None
    cx,cy=(lo+hi)/2
    x=max(0,min(width-side,int(cx-side/2)));y=max(0,min(height-side,int(cy-side/2)))
    return x,y,x+side,y+side


def letterbox(image,size):
    h,w=image.shape[:2];scale=size/max(h,w)
    small=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))))
    canvas=np.zeros((size,size,3),np.uint8)
    y=(size-small.shape[0])//2;x=(size-small.shape[1])//2
    canvas[y:y+small.shape[0],x:x+small.shape[1]]=small
    return canvas


def recrop(source,output,landmarker):
    import mediapipe as mp
    source,out=Path(source),Path(output)
    if not (source/'READY').exists():raise ValueError('Source dataset incomplete')
    meta=json.loads((source/'metadata.json').read_text())
    if meta['kind']!='gaze':raise ValueError('Gaze only')
    raw=(source/'samples.csv').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta['samples_sha256']:raise ValueError('Source manifest mismatch')
    with (source/'samples.csv').open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    audit=json.loads((source/'audit.json').read_text());lookup={}
    for record in audit['records']:
        stem=Path(record['video']).stem
        lookup[stem]=record;lookup[safe_component(stem)]=record
    if any(r['session'] not in lookup for r in rows):raise ValueError('Source session mapping missing')
    out.mkdir(parents=True,exist_ok=False);quality=[]
    options=mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(Path(landmarker).resolve())),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1,
        min_face_detection_confidence=.5,min_face_presence_confidence=.5)
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        sessions=list(dict.fromkeys(r['session'] for r in rows))
        for index,session in enumerate(sessions,1):
            selected=[r for r in rows if r['session']==session]
            targets={int(r['source_frame']):r for r in selected}
            if len(targets)!=len(selected):raise ValueError('Duplicate frame')
            video=Path(lookup[session]['video']);cap=cv2.VideoCapture(str(video));frame=0;done=0;fallback=0
            print(f'CROP {index}/{len(sessions)}: {session}',flush=True)
            try:
                while frame<=max(targets) and cap.grab():
                    if frame in targets:
                        ok,image=cap.retrieve()
                        if not ok:raise ValueError('Video decode failed')
                        row=targets[frame];h,w=image.shape[:2]
                        result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
                        box=crop_box(result.face_landmarks[0],w,h) if result.face_landmarks else None
                        if box:
                            x0,y0,x1,y1=box;pixels=image[y0:y1,x0:x1]
                        else:
                            pixels=image;fallback+=1
                        new=Path('images')/row['subject']/safe_component(session)/f'{frame:08d}.jpg'
                        dest=out/new;dest.parent.mkdir(parents=True,exist_ok=True)
                        if not cv2.imwrite(str(dest),letterbox(pixels,meta['size']),[cv2.IMWRITE_JPEG_QUALITY,90]):raise OSError('Write failed')
                        row['image']=new.as_posix()
                        quality.append(dict(image=row['image'],subject=row['subject'],split=row['split'],gaze=row['gaze'],
                            face_found=bool(box),box=list(box) if box else None))
                        done+=1
                    frame+=1
            finally:cap.release()
            if done!=len(targets):raise ValueError(f'Missing decoded frames: {done}/{len(targets)}')
            print(f'  {done} samples; full-frame fallback {fallback}',flush=True)
    with (out/'samples.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    meta['parent_samples_sha256']=meta['samples_sha256']
    meta['samples_sha256']=hashlib.sha256((out/'samples.csv').read_bytes()).hexdigest()
    meta['preprocessing']='RGB original-video MediaPipe face bbox square 1.4x max side, letterbox to size; full-frame fallback; no flip'
    meta['crop']=dict(version='face-box-v1',model_sha256=hashlib.sha256(Path(landmarker).read_bytes()).hexdigest(),
        full_frame_fallback=sum(not q['face_found'] for q in quality),samples=len(rows),padding_factor=1.4)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    (out/'crop_quality.json').write_text(json.dumps(quality,indent=2))
    shutil.copyfile(source/'audit.json',out/'audit.json')
    (out/'READY').write_text('Face crop dataset prepared\n')
    package(out,out.with_suffix('.zip'))
    print('CROP COMPLETE:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--landmarker',default='models/face_landmarker.task');a=p.parse_args()
    recrop(a.source,a.output,a.landmarker)
