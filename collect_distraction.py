"""Collect timestamped pose and provisional operator annotations in a stationary setup."""
import argparse
import csv
import json
import re
import time
from pathlib import Path
import cv2
from core.face_analyzer import FaceAnalyzer


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--subject',required=True);p.add_argument('--session',required=True)
    p.add_argument('--output',default='data/distraction')
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--face-model',default='models/face_landmarker.task')
    p.add_argument('--record-video',action='store_true',help='Explicitly save sampled frames for offline annotation review')
    a=p.parse_args()
    for value in (a.subject,a.session):
        if not re.fullmatch(r'[A-Za-z0-9_-]+',value):raise ValueError('Use simple alphanumeric subject/session IDs')
    folder=Path(a.output)/a.session
    if folder.exists():raise ValueError('Session folder already exists; use a new session ID')
    cap=cv2.VideoCapture(a.camera)
    if not cap.isOpened():cap.release();raise RuntimeError('Cannot open camera')
    analyzer=writer=None; intervals=[]; start=last=None; label='CALIBRATION';pending=None
    folder.mkdir(parents=True)
    metadata=dict(subject_id=a.subject,session_id=a.session,pose_convention='camera-v2',
        sample_fps=10,reviewed=False,annotation_source='provisional human key presses',
        video_recorded=a.record_video,video_timing='one video frame per poses.csv row; use timestamp_s, not nominal encoded FPS',
        completed=False)
    (folder/'session.json').write_text(json.dumps(metadata,indent=2))
    try:
        analyzer=FaceAnalyzer(model_path=a.face_model,use_image_mode=True,pose_convention='camera-v2')
        with (folder/'poses.csv').open('w',newline='',encoding='utf-8') as stream:
            csvout=csv.writer(stream);csvout.writerow(['timestamp_s','yaw','pitch','video_frame_index'])
            origin=time.monotonic();next_sample=0.;index=0
            while True:
                ok,frame=cap.read()
                if not ok:raise RuntimeError('Camera read failed')
                now=time.monotonic()-origin
                if now>=next_sample:
                    next_sample=(int(now*10)+1)/10
                    h,w=frame.shape[:2]
                    image=cv2.resize(frame,(640,round(h*640/w))) if w>640 else frame
                    face=analyzer.analyze(image)
                    if start is None:start=now
                    if pending and pending!=label:
                        if now>start:intervals.append((start,now,label))
                        start=now;label=pending
                    pending=None;last=now
                    csvout.writerow([f'{now:.9f}','' if face is None else face.yaw,'' if face is None else face.pitch,index])
                    stream.flush()
                    if a.record_video:
                        if writer is None:
                            writer=cv2.VideoWriter(str(folder/'review.avi'),cv2.VideoWriter_fourcc(*'MJPG'),10,(image.shape[1],image.shape[0]))
                            if not writer.isOpened():raise RuntimeError('Cannot open video writer')
                        writer.write(image)
                    index+=1
                cv2.putText(frame,f'LABEL: {label} - {now:.1f}s',(10,30),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,220,255),2)
                cv2.putText(frame,'1 Forward | 2 Short glance | 3 Long away | 0 Unknown | Q Stop',(10,60),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,220,255),1)
                cv2.putText(frame,'Initial: look forward, hold still >= 6s, then observer presses 1',(10,90),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,220,255),1)
                cv2.imshow('Collect distraction - operator labels, NOT predictions',frame)
                key=cv2.waitKey(1)&0xff
                if key==ord('q'):metadata['completed']=True;break
                mapping={ord('1'):'FORWARD',ord('2'):'GLANCE',ord('3'):'AWAY',ord('0'):'UNKNOWN'}
                if key in mapping and (label!='CALIBRATION' or now>=6.):pending=mapping[key]
    finally:
        cap.release();cv2.destroyAllWindows()
        if analyzer is not None:analyzer.close()
        if writer is not None:writer.release()
        if start is not None and last>start:intervals.append((start,last,label))
        with (folder/'annotations.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['start_s','end_s','label']);w.writerows(intervals)
        (folder/'session.json').write_text(json.dumps(metadata,indent=2))
        print('Saved:',folder,'Review annotations before setting reviewed=true; no split assigned automatically.')


if __name__=='__main__':main()
