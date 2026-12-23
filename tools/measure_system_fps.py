"""Measure full-loop FPS of the released demo with the original and the compressed models.

Runs the demo's own code (decode, face landmarker, networks, alert policy, overlay); the released demo
is not modified. With --camera, frames stay in memory: nothing is recorded, uploaded or saved.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
INT8={'gaze':('int8_v1','gaze'),'drowsiness':('int8_v1','drowsiness'),'action':('int8_v1','distraction')}
VARIANTS={'original':None,'int8':INT8,'int8_gaze_pruned30':{**INT8,'gaze':('prune30_v1','gaze')}}


class GazeOnly(torch.nn.Module):
    """The exported network returns a dict of heads; GazePredictor expects the gaze logits."""
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,x):return self.model(x)['gaze']


def use_compressed(system,files):
    from training.compress import sha
    for branch,(folder,kind) in files.items():
        folder=ROOT/'exports'/folder;entry=json.loads((folder/'manifest.json').read_text())['models'][kind];path=folder/entry['file']
        if sha(path)!=entry['sha256']:raise ValueError(f'{path.name}: hash mismatch')
        predictor=getattr(system,branch)
        if entry['classes']!=system.manifest['models'][kind]['classes']:raise ValueError('Class order changed')
        model=torch.jit.load(str(path),map_location='cpu').eval()
        predictor.model=GazeOnly(model) if branch=='gaze' else model


def timed(store,name,function):
    def call(*args,**kwargs):
        t=time.perf_counter()
        try:return function(*args,**kwargs)
        finally:store[name]+=time.perf_counter()-t
    return call


class Pipeline:
    def __init__(self,demo,bundle,variant,body):
        from driver_system.runtime import DriverSystem
        from driver_system.demo_alerts import YawnDemoAlert,ObservationDemoAlert
        policy=demo.verify(bundle)['policy'];self.demo,self.body=demo,body
        self.system=DriverSystem(bundle,'cpu',body,policy_config=policy)
        if VARIANTS[variant]:use_compressed(self.system,VARIANTS[variant])
        self.yawn,self.monitor=YawnDemoAlert(),ObservationDemoAlert();self.parts=defaultdict(float);self.clock=0.
        self.system.preprocess.process=timed(self.parts,'face_landmarker_and_crop',self.system.preprocess.process)
        for b in INT8:p=getattr(self.system,b);p.predict=timed(self.parts,b,p.predict)
    def step(self,frame,show=False):
        self.clock+=.1
        t=time.perf_counter();r=self.system.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),self.clock)
        r=self.monitor.update(self.yawn.update(r));self.parts['process_total']+=time.perf_counter()-t
        t=time.perf_counter();panel=self.demo.overlay(frame,r,self.body,0)
        if show:cv2.imshow('FPS test - no recording',panel);cv2.waitKey(1)
        self.parts['overlay']+=time.perf_counter()-t
        return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True);source.add_argument('--videos',nargs='+');source.add_argument('--camera',type=int)
    p.add_argument('--demo-root',type=Path,default=ROOT.parent/'driver-monitoring-results');p.add_argument('--report',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=['face_only','all_branches'],default=['face_only','all_branches'])
    p.add_argument('--samples',type=int,default=30,help='Measured frames per block');p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--repeats',type=int,default=2);p.add_argument('--skip',type=int,default=14,help='Untimed video frames between samples')
    p.add_argument('--start',type=float,default=60,help='Video start, seconds');p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    # driver_system must come from the released demo; training.compress only needs the same Encoder class.
    sys.path[:0]=[str(a.demo_root),str(ROOT)]
    import demo
    if Path(demo.__file__).resolve().parent!=a.demo_root.resolve():raise ImportError('Wrong demo module')
    torch.set_num_threads(a.threads)
    configs={(v,m):Pipeline(demo,a.demo_root/'models',v,m=='all_branches') for m in a.modes for v in VARIANTS}
    times=defaultdict(list);parts=defaultdict(lambda:defaultdict(float));labels=defaultdict(dict);faces=defaultdict(int);shape=None
    sources=[a.camera] if a.camera is not None else a.videos
    for repeat in range(a.repeats):
        order=list(configs) if repeat%2==0 else list(configs)[::-1]
        for src in sources:
            for key in order:
                pipe=configs[key];cap=cv2.VideoCapture(src)
                if not cap.isOpened():raise ValueError(f'Cannot open {src}')
                if a.camera is None:cap.set(cv2.CAP_PROP_POS_MSEC,1000*(a.start+repeat*60))
                try:
                    for i in range(a.warmup+a.samples):
                        if a.camera is None:
                            for _ in range(a.skip):cap.grab()
                        before=dict(pipe.parts);t=time.perf_counter();ok,frame=cap.read();decode=time.perf_counter()-t
                        if not ok:raise ValueError(f'Cannot read {src}')
                        r=pipe.step(frame,a.camera is not None);total=time.perf_counter()-t
                        if i<a.warmup:continue
                        shape=frame.shape;times[key].append(total);parts[key]['read_frame']+=decode;faces[key]+=r['quality']['face_available']
                        for k,v in pipe.parts.items():parts[key][k]+=v-before.get(k,0)
                        if a.camera is None:labels[key][src,repeat,i]={h:q['label'] for h,q in r['predictions'].items()}
                finally:cap.release()
    result={}
    for key,t in times.items():
        ms=1000*np.array(t);result.setdefault(key[1],{})[key[0]]=dict(frames=len(t),fps=float(1000/ms.mean()),median_ms=float(np.median(ms)),
            p95_ms=float(np.percentile(ms,95)),face_found=faces[key],mean_ms_by_part={k:1000*v/len(t) for k,v in parts[key].items()})
    agreement={}
    for variant,mode in configs:
        x,y=labels['original',mode],labels[variant,mode]
        for h in('gaze','eyes','yawn','action'):
            pairs=[(x[k][h],y[k][h]) for k in x if h in x[k] and h in y[k]]
            if pairs and variant!='original':agreement.setdefault(mode,{}).setdefault(variant,{})[h]=[sum(u==v for u,v in pairs),len(pairs)]
    for pipe in configs.values():pipe.system.close()
    if a.camera is not None:cv2.destroyAllWindows()
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.write_text(json.dumps(dict(source='camera' if a.camera is not None else [Path(s).name for s in a.videos],frame_shape=shape,
        threads=a.threads,torch=str(torch.__version__),device='cpu',variants=VARIANTS,results=result,same_label_as_original=agreement,
        note='Every frame processed as fast as possible. Includes frame read, face landmarker, networks, alert policy and overlay drawing. '
        +('Includes the preview window; limited by the camera frame rate.' if a.camera is not None else 'Excludes camera capture, preview window and sound.')),indent=2))
    for mode,v in result.items():
        for k,r in v.items():print(mode,k,f"{r['fps']:.1f} FPS, median {r['median_ms']:.0f} ms, P95 {r['p95_ms']:.0f} ms, face {r['face_found']}/{r['frames']}",{n:round(q,1) for n,q in r['mean_ms_by_part'].items()})
    print(shape,agreement)


if __name__=='__main__':main()
