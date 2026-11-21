"""Prepare one downloaded DMD part locally before uploading compact images to Kaggle."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
from training.dmd_data import prepare
from training.dmd_pack import package


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--part',type=int,choices=[1,2,3],required=True)
    p.add_argument('--root',type=Path,default=Path('E:/dataset'))
    p.add_argument('--out',type=Path,default=Path('E:/dmd_prepared'))
    p.add_argument('--zip',action='store_true')
    args=p.parse_args();kind={1:'gaze',2:'drowsiness',3:'distraction'}[args.part]
    dest=args.out/f'dmd_{args.part}_{kind}_{datetime.now():%Y%m%d_%H%M%S}'
    prepare(args.root/str(args.part)/'dmd',kind,dest,sample_fps=10 if args.part==2 else 2)
    if args.zip:
        archive=package(dest,dest.with_suffix('.zip'))
        print('UPLOAD TO PRIVATE KAGGLE DATASET:',archive)
    else:print('UPLOAD THIS FOLDER TO PRIVATE KAGGLE DATASET:',dest)
