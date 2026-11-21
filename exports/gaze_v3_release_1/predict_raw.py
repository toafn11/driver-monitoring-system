"""Run on one still image, no webcam."""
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
