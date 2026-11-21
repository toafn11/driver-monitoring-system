"""Prepare the frozen 11-class DMD body-camera experiment."""
from pathlib import Path
from training.dmd_data import prepare
from training.dmd_pack import package

if __name__=='__main__':
    output=Path('E:/dmd_prepared/dmd_3_distraction11_v1')
    prepare('E:/dataset/3/dmd','distraction',output,sample_fps=2,size=224,
        exclude_actions=('change_gear','standstill_or_waiting'))
    package(output,output.with_suffix('.zip'))
