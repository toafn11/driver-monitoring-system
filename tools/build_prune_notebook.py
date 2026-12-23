"""Package the three locked checkpoints and a self-contained Kaggle pruning notebook."""
import json
import zipfile
from pathlib import Path
from build_distraction_v2_notebook import cell
ROOT=Path(__file__).resolve().parents[1]

def strip(text,line):
    assert line in text,line
    return text.replace(line,'')

runtime=(ROOT/'driver_system/gaze_runtime.py').read_text(encoding='utf-8')
encoder='import torch\nfrom torch import nn\n\n\nclass Block'+runtime.split('class Block',1)[1].split('class FaceEyes',1)[0]
trainer=(ROOT/'training/dmd_train.py').read_text(encoding='utf-8').split("\nif __name__=='__main__':")[0]
compress=(ROOT/'training/compress.py').read_text(encoding='utf-8').split('\ndef main():')[0]
compress=strip(compress,'from training.dmd_train import DMDNet, FaceEyeBackbone, Images, evaluate, run, stable_eye_labels\n')
compress=strip(compress,'    from driver_system.gaze_runtime import Encoder\n')
setup='''from pathlib import Path
from datetime import datetime,timezone
import json,shutil,gc
import torch
EPOCHS=20
RATIOS=[.3,.5]
SEEDS=[43]
BATCH_SIZE=64
WORKERS=2
INPUT=Path('/kaggle/input');DEVICE='cuda'
if not torch.cuda.is_available():raise RuntimeError('Enable GPU T4')
OUTPUT=Path('/kaggle/working')/('cat_tia_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
'''
execution='''OUTPUT.mkdir()
jobs={}
# Check every model and dataset before training anything.
for kind,b in BRANCHES.items():
    bundles=[p.parent for p in INPUT.rglob('best.pt') if p.parent.name==b['folder']]
    if len(bundles)!=1:raise ValueError(f"Attach the locked models ZIP exactly once; {kind}: {bundles}")
    model,config=load_locked(bundles[0],kind)
    data=[p.parent for p in INPUT.rglob('samples.csv') if sha(p)==config['samples_sha256']]
    if len(data)!=1:raise ValueError(f"Attach dataset {b['data']} exactly once; found {data}")
    load_rows(data[0],config);jobs[kind]=(bundles[0],data[0]);print('OK',kind,data[0])
results=[]
for kind,(bundle,data) in jobs.items():
    base=summary(json.loads((bundle/'validation.json').read_text())['heads'])
    for ratio in RATIOS:
        for seed in SEEDS:
            folder=OUTPUT/f'{kind}_prune{round(100*ratio)}_seed{seed}'
            report=finetune_pruned(kind,bundle,data,folder,ratio,EPOCHS,BATCH_SIZE,WORKERS,seed,DEVICE)
            model,_=load_pruned(folder/'best.pt');s=summary(report)
            results.append(dict(kind=kind,ratio=ratio,seed=seed,size_mb=size_mb(model),
                params=sum(p.numel() for p in model.parameters()),locked_validation_f1=base['mean_macro_f1'],
                pruned_validation_f1=s['mean_macro_f1'],heads={h:m['macro_f1'] for h,m in s['heads'].items()}))
            (OUTPUT/'pruning.json').write_text(json.dumps(dict(runs=results,test_evaluated=False),indent=2))
            print(results[-1]);gc.collect()
            if DEVICE=='cuda':torch.cuda.empty_cache()
from IPython.display import display,FileLink
display(FileLink(shutil.make_archive(str(OUTPUT),'zip',OUTPUT)))
'''
intro='''# Cắt tỉa (pruning) ba mô hình ResNet18 đã khóa

Gắn 4 input: **dmd_1_gaze_faceeyes_v1**, **dmd_2_drowsiness_face_v1**, **dmd_3_distraction11_v1** và **model_goc_de_cat_tia**. GPU T4, Internet không cần. Chọn **Save Version → Save & Run All**.

Notebook cắt 30% và 50% số kênh bên trong mỗi khối của ResNet18, rồi huấn luyện lại với cấu hình ban đầu. Chỉ dùng train và validation, không mở test.
'''
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},
    cells=[cell('markdown',intro),cell('code',setup),cell('code',encoder),cell('code',trainer),cell('code',compress),cell('code',execution)])
path=ROOT/'kaggle_cat_tia_model.ipynb';path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8');print(path)
archive=ROOT/'exports/model_goc_de_cat_tia.zip'
if not archive.exists():
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in ('gaze_v3_locked_seed43','drowsiness_v3_locked_seed43','distraction11_locked_seed43'):
            for f in sorted((ROOT/'exports'/name).iterdir()):
                if f.suffix in('.pt','.json'):z.write(f,f'{name}/{f.name}')
print(archive,round(archive.stat().st_size/1e6,1),'MB')
