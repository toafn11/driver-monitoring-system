"""Package the validation-selected checkpoint and a standalone test notebook."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(r'E:\dataset\1\results (5).zip')
BUNDLE=ROOT/'exports'/'distraction11_locked_seed43'
EXPECTED='bab541c67d87b904fc15cb04e5042fe389e1d976a37d0f622b26ad4c264ec3fc'
BUNDLE.mkdir(parents=True,exist_ok=False)
with zipfile.ZipFile(SOURCE) as z:
    names=[n for n in z.namelist() if n.endswith('/resnet18_seed43/best.pt')]
    if len(names)!=1:raise ValueError('Expected one selected checkpoint')
    prefix=names[0].rsplit('/',1)[0]
    raw=z.read(names[0])
    if hashlib.sha256(raw).hexdigest()!=EXPECTED:raise ValueError('Checkpoint integrity mismatch')
    for name in ['best.pt','config.json','validation.json','complete.json','split_subjects.json']:
        (BUNDLE/name).write_bytes(z.read(prefix+'/'+name))
config=json.loads((BUNDLE/'config.json').read_text())
lock=dict(version='distraction11-lock-1',locked_at_utc=datetime.now(timezone.utc).isoformat(),
    checkpoint_sha256=EXPECTED,data_metadata_sha256=config['data_metadata_sha256'],
    samples_sha256=config['samples_sha256'],architecture=config['architecture'],classes=config['classes'],
    seed=43,epoch=8,input_view='rgb',selection='Highest validation macro-F1 among completed distraction11 runs',
    validation_macro_f1=0.823718178226933,decision_rule='argmax over eleven classes',
    alert_threshold=None,alert_policy_locked=False,test_evaluated_at_lock=False)
(BUNDLE/'distraction_lock.json').write_text(json.dumps(lock,indent=2))
(BUNDLE/'README.txt').write_text('Locked Distraction11 seed 43 epoch 8. Use kaggle_dmd_3_distraction_test.ipynb with distraction11_v1 dataset. No training. No alert threshold has been selected. Body RGB letterbox224, no horizontal flip.\n')
archive=BUNDLE.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for file in BUNDLE.iterdir():z.write(file,BUNDLE.name+'/'+file.name)

def cell(kind,text):
    c=dict(cell_type=kind,metadata={},source=text.splitlines(True))
    if kind=='code':ast.parse(text);c.update(execution_count=None,outputs=[])
    return c

# Freeze only inference helpers. No optimizer or training run function in notebook.
inference=(ROOT/'training/dmd_train.py').read_text(encoding='utf-8').split('\ndef freeze_batchnorm')[0]
evaluation=(ROOT/'training/distraction_locked_test.py').read_text(encoding='utf-8').replace('from training.dmd_train import DMDNet, Images, evaluate, metrics\n','')
setup='''from pathlib import Path
from datetime import datetime, timezone
import json, shutil
datasets=[]
for p in Path('/kaggle/input').rglob('metadata.json'):
    try:m=json.loads(p.read_text())
    except (ValueError,OSError):continue
    if m.get('kind')=='distraction':datasets.append(p.parent)
bundles=[p.parent for p in Path('/kaggle/input').rglob('distraction_lock.json')]
if len(datasets)!=1 or len(bundles)!=1:
    raise ValueError(f'Attach ONE distraction11_v1 dataset and ONE locked seed43 bundle. Found {datasets}, {bundles}')
DATA,BUNDLE=datasets[0],bundles[0]
OUTPUT=Path('/kaggle/working')/('distraction_final_test_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
print('Data:',DATA,'Locked model:',BUNDLE)
'''
execution='''report=run_locked_test(DATA,BUNDLE,OUTPUT,device='cuda',workers=2)
print('TEST macro-F1:',report['metrics']['macro_f1'])
print('TEST accuracy:',report['metrics']['accuracy'])
print('Per subject:',{s:m['macro_f1'] for s,m in report['by_subject'].items()})
archive=shutil.make_archive(str(OUTPUT),'zip',OUTPUT)
from IPython.display import display,FileLink
display(FileLink(archive))
print('Download this ZIP. Test was evaluated with the previously locked model; do not use it to choose another seed or threshold.')
'''
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},cells=[
    cell('markdown','# Distraction11 — đánh giá test đã khóa\n\nInput: **dmd_3_distraction_distraction11_v1** và **distraction11_locked_seed43**. GPU T4; Internet không bắt buộc. Không cần notebook train hoặc trọng số ImageNet.\n\nCheckpoint seed43 epoch8 đã được chọn bằng validation. Notebook không train, không tìm ngưỡng, chỉ dùng argmax 11 lớp trên 6321 mẫu của người 7, 23, 36. Chạy một lượt và lưu kết quả, không dùng điểm test để chọn lại seed. Đây là đánh giá hành vi từng frame, chưa đánh giá cảnh báo theo thời gian.\n'),
    cell('code',setup),cell('code',inference+'\n'+evaluation),cell('code',execution)])
(ROOT/'kaggle_dmd_3_distraction_test.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print(archive)
print(ROOT/'kaggle_dmd_3_distraction_test.ipynb')
