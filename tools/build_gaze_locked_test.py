"""Package the validation-selected checkpoint and a standalone test notebook."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(r'E:\dataset\1\results (3).zip')
BUNDLE=ROOT/'exports'/'gaze_v3_locked_seed43'
EXPECTED='9c6e90e7a50ad7dd5bafe2c7021b75bf4c3cc1be5ec27087b86b1568a9505717'
BUNDLE.mkdir(parents=True,exist_ok=False)
with zipfile.ZipFile(SOURCE) as z:
    names=[n for n in z.namelist() if n.endswith('/resnet18_face_eyes_seed43/best.pt')]
    if len(names)!=1:raise ValueError('Expected one selected checkpoint')
    prefix=names[0].rsplit('/',1)[0]
    raw=z.read(names[0])
    if hashlib.sha256(raw).hexdigest()!=EXPECTED:raise ValueError('Checkpoint integrity mismatch')
    for name in ['best.pt','config.json','validation.json','complete.json','split_subjects.json']:
        (BUNDLE/name).write_bytes(z.read(prefix+'/'+name))
config=json.loads((BUNDLE/'config.json').read_text())
lock=dict(version='gaze-v3-lock-1',locked_at_utc=datetime.now(timezone.utc).isoformat(),
    checkpoint_sha256=EXPECTED,data_metadata_sha256=config['data_metadata_sha256'],
    samples_sha256=config['samples_sha256'],architecture=config['architecture'],classes=config['classes'],
    seed=43,epoch=7,input_view='face_eye',selection='Highest validation macro-F1 among completed v3 runs',
    validation_macro_f1=0.795593989035187,decision_rule='argmax over nine classes',
    alert_threshold=None,alert_policy_locked=False,test_evaluated_at_lock=False)
(BUNDLE/'gaze_lock.json').write_text(json.dumps(lock,indent=2))
for name in ['dmd_gaze_crop.py','dmd_gaze_eyes.py']:
    (BUNDLE/name).write_bytes((ROOT/'training'/name).read_bytes())
(BUNDLE/'README.txt').write_text('Locked Gaze v3 seed 43 epoch 7. Use kaggle_dmd_1_gaze_test.ipynb with faceeyes_v1 dataset. No training. No alert threshold has been selected. Preprocessing source included for provenance.\n')
archive=BUNDLE.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for file in BUNDLE.iterdir():z.write(file,BUNDLE.name+'/'+file.name)

def cell(kind,text):
    c=dict(cell_type=kind,metadata={},source=text.splitlines(True))
    if kind=='code':ast.parse(text);c.update(execution_count=None,outputs=[])
    return c

# Freeze only inference helpers. No optimizer or training run function in notebook.
inference=(ROOT/'training/dmd_train.py').read_text(encoding='utf-8').split('\ndef freeze_batchnorm')[0]
evaluation=(ROOT/'training/gaze_locked_test.py').read_text(encoding='utf-8').replace('from training.dmd_train import DMDNet, Images, evaluate, metrics\n','')
setup='''from pathlib import Path
from datetime import datetime, timezone
import json, shutil
datasets=[]
for p in Path('/kaggle/input').rglob('metadata.json'):
    try:m=json.loads(p.read_text())
    except (ValueError,OSError):continue
    if m.get('layout')=='face224_eye224_horizontal_v1':datasets.append(p.parent)
bundles=[p.parent for p in Path('/kaggle/input').rglob('gaze_lock.json')]
if len(datasets)!=1 or len(bundles)!=1:
    raise ValueError(f'Attach ONE faceeyes_v1 dataset and ONE locked seed43 bundle. Found {datasets}, {bundles}')
DATA,BUNDLE=datasets[0],bundles[0]
OUTPUT=Path('/kaggle/working')/('gaze_final_test_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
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
    cell('markdown','# Gaze v3 — đánh giá test đã khóa\n\nInput: **dmd_1_gaze_faceeyes_v1** và **gaze_v3_locked_seed43**. GPU T4; Internet không bắt buộc. Không cần notebook train hoặc trọng số ImageNet.\n\nCheckpoint seed43 epoch7 đã được chọn bằng validation. Notebook không train, không tìm ngưỡng, chỉ dùng argmax 9 lớp trên 607 mẫu của người 7, 23, 36. Chạy một lượt và lưu kết quả, không dùng điểm test để chọn lại seed. Đây là đánh giá vùng nhìn từng frame, chưa đánh giá cảnh báo theo thời gian.\n'),
    cell('code',setup),cell('code',inference+'\n'+evaluation),cell('code',execution)])
(ROOT/'kaggle_dmd_1_gaze_test.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print(archive)
print(ROOT/'kaggle_dmd_1_gaze_test.ipynb')
