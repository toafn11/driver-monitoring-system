"""Build a self-contained, paired face-eye Gaze validation experiment."""
import ast
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def cell(kind,text):
    result=dict(cell_type=kind,metadata={},source=text.splitlines(True))
    if kind=='code':
        ast.parse(text)
        result.update(execution_count=None,outputs=[])
    return result

setup='''from pathlib import Path
from datetime import datetime, timezone
import json, shutil, hashlib, gc
import torch
EPOCHS = 20
SEEDS = [42, 43, 44]
BATCH_SIZE = 64
WORKERS = 2
EXPECTED_LAYOUT = 'face224_eye224_horizontal_v1'
EXPECTED_METADATA_SHA256 = '250ff96c6af6e446fc42fc6ee59790f94eac4afd6ae022461862d0135a99a8b3'
candidates=[]
for path in Path('/kaggle/input').rglob('metadata.json'):
    try:
        meta=json.loads(path.read_text())
    except (ValueError,OSError):
        continue
    if meta.get('kind')=='gaze' and meta.get('format')=='dmd-rgb-v1':
        candidates.append(path)
if len(candidates)!=1:
    raise ValueError(f'Attach only dmd_1_gaze_faceeyes_v1, found {candidates}')
if json.loads(candidates[0].read_text()).get('layout')!=EXPECTED_LAYOUT:
    raise ValueError('Wrong dataset revision: use the new faceeyes_v1 ZIP')
if hashlib.sha256(candidates[0].read_bytes()).hexdigest()!=EXPECTED_METADATA_SHA256:
    raise ValueError('Dataset metadata hash mismatch; use faceeyes_v1 ZIP unchanged')
if not torch.cuda.is_available():raise RuntimeError('Enable GPU T4')
DATA=candidates[0].parent
OUTPUT=Path('/kaggle/working')/('gaze_v3_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
OUTPUT.mkdir()
print('Verified face-eye layout:',DATA,'GPU:',torch.cuda.get_device_name(0))
'''

experiment='''# Six runs: same data and seeds; face-only control versus shared face/eye encoder.
# A failure stops the cell; completed run folders remain in Output.
results=[]
for architecture in ['resnet18','resnet18_face_eyes']:
    for seed in SEEDS:
        folder=OUTPUT/f'{architecture}_seed{seed}'
        run(DATA,folder,'gaze',epochs=EPOCHS,batch_size=BATCH_SIZE,workers=WORKERS,
            seed=seed,device='cuda',architecture=architecture,freeze_bn=True,
            input_view='face_eye' if architecture=='resnet18_face_eyes' else 'face_only')
        val=json.loads((folder/'validation.json').read_text())
        done=json.loads((folder/'complete.json').read_text())
        m=val['heads']['gaze']
        entry=dict(architecture=architecture,seed=seed,best_epoch=done['best_epoch'],
            macro_f1=m['macro_f1'],accuracy=m['accuracy'],recall=m['recall'],
            worst_class_recall=min(m['recall']),
            subject_macro_f1={s:v['gaze']['macro_f1'] for s,v in val['by_subject'].items()},
            checkpoint_sha256=done['checkpoint_sha256'])
        results.append(entry)
        (OUTPUT/'runs.json').write_text(json.dumps(results,indent=2))
        print(entry)
        gc.collect();torch.cuda.empty_cache()
summary=[]
for architecture in ['resnet18','resnet18_face_eyes']:
    group=[r for r in results if r['architecture']==architecture]
    scores=np.array([r['macro_f1'] for r in group])
    summary.append(dict(architecture=architecture,seeds=[r['seed'] for r in group],
        mean_macro_f1=float(scores.mean()),std_macro_f1=float(scores.std()),
        mean_accuracy=float(np.mean([r['accuracy'] for r in group])),
        min_class_recall_across_runs=min(r['worst_class_recall'] for r in group),
        min_subject_macro_f1_across_runs=min(min(r['subject_macro_f1'].values()) for r in group)))
report=dict(experiments=summary,prior_resnet_single_seed_macro_f1=0.6887911254273733,
    candidate_by_mean_validation_f1=max(summary,key=lambda x:x['mean_macro_f1'])['architecture'],
    test_evaluated=False,deployment_approved=False,
    note='Validation comparison only. Inspect class/subject failures and seed variability. No automatic deployment or test evaluation.')
(OUTPUT/'comparison.json').write_text(json.dumps(report,indent=2))
archive=shutil.make_archive(str(OUTPUT),'zip',OUTPUT)
print(json.dumps(report,indent=2))
from IPython.display import FileLink,display
display(FileLink(archive))
'''

source=(ROOT/'training/dmd_train.py').read_text(encoding='utf-8').split("\nif __name__=='__main__':")[0]
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},cells=[
    cell('markdown','# DMD Gaze v3: mặt + vùng mắt\n\nInput duy nhất: **dmd_1_gaze_faceeyes_v1**. GPU T4, Internet On.\n\nSo sánh ResNet18 chỉ dùng mặt và ResNet18 encoder chung cho mặt/mắt; 3 seed mỗi cấu hình, tối đa 20 epoch. Giữ BatchNorm pretrained. Không đổi nhãn/split, không đọc test. Ảnh mặt giữ nguyên pixel crop-v1; mắt được crop từ video gốc. Mẫu thiếu mắt có tile đen và vector mắt bằng 0.\n\nTải ZIP tổng sau sáu lượt. Kết quả chỉ là thử nghiệm validation; chưa tự khóa model hoặc bật cảnh báo.\n'),
    cell('code',setup),cell('code',source),cell('code',experiment)])
path=ROOT/'kaggle_dmd_1_gaze_v3.ipynb'
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print(path)
