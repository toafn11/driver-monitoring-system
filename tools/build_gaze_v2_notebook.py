"""Build a self-contained, bounded Gaze validation experiment."""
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
EXPECTED_METADATA_SHA256 = 'dc380308145da8af4e643f655063d5d8d4eea5bf01a8edccc4076ac505867de3'
candidates=[]
for path in Path('/kaggle/input').rglob('metadata.json'):
    try:
        meta=json.loads(path.read_text())
    except (ValueError,OSError):
        continue
    if meta.get('kind')=='gaze' and meta.get('format')=='dmd-rgb-v1':
        candidates.append(path)
if len(candidates)!=1:
    raise ValueError(f'Attach only dmd_1_gaze_facecrop_v1, found {candidates}')
if hashlib.sha256(candidates[0].read_bytes()).hexdigest()!=EXPECTED_METADATA_SHA256:
    raise ValueError('Wrong dataset revision: use the existing facecrop_v1 ZIP')
if not torch.cuda.is_available():raise RuntimeError('Enable GPU T4')
DATA=candidates[0].parent
OUTPUT=Path('/kaggle/working')/('gaze_v2_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
OUTPUT.mkdir()
print('Verified crop v1:',DATA,'GPU:',torch.cuda.get_device_name(0))
'''

experiment='''# Six bounded runs. Only architecture and BN policy differ from the old trainer.
# A failure stops the cell; completed run folders remain in Output.
results=[]
for architecture in ['mobilenet_v3_small','resnet18']:
    for seed in SEEDS:
        folder=OUTPUT/f'{architecture}_seed{seed}'
        run(DATA,folder,'gaze',epochs=EPOCHS,batch_size=BATCH_SIZE,workers=WORKERS,
            seed=seed,device='cuda',architecture=architecture,freeze_bn=True)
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
for architecture in ['mobilenet_v3_small','resnet18']:
    group=[r for r in results if r['architecture']==architecture]
    scores=np.array([r['macro_f1'] for r in group])
    summary.append(dict(architecture=architecture,seeds=[r['seed'] for r in group],
        mean_macro_f1=float(scores.mean()),std_macro_f1=float(scores.std()),
        mean_accuracy=float(np.mean([r['accuracy'] for r in group])),
        min_class_recall_across_runs=min(r['worst_class_recall'] for r in group),
        min_subject_macro_f1_across_runs=min(min(r['subject_macro_f1'].values()) for r in group)))
report=dict(experiments=summary,prior_crop_single_seed_macro_f1=0.422350758461848,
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
    cell('markdown','# DMD Gaze v2: kiểm tra khả năng tổng quát hóa\n\nInput duy nhất: dataset **dmd_1_gaze_facecrop_v1** đã upload. GPU T4, Internet On. Không cần tải dataset mới.\n\nChạy MobileNetV3 Small và ResNet18, mỗi model 3 seed, tối đa 20 epoch/run; early stopping 5 epoch. Giữ thống kê BatchNorm pretrained khi fine-tune, giữ nguyên nhãn và split. Sáu lượt dùng một GPU, chạy tuần tự. Đây là thử nghiệm cải thiện, chưa đảm bảo tốt hơn.\n\nKhông mở ảnh test, không đổi nhãn để khớp dự đoán, không tự bật cảnh báo webcam. Output có đủ checkpoint, dự đoán validation và bảng so sánh; gửi ZIP tổng sau khi chạy.\n'),
    cell('code',setup),cell('code',source),cell('code',experiment)])
path=ROOT/'kaggle_dmd_1_gaze_v2.ipynb'
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print(path)
