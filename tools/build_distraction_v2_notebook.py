"""Self-contained 11-class DMD body-camera baseline, three seeds."""
import ast
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def cell(kind,text):
    c=dict(cell_type=kind,metadata={},source=text.splitlines(True))
    if kind=='code':ast.parse(text);c.update(execution_count=None,outputs=[])
    return c

setup='''from pathlib import Path
from datetime import datetime,timezone
import json,shutil,gc,hashlib
import torch
EPOCHS=20
SEEDS=[42,43,44]
BATCH_SIZE=64
WORKERS=2
EXPECTED_CLASSES=['drinking','hair_and_makeup','phonecall_left','phonecall_right','radio','reach_backseat','reach_side','safe_drive','talking_to_passenger','texting_left','texting_right']
candidates=[]
for p in Path('/kaggle/input').rglob('metadata.json'):
    try:m=json.loads(p.read_text())
    except (ValueError,OSError):continue
    if m.get('kind')=='distraction' and m.get('format')=='dmd-rgb-v1':candidates.append(p)
if len(candidates)!=1:raise ValueError(f'Attach exactly ONE prepared distraction11 dataset: {candidates}')
meta=json.loads(candidates[0].read_text())
if hashlib.sha256(candidates[0].read_bytes()).hexdigest()!='4f2f3be60138f30b2bfc1815d7864bbaa560a0198dc26c646bf5ff3e4d1b2c4a':
    raise ValueError('Wrong dataset revision: attach the verified distraction11_v1 ZIP')
if meta['classes']!={'action':EXPECTED_CLASSES} or set(meta.get('excluded_actions',[]))!={'change_gear','standstill_or_waiting'}:
    raise ValueError('Use dmd_3_distraction11_v1, not an old 13-class dataset')
if not torch.cuda.is_available():raise RuntimeError('Enable GPU T4')
DATA=candidates[0].parent
OUTPUT=Path('/kaggle/working')/('distraction11_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
OUTPUT.mkdir()
print('Dataset:',DATA,'Counts:',meta['counts'])
'''
execution='''results=[]
for seed in SEEDS:
    folder=OUTPUT/f'resnet18_seed{seed}'
    run(DATA,folder,'distraction',epochs=EPOCHS,batch_size=BATCH_SIZE,workers=WORKERS,
        seed=seed,device='cuda',architecture='resnet18',freeze_bn=True)
    val=json.loads((folder/'validation.json').read_text());done=json.loads((folder/'complete.json').read_text())
    m=val['heads']['action'];safe=EXPECTED_CLASSES.index('safe_drive')
    cm=np.array(m['confusion'])
    # Descriptive classifier errors, NOT alarm false positives per hour.
    entry=dict(seed=seed,best_epoch=done['best_epoch'],macro_f1=m['macro_f1'],accuracy=m['accuracy'],
        recall=dict(zip(EXPECTED_CLASSES,m['recall'])),
        safe_drive_misclassified_fraction=float(1-cm[safe,safe]/max(cm[safe].sum(),1)),
        by_subject={s:v['action']['macro_f1'] for s,v in val['by_subject'].items()},
        checkpoint_sha256=done['checkpoint_sha256'])
    results.append(entry);(OUTPUT/'runs.json').write_text(json.dumps(results,indent=2))
    print(entry);gc.collect();torch.cuda.empty_cache()
summary=dict(runs=results,mean_macro_f1=float(np.mean([r['macro_f1'] for r in results])),
    std_macro_f1=float(np.std([r['macro_f1'] for r in results])),classes=EXPECTED_CLASSES,
    excluded_actions=meta['excluded_actions'],test_evaluated=False,alert_policy_evaluated=False)
(OUTPUT/'comparison.json').write_text(json.dumps(summary,indent=2))
archive=shutil.make_archive(str(OUTPUT),'zip',OUTPUT)
from IPython.display import display,FileLink
display(FileLink(archive))
print('Download this ZIP. No final test or alert threshold selection has been performed.')
'''
source=(ROOT/'training/dmd_train.py').read_text(encoding='utf-8').split("\nif __name__=='__main__':")[0]
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},cells=[
    cell('markdown','# DMD Distraction 11 hành vi — ResNet18\n\nInput: **dmd_3_distraction11_v1**. GPU T4, Internet On để tải ImageNet weights. Dùng một GPU; ba seed chạy tuần tự. Không cần checkpoint Gaze/StateFarm hoặc Face Landmarker.\n\nẢnh camera body 2 FPS, giữ toàn khung, không lật ngang. Giữ nguyên split theo tài xế. Loại change_gear và standstill_or_waiting do độ phủ train/validation không đủ; không gộp chúng vào safe_drive. Model không hỗ trợ hai nhãn này.\n\nResNet18 là ứng viên khởi đầu; kết quả tốt trên Gaze không đảm bảo tốt trên hành vi. Tối đa 20 epoch, early stopping 5 epoch. Chỉ đánh giá validation, chưa chạm test. Radio/talking_to_passenger là tên hành vi, không tự động là quyết định cảnh báo.\n'),
    cell('code',setup),cell('code',source),cell('code',execution)])
if __name__=="__main__":
    path=ROOT/'kaggle_dmd_3_distraction_v2.ipynb';path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8');print(path)
