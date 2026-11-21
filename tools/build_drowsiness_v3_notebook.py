"""Generate the stable-eye binary and yawn training notebook."""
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
candidates=[]
for p in Path('/kaggle/input').rglob('metadata.json'):
    try:m=json.loads(p.read_text())
    except (ValueError,OSError):continue
    if m.get('format')=='dmd-rgb-v1' and m.get('kind')=='drowsiness':candidates.append(p)
if len(candidates)!=1:raise ValueError(f'Attach ONE dmd_2_drowsiness_face_v1 dataset: {candidates}')
meta=json.loads(candidates[0].read_text())
if hashlib.sha256(candidates[0].read_bytes()).hexdigest()!='a66595b847473dc50d854959ab49e7709f09a17c4e72af7cfab8e12739319186':
    raise ValueError('Wrong prepared revision; use verified drowsiness_face_v1 ZIP')
if meta.get('crop',{}).get('version')!='drowsiness-face-v1':raise ValueError('Wrong dataset: use face crops, not full-frame baseline')
if meta['classes']!={'eyes':['close','closing','open','opening'],'yawn':['no_yawn','yawning_with_hand','yawning_without_hand']}:
    raise ValueError('Class order changed')
if not torch.cuda.is_available():raise RuntimeError('Enable GPU T4')
DATA=candidates[0].parent
OUTPUT=Path('/kaggle/working')/('drowsiness_stable_v3_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
OUTPUT.mkdir()
print('Dataset:',DATA,'Counts:',meta['counts'])
'''
execution='''results=[]
for seed in SEEDS:
    folder=OUTPUT/f'resnet18_seed{seed}'
    run(DATA,folder,'drowsiness',epochs=EPOCHS,batch_size=BATCH_SIZE,workers=WORKERS,
        seed=seed,device='cuda',architecture='resnet18',freeze_bn=True,eye_policy='stable_binary_v1')
    val=json.loads((folder/'validation.json').read_text());done=json.loads((folder/'complete.json').read_text())
    entry=dict(seed=seed,best_epoch=done['best_epoch'],mean_head_macro_f1=done['score'],
        heads=val['heads'],by_subject=val['by_subject'],checkpoint_sha256=done['checkpoint_sha256'])
    results.append(entry);(OUTPUT/'runs.json').write_text(json.dumps(results,indent=2))
    print('Seed',seed,{h:m['macro_f1'] for h,m in val['heads'].items()})
    gc.collect();torch.cuda.empty_cache()
summary=dict(mean_score=float(np.mean([r['mean_head_macro_f1'] for r in results])),
    std_score=float(np.std([r['mean_head_macro_f1'] for r in results])),runs=results,
    test_evaluated=False,physiological_drowsiness_evaluated=False)
(OUTPUT/'comparison.json').write_text(json.dumps(summary,indent=2))
archive=shutil.make_archive(str(OUTPUT),'zip',OUTPUT)
from IPython.display import display,FileLink
display(FileLink(archive))
print('Download ZIP. Eye/yawn classification only, not physiological sleepiness or alarm evaluation.')
'''
source=(ROOT/'training/dmd_train.py').read_text(encoding='utf-8').split("\nif __name__=='__main__':")[0]
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},cells=[
    cell('markdown','# DMD phần 2: mắt mở/nhắm và ngáp — v3\n\nInput **dmd_2_drowsiness_face_v1**. GPU T4, Internet On. Không cần Gaze checkpoint, RLDD hoặc Face Landmarker trên Kaggle.\n\nResNet18 có hai head: mắt 2 lớp (close/open), ngáp 3 lớp. Chỉ nhãn hợp lệ tham gia loss; sample cân bằng theo người và ba nhóm mắt: close/open/nhãn bị bỏ qua, hai loss có trọng số bằng nhau khi có nhãn. Không dùng accuracy ngáp vốn bị no_yawn chi phối để chọn model. Chọn trung bình macro-F1 hai head trên validation.\n\n3 seed, tối đa 20 epoch, early stopping 5 epoch. Ảnh crop mặt 10 FPS, không lật. Người 28 không thuộc bản phát hành phần 2. Opening/closing và nhãn mắt thiếu được mask (-1) khỏi loss và metric mắt; vẫn học ngáp. Không quy chuyển tiếp thành mắt nhắm. Macro-F1 mắt hai lớp không so trực tiếp với bốn lớp cũ. Chưa suy ra buồn ngủ sinh lý. Test giữ lại, chưa đánh giá.\n'),
    cell('code',setup),cell('code',source),cell('code',execution)])
path=ROOT/'kaggle_dmd_2_drowsiness_v3.ipynb';path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8');print(path)
