"""Regenerate self-contained notebooks from the tested shared trainer."""
import ast
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
source=(ROOT/'training/dmd_train.py').read_text(encoding='utf-8').split("\nif __name__=='__main__':")[0]
def cell(kind,text):
    c=dict(cell_type=kind,metadata={},source=text.splitlines(True))
    if kind=='code':c.update(execution_count=None,outputs=[]);ast.parse(text)
    return c

for part,kind in [(1,'gaze'),(2,'drowsiness'),(3,'distraction')]:
    explanation={'gaze':'Học 9 vùng nhìn. Không tự coi nhìn gương là mất tập trung.',
      'drowsiness':'Hai đầu ra: trạng thái mắt và ngáp. Dữ liệu diễn lại; chưa phải model buồn ngủ nhị phân RLDD.',
      'distraction':'Học các hành vi có nhãn; loại Unclassified. Giữ Change Gear và Waiting riêng, không tự coi là mất tập trung.'}[kind]
    setup=f'''from pathlib import Path
from datetime import datetime, timezone
import json, shutil
PART = {kind!r}
EPOCHS = 20
BATCH_SIZE = 64
WORKERS = 2
SEED = 42
candidates=[]
for path in Path('/kaggle/input').rglob('metadata.json'):
    try:
        metadata=json.loads(path.read_text())
    except (ValueError, OSError):
        continue
    if metadata.get('format')=='dmd-rgb-v1' and metadata.get('kind')==PART:
        candidates.append(path.parent)
if len(candidates)!=1:
    raise ValueError(f'Attach exactly ONE prepared {{PART}} dataset, found {{candidates}}. Raw videos and RLDD caches are not this input.')
DATA=candidates[0]
OUTPUT=Path('/kaggle/working') / ('dmd_'+PART+'_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
print('Dataset:',DATA,'Output:',OUTPUT)
'''
    train='''report=run(DATA, OUTPUT, PART, epochs=EPOCHS, batch_size=BATCH_SIZE,
           workers=WORKERS, seed=SEED, device='cuda')
archive=shutil.make_archive(str(OUTPUT),'zip',OUTPUT)
from IPython.display import FileLink, display
display(FileLink(archive))
print('Download output ZIP. Test has not been evaluated; no alert threshold is locked yet.')
'''
    nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},
      cells=[cell('markdown',f'# DMD phần {part}: {kind}\n\n{explanation}\n\nInput: dataset ảnh đã chuẩn bị bằng prepare_dmd.py --part {part}. GPU T4, Internet On để tải MobileNetV3 pretrained. Một GPU được sử dụng. Không cần Face Landmarker, RLDD, hoặc checkpoint State Farm.\n\nChia theo người dùng chung cả 3 phần. Test giữ lại, chỉ chọn best.pt bằng validation. Không lật ảnh. Tối đa 20 epoch, early stopping sau 5 epoch fine-tune không cải thiện. Notebook độc lập, không tải code GitHub.\n'),cell('code',setup),cell('code',source),cell('code',train)])
    path=ROOT/f'kaggle_dmd_{part}_{kind}.ipynb'
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
    (ROOT/f'PREPARE_DMD_{part}.cmd').write_text('@echo off\ncd /d "%~dp0"\n"%~dp0.venv-review\\Scripts\\python.exe" -u "%~dp0prepare_dmd.py" --part '+str(part)+' --zip\npause\n')
    print(path.name)
