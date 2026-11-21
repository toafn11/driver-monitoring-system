import ast,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
files={p.relative_to(ROOT).as_posix():p.read_text(encoding='utf-8-sig') for p in (ROOT/'driver_system').glob('*.py')}
for name in ['training/dmd_data.py','training/dmd_pack.py','training/validate_dmd_video.py']:files[name]=(ROOT/name).read_text(encoding='utf-8-sig')
files['training/__init__.py']=''
setup='''from pathlib import Path
import sys,subprocess,importlib.util,json,hashlib
if importlib.util.find_spec('mediapipe') is None:
    subprocess.run([sys.executable,'-m','pip','install','-q','mediapipe'],check=True)
import torch
if not torch.cuda.is_available():raise RuntimeError('Enable GPU T4')
ROOT=Path('/kaggle/working/dmd_validation_code');ROOT.mkdir(exist_ok=True)
'''
setup+='FILES='+repr(files)+'\n'
setup+='''for name,text in FILES.items():
    p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')
for name in list(sys.modules):
    if name in ('driver_system','training') or name.startswith(('driver_system.','training.')):del sys.modules[name]
sys.path.insert(0,str(ROOT))
DATA=[p.parent for p in Path('/kaggle/input').rglob('validation_manifest.json')]
BUNDLES=[]
for p in Path('/kaggle/input').rglob('manifest.json'):
    try:m=json.loads(p.read_text())
    except (ValueError,OSError):continue
    if m.get('version')=='driver-system-v1':BUNDLES.append(p.parent)
if len(DATA)!=1 or len(BUNDLES)!=1:raise ValueError(f'Attach one dmd_validation_v1 and one driver_system_v1: {DATA}, {BUNDLES}')
DATA,BUNDLE=DATA[0],BUNDLES[0]
from training.validate_dmd_video import audit,run
print('Code:',ROOT,'Data:',DATA,'Models:',BUNDLE)
'''
audit='''RUN_VALIDATION=False # First run audit only. Change to True after audit passes.
SAMPLE_FPS=10
manifest=audit(DATA)
print('AUDIT PASSED:',len(manifest['records']),'videos; validation subjects',manifest['subjects'])
print({kind:sum(r['kind']==kind for r in manifest['records']) for kind in ['gaze','drowsiness','distraction']})
'''
execute='''from datetime import datetime,timezone
import shutil
if RUN_VALIDATION:
    OUTPUT=Path('/kaggle/working')/('dmd_video_validation_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    report=run(DATA,BUNDLE,OUTPUT,SAMPLE_FPS,device='cuda')
    archive=shutil.make_archive(str(OUTPUT),'zip',OUTPUT)
    from IPython.display import display,FileLink
    display(FileLink(archive))
    print('Complete. Download results; no training or test-set tuning performed.')
else:
    print('Audit only. Set RUN_VALIDATION=True then Save & Run All to evaluate.')
'''
def cell(kind,s):
 c={'cell_type':kind,'metadata':{},'source':s.splitlines(True)}
 if kind=='code':ast.parse(s);c.update(outputs=[],execution_count=None)
 return c
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':[cell('markdown','# DMD video validation — tự kiểm tra\n\nInput: dmd_validation_v1 (video gốc + annotation của người 5,13,29) và driver_system_v1 (ba model). GPU T4, Internet On để cài MediaPipe nếu cần. Dataset ảnh dùng train không thay thế được video gốc.\n\nAudit trước, bật RUN_VALIDATION=True sau. Chỉ đánh giá từng nhánh theo camera. Chính sách thời gian thử nghiệm cố định; báo cáo sự kiện suy ra từ hành vi, không khẳng định báo nhầm/giờ ngoài thực tế. Không chọn ngưỡng tự động, không dùng tập test.\n'),cell('code',setup),cell('code',audit),cell('code',execute)]}
(ROOT/'kaggle_dmd_video_validation.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('Notebook generated')
