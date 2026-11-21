import ast,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
files={p.relative_to(ROOT).as_posix():p.read_text(encoding='utf-8-sig') for p in (ROOT/'driver_system').glob('*.py')}
for name in ['training/dmd_data.py','training/dmd_pack.py','training/test_dmd_temporal_locked.py','training/policy_metrics.py']:files[name]=(ROOT/name).read_text(encoding='utf-8-sig')
files['training/__init__.py']=''
setup='''from pathlib import Path
import sys,subprocess,importlib.util,json,hashlib
if importlib.util.find_spec('mediapipe') is None:
    subprocess.run([sys.executable,'-m','pip','install','-q','mediapipe'],check=True)
import torch
if not torch.cuda.is_available():raise RuntimeError('Enable GPU T4')
ROOT=Path('/kaggle/working/dmd_temporal_test_code');ROOT.mkdir(exist_ok=True)
'''
setup+='FILES='+repr(files)+'\n'
setup+='''for name,text in FILES.items():
    p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')
for name in list(sys.modules):
    if name in ('driver_system','training') or name.startswith(('driver_system.','training.')):del sys.modules[name]
sys.path.insert(0,str(ROOT))
DATA=[p.parent for p in Path('/kaggle/input').rglob('temporal_test_manifest.json')]
BUNDLES=[]
for p in Path('/kaggle/input').rglob('manifest.json'):
    try:m=json.loads(p.read_text())
    except (ValueError,OSError):continue
    if m.get('version')=='driver-system-v1':BUNDLES.append(p.parent)
if len(DATA)!=1 or len(BUNDLES)!=1:raise ValueError(f'Attach one dmd_temporal_test_v1 and one driver_system_v1: {DATA}, {BUNDLES}')
DATA,BUNDLE=DATA[0],BUNDLES[0]
from training.test_dmd_temporal_locked import audit,run
print('Code:',ROOT,'Data:',DATA,'Models:',BUNDLE)
'''
audit='''RUN_FINAL_EVALUATION=False # First run audit only. Change to True after audit passes.
SAMPLE_FPS=10
manifest=audit(DATA)
print('AUDIT PASSED:',len(manifest['records']),'videos; validation subjects',manifest['subjects'])
print({kind:sum(r['kind']==kind for r in manifest['records']) for kind in ['gaze','drowsiness','distraction']})
'''
execute='''from datetime import datetime,timezone
import shutil
if RUN_FINAL_EVALUATION:
    OUTPUT=Path('/kaggle/working')/('dmd_temporal_final_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    report=run(DATA,BUNDLE,OUTPUT,SAMPLE_FPS,device='cuda')
    archive=shutil.make_archive(str(OUTPUT),'zip',OUTPUT)
    from IPython.display import display,FileLink
    display(FileLink(archive))
    print('Complete. Download results; no training or test-set tuning performed.')
else:
    print('Audit only. Set RUN_FINAL_EVALUATION=True then Save & Run All to evaluate.')
'''
def cell(kind,s):
 c={'cell_type':kind,'metadata':{},'source':s.splitlines(True)}
 if kind=='code':ast.parse(s);c.update(outputs=[],execution_count=None)
 return c
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':[cell('markdown','# DMD — đánh giá cuối chính sách thời gian v3 đã khóa\n\nInput: dmd_temporal_test_v1 (video + annotation người 7,23,36) và driver_system_v1 (model cũ). GPU T4, Internet On. Chính sách v3 đã nhúng và khóa trong notebook; không tải model mới hoặc chỉnh ngưỡng.\n\nGiữ RUN_FINAL_EVALUATION=False để audit, sau đó bật True. Đây là đánh giá thời gian bổ sung: các người này đã được test phân loại ảnh trước đó. Không dùng kết quả để dò ngưỡng; không diễn giải nhãn hành vi thành nhãn nguy hiểm thực tế.\n'),cell('code',setup),cell('code',audit),cell('code',execute)]}
(ROOT/'kaggle_dmd_temporal_final.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('Notebook generated')
