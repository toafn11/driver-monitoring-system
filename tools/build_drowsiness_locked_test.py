import ast,json,zipfile,hashlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
bundle=ROOT/'exports/drowsiness_v3_locked_seed43'
bundle.mkdir(exist_ok=False)
expected='01eb9e1288444b74bc9957fa9d4a40d13402ffddd4e0bf11fd0887471ca0b83f'
with zipfile.ZipFile(r'D:\download\results (7).zip') as z:
 prefix=next(n.rsplit('/',1)[0] for n in z.namelist() if n.endswith('/resnet18_seed43/best.pt'))
 assert hashlib.sha256(z.read(prefix+'/best.pt')).hexdigest()==expected
 for name in ['best.pt','config.json','validation.json','complete.json','split_subjects.json']:
  (bundle/name).write_bytes(z.read(prefix+'/'+name))
c=json.loads((bundle/'config.json').read_text())
lock=dict(version='drowsiness-v3-lock-1',locked_at_utc=datetime.now(timezone.utc).isoformat(),checkpoint_sha256=expected,data_metadata_sha256=c['data_metadata_sha256'],samples_sha256=c['samples_sha256'],seed=43,epoch=6,classes=c['classes'],eye_policy='stable_binary_v1',selection='Highest mean validation macro-F1 across both heads among three v3 seeds',validation_mean_macro_f1=0.944753843684944,decision_rule='argmax per head; transition eye labels masked',alert_policy_locked=False,test_evaluated_at_lock=False)
(bundle/'drowsiness_lock.json').write_text(json.dumps(lock,indent=2))
with zipfile.ZipFile(bundle.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
 for p in bundle.iterdir():z.write(p,bundle.name+'/'+p.name)
source=(ROOT/'training/dmd_train.py').read_text(encoding='utf-8')
inference=source.split('\ndef freeze_batchnorm')[0]+'\ndef stable_eye_labels'+source.split('def stable_eye_labels')[1].split('\ndef run(')[0]
evaluation=(ROOT/'training/drowsiness_locked_test.py').read_text(encoding='utf-8').replace('from training.dmd_train import DMDNet, Images, evaluate, metrics, stable_eye_labels\n','')
setup='''from pathlib import Path
from datetime import datetime,timezone
import json,shutil
candidates=[]
for p in Path('/kaggle/input').rglob('metadata.json'):
    try:m=json.loads(p.read_text())
    except (ValueError,OSError):continue
    if m.get('kind')=='drowsiness':candidates.append(p.parent)
bundles=[p.parent for p in Path('/kaggle/input').rglob('drowsiness_lock.json')]
if len(candidates)!=1 or len(bundles)!=1:raise ValueError(f'Attach ONE dmd_2_drowsiness_face_v1 and ONE drowsiness_v3_locked_seed43: {candidates}, {bundles}')
DATA,BUNDLE=candidates[0],bundles[0]
OUTPUT=Path('/kaggle/working')/('drowsiness_final_test_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
'''
execution='''report=run_locked_test(DATA,BUNDLE,OUTPUT,device='cuda',workers=2)
print({h:{k:m[k] for k in ['accuracy','macro_f1','recall']} for h,m in report['heads'].items()})
archive=shutil.make_archive(str(OUTPUT),'zip',OUTPUT)
from IPython.display import display,FileLink
display(FileLink(archive))
print('Download ZIP. Do not select a new checkpoint or tune thresholds on test results.')
'''
def cell(kind,text):
 c=dict(cell_type=kind,metadata={},source=text.splitlines(True))
 if kind=='code':ast.parse(text);c.update(execution_count=None,outputs=[])
 return c
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},cells=[cell('markdown','# Drowsiness v3: test checkpoint đã khóa\n\nInput: dmd_2_drowsiness_face_v1 và drowsiness_v3_locked_seed43. GPU T4; không cần Internet. Seed43 epoch6; không train, không tìm ngưỡng. Mắt close/open, ngáp 3 lớp. Mask nhãn mắt chuyển tiếp; giữ nhãn ngáp. Test 7629 ảnh người 7,23,36. Không dùng test để chọn lại model. Chưa đánh giá buồn ngủ sinh lý hoặc cảnh báo theo thời gian.\n'),cell('code',setup),cell('code',inference+'\n'+evaluation),cell('code',execution)])
(ROOT/'kaggle_dmd_2_drowsiness_test.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print(bundle.with_suffix('.zip'))
