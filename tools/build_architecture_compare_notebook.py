"""Self-contained Kaggle notebook: ResNet18 vs MobileNetV2 vs YOLOv8n-cls on Distraction11."""
import json
from pathlib import Path
from build_distraction_v2_notebook import cell, setup
ROOT=Path(__file__).resolve().parents[1]

install='''import subprocess,sys
# --no-deps: keep Kaggle's own torch; ultralytics only supplies YOLOv8n-cls.
subprocess.run([sys.executable,'-m','pip','install','-q','--no-deps','ultralytics'],check=True)
import ultralytics,torchvision
print('ultralytics',ultralytics.__version__,'torchvision',torchvision.__version__)
'''
setup=setup.replace("'distraction11_'+","'so_sanh_kien_truc_'+").replace('OUTPUT.mkdir()\n','')
trainer=(ROOT/'training/dmd_train.py').read_text(encoding='utf-8').split("\nif __name__=='__main__':")[0]
compare=(ROOT/'training/architecture_compare.py').read_text(encoding='utf-8')
line='from training.dmd_train import DMDNet, Images, evaluate, metrics, run\n'
assert line in compare
compare=compare.replace(line,'')
execution='''import os
table=compare(DATA,OUTPUT,seeds=SEEDS,epochs=EPOCHS,batch_size=BATCH_SIZE,workers=WORKERS,
    speed=dict(threads=(1,os.cpu_count())))
import pandas as pd
from IPython.display import display,FileLink
display(pd.DataFrame(table).round(2).T)
# Checkpoints stay in the output folder; the small ZIP has every number needed for the report.
small=OUTPUT.parent/(OUTPUT.name+'_ket_qua');shutil.copytree(OUTPUT,small,ignore=shutil.ignore_patterns('best.pt'))
display(FileLink(shutil.make_archive(str(small),'zip',small)))
'''
intro='''# So sánh ResNet18, MobileNetV2 và YOLOv8n-cls

Input: **dmd_3_distraction11_v1** (dataset đã dùng cho ResNet18). GPU T4, Internet On. Chọn **Save Version → Save & Run All**.

Cả ba mô hình dùng cùng ảnh, cùng cách chia theo người, cùng 3 seed và cùng cấu hình huấn luyện. Xếp hạng theo validation; tập test chỉ mở sau khi đã ghi xếp hạng. YOLOv8 dùng bản phân loại (`yolov8n-cls`), vì dữ liệu không có khung bao vật thể để huấn luyện bản phát hiện.
'''
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},
    cells=[cell('markdown',intro),cell('code',install),cell('code',setup),cell('code',trainer),cell('code',compare),cell('code',execution)])
path=ROOT/'kaggle_so_sanh_kien_truc.ipynb';path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8');print(path)
