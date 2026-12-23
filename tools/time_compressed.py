"""Time the original, INT8, pruned and pruned INT8 files of all branches in one CPU session (batch 1)."""
import argparse
import json
from pathlib import Path
import torch
from training.compress import BRANCHES,load_locked,load_pruned,speed

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',required=True)
p.add_argument('--repeats',type=int,default=3);p.add_argument('--rounds',type=int,default=12);a=p.parse_args()
int8,pruned=Path('exports/int8_v1'),Path('exports/prune30_v1');result={}
for kind,b in BRANCHES.items():
    shape=json.loads((int8/'manifest.json').read_text())['models'][kind]['input_shape'][1:]
    models={'float32':load_locked(Path('exports')/b['folder'],kind)[0],'int8':torch.jit.load(str(int8/f'{kind}_int8.ts'))}
    if (pruned/f'{kind}_prune30.pt').exists():
        models['prune30']=load_pruned(pruned/f'{kind}_prune30.pt')[0]
        models['prune30_int8']=torch.jit.load(str(pruned/f'{kind}_prune30_int8.ts'))
    result[kind]=speed(models,shape,rounds=a.rounds,repeats=a.repeats)
    for c in('cpu1','cpu4'):print(kind,c,{k:(round(v[c]['median_ms'],1),round(v[c]['p95_ms'],1)) for k,v in result[kind].items()},flush=True)
Path(a.report).write_text(json.dumps(dict(speed=result,torch=str(torch.__version__),rounds=a.rounds,repeats=a.repeats,
    note='Network only, batch 1. INT8 variants are the exported TorchScript files.'),indent=2))
