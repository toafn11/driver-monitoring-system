"""CPU quantization experiment on validation only; never replaces the locked model."""
import argparse
import io
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from training.locked20 import verify, digest, report
from training.train20 import predict_batches


def benchmark(data, checkpoint, lock_path, output):
    output=Path(output); data=Path(data)
    if output.exists(): raise ValueError('Use a new output directory')
    lock=json.loads(Path(lock_path).read_text())
    model,saved=verify(checkpoint,lock)
    if digest(data/'metadata.json')!=lock['data_metadata_sha256']: raise ValueError('Dataset mismatch')
    with np.load(data/'val.npz',allow_pickle=False) as a:
        x,y,subjects=a['X'],a['y'],a['subjects']
    torch.set_num_threads(1)
    quantized=torch.ao.quantization.quantize_dynamic(model,{torch.nn.GRU,torch.nn.Linear},dtype=torch.qint8,inplace=False)
    results={}
    for name,net in [('float32',model),('dynamic_int8',quantized)]:
        probs=predict_batches(net,x,'cpu',1)  # live deployment batch size, quantized activation ranges can depend on batch
        score=report(y,probs,subjects,lock['threshold'],saved['config']['classes'])
        buffer=io.BytesIO();torch.save(net.state_dict(),buffer)
        timings=[]
        with torch.inference_mode():
            for i in range(20):net(torch.from_numpy(x[i:i+1]))
            for i in np.linspace(0,len(x)-1,200,dtype=int):
                sample=torch.from_numpy(x[i:i+1]);start=time.perf_counter();net(sample)
                timings.append((time.perf_counter()-start)*1000)
        results[name]=dict(validation=score,state_dict_bytes=buffer.tell(),
            latency_median_ms=float(np.median(timings)),latency_p95_ms=float(np.percentile(timings,95)))
        print(name,score['macro_f1'],results[name]['latency_p95_ms'],flush=True)
    results['protocol']=dict(dataset_metadata_sha256=digest(data/'metadata.json'),checkpoint_sha256=digest(checkpoint),
        torch=str(torch.__version__),python=platform.python_version(),platform=platform.platform(),processor=platform.processor(),
        threads=1,batch_size=1,timed_samples=200,warmup=20,threshold=lock['threshold'],split='validation',
        limitation='Model-only timings, excludes MediaPipe/camera/audio. One run on this host; no test evaluation.',
        deployment_changed=False)
    results['validation_f1_delta']=results['dynamic_int8']['validation']['macro_f1']-results['float32']['validation']['macro_f1']
    results['experimental_gate_passed']=(results['validation_f1_delta']>=-.005 and
        results['dynamic_int8']['latency_p95_ms']<results['float32']['latency_p95_ms'])
    output.mkdir(parents=True)
    (output/'benchmark.json').write_text(json.dumps(results,indent=2))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True)
    p.add_argument('--checkpoint',default='models/selected20/best.pt')
    p.add_argument('--lock',default='models/selected20/threshold_lock.json');p.add_argument('--output',required=True)
    a=p.parse_args();benchmark(a.data,a.checkpoint,a.lock,a.output)
