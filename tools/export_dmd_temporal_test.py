"""Export only DMD temporal_test people and the required RGB camera, without re-encoding."""
import argparse,hashlib,json,zipfile
from pathlib import Path
from training.dmd_data import inventory

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='E:/dataset');p.add_argument('--output',default='exports/dmd_temporal_test_v1.zip');a=p.parse_args()
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);records=[]
 with zipfile.ZipFile(out,'x',zipfile.ZIP_STORED) as z:
  for part,kind in [(1,'gaze'),(2,'drowsiness'),(3,'distraction')]:
   audit=inventory(Path(a.root)/str(part)/'dmd',kind)
   if audit['errors']:raise ValueError(f'{kind}: {audit["errors"]}')
   chosen=[r for r in audit['records'] if r['subject'] in [7,23,36]]
   if {r['subject'] for r in chosen}!={7,23,36}:raise ValueError('Test subjects missing')
   for i,r in enumerate(chosen):
    video=Path(r['video']);folder=f'{kind}/{r["subject"]}/{i:03d}';vname=folder+'/video'+video.suffix.lower()
    raw=json.loads(Path(r['annotation']).read_text(encoding='utf-8'))
    raw['openlabel']['streams'][r['camera']+'_camera']['uri']=Path(vname).name
    annotation=json.dumps(raw).encode();aname=folder+'/annotation.json'
    sha=hashlib.sha256()
    with video.open('rb') as f:
     for block in iter(lambda:f.read(8*1024*1024),b''):sha.update(block)
    z.write(video,vname);z.writestr(aname,annotation)
    records.append({'kind':kind,'subject':r['subject'],'camera':r['camera'],'delay':r['delay'],'video':vname,'annotation':aname,'video_sha256':sha.hexdigest(),'annotation_sha256':hashlib.sha256(annotation).hexdigest()})
    print(f'{kind} subject {r["subject"]}: {video.name}',flush=True)
  z.writestr('temporal_test_manifest.json',json.dumps({'version':'dmd-video-temporal_test-v1','subjects':[7,23,36],'records':records},indent=2))
 print('UPLOAD PRIVATE:',out)
if __name__=='__main__':main()
