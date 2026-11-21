"""Restore verified private-release checkpoints without overwriting differing files."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

def restore(archive, root):
    root=root.resolve()
    manifest=json.loads((root/'reports/research_archive_20261121.json').read_text(encoding='utf-8'))
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=manifest['archive']['sha256']:
        raise ValueError('Archive checksum mismatch')
    pending=[]
    with zipfile.ZipFile(archive) as z:
        for entry in manifest['files']:
            dest=(root/entry['path']).resolve()
            if not dest.is_relative_to(root):raise ValueError('Invalid destination')
            data=z.read(entry['archive_member'])
            if len(data)!=entry['bytes'] or hashlib.sha256(data).hexdigest()!=entry['sha256']:
                raise ValueError('Artifact checksum mismatch')
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).hexdigest()!=entry['sha256']:
                    raise ValueError('Different file already exists: '+str(dest))
            else:pending.append((dest,data))
    for dest,data in pending:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as out:out.write(data)
    print('Verified',len(manifest['files']),'artifacts; restored',len(pending))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args();restore(a.archive,a.root)
