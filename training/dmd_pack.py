"""Portable Kaggle packaging, keeping images and labels unchanged."""
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile


def safe_component(value):
    if re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*', value) and len(value)<=120:
        return value
    clean=re.sub(r'[^A-Za-z0-9_.-]', '_', value).strip('._-')[:100] or 'item'
    return clean+'_'+hashlib.sha256(value.encode()).hexdigest()[:12]


def package(source, destination):
    source=Path(source).resolve();destination=Path(destination)
    if not (source/'READY').is_file():raise ValueError('Dataset is not ready')
    if destination.exists():raise FileExistsError(destination)
    meta=json.loads((source/'metadata.json').read_text(encoding='utf-8'))
    original=(source/'samples.csv').read_bytes()
    if hashlib.sha256(original).hexdigest()!=meta['samples_sha256']:raise ValueError('Manifest hash mismatch')
    reader=csv.DictReader(io.StringIO(original.decode('utf-8')))
    fields=reader.fieldnames;rows=list(reader)
    files={};used=set();sessions={}
    for path in source.rglob('*'):
        if path.is_symlink():raise ValueError('Symlinks not supported')
        if not path.is_file():continue
        old=path.relative_to(source).as_posix()
        new='/'.join(safe_component(x) for x in PurePosixPath(old).parts)
        if new.casefold() in used:raise ValueError('Portable path collision')
        used.add(new.casefold());files[old]=(new,path)
    for row in rows:
        if row['image'] not in files:raise ValueError('Referenced image missing')
        row['image']=files[row['image']][0]
        old=row['session'];new=safe_component(old);sessions[old]=new;row['session']=new
    text=io.StringIO(newline='');writer=csv.DictWriter(text,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    manifest=text.getvalue().encode('utf-8')
    meta['samples_sha256']=hashlib.sha256(manifest).hexdigest()
    meta['portable_paths']='ascii-v1'
    for v in meta.get('videos',[]):
        if v['session'] in sessions:
            v.setdefault('source_session',v['session']);v['session']=sessions[v['session']]
    prefix=safe_component(destination.stem)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.name+'.partial')
    with zipfile.ZipFile(temporary,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for old,(new,path) in files.items():
            name=prefix+'/'+new
            if old=='samples.csv':z.writestr(name,manifest)
            elif old=='metadata.json':z.writestr(name,json.dumps(meta,indent=2).encode())
            else:z.write(path,name)
    with zipfile.ZipFile(temporary) as z:
        if z.testzip() is not None:raise ValueError('ZIP CRC failed')
        assert all(re.fullmatch(r'[A-Za-z0-9_./-]+',n) for n in z.namelist())
        assert all(prefix+'/'+r['image'] in z.namelist() for r in rows)
    temporary.replace(destination)
    print(f'KAGGLE ZIP VERIFIED: {destination} ({len(rows)} images)',flush=True)
    return destination


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();package(a.source,a.output)
