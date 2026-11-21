"""Sequential private DMD downloads, resumable transfers and safe in-place extraction.
Python 3.10+ standard library only. Never prints signed URLs; keeps archives.
"""
import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
CHUNK = 1024 * 1024
RESERVE = 2 * 1024**3
LOG = None


def log(message):
    line = f'[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {message}'
    print(line, flush=True)
    if LOG:
        with LOG.open('a', encoding='utf-8') as f:
            f.write(line + '\n')


def write_json(path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temp.replace(path)


def space(folder, needed):
    if shutil.disk_usage(folder).free < needed + RESERVE:
        raise RuntimeError('Not enough disk space (keeping 2 GiB reserve). Free space and rerun.')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(CHUNK), b''):
            h.update(b)
    return h.hexdigest()


def validate_url(url):
    p = urllib.parse.urlsplit(url)
    if p.scheme != 'https' or p.hostname != 'datasets.vicomtech.org':
        raise ValueError('Only the official HTTPS dataset host is allowed')
    return p


def expired(url):
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    if 'X-Amz-Date' not in q:
        return False
    start = dt.datetime.strptime(q['X-Amz-Date'][0], '%Y%m%dT%H%M%SZ').replace(tzinfo=dt.timezone.utc)
    return dt.datetime.now(dt.timezone.utc) >= start + dt.timedelta(seconds=int(q['X-Amz-Expires'][0]))


class OfficialRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(OfficialRedirect())


def transfer(item, folder):
    dest = folder / item['name']
    part = dest.with_name(dest.name + '.part')
    meta = part.with_name(part.name + '.json')
    if dest.exists():
        log(f'EXISTS: {dest.name}; will verify by reading archive during extraction')
        return dest
    for attempt in range(1, 7):
        if expired(item['url']):
            raise RuntimeError('Download link expired. Request fresh links and update links.private.json; partial data is kept.')
        old = json.loads(meta.read_text()) if meta.exists() else {}
        offset = part.stat().st_size if part.exists() else 0
        # Without server identity metadata, an unknown partial file cannot be safely appended.
        if offset and not old.get('etag'):
            raise RuntimeError(f'Cannot safely resume {part.name}: missing ETag metadata')
        if offset and old.get('total') == offset:
            part.replace(dest)
            return dest
        headers = {'Accept-Encoding': 'identity', 'User-Agent': 'DMD-Sequential-Downloader/1.0'}
        if offset:
            headers.update({'Range': f'bytes={offset}-', 'If-Range': old['etag']})
        try:
            request = urllib.request.Request(item['url'], headers=headers)
            with OPENER.open(request, timeout=60) as r:
                if r.status not in (200, 206):
                    raise RuntimeError(f'Unexpected HTTP {r.status}')
                length = int(r.headers.get('Content-Length', '0'))
                if length <= 0:
                    raise RuntimeError('Missing content length; refusing unverifiable transfer')
                if r.status == 206:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range', ''))
                    if not match or int(match[1]) != offset or int(match[2])-int(match[1])+1 != length:
                        raise RuntimeError('Invalid resume Content-Range')
                    total = int(match[3])
                    if old.get('etag') and r.headers.get('ETag') != old['etag']:
                        raise RuntimeError('Remote file identity changed; cannot append')
                    mode = 'ab'
                else:
                    if offset:
                        log('Server did not resume; restarting this partial download safely')
                    offset, total, mode = 0, length, 'wb'
                space(folder, total-offset)
                log(f'DOWNLOAD {dest.name}: {offset/1024**3:.2f}/{total/1024**3:.2f} GiB')
                start, last, begin = time.monotonic(), time.monotonic(), offset
                with part.open(mode) as f:
                    write_json(meta, {'etag': r.headers.get('ETag'), 'total': total})
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        f.write(b); offset += len(b)
                        if time.monotonic()-last >= 5:
                            elapsed = time.monotonic()-start
                            speed = (offset-begin)/max(elapsed, .001)
                            log(f'{100*offset/total:5.1f}% | {offset/1024**3:.2f}/{total/1024**3:.2f} GiB | {speed/1024**2:.2f} MiB/s | ETA {(total-offset)/max(speed,1)/60:.1f} min')
                            last = time.monotonic()
                if offset != total:
                    raise OSError('Transfer ended early')
            part.replace(dest)
            log(f'DOWNLOADED {dest.name}')
            return dest
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise RuntimeError(f'HTTP {e.code}: link denied/expired; refresh email links. Partial file kept.') from None
            if e.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f'Download stopped: HTTP {e.code}') from None
            log(f'HTTP {e.code}; retry {attempt}/6')
        except (OSError, urllib.error.URLError) as e:
            # Do not print exception text: it may include the private signed URL.
            log(f'Network/disk interruption ({type(e).__name__}); retry {attempt}/6')
        if attempt < 6:
            time.sleep(min(5*attempt, 30))
    raise RuntimeError('Download failed after 6 attempts; rerun to resume')


def safe_target(folder, member):
    name = member.name.replace('\\', '/')
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or not p.parts or p.parts[0] != 'dmd':
        raise ValueError(f'Archive member outside dmd: {name}')
    reserved = {'CON','PRN','AUX','NUL', *(f'COM{i}' for i in range(1,10)), *(f'LPT{i}' for i in range(1,10))}
    if any(':' in x or x.endswith((' ', '.')) or x.split('.')[0].upper() in reserved for x in p.parts):
        raise ValueError('Unsafe Windows archive member')
    if not (member.isfile() or member.isdir()):
        raise ValueError('Archive links/devices are not allowed')
    root = (folder/'dmd').resolve()
    target = folder.joinpath(*p.parts)
    if not target.resolve().is_relative_to(root) or root != (folder.resolve()/'dmd'):
        raise ValueError('Extraction path escapes destination')
    return target


def extract(archive, folder):
    marker = archive.with_name(archive.name+'.extracted.json')
    digest = sha256(archive)
    if marker.exists():
        done = json.loads(marker.read_text())
        if done.get('sha256') == digest and all((folder/f['path']).is_file() and (folder/f['path']).stat().st_size == f['size'] for f in done.get('files', [])):
            log(f'EXTRACTION ALREADY COMPLETE: {archive.name}')
            return
    log(f'EXTRACT {archive.name} -> {folder / "dmd"}')
    files = []
    with gzip.open(archive, 'rb') as gz:
        with tarfile.open(fileobj=gz, mode='r|') as tar:
            for member in tar:
                target = safe_target(folder, member)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                if target.exists():
                    if target.stat().st_size != member.size:
                        raise RuntimeError(f'Existing file size conflicts: {target.name}; not overwriting')
                    h = hashlib.sha256()
                    for b in iter(lambda: source.read(CHUNK), b''):
                        h.update(b)
                    if h.hexdigest() != sha256(target):
                        raise RuntimeError(f'Existing file content conflicts: {target.name}; not overwriting')
                else:
                    temp = target.with_name(target.name+'.dmd-extract-part')
                    if temp.is_symlink():
                        raise RuntimeError('Unsafe extraction temporary path')
                    space(folder, member.size)
                    with temp.open('wb') as out:
                        shutil.copyfileobj(source, out, CHUNK)
                    if temp.stat().st_size != member.size:
                        raise RuntimeError('Incomplete extracted file')
                    temp.replace(target)
                files.append({'path': str(target.relative_to(folder)), 'size': member.size})
                log(f'  extracted/verified {len(files)}: {target.name}')
        # Consume the remaining gzip stream to verify its CRC/trailer.
        while gz.read(CHUNK):
            pass
    if not files:
        raise RuntimeError('Archive contains no data files')
    write_json(marker, {'sha256': digest, 'files': files, 'completed': dt.datetime.now().isoformat()})
    log(f'VERIFIED: {len(files)} files; archive retained')


def main():
    global LOG
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('E:/dataset'))
    parser.add_argument('--manifest', type=Path, default=HERE/'links.private.json')
    parser.add_argument('--plan', action='store_true', help='Read-only display; no download/extraction')
    args = parser.parse_args()
    items = json.loads(args.manifest.read_text(encoding='utf-8'))
    for item in items:
        p = validate_url(item['url'])
        if item['name'] != Path(p.path).name or not re.fullmatch(r'dmd-dataset-[A-Za-z0-9-]+\.tar\.gz', item['name']):
            raise ValueError('Invalid manifest filename')
        if item['group'] not in (1,2,3) or not isinstance(item['index'],int) or item['index'] < 1:
            raise ValueError('Invalid manifest ordering')
    if len({(i['group'],i['index']) for i in items}) != len(items):
        raise ValueError('Duplicate manifest entries')
    items.sort(key=lambda x:(x['group'],x['index']))
    selected = [i for i in items if i['group'] != 1 or i['index'] >= 5]
    if args.plan:
        for i in selected:
            print(f'Mail {i["group"]}, File {i["index"]}: {args.root / str(i["group"]) / i["name"]}')
        print(f'{len(selected)} downloads, one at a time. Mail 1 files 1-4: no network download; existing archives verified/extracted at end.')
        return
    args.root.mkdir(parents=True, exist_ok=True)
    LOG = args.root/'download_dmd.log'
    # OS lock releases automatically on crash; prevents two copies running together.
    lock = (args.root/'download_dmd.lock').open('a+b')
    lock.seek(0); lock.write(b'0'); lock.flush(); lock.seek(0)
    if os.name == 'nt':
        import msvcrt
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError('Another downloader is already running') from None
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = args.root/'download_status.json'
    log(f'START: {len(selected)} files; sequential download then extraction; free {shutil.disk_usage(args.root).free/1024**3:.1f} GiB')
    try:
        for count, item in enumerate(selected,1):
            folder = args.root / str(item['group'])
            folder.mkdir(exist_ok=True)
            log(f'QUEUE {count}/{len(selected)} | Mail {item["group"]}, File {item["index"]}')
            write_json(status, dict(state='downloading', queue=count, total=len(selected), group=item['group'], index=item['index'], name=item['name']))
            archive = transfer(item, folder)
            write_json(status, dict(state='extracting', queue=count, total=len(selected), name=item['name']))
            extract(archive, folder)
        # Do not download files 1-4 again. Complete extraction of locally present archives.
        for item in items:
            if item['group']==1 and item['index']<5:
                archive=args.root/'1'/item['name']
                if archive.exists():
                    extract(archive, args.root/'1')
                else:
                    log(f'PREVIOUS FILE {item["index"]}: archive absent; existing dmd contents left unchanged (not verified)')
        write_json(status, dict(state='complete', downloads=len(selected), previous_files='Existing archives checked; absent archives not verified'))
        log('ALL QUEUED DOWNLOADS AND EXTRACTIONS COMPLETE')
    except BaseException as e:
        message = str(e) if isinstance(e,(RuntimeError,ValueError)) else type(e).__name__
        write_json(status, dict(state='stopped', reason=message))
        log('STOPPED: '+message+'; rerun the same launcher to continue')
        return 1
    finally:
        lock.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
