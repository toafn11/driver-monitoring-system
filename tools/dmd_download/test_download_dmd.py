import gzip
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import download_dmd as d


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status, self.headers = status, headers


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def archive(self, name='dmd/gA/1/s6/a.json', body=b'example'):
        path = self.root/'sample.tar.gz'
        with tarfile.open(path,'w:gz') as tar:
            member=tarfile.TarInfo(name); member.size=len(body)
            tar.addfile(member, io.BytesIO(body))
        return path

    def test_extract_and_resume(self):
        archive=self.archive()
        d.extract(archive,self.root)
        d.extract(archive,self.root)
        self.assertEqual((self.root/'dmd/gA/1/s6/a.json').read_bytes(), b'example')
        self.assertTrue(archive.exists())

    def test_traversal(self):
        for name in ['../evil','/evil','dmd/../evil','dmd/C:evil','other/a']:
            with self.assertRaises(ValueError):
                d.safe_target(self.root, tarfile.TarInfo(name))

    def test_links(self):
        member=tarfile.TarInfo('dmd/link'); member.type=tarfile.SYMTYPE
        with self.assertRaises(ValueError): d.safe_target(self.root,member)

    def test_conflicting_existing_content(self):
        archive=self.archive()
        path=self.root/'dmd/gA/1/s6/a.json'; path.parent.mkdir(parents=True)
        path.write_bytes(b'changed')
        with self.assertRaises(RuntimeError): d.extract(archive,self.root)
        self.assertEqual(path.read_bytes(),b'changed')

    def test_corrupt_gzip_no_success_marker(self):
        archive=self.archive()
        raw=bytearray(archive.read_bytes()); raw[-8] ^= 255; archive.write_bytes(raw)
        with self.assertRaises((gzip.BadGzipFile,tarfile.ReadError)): d.extract(archive,self.root)
        self.assertFalse(archive.with_name(archive.name+'.extracted.json').exists())

    def test_resume_range(self):
        item={'name':'a.tar.gz','url':'https://datasets.vicomtech.org/a.tar.gz'}
        (self.root/'a.tar.gz.part').write_bytes(b'abc')
        (self.root/'a.tar.gz.part.json').write_text(json.dumps({'etag':'same','total':6}))
        response=Response(b'def',206,{'Content-Length':'3','Content-Range':'bytes 3-5/6','ETag':'same'})
        with patch.object(d.OPENER,'open',return_value=response) as opened:
            path=d.transfer(item,self.root)
            self.assertEqual(opened.call_args.args[0].get_header('Range'),'bytes=3-')
        self.assertEqual(path.read_bytes(),b'abcdef')

    def test_server_ignores_range(self):
        item={'name':'a.tar.gz','url':'https://datasets.vicomtech.org/a.tar.gz'}
        (self.root/'a.tar.gz.part').write_bytes(b'OLD')
        (self.root/'a.tar.gz.part.json').write_text(json.dumps({'etag':'old','total':6}))
        response=Response(b'fresh!',200,{'Content-Length':'6','ETag':'new'})
        with patch.object(d.OPENER,'open',return_value=response):
            path=d.transfer(item,self.root)
        self.assertEqual(path.read_bytes(),b'fresh!')

    def test_order(self):
        rows=json.loads((d.HERE/'links.private.json').read_text())
        selected=[r for r in rows if r['group']!=1 or r['index']>=5]
        self.assertEqual(len(selected),37)
        self.assertEqual([(r['group'],r['index']) for r in selected],
            [(1,i) for i in range(5,15)]+[(2,i) for i in range(1,14)]+[(3,i) for i in range(1,15)])


if __name__=='__main__': unittest.main()
