import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings
import zipfile

import go2_handoff_integrity as integrity


class HandoffIntegrityTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.entries={'README.md':b'hello\n','src/example.py':b'raise RuntimeError("never execute me")\n'}
        self.m=integrity.manifest_for(self.entries,build_revision='test-v1')

    def pack(self,members=None,manifest=None):
        path=self.root/'handoff.zip'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
                for n,b in self.entries.items() if members is None else members:
                    z.writestr(n,b)
                if manifest is None:
                    manifest=integrity.encode_manifest(self.m)
                z.writestr('MANIFEST.json',manifest)
        return path

    def unpack_fixture(self):
        root=self.root/'tree';root.mkdir()
        for n,b in self.entries.items():
            p=root/n; p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
        (root/'MANIFEST.json').write_bytes(integrity.encode_manifest(self.m))
        return root

    def test_zip_and_directory_match_deterministically_without_import(self):
        path=self.pack(); d=self.unpack_fixture()
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        z=integrity.verify_archive(path,expected_sha256=sha)
        f=integrity.verify_directory(d)
        self.assertEqual(z['manifest'],f['manifest'])
        self.assertEqual(z['file_count'],2)
        self.assertEqual(z['archive_sha256'],sha)
        self.assertTrue(z['compared_to_expected_sha256'])
        self.assertFalse(integrity.verify_archive(path)['compared_to_expected_sha256'])
        self.assertFalse(f['compared_to_expected_sha256']);self.assertNotIn('archive_sha256',f)
        self.assertFalse(f['manifest']['motion_authorized'])
        self.assertEqual(integrity.encode_manifest(self.m),integrity.encode_manifest(
            integrity.manifest_for(dict(reversed(self.entries.items())),build_revision='test-v1')))
        with self.assertRaises(ValueError):integrity.verify_archive(path,expected_sha256='a'*64)

    def test_every_entry_and_manifest_size_and_digest_must_match(self):
        for members in ([('README.md',b'HELLO\n'),('src/example.py',self.entries['src/example.py'])],
                        [('README.md',self.entries['README.md'])],
                        [*self.entries.items(),('extra.txt',b'additional')]):
            with self.subTest(members=members),self.assertRaises(ValueError):
                integrity.verify_archive(self.pack(members))
        for bad in (dict(self.m,motion_authorized=0),dict(self.m,version=True),dict(self.m,field_status='verified'),
                    dict(self.m,human_signoff_verified=True),dict(self.m,extra='unused')):
            with self.subTest(manifest=bad),self.assertRaises(ValueError):
                integrity.verify_archive(self.pack(manifest=json.dumps(bad).encode()))
        forged=integrity.encode_manifest(self.m).replace(b'{',b'{"version":1,',1)
        with self.assertRaises(ValueError):integrity.verify_archive(self.pack(manifest=forged))

    def test_reject_unsafe_paths_case_collisions_directories_and_special_modes(self):
        for name in ('../escape','/absolute','D:/root','pkg\\readme','a//b','a/./b','x:stream',
                     '非ASCII.txt','src/','MANIFEST.json','manifest.JSON','NUL.txt','bad.','trailing '):
            with self.subTest(name=name),self.assertRaises(ValueError):
                integrity.manifest_for({name:b'x'},build_revision='r')
        for names in (('entry','Entry'),('A/x','a/y'),('pkg','pkg/file'),('MANIFEST.json/a',)):
            with self.subTest(names=names),self.assertRaises(ValueError):
                integrity.manifest_for(dict.fromkeys(names,b'data'),build_revision='r')
        for entry in ('README.md','README.MD','src/','../escaped'):
            with self.subTest(entry=entry),self.assertRaises(ValueError):
                integrity.verify_archive(self.pack([*self.entries.items(),(entry,b'')]))
        for filetype in (stat.S_IFLNK,stat.S_IFDIR,stat.S_IFIFO):
            z=zipfile.ZipInfo('README.md');z.create_system=3;z.external_attr=(filetype|0o644)<<16
            with self.subTest(kind=filetype),self.assertRaises(ValueError):
                integrity.verify_archive(self.pack([(z,self.entries['README.md']),('src/example.py',self.entries['src/example.py'])]))

    def test_directory_strict_even_for_cache_and_symlinks(self):
        d=self.unpack_fixture()
        cache=d/'src'/'__pycache__';cache.mkdir()
        with self.assertRaises(ValueError):integrity.verify_directory(d)
        cache.rmdir()
        (d/'README.md').write_bytes(b'HELLO\n')
        with self.assertRaises(ValueError):integrity.verify_directory(d)
        (d/'README.md').unlink()
        other=self.root/'external';other.write_bytes(self.entries['README.md'])
        try:(d/'README.md').symlink_to(other)
        except OSError as exc:self.skipTest(str(exc))
        with self.assertRaises(ValueError):integrity.verify_directory(d)
        (d/'README.md').unlink();os.link(other,d/'README.md')
        with self.assertRaises(ValueError):integrity.verify_directory(d)

    @unittest.skipUnless(hasattr(os,'mkfifo'),'POSIX FIFO')
    def test_fifo_does_not_block_zip_or_directory_verifier(self):
        d=self.unpack_fixture();(d/'README.md').unlink();os.mkfifo(d/'README.md')
        with self.assertRaises(ValueError):integrity.verify_directory(d)
        with self.assertRaises(ValueError):integrity.verify_archive(d/'README.md')

    def test_declared_size_budget_and_bad_zip_rejected(self):
        p=self.pack();data=p.read_bytes()
        with patch.object(integrity,'_MAX_ARCHIVE',len(data)-1),self.assertRaises(ValueError):
            integrity.verify_archive(p)
        with patch.object(integrity,'_MAX_FILE',8),self.assertRaises(ValueError):
            integrity.verify_archive(p)
        p.write_bytes(data[:-30])
        with self.assertRaises(ValueError):integrity.verify_archive(p)
        # Forged oversized central directory length: reject before expanding payload.
        blob=bytearray(data);end=blob.rfind(b'PK\x05\x06')
        struct.pack_into('<I',blob,end+12,0xFFFFFFFF);p.write_bytes(blob)
        with self.assertRaises(ValueError):integrity.verify_archive(p)


if __name__=='__main__':
    unittest.main()
