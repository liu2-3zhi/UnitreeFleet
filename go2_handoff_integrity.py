"""Read-only onsite handoff byte integrity. No payload imports, extraction, or execution.

A matching local manifest is not authentication, field verification, signing,
or authorization. Supply a SHA-256 from a separately trusted channel to compare
the complete ZIP. A directory result describes files read, not future changes.
Only classic single-volume ZIP (stored or raw DEFLATE) is supported.
"""
from __future__ import annotations

import binascii
import hashlib
import hmac
import io
import json
import os
import re
import stat
import struct
import zipfile
import zlib

_MANIFEST = 'MANIFEST.json'
_SCHEMA = 'unitree.go2-onsite-handoff'
_MAX_FILES = 512                 # manifest is additional
_MAX_FILE = 64 << 20
_MAX_TOTAL = 256 << 20
_MAX_ARCHIVE = 256 << 20
_MAX_MANIFEST = 256 << 10
_MAX_CENTRAL = 2 << 20
_CHUNK = 64 << 10
_SHA = re.compile(r'[0-9a-f]{64}')
_COMPONENT = re.compile(r'[A-Za-z0-9._ ()+@-]{1,120}')
_DEVICES = {'CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),*(f'LPT{i}' for i in range(1,10))}


def _sha(value):
    return type(value) is str and _SHA.fullmatch(value) is not None


def _paths(names):
    """Check file/file, file/directory, and directory-case aliases on portable filesystems."""
    nodes = {_MANIFEST.lower(): (_MANIFEST, False)}
    for name in names:
        if type(name) is not str or len(name) > 240:
            raise ValueError('Invalid handoff member name')
        parts = name.split('/')
        if len(parts) > 24:
            raise ValueError('Member path too deep')
        for i, part in enumerate(parts):
            if (not _COMPONENT.fullmatch(part) or part.strip() != part or part.endswith('.')
                    or part in ('.', '..') or part.split('.')[0].rstrip().upper() in _DEVICES):
                raise ValueError(f'Nonportable or unsafe member name: {name!r}')
            prefix = '/'.join(parts[:i+1])
            directory = i != len(parts)-1
            old = nodes.get(prefix.lower())
            if old is not None and (not directory or old != (prefix, True)):
                raise ValueError(f'Duplicate or conflicting member path: {prefix}')
            nodes[prefix.lower()] = (prefix, directory)


def _validate(doc):
    keys = {'schema','version','build_revision','field_status','motion_authorized','human_signoff_verified','files'}
    if (type(doc) is not dict or set(doc) != keys or doc['schema'] != _SCHEMA
            or type(doc['version']) is not int or doc['version'] != 1
            or doc['field_status'] != 'not_verified' or doc['motion_authorized'] is not False
            or doc['human_signoff_verified'] is not False):
        raise ValueError('Invalid or non-neutral handoff manifest')
    rev = doc['build_revision']
    if type(rev) is not str or not 1 <= len(rev) <= 160 or rev.strip() != rev or not rev.isprintable():
        raise ValueError('Expected a printable build revision')
    files = doc['files']
    if type(files) is not dict or not 1 <= len(files) <= _MAX_FILES:
        raise ValueError('Invalid handoff file count')
    _paths(files)
    total = 0
    for item in files.values():
        if (type(item) is not dict or set(item) != {'bytes','sha256'}
                or type(item['bytes']) is not int or not 0 <= item['bytes'] <= _MAX_FILE
                or not _sha(item['sha256'])):
            raise ValueError('Invalid file length or SHA-256')
        total += item['bytes']
    if total > _MAX_TOTAL:
        raise ValueError('Unpacked handoff exceeds size limit')
    return doc


def manifest_for(entries, *, build_revision):
    """Build a payload index. MANIFEST.json is generated separately, never self-hashed."""
    if type(entries) is not dict or not 1 <= len(entries) <= _MAX_FILES:
        raise ValueError('Invalid handoff file count')
    _paths(entries)
    if any(type(v) is not bytes or len(v)>_MAX_FILE for v in entries.values()) or sum(map(len, entries.values()))>_MAX_TOTAL:
        raise ValueError('Expected bounded payload bytes')
    return _validate(dict(schema=_SCHEMA, version=1, build_revision=build_revision,
                          field_status='not_verified', motion_authorized=False, human_signoff_verified=False,
                          files={name:dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                                 for name,data in sorted(entries.items())}))


def encode_manifest(manifest):
    """Canonical serialization for the builder; verifier also accepts ordinary strict UTF-8 JSON."""
    return (json.dumps(_validate(manifest), sort_keys=True, ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False)+'\n').encode('utf-8')


def _decode(raw):
    def pairs(items):
        out = dict(items)
        if len(out) != len(items):
            raise ValueError('Duplicate JSON key in handoff manifest')
        return out
    try:
        return _validate(json.loads(raw.decode('utf-8'), object_pairs_hook=pairs))
    except (UnicodeError, RecursionError) as exc:
        raise ValueError('Invalid UTF-8 handoff manifest') from exc


def _link(s):
    return stat.S_ISLNK(s.st_mode) or bool(getattr(s,'st_file_attributes',0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _lstat(name, fd=None):
    return os.stat(name, dir_fd=fd, follow_symlinks=False)


def _read_regular(name, cap, *, fd=None, collect=False):
    def check(s):
        if _link(s) or not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_size > cap:
            raise ValueError(f'Expected a bounded unlinked regular file: {name}')
    before = _lstat(name,fd)
    check(before)
    flags = os.O_RDONLY | getattr(os,'O_BINARY',0) | getattr(os,'O_NONBLOCK',0) | getattr(os,'O_NOFOLLOW',0)
    handle = os.open(name, flags, dir_fd=fd)
    try:
        current = os.fstat(handle)
        check(current)
        if not os.path.samestat(before,current):
            raise ValueError('File changed before opening')
        sha = hashlib.sha256()
        size = 0
        content = bytearray() if collect else None
        while True:
            data = os.read(handle, min(_CHUNK,cap-size+1))
            if not data:
                break
            size += len(data)
            if size > cap:
                raise ValueError('File exceeds size limit')
            sha.update(data)
            if collect:
                content.extend(data)
        if size != current.st_size or not os.path.samestat(current,_lstat(name,fd)):
            raise ValueError('File changed while verifying')
        return size,sha.hexdigest(),bytes(content) if collect else None
    finally:
        os.close(handle)


_END = struct.Struct('<4s4H2IH')
_LOCAL = struct.Struct('<4s5H3I2H')


def _zip_bounds(raw):
    # Bound the central directory BEFORE ZipFile builds Python objects for
    # all entries; a claimed entry count alone is not a memory budget.
    offset = raw.rfind(b'PK\x05\x06', max(0,len(raw)-_END.size-65535))
    if offset < 0 or offset+_END.size > len(raw):
        raise ValueError('Missing ZIP end record')
    # ZipFile consults a ZIP64 locator immediately before the classic EOCD.
    # It must not override the central bounds preflighted below, even if such
    # bytes appear in the final central member's extra/comment data.
    if offset >= 20 and raw[offset-20:offset-16] == b'PK\x06\x07':
        raise ValueError('ZIP64 is outside the portable handoff format')
    _, disk, cd_disk, disk_count, n, size, start, comment = _END.unpack_from(raw,offset)
    if (disk or cd_disk or disk_count != n or not 2 <= n <= _MAX_FILES+1
            or size > _MAX_CENTRAL or start + size != offset or offset+_END.size+comment != len(raw)):
        raise ValueError('Invalid, oversized or split ZIP central directory')
    index = start
    for _ in range(n):
        if index+46>offset or raw[index:index+4] != b'PK\x01\x02':
            raise ValueError('Inconsistent ZIP central directory')
        length,extra,note = struct.unpack_from('<3H',raw,index+28)
        disk_id, = struct.unpack_from('<H',raw,index+34)
        if disk_id or length > 240:
            raise ValueError('Invalid ZIP filename or start disk')
        index += 46+length+extra+note
    if index != offset:
        raise ValueError('ZIP central count or size mismatch')
    return start,n


def _check_extra(extra):
    # Unknown platform/link representations and ZIP64 are outside this small
    # portable format. Permit ordinary timestamps and Unix UID/GID metadata.
    i=0
    while i<len(extra):
        if i+4>len(extra):raise ValueError('Malformed ZIP extra field')
        code,length=struct.unpack_from('<HH',extra,i)
        i+=4+length
        if i>len(extra) or code not in (0x5455,0x7875,0x000a):
            raise ValueError('Unsupported ZIP extra field')


def _layout(raw, infos, central):
    """Validate both views of each name and the contiguous local member ranges."""
    end = 0
    offsets = {}
    total = 0
    for info in sorted(infos, key=lambda e:e.header_offset):
        name = info.filename
        cap = _MAX_MANIFEST if name == _MANIFEST else _MAX_FILE
        if (info.orig_filename != name or info.is_dir() or info.header_offset != end
                or end+_LOCAL.size > central or info.file_size > cap
                or info.flag_bits & ~0x080e or info.external_attr & 0x410
                or stat.S_IFMT(info.external_attr>>16) not in (0,stat.S_IFREG)
                or info.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)):
            raise ValueError(f'Unsupported, oversized, or non-regular ZIP member: {name!r}')
        if info.compress_type==zipfile.ZIP_STORED and info.compress_size!=info.file_size:
            raise ValueError('Stored member length mismatch')
        if info.file_size > (1<<20) and info.file_size > 1000*max(1,info.compress_size):
            raise ValueError('Excessive ZIP compression ratio')
        _check_extra(info.extra)
        sig,_,flag,method,_,_,crc,packed,size,nlen,xlen = _LOCAL.unpack_from(raw,end)
        p = end+_LOCAL.size
        if (sig!=b'PK\x03\x04' or flag!=info.flag_bits or method!=info.compress_type
                or raw[p:p+nlen] != name.encode('ascii')):
            raise ValueError('Conflicting local and central ZIP headers')
        if (crc,packed,size) != (info.CRC,info.compress_size,info.file_size) and not (
                flag&8 and (crc,packed,size)==(0,0,0)):
            raise ValueError('Conflicting ZIP size or CRC')
        _check_extra(raw[p+nlen:p+nlen+xlen])
        begin = p+nlen+xlen
        end = begin+info.compress_size
        if end > central:
            raise ValueError('Overlapping ZIP data')
        offsets[name] = begin
        if flag&8:
            if raw[end:end+4]==b'PK\x07\x08':
                end+=4
            if end+12>central or struct.unpack_from('<III',raw,end)!=(info.CRC,info.compress_size,info.file_size):
                raise ValueError('Invalid ZIP data descriptor')
            end+=12
        total += info.file_size
        if total>_MAX_TOTAL+_MAX_MANIFEST:
            raise ValueError('Unpacked ZIP exceeds size limit')
    if end != central:
        raise ValueError('Unexpected data outside ZIP members')
    return offsets


def _member(raw, entry, begin, collect=False):
    # Limit actual inflation, not just the sizes advertised in the directory.
    stream = None if entry.compress_type==zipfile.ZIP_STORED else zlib.decompressobj(-15)
    sha = hashlib.sha256()
    n = crc = 0
    content = bytearray() if collect else None
    end = begin+entry.compress_size
    for pos in range(begin,end,_CHUNK):
        block = raw[pos:min(end,pos+_CHUNK)]
        while block:
            if stream is None:
                data,block = block,b''
            else:
                data = stream.decompress(block,min(_CHUNK,entry.file_size-n+1))
                if stream.unused_data:
                    raise ValueError('Trailing data in compressed ZIP member')
                block=stream.unconsumed_tail
            n += len(data)
            if n>entry.file_size:
                raise ValueError('Inflated ZIP content exceeds advertised size')
            sha.update(data)
            crc=binascii.crc32(data,crc)
            if collect:
                content.extend(data)
    if (stream is not None and not stream.eof) or n!=entry.file_size or crc!=entry.CRC:
        raise ValueError('Incomplete ZIP data or CRC/length mismatch')
    return sha.hexdigest(),bytes(content) if collect else None


def verify_archive(path, *, expected_sha256=None):
    """Verify one immutable read of a local regular ZIP (do not extract or import)."""
    if expected_sha256 is not None and not _sha(expected_sha256):
        raise ValueError('Expected a lowercase SHA-256')
    _, digest, raw = _read_regular(path,_MAX_ARCHIVE,collect=True)
    if expected_sha256 is not None and not hmac.compare_digest(digest,expected_sha256):
        raise ValueError('Archive SHA-256 mismatch')
    central,count = _zip_bounds(raw)
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            names = [v.filename for v in infos]
            if len(infos)!=count or names.count(_MANIFEST)!=1:
                raise ValueError('Missing or duplicate MANIFEST.json')
            _paths(name for name in names if name!=_MANIFEST)
            offsets=_layout(raw,infos,central)
            manifest=archive.getinfo(_MANIFEST)
            _, data=_member(raw,manifest,offsets[_MANIFEST],True)
            doc=_decode(data)
            if set(names) != set(doc['files'])|{_MANIFEST}:
                raise ValueError('Missing or unlisted ZIP files')
            for entry in infos:
                if entry.filename == _MANIFEST:continue
                expected = doc['files'][entry.filename]
                if entry.file_size != expected['bytes'] or _member(raw,entry,offsets[entry.filename])[0] != expected['sha256']:
                    raise ValueError(f'Handoff payload mismatch: {entry.filename}')
    except (zipfile.BadZipFile, UnicodeError, zlib.error, struct.error) as exc:
        raise ValueError('Invalid handoff ZIP') from exc
    return dict(manifest=doc, archive_sha256=digest, file_count=len(doc['files']),
                compared_to_expected_sha256=expected_sha256 is not None)


def verify_directory(root):
    """Check the exact expanded tree: no extra files, empty dirs, links, or caches.

    On POSIX, pin each directory FD and open descendants relative to it, with
    O_NOFOLLOW. Platforms without openat use regular-file/identity checks and
    reject reparse points; verify a quiescent tree, not a concurrent installation.
    """
    root = os.path.abspath(os.fspath(root))
    use_fds = (hasattr(os,'O_DIRECTORY') and hasattr(os,'O_NOFOLLOW')
               and os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
               and os.scandir in os.supports_fd)

    def directory(path, parent_fd):
        info = _lstat(path,parent_fd)
        if _link(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError(f'Expected an ordinary handoff directory: {path}')
        if not use_fds:
            return info,None
        handle = os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=parent_fd)
        if not os.path.samestat(info,os.fstat(handle)):
            os.close(handle)
            raise ValueError('Directory changed before verification')
        return info,handle

    def here(base, fd, name):
        return name if fd is not None else os.path.join(base,name)

    root_info,root_fd = directory(root,None)
    try:
        _, manifest_digest, data = _read_regular(here(root,root_fd,_MANIFEST),
                                                 _MAX_MANIFEST,fd=root_fd,collect=True)
        doc = _decode(data)
        expected = {_MANIFEST: {'bytes':len(data), 'sha256':manifest_digest}, **doc['files']}
        children = {}
        for path in expected:
            prefix = ''
            for part in path.split('/'):
                children.setdefault(prefix,set()).add(part)
                prefix = f'{prefix}/{part}' if prefix else part

        def walk(base, fd, prefix):
            seen=set()
            with os.scandir(fd if fd is not None else base) as listing:
                for entry in listing:
                    name = entry.name
                    if name not in children[prefix] or name in seen:
                        raise ValueError(f'Unlisted or duplicate extracted entry: {name!r}')
                    seen.add(name)
                    rel = f'{prefix}/{name}' if prefix else name
                    path = here(base,fd,name)
                    if rel in expected:
                        size,digest,_ = _read_regular(path,expected[rel]['bytes'],fd=fd)
                        if size!=expected[rel]['bytes'] or digest!=expected[rel]['sha256']:
                            raise ValueError(f'Extracted payload mismatch: {rel}')
                    else:
                        info,sub_fd = directory(path,fd)
                        try:
                            walk(os.path.join(base,name),sub_fd,rel)
                            if not os.path.samestat(info,_lstat(path,fd)):
                                raise ValueError('Directory replaced during verification')
                        finally:
                            if sub_fd is not None:
                                os.close(sub_fd)
            if seen!=children[prefix]:
                raise ValueError(f'Missing extracted file or directory in {prefix or "."}')
        walk(root,root_fd,'')
        if not os.path.samestat(root_info,_lstat(root)):
            raise ValueError('Root directory replaced during verification')
    finally:
        if root_fd is not None:
            os.close(root_fd)
    return dict(manifest=doc, file_count=len(doc['files']), compared_to_expected_sha256=False)
