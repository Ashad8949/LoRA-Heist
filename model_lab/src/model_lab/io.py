"""Portable records and cryptographic identities. No model dependencies."""
import hashlib
import json
from pathlib import Path, PurePosixPath


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def fresh_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def relative_file(root, value):
    """Reject traversal and symlink escapes, including foreign drive syntax."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("Expected portable relative path")
    rel = PurePosixPath(value)
    if rel.is_absolute() or any(part in {'', '.', '..'} for part in value.split('/')):
        raise ValueError("Path escapes bundle")
    root = Path(root).resolve()
    target = (root / rel).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError("Missing file or bundle escape")
    return target


def file_records(root):
    root = Path(root).resolve()
    records = []
    for p in sorted(root.rglob('*')):
        if p.is_symlink():
            raise ValueError('Symlinks are not allowed in exchanged bundles')
        if p.is_file() and p != root/'manifest.json':
            records.append({'path':p.relative_to(root).as_posix(), 'size_bytes':p.stat().st_size, 'sha256':sha256(p)})
    return records


def verify_file_records(root, records):
    if not isinstance(records,list) or not records:
        raise ValueError('Expected nonempty file manifest')
    paths = set()
    for item in records:
        if not isinstance(item,dict) or not {'path','size_bytes','sha256'}.issubset(item):
            raise ValueError('Invalid file record')
        if item['path'] in paths:
            raise ValueError('Duplicate manifest file')
        paths.add(item['path'])
        p = relative_file(root,item['path'])
        if type(item['size_bytes']) is not int or item['size_bytes'] < 0 or p.stat().st_size != item['size_bytes'] or sha256(p) != item['sha256']:
            raise ValueError(f"Digest/size mismatch: {item['path']}")
    if paths != {r['path'] for r in file_records(root)}:
        raise ValueError('Unlisted or missing bundle files')
