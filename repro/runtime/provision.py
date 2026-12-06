#!/usr/bin/env python3
"""Check or restore selected, digest-pinned runtime files. Standard library only."""
import argparse
import csv
import hashlib
import os
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def roster():
    files = {}
    with (HERE / 'assets.tsv').open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            name = row['path']
            p = PurePosixPath(name)
            if (p.is_absolute() or p.as_posix() != name or '..' in p.parts or
                    p.parts[0] not in ('results', 'builds') or name in files):
                raise ValueError(f'Unsafe or duplicate inventory path: {name}')
            files[name] = (row['group'], int(row['bytes']), row['sha256'])
    return files


def path_at(root, name):
    path = root / name
    if path.resolve() != path:
        raise ValueError(f'Refusing symlink in asset path: {path}')
    return path


def consume(stream, size, digest, path, output=None):
    h = hashlib.sha256()
    count = 0
    while chunk := stream.read(1024 * 1024):
        count += len(chunk)
        if count > size:
            raise ValueError(f'Oversize asset: {path}')
        h.update(chunk)
        if output is not None:
            output.write(chunk)
    if count != size or h.hexdigest() != digest:
        raise ValueError(f'Size/SHA-256 mismatch: {path}')


def install(root, name, entry, source):
    _, size, digest = entry
    dst = path_at(root, name)
    if dst.exists():
        if not dst.is_file():
            raise ValueError(f'Not a regular file: {dst}')
        with dst.open('rb') as f:
            consume(f, size, digest, dst)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent) as tmp:
        consume(source, size, digest, name, tmp)
        tmp.flush()
        os.chmod(tmp.name, 0o755 if dst.name.endswith('.x86_64') else 0o644)
        os.link(tmp.name, dst)  # Install atomically without replacing an existing entry.


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['list', 'check', 'restore'])
    ap.add_argument('--root', type=Path, default=ROOT, help='Input for check, destination for restore')
    ap.add_argument('--groups', nargs='+', help='Only these inventory groups (default: all)')
    src = ap.add_mutually_exclusive_group()
    src.add_argument('--source', type=Path, help='External directory tree containing the inventory paths')
    src.add_argument('--archive', type=Path, help='External tar[.gz] containing the inventory paths (not bundled)')
    a = ap.parse_args()
    all_files = roster()
    groups = set(a.groups or {e[0] for e in all_files.values()})
    unknown = groups - {e[0] for e in all_files.values()}
    if unknown:
        ap.error('Unknown groups: ' + ', '.join(sorted(unknown)))
    files = {n: e for n, e in all_files.items() if e[0] in groups}
    root = a.root.resolve()
    if (a.source or a.archive) and a.action != 'restore':
        ap.error('Use --root with check; --source/--archive are only for restore')
    if a.action == 'list':
        counts = Counter(e[0] for e in files.values())
        for g in sorted(counts):
            print(g, counts[g], sum(e[1] for e in files.values() if e[0] == g), sep='\t')
    elif a.action == 'check':
        for n, (_, size, h) in files.items():
            p = path_at(root, n)
            if not p.is_file():
                raise ValueError(f'Missing regular file: {p}')
            with p.open('rb') as f:
                consume(f, size, h, p)
            if p.name.endswith('.x86_64') and not os.access(p, os.X_OK):
                raise ValueError(f'Player not executable: {p}')
    elif a.source:
        source = a.source.resolve(strict=True)
        if root == source:
            ap.error('Restore to a different directory; use check for existing files')
        for n, e in files.items():
            p = path_at(source, n)
            if not p.is_file():
                raise ValueError(f'Missing regular file: {p}')
            with p.open('rb') as stream:
                install(root, n, e, stream)
    elif a.archive:
        seen = set()
        with tarfile.open(a.archive, 'r|*') as tar:
            for member in tar:
                n = member.name
                if not member.isfile() or n not in all_files or n in seen:
                    raise ValueError(f'Unexpected/nonregular/duplicate archive member: {n}')
                seen.add(n)
                if n in files:
                    if member.size != files[n][1]:
                        raise ValueError(f'Wrong archive size for {n}')
                    with tar.extractfile(member) as stream:
                        install(root, n, files[n], stream)
        missing = files.keys() - seen
        if missing:
            raise ValueError(f'Missing {len(missing)} archive members, first: {min(missing)}')
    else:
        ap.error('restore needs --source TREE or --archive TAR')
    print(f'{a.action}: {len(files)} files, {sum(e[1] for e in files.values())} bytes')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, tarfile.TarError) as error:
        sys.exit(str(error))
