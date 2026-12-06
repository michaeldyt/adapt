#!/usr/bin/env python3
"""Make a read-only-input view of exact recollected shards under the historical fitter's metadata."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

from provision import ROOT, consume, roster


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('kind', choices=['position', 'velocity'])
    ap.add_argument('--fresh', type=Path, required=True, help='Unmodified new collector output')
    ap.add_argument('--out', type=Path, required=True, help='New directory; keep the fresh collector output')
    a = ap.parse_args()
    tag = 'body-world-joints-v2' if a.kind == 'position' else 'body-velocity-labels-v1'
    ref = ROOT / 'results' / tag
    fresh = a.fresh.resolve(strict=True)
    out = a.out.resolve()
    if fresh == ref or out == fresh or fresh in out.parents or ref in out.parents:
        ap.error('Use a new sibling view and independent collection output')
    inventory = roster()
    for filename in ('dataset.json', 'protocol.json', 'runtime.json'):
        p = ref / filename
        _, n, h = inventory[p.relative_to(ROOT).as_posix()]
        with p.open('rb') as f:
            consume(f, n, h, p)
    reference = json.loads((ref / 'dataset.json').read_text())
    new = json.loads((fresh / 'dataset.json').read_text())
    if (reference['points'] != new['points'] or len(new['shards']) != 128 or
            json.loads((fresh / 'runtime.json').read_text())['env_runtime_sha256'] !=
            json.loads((ref / 'runtime.json').read_text())['env_runtime_sha256']):
        raise ValueError('Wrong collection runtime, marker order, or shard count')
    by_name = {r['data_file']: r for r in new['shards']}
    shards = []
    for r in reference['shards']:
        name = r['data_file']
        _, n, h = inventory[(ref / name).relative_to(ROOT).as_posix()]
        if r['sha256'] != h or r != by_name[name]:
            raise ValueError(f'Unmatched collected shard receipt: {name}')
        with (fresh / name).open('rb') as f:
            consume(f, n, h, fresh / name)
        shards.append(name)
    out.mkdir(parents=True, exist_ok=False)
    for name in shards:
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(fresh / name)
    for name in ('dataset.json', 'protocol.json', 'runtime.json'):
        copyfile(ref / name, out / name)
    (out / 'view.json').write_text(json.dumps({'shards_from': str(fresh), 'original_metadata_from': str(ref),
                                               'matched_shards': len(shards)}, indent=2) + '\n')
    print(f'{len(shards)} new shards match archived receipts and bytes; metadata view: {out}')


if __name__ == '__main__':
    main()
