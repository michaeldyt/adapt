"""Verify or materialize the Windows Editor study from local inputs; never fetch or launch Unity."""
import argparse
import hashlib
import io
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / 'historical/stage1'
VENDOR = ROOT / 'third_party/ml-agents'
DATA = Path(__file__).resolve().parent / 'two-factor'
POOL = 'Project/Assets/ML-Agents/Examples/Walker/Resources/WalkerTerrainBandV1.json'
VENDOR_ASSETS = ROOT / 'artifacts/stage1'
UPSTREAM = 'https://raw.githubusercontent.com/Unity-Technologies/ml-agents/release_23'
EXTERNAL = {
    'Project/Assets/ML-Agents/Examples/Walker/WalkerRagdoll.fbx':
        'dded5c12287171cc2bb6c86a84805e23904f9652420e59af653ad394e5abe3f8',
    'com.unity.ml-agents/Plugins/ProtoBuffer/Grpc.Core.dll':
        'b916bb851b2539e9845b30c81f1d5ccb7452c3bac095f220908903a301eaf116',
}
MANIFEST_SHA = '30736104c635e73d55a57039f7a0d45878ed015b77ed601a3d32f724c6c3b435'
BASELINE_INVENTORY_SHA = '544984cd8a3a52807376cb4ef38d9545e6952d65888608e6f2bb0cab6f154cfd'
DRIVERS = {
    'stage2_handoff/formal_300k.py': '680d1e2d128a45b53b6a848821337e3980a540c889091dea9ade00153c891cf1',
    'stage2_handoff/weak_region.py': '4eab0552a350fd028c292ae51ff139c20be671a10389f6453473022bbdca7bc7',
}
CHECKPOINT = 'results/flat-foundation-v1/Walker/checkpoint.pt'
CK_SHA = '36aa504303d9000607d0ed3d6d3fd93af10a10731d2165da25bec85698028128'
ZIP_SHA = '582f480ac132be1f54842e307319a05e230c3bc3e7f09a1a9a2b87fb921c56e4'


def hashed(data, expected, label):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch: {label}')
    return data


def checkpoint(foundation):
    if foundation is not None or (ROOT / CHECKPOINT).exists():
        path = foundation if foundation is not None else ROOT / CHECKPOINT
        data = path.read_bytes()
        # A raw Torch checkpoint is also a ZIP. Never identify it by extension alone.
        if hashlib.sha256(data).hexdigest() == CK_SHA:
            return data
        hashed(data, ZIP_SHA, path)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return hashed(archive.read(CHECKPOINT), CK_SHA, CHECKPOINT)
    path = ROOT / 'artifacts/walker-runtime.tar.gz'
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            if member.name == CHECKPOINT:
                if not member.isfile() or member.size != 4812873:
                    raise ValueError(f'Invalid checkpoint member in {path}')
                with archive.extractfile(member) as stream:
                    return hashed(stream.read(), CK_SHA, CHECKPOINT)
    raise ValueError(f'{CHECKPOINT} not found in {path}')


def git_blob_id(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def sources(prepared=None, vendor_assets=VENDOR_ASSETS):
    """Read only inventoried files. A prepared worktree can be checked in place."""
    inventory = hashed((HISTORY / 'baseline.blobs').read_bytes(), BASELINE_INVENTORY_SHA, 'baseline.blobs')
    for line in inventory.decode('ascii').splitlines():
        expected, name = line.split('  ', 1)
        shared = name.startswith(('ml-agents/', 'ml-agents-envs/'))
        source = prepared if prepared is not None else (VENDOR if shared else HISTORY / 'source')
        path = vendor_assets / Path(name).name if prepared is None and name in EXTERNAL else source / name
        data = path.read_bytes()
        if name in EXTERNAL:
            hashed(data, EXTERNAL[name], path)
        if git_blob_id(data) != expected:
            # Windows Git clients can check out ordinary shared Python files as CRLF.
            if shared and prepared is None:
                data = data.replace(b'\r\n', b'\n')
            if git_blob_id(data) != expected:
                raise ValueError(f'Baseline Git blob mismatch: {name}')
        yield name, data

    source = prepared if prepared is not None else HISTORY / 'source'
    manifest = json.loads(hashed((HISTORY / 'source_sha256.json').read_bytes(), MANIFEST_SHA, 'source_sha256.json'))
    for name, digest in {**manifest, **DRIVERS}.items():
        path = DATA / Path(POOL).name if name == POOL and prepared is None else source / name
        yield name, hashed(path.read_bytes(), digest, name)
    # setup.py opens these package descriptions; they are not experiment inputs.
    for package in ('ml-agents', 'ml-agents-envs'):
        name = f'{package}/README.md'
        yield name, ((prepared if prepared is not None else VENDOR) / name).read_bytes()


def prepare(dest, foundation, vendor_assets):
    for name in EXTERNAL:
        path = vendor_assets / Path(name).name
        if not path.is_file():
            raise FileNotFoundError(f'Missing vendor asset: save {UPSTREAM}/{name} as {path}')
    ck = checkpoint(foundation)
    if dest is not None:
        dest = dest.resolve()
        if dest == ROOT or ROOT in dest.parents:
            raise ValueError('Choose a new worktree outside the ADAPT-Walker checkout')
        dest.mkdir(parents=True, exist_ok=False)
    for name, data in sources(vendor_assets=vendor_assets):
        if dest is not None:
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    print('Baseline blobs, external vendor assets, both drivers, and 35 public overlays match.')
    print(f'Foundation checkpoint SHA-256: {CK_SHA}')
    if dest is None:
        return

    # Give run.py a local revision for its source snapshots, independent of any other repository.
    def git(*args):
        subprocess.run(['git', '-C', str(dest), *args], check=True)

    git('init', '-q', '--template=')
    git('config', 'core.autocrlf', 'false')
    git('add', '--force', '--', '.')
    git('-c', 'user.name=ADAPT-Walker', '-c', 'user.email=stage1@localhost',
        '-c', 'core.hooksPath=.git/no-hooks', 'commit', '-q', '--no-gpg-sign', '-m',
        'Materialize the ADAPT-Walker two-factor experiment')
    path = dest / CHECKPOINT
    path.parent.mkdir(parents=True)
    path.write_bytes(ck)
    (dest / 'experiments/residual/runs').mkdir()
    print(f'Prepared {dest}. No Editor or training process was started.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', nargs='?', type=Path, help='new directory outside this checkout')
    parser.add_argument('foundation', nargs='?', type=Path, help='optional exact checkpoint.pt or flat-foundation-v1.zip')
    parser.add_argument('--check', action='store_true', help='check sources, vendor assets and default checkpoint without writing')
    parser.add_argument('--vendor-assets', type=Path, default=VENDOR_ASSETS,
                        help='directory containing stock Grpc.Core.dll and WalkerRagdoll.fbx (default: artifacts/stage1)')
    args = parser.parse_args()
    if args.check == (args.destination is not None):
        parser.error('choose a new destination or --check, not both')
    try:
        prepare(args.destination, args.foundation, args.vendor_assets)
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
