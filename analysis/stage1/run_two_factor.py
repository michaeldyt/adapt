"""Run the unmodified formal_300k driver on Windows, supplying site-specific paths."""
import argparse
import os
import runpy
import subprocess
import sys
from pathlib import Path

from prepare_two_factor import CHECKPOINT, CK_SHA, DATA, POOL, hashed, sources
from replay import load


def default_editor():
    return (Path(os.environ.get('ProgramFiles', 'C:/Program Files')) /
            'Unity/Hub/Editor/6000.0.77f1/Editor/Unity.exe')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worktree', type=Path, help='output of prepare_two_factor.py')
    parser.add_argument('editor', nargs='?', type=Path, default=default_editor(), help='licensed Unity 6000.0.77f1 Unity.exe (default: standard Unity Hub location)')
    parser.add_argument('--execute', action='store_true', help='start the historical full batch, not just its design preflight')
    args = parser.parse_args()
    if sys.platform != 'win32':
        parser.error('the formal driver and PLR bridge require Windows')
    root, editor = args.worktree.resolve(), args.editor.resolve()
    foundation = root / CHECKPOINT
    if not editor.is_file():
        parser.error(f'Unity Editor executable not found: {editor}')
    try:
        for _ in sources(prepared=root):
            pass
        hashed(foundation.read_bytes(), CK_SHA, foundation)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Historical input preflight failed: {error}\n')
    # The sealed original check_local.py selects the worktree's PPO, not a global install.
    subprocess.run([sys.executable, str(root / 'experiments/residual/check_local.py'),
                    '--dynamics-context', '--foundation', str(foundation)], cwd=root, check=True)
    sys.path.insert(0, str(root / 'experiments/residual'))
    import heldout_batch

    historical_launch = heldout_batch.launch

    def launch(key, argv, state):
        return historical_launch(key, [*argv, '--foundation', str(foundation), '--editor', str(editor)], state)

    # The historical batch runner does not expose its per-process machine-path flags.
    # Retain everything else, including its lock, launches, export and audits.
    heldout_batch.launch = launch
    driver = root / 'stage2_handoff/formal_300k.py'
    design = runpy.run_path(str(driver))['design']()
    locked = load('plan.json')
    hashed((root / POOL).read_bytes(), locked['training_pool_sha256'], POOL)
    if design != {k: v for k, v in locked.items() if k != 'training_pool_sha256'}:
        parser.error(f'Historical driver design differs from {DATA / "plan.json"}')
    sys.argv = [str(driver), str(root)] + (['--execute'] if args.execute else [])
    runpy.run_path(str(driver), run_name='__main__')
