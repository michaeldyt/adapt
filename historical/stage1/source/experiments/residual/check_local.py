"""Check the NEW worktree, never the old editable Python installation."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import runpy
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path[:0] = [str(here), str(root/'ml-agents'), str(root/'ml-agents-envs')]
import mlagents.trainers.ppo.trainer as trainer
print("Using PPO source:", trainer.__file__)
assert Path(trainer.__file__).resolve().is_relative_to(root)
from mlagents.torch_utils import torch
from mlagents.torch_utils.torch import set_torch_config
from mlagents.trainers.settings import TorchSettings
set_torch_config(TorchSettings(device='cpu'))
torch.set_default_device('cpu')
runpy.run_path(str(here/'check.py'), run_name='__main__')


