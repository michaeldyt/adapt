"""Methods, target controls and integrity checks shared by the study drivers."""
from adapt_study import DESIGN
from body_study import load
from experiment import ROOT, require, sha256

METHOD = 'world-latent-posvel64-raw'
MANIFEST = ROOT / 'repro/stage3-posvel64/manifest.json'
COST = ROOT / 'results/stage3-target-cost-v1'
ARMS = ('none', 'terrain-only', 'raw', 'interaction', 'learned', 'film', METHOD)
CONTROLS = ('seeds', 'rollout', 'agents', 'episodes_per_agent', 'time_scale', 'train_seed_offset',
            'eval_seed_offset', 'train_env', 'eval_env', 'train_runtime', 'eval_runtime')


def locked(study):
    spec, plan = load(study / DESIGN.name), load(study / 'plan.json')
    require(sha256(study / DESIGN.name) == plan['protocol_sha256'], f'Protocol changed: {study}')
    return spec, plan
