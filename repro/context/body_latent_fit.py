#!/usr/bin/env python3
"""Fit matched body latents on the archived Stage 2 training-pool transitions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from body_latent import BodyLatentEncoder
from experiment import fresh_directory, require, save_json, sha256, torch_setup

# Bind both fits to exactly the historical reference rows, layout, split and budget.
REFERENCE_DATASET = '7e560a2582bd5d52d1593a1df18f53e425adfb8cfbe5b4035a49de0ed998002a'
REFERENCE_PROTOCOL = '75f424702369ee4ed2f7d79f568014183349e81a882dc5c7aadea238c608191e'
REFERENCE_VELOCITY_DATASET = '46cd1c0eaf593165f5baf918199e660c639bbc03696e5010a80c5bbe8e0d1352'


class LatentDynamics(nn.Module):
    """Both fits initialize every parameter, in the same order, before reading any labels."""

    def __init__(self, latent_width=16):
        super().__init__()
        self.encoder = BodyLatentEncoder(latent_width)
        self.torso = nn.Sequential(nn.Linear(latent_width + 39, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU())
        self.position = nn.Linear(128, 48)
        self.velocity = nn.Linear(128, 48)

    def forward(self, normalized_inputs, velocity):
        # Latent centering/scaling is a PPO readout calibration, NOT a decoder input.
        z = self.encoder.network(normalized_inputs[:, :250])
        h = self.torso(torch.cat((z, normalized_inputs[:, 250:]), dim=1))
        displacement = self.position(h)
        if velocity:
            return torch.cat((displacement, self.velocity(h)), dim=1)
        return displacement


def parameter_digest(module):
    h = hashlib.sha256()
    for name, value in module.named_parameters():
        h.update(name.encode() + b'\0')
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def reference_manifest(root):
    manifest, protocol = root / 'dataset.json', root / 'protocol.json'
    require(sha256(manifest) == REFERENCE_DATASET and sha256(protocol) == REFERENCE_PROTOCOL,
            'Expected unchanged body-world-joints-v2 training-pool dataset and protocol')
    data = json.loads(manifest.read_text())
    groups = {s: sorted((r for r in data['shards'] if r['split'] == s), key=lambda r: r['level_id'])
              for s in ('train', 'validation')}
    return data, groups, json.loads(protocol.read_text())


def velocity_manifest(root, reference):
    manifest = root / 'dataset.json'
    data = json.loads(manifest.read_text())
    require(data['reference_dataset_sha256'] == REFERENCE_DATASET and data['points'] == reference['points'],
            'Velocity dataset does not bind the reference rows and marker order')
    by_path = {v['data_file']: v for v in data['shards']}
    require(len(by_path) == len(data['shards']) == len(reference['shards']), 'Wrong velocity shard roster')
    for r in reference['shards']:
        v = by_path[r['data_file']]
        require(v['reference_sha256'] == r['sha256'] and
                all(v[k] == r[k] for k in ('split', 'level_id', 'transitions')), 'Velocity pairing mismatch')
    return by_path


def array(data, key, shape):
    value = data[key]
    require(value.shape == shape and value.dtype == np.float32 and np.isfinite(value).all(),
            f'Wrong shape/dtype or nonfinite values: {key}')
    return value


def load_split(root, records, velocity_root=None, paired=None, persistence=False):
    n = sum(r['transitions'] for r in records)
    x = torch.empty(n, 289)
    y = torch.empty(n, 96 if paired is not None else 48)
    previous = torch.empty(n, 48) if paired is not None and persistence else None
    start = 0
    for r in records:
        path = root / r['data_file']
        count = r['transitions']
        rows = slice(start, start + count)
        xyz = (count, 16, 3)
        require(sha256(path) == r['sha256'], f'Changed reference shard: {path}')
        with np.load(path, allow_pickle=False) as a:
            x[rows, :250] = torch.from_numpy(array(a, 'state', (count, 250)))
            x[rows, 250:] = torch.from_numpy(array(a, 'action', (count, 39)))
            delta = array(a, 'next_position_m', xyz) - array(a, 'position_m', xyz)
            y[rows, :48] = torch.from_numpy(delta.reshape(count, 48))
        if paired is not None:
            v = paired[r['data_file']]
            path = velocity_root / v['data_file']
            require(sha256(path) == v['sha256'], f'Changed velocity shard: {path}')
            with np.load(path, allow_pickle=False) as a:
                y[rows, 48:] = torch.from_numpy(array(a, 'next_velocity_mps', xyz).reshape(count, 48))
                if previous is not None:
                    previous[rows] = torch.from_numpy(array(a, 'current_velocity_mps', xyz).reshape(count, 48))
        start += count
    return x, y, previous


def moments(value, inputs=False):
    # Historical reference convention: population moments of training rows, accumulated in fp64.
    std, mean = torch.std_mean(value.double(), dim=0, unbiased=False)
    scale = torch.where(std < 1e-3, 1., std) if inputs else std.clamp_min(1e-4)
    require(torch.isfinite(mean).all() and torch.isfinite(scale).all(), 'Nonfinite normalization')
    return mean.float(), scale.float()


@torch.no_grad()
def export_encoder(directory, name, encoder, normalized_train):
    # Same population, rule and units for initial/random, position and velocity latents.
    z = torch.cat([encoder.network(batch[:, :250]) for batch in normalized_train.split(4096)])
    mean, scale = moments(z)
    encoder.latent_mean.copy_(mean)
    encoder.latent_scale.copy_(scale)
    weights = {k: v.detach().cpu() for k, v in encoder.state_dict().items()}
    require(all(torch.isfinite(v).all() for v in weights.values()), 'Nonfinite encoder checkpoint')
    path = directory / f'{name}.pt'
    temporary = path.with_suffix('.pt.tmp')
    with temporary.open('xb') as f:
        torch.save(weights, f)
    temporary.replace(path)  # A consumer may start as soon as the final path exists.
    digest = sha256(path)
    print(f'encoder ready: {path} sha256={digest}', flush=True)
    return digest


@torch.no_grad()
def evaluate(model, x, y, previous, xm, xs, ym, ys, records, device):
    velocity = previous is not None
    normalized = ((x - xm) / xs).to(device)
    pred = torch.cat([model(b, velocity).cpu() for b in normalized.split(4096)]) * ys + ym
    # Average over held-out transitions and all 16 xyz coordinates, not distances between point pairs.
    errors = {'displacement_rmse_mm': {'model': pred[:, :48] - y[:, :48],
              'persistence': -y[:, :48], 'train_mean': ym[:48] - y[:, :48]}}
    if velocity:
        errors['velocity_rmse_mps'] = {'model': pred[:, 48:] - y[:, 48:],
                                       'persistence': previous - y[:, 48:], 'train_mean': ym[48:] - y[:, 48:]}
    squared = {metric: {k: e.double().square_() for k, e in values.items()} for metric, values in errors.items()}

    def metrics(rows):
        return {metric: {k: float(e[rows].mean().sqrt()) * (1000 if metric == 'displacement_rmse_mm' else 1)
                         for k, e in values.items()} for metric, values in squared.items()}

    result = metrics(slice(None))
    require(all(np.isfinite(v) for m in result.values() for v in m.values()), 'Nonfinite validation metric')
    levels, start = [], 0
    for r in records:
        end = start + r['transitions']
        levels.append(dict(level_id=r['level_id'], slope_degrees=r['slope_degrees'], friction_scale=r['friction_scale'],
                           transitions=end - start, **metrics(slice(start, end))))
        start = end
    return dict(**result, by_level=levels)


def run(args):
    start = time.monotonic()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    ref, groups, budget = reference_manifest(args.reference)
    velocity = args.mode == 'velocity'
    grouped = getattr(args, 'grouped', False)
    latent_width = getattr(args, 'latent_width', 16)
    require(latent_width in (16, 32, 64), 'Expected latent width 16, 32 or 64')
    if grouped:
        require(velocity, '--grouped requires --mode velocity')
        require(latent_width == 16, '--grouped requires --latent-width 16')
    if velocity:
        require(sha256(args.velocity_data / 'dataset.json') == REFERENCE_VELOCITY_DATASET,
                'Expected the archived posvel velocity labels')
    # Deliberately do not touch even the velocity manifest in the position-only arm.
    paired = velocity_manifest(args.velocity_data, ref) if velocity else None
    torch_setup('cpu', budget['model_seed'])
    device = torch.device(args.device)
    require(device.type == 'cpu' or (device.type == 'cuda' and torch.cuda.is_available()), 'Unavailable fit device')
    model = LatentDynamics(latent_width)
    decoder = (model.torso, model.position, model.velocity)
    decoder_count = sum(p.numel() for module in decoder for p in module.parameters())
    encoder_count = sum(p.numel() for p in model.encoder.parameters())
    output = fresh_directory(args.output)
    protocol = dict(version='body-latent-v1', mode=args.mode, reference=str(args.reference.resolve()),
        reference_dataset_sha256=REFERENCE_DATASET, reference_protocol_sha256=REFERENCE_PROTOCOL,
        velocity_dataset_sha256=REFERENCE_VELOCITY_DATASET if velocity else None,
        velocity_data=str(args.velocity_data.resolve()) if velocity else None,
        train_rows=sum(r['transitions'] for r in groups['train']), heldout_rows=sum(r['transitions'] for r in groups['validation']),
        sources={p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name('body_latent.py'))},
        initial_model_parameters_sha256=parameter_digest(model), initial_encoder_parameters_sha256=parameter_digest(model.encoder),
        latent_width=latent_width, encoder_parameters=encoder_count, decoder_parameters=decoder_count,
        total_parameters=encoder_count + decoder_count,
        encoder=f'Standardized 250-D decision observation -> 128 ELU -> {latent_width}. No action. All moments train-only.',
        decoder='Unscaled z and standardized 39-D executed action -> 128 ELU -> 128 ELU -> two linear 48-D heads.',
        loss='Sum of active per-head MSE on coordinatewise standardized targets; position coefficient is always one.',
        calibration='After fit (or before any update for random): center z and divide by per-channel population std, floor 1e-4, on all training observations.',
        selection='Fixed final epoch; no validation/OOD observations used for calibration, optimization or selection.',
        device=str(device), torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        **{k: budget[k] for k in ('epochs', 'batch_size', 'lr', 'model_seed', 'order_seed', 'optimizer')})
    if grouped:
        from body_tokens import GroupedBodyEncoder, token_layout

        # Construct the complete historical model first: the common decoder
        # keeps precisely its baseline weights and downstream CPU RNG state.
        protocol['baseline_controls'] = dict(
            initial_model_parameters_sha256=protocol['initial_model_parameters_sha256'],
            initial_encoder_parameters_sha256=protocol['initial_encoder_parameters_sha256'],
            initial_decoder_parameters_sha256={name: parameter_digest(module)
                for name, module in zip(('torso', 'position', 'velocity'), decoder)},
            encoder_parameters=encoder_count, decoder_parameters=decoder_count,
            total_parameters=encoder_count + decoder_count)
        with torch.random.fork_rng(devices=[]):
            model.encoder = GroupedBodyEncoder()
        encoder_count = sum(p.numel() for p in model.encoder.parameters())
        protocol.update(version='body-token-posvel-v1', encoder='Four independent local 32-ELU -> 4 MLPs, each with shared task and physics. No action. All moments train-only.',
            token_layout=token_layout(), encoder_parameters=encoder_count, decoder_parameters=decoder_count,
            total_parameters=encoder_count + decoder_count, initial_model_parameters_sha256=parameter_digest(model),
            initial_encoder_parameters_sha256=parameter_digest(model.encoder))
        protocol['sources']['body_tokens.py'] = sha256(Path(__file__).with_name('body_tokens.py'))
    save_json(output / 'protocol.json', protocol)
    x, y, _ = load_split(args.reference, groups['train'], args.velocity_data, paired)
    xm, xs = moments(x, inputs=True)
    ym, ys = moments(y)
    model.encoder.input_mean.copy_(xm[:250])
    model.encoder.input_scale.copy_(xs[:250])
    x = x.sub_(xm).div_(xs).to(device)
    y = y.sub_(ym).div_(ys).to(device)
    model.to(device)
    artifacts = {}
    if not velocity:
        artifacts['random.pt'] = export_encoder(output, 'random', model.encoder, x)
    adam = torch.optim.Adam(model.parameters(), lr=budget['lr'])
    order = torch.Generator(device=device).manual_seed(budget['order_seed'])
    losses = []
    for epoch in range(1, budget['epochs'] + 1):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(x), generator=order, device=device).split(budget['batch_size']):
            error = model(x[idx], velocity) - y[idx]
            loss = error.square().mean() * (2 if velocity else 1)
            adam.zero_grad(set_to_none=True)
            loss.backward()
            adam.step()
            total += loss.detach() * len(idx)
        value = float(total / len(x))
        require(np.isfinite(value), f'Nonfinite training loss at epoch {epoch}')
        losses.append(value)
        if epoch % 100 == 0:
            print(f'epoch {epoch}/{budget["epochs"]}: standardized loss {value:.6g}', flush=True)
    model.eval().requires_grad_(False)
    artifacts[args.mode + '.pt'] = export_encoder(output, args.mode, model.encoder, x)
    del x, y
    vx, vy, previous = load_split(args.reference, groups['validation'], args.velocity_data, paired, persistence=True)
    validation = evaluate(model, vx, vy, previous, xm, xs, ym, ys, groups['validation'], device)
    save_json(output / 'report.json', dict(protocol_sha256=sha256(output / 'protocol.json'),
        artifact_sha256=artifacts, encoder_parameters_sha256=parameter_digest(model.encoder),
        **{k: protocol[k] for k in ('latent_width', 'encoder_parameters', 'decoder_parameters', 'total_parameters')},
        train_standardized_loss=losses, validation=validation, seconds=time.monotonic() - start))
    print(json.dumps({k: v for k, v in validation.items() if k != 'by_level'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('position', 'velocity'), required=True)
    parser.add_argument('--latent-width', type=int, choices=(16, 32, 64), default=16)
    parser.add_argument('--grouped', action='store_true', help='Fit four anatomical tokens (velocity mode only)')
    parser.add_argument('--velocity-data', type=Path, default=Path('results/body-velocity-labels-v1'))
    parser.add_argument('--device', default='cuda:0')
    run(parser.parse_args())
