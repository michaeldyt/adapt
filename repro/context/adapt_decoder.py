#!/usr/bin/env python3
"""Recover a position decoder for the frozen source encoder, using only archived source rows."""
import argparse
import json
from pathlib import Path

import torch

from body_latent_fit import (REFERENCE_DATASET, REFERENCE_PROTOCOL, LatentDynamics, evaluate,
                             load_split, moments, parameter_digest, reference_manifest)
from experiment import fresh_directory, require, save_json, sha256, torch_setup


RESULTS = Path(__file__).resolve().parents[2] / 'results'
ARCHIVE = RESULTS / 'body-latent-position-v1'
REFERENCE = RESULTS / 'body-world-joints-v2'
EPOCHS = 50


@torch.no_grad()
def decoder_inputs(encoder, x, action_mean, action_scale, device):
    # The archived decoder consumes raw network latents, NOT the calibrated PPO features.
    cached = torch.empty(len(x), 16 + 39, device=device)
    for raw, out in zip(x.split(4096), cached.split(4096)):
        raw = raw.to(device)
        out[:, :16] = encoder.network((raw[:, :250] - encoder.input_mean) / encoder.input_scale)
        out[:, 16:] = (raw[:, 250:] - action_mean) / action_scale
    return cached


def fit(output, device):
    _, groups, budget = reference_manifest(REFERENCE)
    archived = json.loads((ARCHIVE / 'report.json').read_text())
    require(sha256(ARCHIVE / 'protocol.json') == archived['protocol_sha256'], 'Changed encoder protocol')
    source = json.loads((ARCHIVE / 'protocol.json').read_text())
    require(source['mode'] == 'position' and source['reference_dataset_sha256'] == REFERENCE_DATASET
            and source['reference_protocol_sha256'] == REFERENCE_PROTOCOL, 'Wrong encoder data provenance')
    path = ARCHIVE / 'position.pt'
    encoder_hash = sha256(path)
    require(encoder_hash == archived['artifact_sha256']['position.pt'], 'Changed archived position.pt')
    torch_setup('cpu', budget['model_seed'])
    model = LatentDynamics()
    model.encoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    encoder_digest = parameter_digest(model.encoder)
    require(encoder_digest == archived['encoder_parameters_sha256'], 'Wrong source encoder parameters')
    model.encoder.eval().requires_grad_(False)
    model.to(device)

    output = fresh_directory(output)
    x, y, _ = load_split(REFERENCE, groups['train'])
    train_rows = len(x)
    require(train_rows == source['train_rows'], 'Wrong source training row count')
    am, asc = moments(x[:, 250:], inputs=True)
    ym, ys = moments(y)
    cached = decoder_inputs(model.encoder, x, am.to(device), asc.to(device), device)
    del x
    y = y.sub_(ym).div_(ys).to(device)
    optimizer = torch.optim.Adam([*model.torso.parameters(), *model.position.parameters()], lr=budget['lr'])
    order = torch.Generator(device=device).manual_seed(budget['order_seed'])
    losses = []
    for epoch in range(1, EPOCHS + 1):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(train_rows, generator=order, device=device).split(budget['batch_size']):
            loss = (model.position(model.torso(cached[idx])) - y[idx]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        require(torch.isfinite(total), f'Nonfinite loss at epoch {epoch}')
        losses.append(float(total / train_rows))
    del cached, y

    model.eval().requires_grad_(False)
    require(parameter_digest(model.encoder) == encoder_digest, 'Encoder changed during fit')
    vx, vy, _ = load_split(REFERENCE, groups['validation'])
    require(len(vx) == source['heldout_rows'], 'Wrong source held-out row count')
    xm = torch.cat((model.encoder.input_mean.cpu(), am))
    xs = torch.cat((model.encoder.input_scale.cpu(), asc))
    validation = evaluate(model, vx, vy, None, xm, xs, ym, ys, groups['validation'], device)
    checkpoint = output / 'decoder.pt'
    bundle = dict(torso=model.torso.cpu().state_dict(), position=model.position.cpu().state_dict(),
                  action_mean=am, action_scale=asc, target_mean=ym, target_scale=ys)
    with checkpoint.with_suffix('.pt.tmp').open('xb') as f:
        torch.save(bundle, f)
    checkpoint.with_suffix('.pt.tmp').replace(checkpoint)
    save_json(output / 'report.json', dict(
        encoder_sha256=encoder_hash, encoder_parameters_sha256=encoder_digest,
        source_report_sha256=sha256(ARCHIVE / 'report.json'), source_dataset_sha256=REFERENCE_DATASET,
        source_protocol_sha256=REFERENCE_PROTOCOL, decoder_sha256=sha256(checkpoint),
        train_rows=train_rows, heldout_rows=len(vx), target_domain_rows=0,
        selection='Fixed final epoch. Source validation used only for post-fit scoring.',
        decoder_input='Frozen uncalibrated source network latent and standardized executed action.',
        target='Standardized next_position_m minus position_m (16 points x 3 coordinates).',
        model_seed=budget['model_seed'], order_seed=budget['order_seed'], epochs=EPOCHS,
        batch_size=budget['batch_size'], lr=budget['lr'], optimizer='Adam',
        device=str(device), torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        train_standardized_loss=losses, validation=validation))
    print(json.dumps(validation['displacement_rmse_mm']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    fit(args.output, torch.device(args.device))
