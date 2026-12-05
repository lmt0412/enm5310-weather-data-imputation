"""Shared training/evaluation protocol; official PyPOTS SAITS backbone."""

import argparse
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from .config import CONDITIONS, MODEL, SAITS, SEEDS, TRAINING, WINDOW, snapshot
from .experiment import load, masks, score
from .masking import hidden_mask
from .paths import CHECKPOINTS, PREDICTIONS, PROCESSED, RESULTS, ROOT, guard_published

KINDS = ['multivariate', 'temperature_only', 'saits']


def calendar(dates):
    t = pd.DatetimeIndex(dates.reshape(-1))
    h = t.hour.to_numpy() * (2 * np.pi / 24)
    y = (t.dayofyear.to_numpy() - 1 + t.hour.to_numpy() / 24) * (2 * np.pi / 365.25)
    return (
        np.stack([np.sin(h), np.cos(h), np.sin(y), np.cos(y)], -1)
        .reshape(*dates.shape, 4)
        .astype('float32')
    )


class Imputer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'saits':
            from pypots.nn.modules.saits import BackboneSAITS

            self.net = BackboneSAITS(
                WINDOW, 8, SAITS['n_layers'], SAITS['d_model'], SAITS['n_heads'], SAITS['d_k'],
                SAITS['d_v'], SAITS['d_ffn'], SAITS['dropout'], SAITS['attn_dropout'],
            )
        else:
            channels = 1 if kind == 'temperature_only' else 4
            d = MODEL['d_model']
            self.proj = nn.Linear(channels * 2 + 4, d)
            self.position = nn.Parameter(torch.randn(1, WINDOW, d) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d, MODEL['nhead'], MODEL['dim_feedforward'], MODEL['dropout'], batch_first=True
            )
            self.net = nn.TransformerEncoder(layer, MODEL['num_layers'], enable_nested_tensor=False)
            self.head = nn.Linear(d, 1)

    def forward(self, x, h, c):
        available = torch.ones_like(x)
        available[:, :, 0] = (~h).float()
        z = x * available
        if self.kind == 'saits':
            observed = torch.cat([available, torch.ones_like(c)], -1)
            truth = torch.cat([x, c], -1)
            out = self.net(
                torch.cat([z, c], -1), observed, (1 - torch.eye(WINDOW, device=x.device)).unsqueeze(0)
            )
            # SAITS original observed reconstruction + masked imputation MAE.
            ort = sum(((v - truth).abs() * observed).sum() / observed.sum() for v in out[:3]) / 3
            mit = (out[2][:, :, 0] - x[:, :, 0]).abs()[h].mean()
            return out[2][:, :, 0], ort + mit
        if self.kind == 'temperature_only':
            z, available = z[:, :, :1], available[:, :, :1]
        p = self.head(
            self.net(self.proj(torch.cat([z, available, c], -1)) + self.position)
        ).squeeze(-1)
        return p, ((p - x[:, :, 0])[h] ** 2).mean()


def tensors(split, device):
    x, d = load(split)
    with np.load(PROCESSED / 'scaler.npz') as f:
        s = {'mean': f['mean'], 'std': f['std']}
    z = (x - s['mean']) / s['std']
    return (
        torch.tensor(z, dtype=torch.float32, device=device),
        torch.tensor(calendar(d), device=device),
        x,
        d,
        s,
    )


@torch.no_grad()
def predict(model, z, c, h):
    model.eval()
    b = TRAINING['eval_batch_size']
    return (
        torch.cat([model(z[i : i + b], h[i : i + b], c[i : i + b])[0] for i in range(0, len(z), b)])
        .cpu()
        .numpy()
    )


def train(kind, seed, epochs=None, device='cpu', smoke=False):
    if not smoke:
        guard_published('retrain over the published checkpoints')
    epochs = TRAINING['max_epochs'] if epochs is None else epochs
    batch, patience = TRAINING['batch_size'], TRAINING['patience']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    z, c, _, _, _ = tensors('train', device)
    vz, vc, vx, _, s = tensors('validation', device)
    bank = masks('validation', len(vz))
    if smoke:
        z, c = z[:batch], c[:batch]
    model = Imputer(kind).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=TRAINING['lr'], weight_decay=TRAINING['weight_decay']
    )
    best, stale, history = float('inf'), 0, []
    out = ROOT / 'runs/smoke' if smoke else CHECKPOINTS
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(seed * 100000 + epoch)
        indices = rng.permutation(len(z))
        total, count = 0.0, 0
        for i in range(0, len(z), batch):
            ix = indices[i : i + batch]
            hs = []
            for _ in ix:
                _, fraction, block = CONDITIONS[int(rng.integers(len(CONDITIONS)))]
                hs.append(hidden_mask(WINDOW, fraction, int(rng.integers(2**31)), block))
            h = torch.tensor(np.array(hs), device=device)
            optimizer.zero_grad()
            _, loss = model(z[ix], h, c[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), TRAINING['gradient_clip'])
            optimizer.step()
            total += loss.item() * len(ix)
            count += len(ix)
        val = []
        for name, _, _ in CONDITIONS:
            p = (
                predict(model, vz, vc, torch.tensor(bank[name], device=device)) * s['std'][0]
                + s['mean'][0]
            )
            val.append(score(vx[:, :, 0], p, bank[name])['rmse_celsius'])
        v = float(np.mean(val))
        history.append(
            {'epoch': epoch + 1, 'train_objective': total / count, 'validation_mean_rmse': v}
        )
        print(kind, seed, history[-1], flush=True)
        if v < best:
            best, stale = v, 0
            torch.save(
                {'model': model.state_dict(), 'kind': kind, 'seed': seed, 'epoch': epoch + 1},
                out / f'{kind}_{seed}.pt',
            )
        else:
            stale += 1
        if stale >= patience:
            break
    metadata = {
        'kind': kind,
        'seed': seed,
        'max_epochs': epochs,
        'patience': patience,
        'lr': TRAINING['lr'],
        'batch_size': batch,
        'device': device,
        'parameters': sum(p.numel() for p in model.parameters()),
        'seconds': time.perf_counter() - started,
        'history': history,
        'best_validation_rmse': best,
        'smoke_only': smoke,
        'data': 'real Jena training/validation',
        'config_used': snapshot(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f'{"smoke_" if smoke else ""}training_{kind}_{seed}.json').write_text(
        json.dumps(metadata, indent=2)
    )


def evaluate(split, device='cpu'):
    guard_published(f'overwrite {split} neural results')
    torch.set_num_threads(4)
    z, c, x, _, s = tensors(split, device)
    bank = masks(split, len(z))
    rows = []
    predictions = {}
    for kind in KINDS:
        for seed in SEEDS:
            ck = torch.load(CHECKPOINTS / f'{kind}_{seed}.pt', map_location=device, weights_only=True)
            model = Imputer(kind).to(device)
            model.load_state_dict(ck['model'])
            for name, _, _ in CONDITIONS:
                started = time.perf_counter()
                p = (
                    predict(model, z, c, torch.tensor(bank[name], device=device)) * s['std'][0]
                    + s['mean'][0]
                )
                predictions[f'{kind}_{seed}_{name}'] = p
                rows.append(
                    {
                        'split': split,
                        'method': kind,
                        'seed': seed,
                        'condition': name,
                        'seconds': time.perf_counter() - started,
                        **score(x[:, :, 0], p, bank[name]),
                    }
                )
    RESULTS.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / f'{split}_neural.csv', index=False)
    np.savez_compressed(PREDICTIONS / f'{split}_predictions.npz', **predictions)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['train', 'evaluate'])
    p.add_argument('--kind', choices=KINDS, default='multivariate')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=None, help='default: training.max_epochs in config')
    p.add_argument('--device', default='cpu')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    a = p.parse_args()
    if a.command == 'train':
        train(a.kind, a.seed, a.epochs, a.device, a.smoke)
    else:
        evaluate(a.split, a.device)
