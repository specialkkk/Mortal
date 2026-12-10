"""Train Mortal's GRP (global reward predictor, Suphx-style) on any mjai logs,
e.g. the teacher-ensemble games from ``gen-teacher``, so a placement-aware
reward is available without human game records.

The per-kyoku reward used for RL is then the change of the expected final
placement points under ``reward.pts``. With Tenhou Houou-like points such as
``[6, 3, 0, -9]`` (proportional to +90/+45/0/-135) the agent is pushed hard to
avoid 4th place, which is what stable dan rewards.
"""
import glob
import logging
import random

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

log = logging.getLogger('hikari')


def _samples(files):
    from libriichi.dataset import Grp
    for game in Grp.load_gz_log_files(files):
        feature = game.take_feature()
        rank_by_player = game.take_rank_by_player()
        for i in range(feature.shape[0]):
            yield torch.as_tensor(feature[:i + 1], dtype=torch.float64), list(rank_by_player)


def _batches(files, batch_size, file_batch_size=50):
    files = list(files)
    while True:
        random.shuffle(files)
        for s in range(0, len(files), file_batch_size):
            buf = list(_samples(files[s:s + file_batch_size]))
            random.shuffle(buf)
            if 0 < len(buf) < batch_size:
                yield buf
            for b in range(0, len(buf) - batch_size + 1, batch_size):
                yield buf[b:b + batch_size]


def _forward(grp, batch, device):
    seqs = [x for x, _ in batch]
    lengths = torch.tensor([len(x) for x in seqs])
    packed = pack_padded_sequence(pad_sequence(seqs, batch_first=True).to(device), lengths,
                                  batch_first=True, enforce_sorted=False)
    logits = grp.forward_packed(packed)
    ranks = torch.tensor([r for _, r in batch], dtype=torch.int64, device=device)
    return logits, grp.get_label(ranks)


def train_grp(globs, out_file, *, steps=20000, batch_size=512, lr=1e-4, hidden_size=64, num_layers=2,
              device='cpu', val_fraction=0.05, log_every=500):
    from model import GRP
    files = sorted(f for g in globs for f in glob.glob(g, recursive=True))
    assert files, f'no logs matched {globs}'
    random.Random(0).shuffle(files)
    n_val = max(1, int(len(files) * val_fraction)) if len(files) > 1 else 0
    val_files, train_files = files[:n_val], files[n_val:] or files
    device = torch.device(device)
    grp = GRP(hidden_size=hidden_size, num_layers=num_layers).to(device)
    opt = torch.optim.AdamW(grp.parameters(), lr=lr)
    it = _batches(train_files, batch_size)
    for step in range(1, steps + 1):
        logits, labels = _forward(grp, next(it), device)
        loss = F.cross_entropy(logits, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == steps:
            msg = f'grp step {step}: loss={loss.item():.4f}'
            if val_files:
                with torch.no_grad():
                    vb = list(_samples(val_files))[:4096]
                    if vb:
                        vl, vlab = _forward(grp, vb, device)
                        msg += f' val_loss={F.cross_entropy(vl, vlab).item():.4f} val_acc={(vl.argmax(-1) == vlab).double().mean().item():.4f}'
            log.info(msg)
    torch.save({'model': grp.state_dict(), 'network': {'hidden_size': hidden_size, 'num_layers': num_layers}}, out_file)
    log.info(f'GRP saved to {out_file}')
    return grp
