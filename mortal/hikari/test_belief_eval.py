import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from hikari.belief_eval import CalibrationMeter, auc, ece, format_report


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(5):
        s = rng.integers(0, 8, 500).astype(float)          # heavy ties
        y = (rng.random(500) < 0.3 + 0.05 * s).astype(float)
        assert auc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert np.isnan(auc([0.1, 0.2], [1, 1]))


def test_ece_perfect_and_bad():
    p = np.repeat([0.05, 0.95], 1000)
    y = np.concatenate([np.zeros(950), np.ones(50), np.ones(950), np.zeros(50)])
    assert ece(p, y) == pytest.approx(0.0, abs=1e-9)
    assert ece(np.full(10, 0.9), np.zeros(10)) == pytest.approx(0.9)


def _labels(b, g):
    hand = torch.randint(0, 5, (b, 3, 34), generator=g)
    tenpai = (torch.rand(b, 3, generator=g) < 0.4).float()
    waits = (torch.rand(b, 3, 34, generator=g) < 0.08).float() * tenpai[..., None]
    waits[:, :, 0] = torch.maximum(waits[:, :, 0], tenpai)          # tenpai => at least one wait
    furiten = (torch.rand(b, 3, generator=g) < 0.2).float() * tenpai
    masks = torch.zeros(b, 46, dtype=torch.bool)
    masks[:, :37] = torch.rand(b, 37, generator=g) < 0.4
    masks[:b // 4, :37] = False                                    # some samples without discards
    masks[:, 45] = True
    return dict(hand=hand, tenpai=tenpai, waits=waits, furiten=furiten,
                shanten=torch.zeros(b, 3, dtype=torch.long)), masks


def _policy(masks, g):
    return torch.randn(masks.shape, generator=g).masked_fill(~masks, -torch.inf)


def test_oracle_vs_random():
    g = torch.Generator().manual_seed(0)
    t, masks = _labels(512, g)
    # Oracle heads built from the labels (risk is exact only without furiten, see below).
    oracle = dict(
        logits=_policy(masks, g),
        hand_logits=torch.nn.functional.one_hot(t['hand'], 5).float() * 40,
        wait_logits=(t['waits'] * 2 - 1) * 20,
        tenpai_logits=(t['tenpai'] * 2 - 1) * 20,
    )
    m = CalibrationMeter()
    m.add(oracle, t, masks)
    r = m.summary()
    assert r['tenpai_auc'] == 1 and r['wait_top1'] == 1 and r['wait_auc'] == 1
    assert r['hand_nll'] < 1e-6 and r['tenpai_nll'] < 1e-6 and r['wait_nll'] < 1e-6
    assert r['hand_count_mae'] < 1e-6 and r['hand_nll_baseline'] > 1.0

    # furiten-free labels -> deal-in risk is exactly predictable
    t2 = dict(t, furiten=torch.zeros_like(t['furiten']))
    m2 = CalibrationMeter()
    m2.add(oracle, t2, masks)
    r2 = m2.summary()
    assert 0 < r2['dealin_rate'] < 1
    assert r2['dealin_auc'] == 1 and r2['dealin_nll'] < 1e-6 and r2['dealin_ece'] < 1e-6
    assert r2['safest_dealin_rate'] <= r2['dealin_rate']
    assert r2['chosen_dealin_pred'] == pytest.approx(r2['chosen_dealin_rate'], abs=1e-6)
    assert r2['n_samples'] == 512

    rnd = dict(
        logits=_policy(masks, g),
        hand_logits=torch.randn(512, 3, 34, 5, generator=g),
        wait_logits=torch.randn(512, 3, 34, generator=g),
        tenpai_logits=torch.randn(512, 3, generator=g),
    )
    m3 = CalibrationMeter(max_rows=20_000)
    for _ in range(4):
        m3.add(rnd, t, masks)
    r3 = m3.summary()
    for k in ('tenpai_auc', 'wait_auc', 'dealin_auc'):
        assert abs(r3[k] - 0.5) < 0.08, (k, r3[k])
    assert r3['hand_nll'] > r3['hand_nll_baseline']
    assert r3['n_samples'] == 2048
    rep = format_report(r2, r3)
    assert '听牌 AUC' in rep and len(rep.splitlines()) > 20
