"""Run from the ``mortal`` directory (libriichi.so must be built and copied there):

    python -m pytest hikari/test_hikari.py -q
"""
import glob
import json
import os
import torch
import pytest

from libriichi.consts import obs_shape, oracle_obs_shape, ACTION_SPACE
from hikari.model import HikariNet, OracleCritic, belief_targets
from hikari.losses import ach_policy_loss, ppo_policy_loss, centered_logits, entropy, kl_to_anchor
from hikari.stats import summarize, stable_dan
from hikari.league import League

TINY = dict(version=4, dim=32, depth=1, heads=2)


def random_batch(b=8):
    obs = torch.rand(b, *obs_shape(4))
    masks = torch.rand(b, ACTION_SPACE) < 0.5
    masks[:, 0] = True
    return obs, masks


def test_shapes():
    net = HikariNet(**TINY)
    obs, masks = random_batch()
    out = net(obs, masks)
    assert out['logits'].shape == (8, ACTION_SPACE)
    assert torch.isinf(out['logits'][~masks]).all()
    assert torch.isfinite(out['logits'][masks]).all()
    assert out['hand_logits'].shape == (8, 3, 34, 5)
    assert out['wait_logits'].shape == (8, 3, 34)
    assert out['tenpai_logits'].shape == (8, 3)
    critic = OracleCritic(version=4, dim=32, depth=1, heads=2)
    v = critic(obs, torch.rand(8, *oracle_obs_shape(4)))
    assert v.shape == (8,)


def test_discard_head_is_tile_equivariant():
    """Swapping two tile columns of the observation (with the tile embedding
    and relative bias neutralised) swaps the corresponding discard logits."""
    net = HikariNet(**TINY).eval()
    with torch.no_grad():
        net.encoder.tile_emb.zero_()
        for blk in net.encoder.blocks:
            blk.attn.rel_bias.zero_()
    obs, _ = random_batch(2)
    perm = torch.arange(34)
    perm[[2, 30]] = perm[[30, 2]]
    a = net(obs, with_aux=False)['logits'][:, :34]
    b = net(obs[:, :, perm], with_aux=False)['logits'][:, :34]
    assert torch.allclose(a[:, perm], b, atol=1e-5)


def test_ach_gate():
    logits = torch.zeros(4, 3, requires_grad=True)
    masks = torch.ones(4, 3, dtype=torch.bool)
    actions = torch.zeros(4, dtype=torch.int64)
    old = torch.full((4,), torch.log(torch.tensor(1 / 3)))
    adv = torch.tensor([1., -1., 1., -1.])
    loss, stats = ach_policy_loss(logits, old, masks, actions, adv)
    loss.backward()
    # positive advantage pushes the chosen logit up, negative pushes it down
    assert logits.grad[0, 0] < 0 and logits.grad[1, 0] > 0
    assert stats['gate_frac'] == 1

    # beyond the logit threshold a positive-advantage sample stops updating
    big = torch.tensor([[10., 0., 0.]], requires_grad=True)
    loss, stats = ach_policy_loss(big, torch.tensor([0.]), torch.ones(1, 3, dtype=torch.bool),
                                  torch.tensor([0]), torch.tensor([1.]), logit_threshold=6.0)
    assert stats['gate_frac'] == 0
    loss.backward()
    assert big.grad.abs().sum() == 0


@pytest.mark.parametrize('fn', [ach_policy_loss, ppo_policy_loss])
def test_policy_loss_solves_bandit(fn):
    """3-armed bandit with rewards (0, 1, 0.5): the learned policy should put
    most mass on arm 1 while ACH keeps its centered logits bounded."""
    torch.manual_seed(0)
    logits = torch.zeros(1, 3, requires_grad=True)
    opt = torch.optim.SGD([logits], lr=0.05)
    masks = torch.ones(256, 3, dtype=torch.bool)
    rewards = torch.tensor([0., 1., 0.5])
    for _ in range(400):
        with torch.no_grad():
            logp = logits.log_softmax(-1).expand(256, -1)
            a = torch.distributions.Categorical(logits=logp).sample()
            r = rewards[a]
            adv = r - (logp.exp()[0] * rewards).sum()
            old = logp.gather(-1, a[:, None]).squeeze(-1)
        loss, _ = fn(logits.expand(256, -1), old, masks, a, adv)
        opt.zero_grad(); loss.backward(); opt.step()
    p = logits.softmax(-1)[0]
    assert p[1] > 0.8, p
    if fn is ach_policy_loss:
        assert centered_logits(logits.detach(), masks[:1]).abs().max() < 6.0 + 1.0


def test_entropy_and_kl():
    obs, masks = random_batch()
    logits = torch.randn(8, ACTION_SPACE)
    assert entropy(logits, masks) > 0
    assert kl_to_anchor(logits, logits, masks).abs() < 1e-5


def test_stats():
    s = summarize([25, 25, 25, 25])
    assert abs(s['avg_rank'] - 2.5) < 1e-9
    assert abs(stable_dan([0.25, 0.25, 0.25, 0.25]) - 8.0) < 1e-9
    lo, hi = s['avg_rank_ci95']
    assert lo < 2.5 < hi


def test_league(tmp_path):
    lg = League(str(tmp_path / 'l.json'), self_play_prob=0.0, max_snapshots=2, external={'mortal': '/x.pth'})
    for i in range(4):
        lg.add_snapshot(f's{i}', f'/s{i}.pth')
    assert set(lg.members) == {'mortal', 's2', 's3'}
    lg.record('mortal', 2.9, 100)
    picks = [lg.pick() for _ in range(2000)]
    assert picks.count('mortal') > picks.count('s2')
    lg.save()
    assert League(str(tmp_path / 'l.json')).members['mortal']['games'] == 100


def test_init_from_mortal_matches_q(tmp_path):
    from model import Brain, DQN
    from hikari.model import init_from_mortal, mortal_net_config, MortalEnsemble
    f = str(tmp_path / 'm.pth')
    _fake_mortal_ckpt(f)
    net = HikariNet(**mortal_net_config(f)).eval()
    init_from_mortal(net, f, q_temperature=0.1)
    state = torch.load(f, weights_only=True)
    brain, dqn = Brain(version=4, conv_channels=16, num_blocks=1).eval(), DQN(version=4).eval()
    brain.load_state_dict(state['mortal']); dqn.load_state_dict(state['current_dqn'])
    obs, masks = random_batch()
    with torch.no_grad():
        q = dqn(brain(obs), masks)
        out = net(obs, masks)
        ens = MortalEnsemble([f, f], q_temperature=0.1)(obs, masks)['logits']
    # same policy as softmax(Q / 0.1), up to a per-state constant
    assert torch.allclose(out['logits'].log_softmax(-1)[masks], (q / 0.1).log_softmax(-1)[masks], atol=1e-4)
    assert torch.allclose(ens.exp()[masks], (q / 0.1).softmax(-1)[masks], atol=1e-5)
    assert out['hand_logits'].shape == (8, 3, 34, 5)


def test_weighted_ensemble(tmp_path):
    from hikari.model import MortalEnsemble, parse_ensemble_spec
    f1, f2 = str(tmp_path / 'a.pth'), str(tmp_path / 'b.pth')
    _fake_mortal_ckpt(f1); _fake_mortal_ckpt(f2)
    obs, masks = random_batch()
    with torch.no_grad():
        p1 = MortalEnsemble([f1])(obs, masks)['logits'].exp()
        p2 = MortalEnsemble([f2])(obs, masks)['logits'].exp()
        pw = MortalEnsemble([f1, f2], weights=[3, 1])(obs, masks)['logits'].exp()
        p0 = MortalEnsemble([f1, f2], weights=[1, 0])(obs, masks)['logits'].exp()
    assert torch.allclose(pw[masks], (0.75 * p1 + 0.25 * p2)[masks], atol=1e-5)
    assert torch.allclose(p0[masks], p1[masks], atol=1e-6)
    assert parse_ensemble_spec('a.pth,b.pth') == (['a.pth', 'b.pth'], None)
    assert parse_ensemble_spec('D:/m/z.pth@0.5,/x@y.pth@0.25') == (['D:/m/z.pth', '/x@y.pth'], [0.5, 0.25])
    with pytest.raises(ValueError):
        parse_ensemble_spec('a.pth@0.5,b.pth')
    with pytest.raises(ValueError):
        MortalEnsemble([f1, f2], weights=[1])


def test_attention_insert_keeps_warm_start(tmp_path):
    """Zero-initialised attention blocks inside the Mortal ResNet do not change
    the warm-started policy, and they receive gradient through their gates."""
    from hikari.model import init_from_mortal, mortal_net_config
    f = str(tmp_path / 'm.pth')
    _fake_mortal_ckpt(f, num_blocks=2)
    plain = HikariNet(**mortal_net_config(f)).eval()
    init_from_mortal(plain, f)
    attn = HikariNet(**mortal_net_config(f), attn_after_blocks=[1, 2], attn_heads=2).eval()
    init_from_mortal(attn, f)
    obs, masks = random_batch()
    with torch.no_grad():
        assert torch.allclose(plain(obs, masks)['logits'][masks], attn(obs, masks)['logits'][masks], atol=1e-5)
    out = attn(obs, masks)
    out['logits'][masks].sum().backward()
    assert attn.tile_attn['1'].gamma1.grad.abs().sum() > 0
    new = {id(p) for p in attn.new_parameters()}
    assert id(attn.tile_attn['1'].gamma1) in new and id(attn.policy_head.weight) not in new


def test_optimizer_groups_and_ema():
    from hikari.train import build_optimizer, set_lr, EMA, load_config
    cfg = load_config(None)
    cfg['optim'].update(lr=1e-4, new_param_lr_mult=10)
    net = HikariNet(**TINY)
    critic = OracleCritic(version=4, dim=32, depth=1, heads=2)
    opt = build_optimizer(cfg, net, critic)
    set_lr(opt, 1e-5)
    lrs = sorted({round(g['lr'], 12) for g in opt.param_groups})
    assert lrs == [1e-5, 1e-4]
    ema = EMA(net, 0.5)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
    before = next(ema.net.parameters()).clone()
    ema.update(net)
    after = next(ema.net.parameters())
    assert torch.allclose(after, before + 0.5)


def _tiny_cfg(run_dir):
    from hikari.train import load_config
    cfg = load_config(None)
    cfg.update(device='cpu', run_dir=str(run_dir), amp=False)
    cfg['model'].update(dim=32, depth=1, heads=2)
    cfg['critic'].update(dim=32, depth=1, heads=2)
    cfg['selfplay'].update(seeds_per_iter=1, batch_size=64, snapshot_every=1, self_play_prob=0.0)
    cfg['bc'].update(globs=[str(run_dir / 'games*' / '*' / '*.json.gz')], batch_size=64, max_steps=3, num_workers=0, log_every=1)
    return cfg


def _fake_mortal_ckpt(file, num_blocks=1):
    from model import Brain, DQN
    brain, dqn = Brain(version=4, conv_channels=16, num_blocks=num_blocks), DQN(version=4)
    # non-trivial BN statistics so a broken warm start would show up
    for m in brain.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.uniform_(-0.1, 0.1); m.running_var.uniform_(0.5, 1.5)
    torch.save({'mortal': brain.state_dict(), 'current_dqn': dqn.state_dict(),
                'config': {'control': {'version': 4}, 'resnet': {'conv_channels': 16, 'num_blocks': num_blocks}}}, file)


def _fake_grp_ckpt(file):
    from model import GRP
    torch.save({'model': GRP(hidden_size=8, num_layers=1).state_dict()}, file)


def test_end_to_end(tmp_path):
    """Real libriichi games: self-play vs a Mortal checkpoint (league),
    learning with GRP rewards, BC on the produced logs, duplicate evaluation."""
    from hikari.train import run_selfplay, run_bc, evaluate, load_net
    from libriichi.dataset import GameplayLoader
    mortal_ckpt, grp_ckpt = str(tmp_path / 'mortal.pth'), str(tmp_path / 'grp.pth')
    _fake_mortal_ckpt(mortal_ckpt)
    _fake_grp_ckpt(grp_ckpt)
    cfg = _tiny_cfg(tmp_path)
    cfg['selfplay']['external_opponents'] = {'mortal': mortal_ckpt}
    cfg['reward'] = {'grp_state_file': grp_ckpt, 'grp_network': {'hidden_size': 8, 'num_layers': 1}}

    assert run_selfplay(cfg, iterations=1) == 1
    assert os.path.exists(tmp_path / 'latest.pth')
    files = glob.glob(str(tmp_path / 'games0' / '*' / '*.json.gz'))
    assert len(files) == 4

    # belief labels from real oracle observations are consistent
    loader = GameplayLoader(version=4, oracle=True, player_names=['trainee'], trust_seed=True)
    game = loader.load_gz_log_files(files[:1])[0][0]
    inv = torch.as_tensor(__import__('numpy').stack(game.take_invisible_obs()))
    hand, tenpai, waits = belief_targets(inv)
    concealed = hand.sum(-1)
    assert ((concealed >= 1) & (concealed <= 14)).all()
    assert (concealed % 3 == 1).all()  # 13, 10, 7, 4 or 1 tiles outside the opponent's own turn
    assert ((waits.sum(-1) > 0) <= (tenpai > 0)).all()  # waits only for tenpai opponents

    # learner-side filtering: forced positions dropped, random subset
    from hikari.data import LogDataset
    n_all = sum(1 for _ in LogDataset(files, trust_seed=True))
    n_unforced = sum(1 for _ in LogDataset(files, trust_seed=True, skip_forced=True))
    n_half = sum(1 for _ in LogDataset(files, trust_seed=True, keep_prob=0.5))
    assert n_unforced < n_all and 0.3 * n_all < n_half < 0.7 * n_all

    # the sp cache must not change any feature
    import numpy as np
    from libriichi import sp_cache
    def load_obs():
        gl = GameplayLoader(version=4, oracle=False, trust_seed=True)
        return np.concatenate([np.stack(g.take_obs()) for f in gl.load_gz_log_files(files) for g in f])
    sp_cache.configure(0)
    ref = load_obs()
    sp_cache.configure(100000)
    cold, warm = load_obs(), load_obs()
    assert sp_cache.stats()[1] > 0
    assert np.array_equal(ref, cold) and np.array_equal(ref, warm)

    # resume, two pipelined iterations (generation overlaps learning), 2 arenas in threads, sp cache on
    cfg['selfplay'].update(gen_threads=2, batch_buckets=True)
    assert run_selfplay(cfg, iterations=2) == 3
    rec = [json.loads(l) for l in open(tmp_path / 'metrics.jsonl')][-1]
    assert rec['sp_cache']['hits'] > 0 and rec['hanchans_per_hour'] > 0
    assert run_bc(cfg) == 3

    # strongest-version path: start from a Mortal checkpoint, distil a teacher
    # ensemble from its own games, then ACH self-play with the teachers in the
    # league and as KL anchor
    from hikari.train import gen_teacher_games, league_eval
    mortal2 = str(tmp_path / 'mortal2.pth')
    _fake_mortal_ckpt(mortal2)
    run2 = tmp_path / 'run2'
    cfg2 = _tiny_cfg(run2)
    cfg2['init'] = {'mortal': mortal_ckpt, 'q_temperature': 0.1}
    cfg2['model'].update(attn_after_blocks=[1], attn_heads=2)
    cfg2['ema_decay'] = 0.9
    cfg2['optim']['new_param_lr_mult'] = 10
    cfg2['teachers'] = {'files': [mortal_ckpt, mortal2], 'q_temperature': 0.1, 'weights': [0.7, 0.3]}
    cfg2['selfplay'].update(external_opponents={'m1': mortal_ckpt, 'm2': mortal2}, self_play_prob=0.5, kl_target=0.01)
    cfg2['eval'] = {'every': 1, 'opponent': f'mortal:{mortal_ckpt}', 'seeds': 1,
                    'extra_seeds': 1, 'extra_opponents': {'m2': f'mortal:{mortal2}'}}
    gen_teacher_games(cfg2, 'ensemble', 1, str(run2 / 'teacher'))
    assert len(glob.glob(str(run2 / 'teacher' / '*.json.gz'))) == 4
    cfg2['bc'].update(globs=[str(run2 / 'teacher' / '*.json.gz')], trust_seed=True)
    # placement-aware reward without human logs: GRP trained on the teacher games
    from hikari.grp import train_grp
    train_grp([str(run2 / 'teacher' / '*.json.gz')], str(run2 / 'grp.pth'), steps=3, batch_size=16, hidden_size=8, num_layers=1)
    cfg2['reward'] = {'grp_state_file': str(run2 / 'grp.pth'), 'pts': [6.0, 3.0, 0.0, -9.0]}
    cfg2['loss'].update(entropy_target=1.0, entropy_beta=1e-3, style_ref=mortal_ckpt)
    assert run_bc(cfg2) == 3
    assert os.path.exists(run2 / 'bc_ema.pth')
    assert run_selfplay(cfg2, iterations=1) == 1
    assert os.path.exists(run2 / 'best.pth')
    best, _ = load_net(str(run2 / 'best.pth'))
    assert '1' in best.tile_attn
    table = league_eval(cfg2, [f'mortal:{mortal_ckpt}', f'mortal:{mortal2}'], 1, str(run2 / 'le'))
    from hikari.train import gauntlet
    passed, res = gauntlet(cfg2, str(run2 / 'best.pth'), [f'mortal:{mortal_ckpt}', f'mortal:{mortal2}'], 1, str(run2 / 'ga'))
    assert len(res) == 2 and all('verdict' in r for r in res.values())
    rec = [json.loads(l) for l in open(run2 / 'metrics.jsonl')][-1]
    assert 'm2' in rec['eval_extra']
    sp = [r for r in map(json.loads, open(run2 / 'metrics.jsonl')) if r.get('stage') == 'selfplay'][-1]
    assert 0 <= sp['style_top1'] <= 1 and 0 <= sp['anchor_top1'] <= 1
    assert len(table) == 2
    net, _ = load_net(str(tmp_path / 'latest.pth'))
    s = evaluate(net, 'mortal', mortal_ckpt, 1, torch.device('cpu'), str(tmp_path / 'eval'))
    assert s['games'] == 4


def test_small_actor_big_learner(tmp_path):
    """A small actor plays the games, the learner is trained off-policy on
    them and distilled into the actor; the first iteration is played by the
    learner (warm-up)."""
    from hikari.train import run_selfplay, load_net
    cfg = _tiny_cfg(tmp_path)
    cfg['selfplay'].update(self_play_prob=1.0)
    cfg['actor'] = {'backbone': 'transformer', 'dim': 16, 'depth': 1, 'heads': 2, 'warmup_iters': 1, 'lr': 1e-3}
    cfg['selfplay']['seeds_per_iter'] = 1
    assert run_selfplay(cfg, iterations=3) == 3
    recs = [json.loads(l) for l in open(tmp_path / 'metrics.jsonl')]
    assert [r['games_by'] for r in recs] == ['learner', 'actor', 'actor']
    assert all('actor_kl' in r and 'rho' in r for r in recs)
    # the reference policy is pi_old, not the current learner: the ratio and
    # approx_kl must move once the learner trains
    assert any(abs(r['approx_kl']) > 0 for r in recs)
    state = torch.load(tmp_path / 'latest.pth', weights_only=True)
    assert state['actor_config']['dim'] == 16
    assert run_selfplay(cfg, iterations=1) == 4  # resume restores the actor
    # per-iteration trust region: a tiny kl_stop stops the policy update early
    cfg['selfplay']['kl_stop'] = 1e-12
    cfg['loss'].update(policy_loss='ppo', ratio_clip=0.2)   # the PPO path of selfplay
    assert run_selfplay(cfg, iterations=1) == 5
    last = json.loads(open(tmp_path / 'metrics.jsonl').readlines()[-1])
    assert last['policy_early_stop'] and 'iter_kl' in last
    # rollback to an earlier snapshot keeps the iteration counter and resumes
    from hikari.train import rollback
    snaps = sorted((tmp_path / 'snapshots').glob('*.pth'))
    assert rollback(cfg, str(snaps[0])) == 5
    assert torch.load(tmp_path / 'latest.pth', weights_only=True)['rolled_back_from']['at_iteration'] == 5
    assert list(tmp_path.glob('latest_before_rollback_*.pth'))
    assert run_selfplay(cfg, iterations=1) == 6
    # bc also trains the actor and selfplay picks it up
    from hikari.train import run_bc
    cfg2 = _tiny_cfg(tmp_path / 'b')
    cfg2['actor'] = dict(cfg['actor'], warmup_iters=0)
    cfg2['bc']['globs'] = [str(tmp_path / 'games*' / '*' / '*.json.gz')]
    assert run_bc(cfg2) == 3
    assert torch.load(tmp_path / 'b' / 'bc.pth', weights_only=True)['actor'] is not None
    cfg2['selfplay'].update(self_play_prob=1.0)
    assert run_selfplay(cfg2, iterations=1) == 1
    assert json.loads(open(tmp_path / 'b' / 'metrics.jsonl').readlines()[-1])['games_by'] == 'actor'
