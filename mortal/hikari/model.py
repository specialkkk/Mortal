"""Hikari networks.

* ``TileTransformer``: treats each of the 34 tile kinds as a token (the
  Mortal observation is already laid out as ``(channels, 34)``) and adds a few
  learned global tokens. A learned 34x34 relative bias per head lets attention
  pick up suit / adjacency structure (1m-2m-3m etc.) without hand-written
  features.
* ``HikariNet``: the acting network. Heads:
    - policy logits over Mortal's 46 actions; discards are read off the tile
      tokens (tile-equivariant), other actions off a global token;
    - public value (expected kyoku reward) and next-rank logits;
    - belief: for every opponent, tile counts (0..4) and waits per tile, plus a
      tenpai flag. Targets come straight from Mortal's oracle observation, so no
      extra labelling is needed.
* ``OracleCritic``: a value network that also sees the invisible observation
  (opponent hands, wall). It is only used during training to compute
  low-variance advantages (asymmetric actor-critic, as in Suphx oracle guiding
  and PerfectDou's perfect-training-imperfect-execution).
"""
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from typing import Dict, Optional

from libriichi.consts import obs_shape, oracle_obs_shape, ACTION_SPACE

NUM_TILES = 34
NUM_OPP = 3
HAND_CLASSES = 5          # an opponent holds 0..4 copies of a tile kind
DISCARD_NORMAL = 34       # actions 0..33: discard tile kind
AKA_ACTIONS = (34, 35, 36)  # discard red 5m / 5p / 5s
AKA_TILES = (4, 13, 22)     # token index of 5m / 5p / 5s
NUM_OTHER = ACTION_SPACE - 37  # riichi, chi x3, pon, kan, agari, ryukyoku, pass


class RelBiasAttention(nn.Module):
    def __init__(self, dim, heads, n_tokens, dropout=0.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(heads, n_tokens, n_tokens))
        self.dropout = dropout

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        bias = self.rel_bias.to(q.dtype).unsqueeze(0)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0,
        )
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, dim, heads, n_tokens, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = RelBiasAttention(dim, heads, n_tokens, dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TileTransformer(nn.Module):
    """(B, C, 34) -> tile tokens (B, 34, D) and global tokens (B, G, D)."""

    def __init__(self, in_channels, dim=256, depth=8, heads=8, n_global=2, dropout=0.0):
        super().__init__()
        self.n_global = n_global
        self.in_proj = nn.Linear(in_channels, dim)
        self.tile_emb = nn.Parameter(torch.zeros(NUM_TILES, dim))
        self.global_tokens = nn.Parameter(torch.zeros(n_global, dim))
        nn.init.normal_(self.tile_emb, std=0.02)
        nn.init.normal_(self.global_tokens, std=0.02)
        n_tokens = NUM_TILES + n_global
        self.blocks = nn.ModuleList(Block(dim, heads, n_tokens, dropout=dropout) for _ in range(depth))
        self.ln = nn.LayerNorm(dim)

    def forward(self, obs: Tensor):
        b = obs.shape[0]
        tiles = self.in_proj(obs.transpose(1, 2)) + self.tile_emb
        glob = self.global_tokens.unsqueeze(0).expand(b, -1, -1)
        x = torch.cat((glob, tiles), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        return x[:, self.n_global:], x[:, :self.n_global]


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class GatedTileAttention(nn.Module):
    """Transformer block over the 34 tile positions of a ResNet feature map
    ``(B, C, 34)``, inserted between Mortal's residual blocks.

    Convolutions only mix neighbouring tiles (kernel 3); attention lets any
    tile look at any other (e.g. suji, honours, dora relations) in one layer.
    Pre-norm RMSNorm, SwiGLU feed-forward, a learned 34x34 relative bias per
    head and LayerScale gates initialised to zero, so inserting the block into
    a trained network leaves its outputs *exactly* unchanged and the warm start
    is preserved; the gates open as training finds attention useful."""

    def __init__(self, channels, heads=8, mlp_ratio=2, init_scale=0.0):
        super().__init__()
        self.norm1 = RMSNorm(channels)
        self.attn = RelBiasAttention(channels, heads, NUM_TILES)
        self.norm2 = RMSNorm(channels)
        self.mlp = SwiGLU(channels, channels * mlp_ratio)
        self.gamma1 = nn.Parameter(torch.full((channels,), init_scale))
        self.gamma2 = nn.Parameter(torch.full((channels,), init_scale))

    def forward(self, x):
        t = x.transpose(1, 2)
        t = t + self.gamma1 * self.attn(self.norm1(t))
        t = t + self.gamma2 * self.mlp(self.norm2(t))
        return t.transpose(1, 2)


class BeliefAdapter(nn.Module):
    """Per-tile belief head that reads Mortal's residual trunk *before* it is
    flattened to the 1024-d policy feature.

    The trunk map ``(B, C, 34)`` keeps one feature vector per tile kind, which
    is exactly the granularity of the belief targets (how many copies of tile
    k does opponent j hold, is k one of j's waits). Reading the 1024-d feature
    instead forces those 3x34 per-tile answers through a bottleneck that was
    trained only for the policy. A small Transformer over the 34 tile tokens
    plus one global token (initialised from the policy feature) produces

    * per opponent and tile: 5 hand-count logits + 1 wait logit,
    * per opponent: a tenpai logit and a furiten-given-tenpai logit (from the
      global token; a furiten opponent cannot ron, which matters for deal-in risk),
    * an optional value / rank estimate (also from the global token).

    It only reads the trunk, so training it with the trunk frozen leaves the
    policy bit-for-bit unchanged."""

    def __init__(self, channels, feat_dim=1024, dim=128, depth=2, heads=4):
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, dim))
        self.tile_emb = nn.Parameter(torch.zeros(NUM_TILES, dim))
        nn.init.normal_(self.tile_emb, std=0.02)
        self.glob_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, dim))
        self.blocks = nn.ModuleList(Block(dim, heads, NUM_TILES + 1) for _ in range(depth))
        self.ln = nn.LayerNorm(dim)
        self.tile_out = nn.Linear(dim, NUM_OPP * (HAND_CLASSES + 1))
        self.tenpai_out = nn.Linear(dim, NUM_OPP * 2)
        self.value_out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1 + 4))
        # post-hoc temperature scaling (hand, tenpai, wait, furiten), fitted on
        # held-out games by ``belief_train`` after training; 1 = no scaling
        self.register_buffer('temps', torch.ones(4))

    def forward(self, tile_map: Tensor, phi: Tensor):
        b = tile_map.shape[0]
        t = self.in_proj(tile_map.transpose(1, 2)) + self.tile_emb       # (B, 34, D)
        g = self.glob_proj(phi).unsqueeze(1)                              # (B, 1, D)
        x = torch.cat((g, t), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        g, t = x[:, 0], x[:, 1:]
        bel = self.tile_out(t).view(b, NUM_TILES, NUM_OPP, HAND_CLASSES + 1).transpose(1, 2)
        tf = self.tenpai_out(g).view(b, 2, NUM_OPP)
        temps = self.temps.to(bel.dtype)
        hand = bel[..., :HAND_CLASSES] / temps[0]
        wait = bel[..., HAND_CLASSES] / temps[2]
        return hand, wait, tf[:, 0] / temps[1], tf[:, 1] / temps[3], self.value_out(g)


class HikariNet(nn.Module):
    """``backbone='transformer'``: the tile Transformer above.
    ``backbone='mortal'``: Mortal's ResNet ``Brain`` (so an existing Mortal
    checkpoint can be loaded as the starting point, see ``init_from_mortal``)
    with the same Hikari heads on its 1024-d feature."""

    def __init__(self, *, version=4, backbone='transformer', dim=256, depth=8, heads=8, dropout=0.0,
                 conv_channels=192, num_blocks=40, freeze_bn=True, attn_after_blocks=(), attn_heads=8,
                 attn_mlp_ratio=2, belief_tap='feature', belief_dim=128, belief_depth=2, belief_heads=4,
                 adapter_value=False):
        super().__init__()
        self.version = version
        self.backbone = backbone
        self.config = dict(version=version, backbone=backbone, dim=dim, depth=depth, heads=heads, dropout=dropout,
                           conv_channels=conv_channels, num_blocks=num_blocks, freeze_bn=freeze_bn,
                           attn_after_blocks=list(attn_after_blocks), attn_heads=attn_heads, attn_mlp_ratio=attn_mlp_ratio,
                           belief_tap=belief_tap, belief_dim=belief_dim, belief_depth=belief_depth,
                           belief_heads=belief_heads, adapter_value=adapter_value)
        assert belief_tap in ('feature', 'tiles')
        assert belief_tap == 'feature' or backbone == 'mortal', "belief_tap='tiles' is for the Mortal backbone"
        self.belief_tap = belief_tap
        # adapter_value: value / rank come from the belief adapter's global
        # token (which reads the per-tile trunk map) instead of value_head(phi)
        self.adapter_value = adapter_value and belief_tap == 'tiles'
        if backbone == 'transformer':
            in_channels = obs_shape(version)[0]
            # global token 0: policy/value, global token 1: belief
            self.encoder = TileTransformer(in_channels, dim, depth, heads, n_global=2, dropout=dropout)
            self.discard_head = nn.Linear(dim, 1)
            self.aka_head = nn.Linear(dim, 1)
            self.other_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, NUM_OTHER))
            self.value_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1 + 4))
            self.belief_tile_head = nn.Linear(dim, NUM_OPP * (HAND_CLASSES + 1))
            self.tenpai_head = nn.Linear(dim, NUM_OPP)
        elif backbone == 'mortal':
            from model import Brain
            self.encoder = Brain(version=version, conv_channels=conv_channels, num_blocks=num_blocks)
            self.encoder.freeze_bn(freeze_bn)
            # encoder.encoder.net = [conv_in, block_1 .. block_n, norm, actv, conv, actv, flatten, linear]
            assert all(1 <= k <= num_blocks for k in attn_after_blocks)
            self.tile_attn = nn.ModuleDict({
                str(k): GatedTileAttention(conv_channels, attn_heads, attn_mlp_ratio) for k in attn_after_blocks
            })
            feat = 1024
            self.policy_head = nn.Linear(feat, ACTION_SPACE)
            self.value_head = nn.Sequential(nn.Linear(feat, 256), nn.GELU(), nn.Linear(256, 1 + 4))
            self.belief_head = nn.Sequential(
                nn.Linear(feat, 512), nn.GELU(), nn.Linear(512, NUM_OPP * NUM_TILES * (HAND_CLASSES + 1)),
            )
            self.tenpai_head = nn.Linear(feat, NUM_OPP)
            if belief_tap == 'tiles':
                self.belief_adapter = BeliefAdapter(conv_channels, feat, belief_dim, belief_depth, belief_heads)
        else:
            raise ValueError(f'unknown backbone {backbone}')

    def forward(self, obs: Tensor, masks: Optional[Tensor] = None, *, with_aux=True) -> Dict[str, Tensor]:
        b = obs.shape[0]
        if self.backbone == 'transformer':
            tiles, glob = self.encoder(obs)
            g_pol, g_bel = glob[:, 0], glob[:, 1]
            discard = self.discard_head(tiles).squeeze(-1)                     # (B, 34)
            aka = self.aka_head(tiles[:, list(AKA_TILES)]).squeeze(-1)          # (B, 3)
            other = self.other_head(g_pol)                                      # (B, 9)
            logits = torch.cat((discard, aka, other), dim=-1)
        else:
            if self.belief_tap == 'tiles' and with_aux:
                phi, tile_map = self._mortal_features(obs, tap=True)
            else:
                phi = self._mortal_features(obs)
            g_pol = g_bel = phi
            logits = self.policy_head(phi)
        if masks is not None:
            logits = logits.masked_fill(~masks, -torch.inf)
        out = {'logits': logits}
        if not with_aux:
            return out

        v = self.value_head(g_pol)
        tenpai = hand = wait = None
        if self.backbone == 'transformer':
            bel = self.belief_tile_head(tiles).view(b, NUM_TILES, NUM_OPP, HAND_CLASSES + 1).transpose(1, 2)
        elif self.belief_tap == 'tiles':
            hand, wait, tenpai, out['furiten_logits'], v_ad = self.belief_adapter(tile_map, phi)
            if self.adapter_value:
                v = v_ad
        else:
            bel = self.belief_head(phi).view(b, NUM_OPP, NUM_TILES, HAND_CLASSES + 1)
        out['value'] = v[:, 0]
        out['rank_logits'] = v[:, 1:]
        out['hand_logits'] = bel[..., :HAND_CLASSES] if hand is None else hand   # (B, 3, 34, 5)
        out['wait_logits'] = bel[..., HAND_CLASSES] if wait is None else wait    # (B, 3, 34)
        out['tenpai_logits'] = self.tenpai_head(g_bel) if tenpai is None else tenpai   # (B, 3)
        return out


    def _mortal_features(self, obs, tap=False):
        """``phi`` (B, 1024); with ``tap=True`` also the trunk map (B, C, 34)
        after the last residual block + norm + activation."""
        if len(self.tile_attn) == 0 and not tap:
            return self.encoder(obs)
        tap_at = self.config['num_blocks'] + 2   # [conv_in, blocks.., norm, actv] -> index of actv
        x, tile_map = obs, None
        for i, layer in enumerate(self.encoder.encoder.net):
            x = layer(x)
            if str(i) in self.tile_attn:
                x = self.tile_attn[str(i)](x)
            if tap and i == tap_at:
                tile_map = x
        phi = self.encoder.actv(x)
        return (phi, tile_map) if tap else phi

    def policy_parameters(self):
        """Everything the action logits depend on (trunk + policy head)."""
        if self.backbone == 'mortal':
            return [p for n, p in self.named_parameters()
                    if n.startswith(('encoder.', 'policy_head.', 'tile_attn.'))]
        return [p for n, p in self.named_parameters()
                if n.startswith(('encoder.', 'discard_head.', 'aka_head.', 'other_head.'))]

    def head_parameters(self):
        """Belief / tenpai / value / rank heads: the logits do not depend on them."""
        pol = {id(p) for p in self.policy_parameters()}
        return [p for p in self.parameters() if id(p) not in pol]

    def new_parameters(self):
        """Parameters that do not come from a Mortal checkpoint (heads,
        attention); they get a larger learning rate when fine-tuning."""
        if self.backbone != 'mortal':
            return []
        return [p for n, p in self.named_parameters() if not n.startswith('encoder.') and not n.startswith('policy_head.')]


def load_mortal(state_file, device='cpu'):
    """Returns (Brain, DQN, version) from a Mortal checkpoint."""
    from model import Brain, DQN
    state = torch.load(state_file, weights_only=True, map_location='cpu')
    c = state['config']
    version = c['control'].get('version', 1)
    brain = Brain(version=version, conv_channels=c['resnet']['conv_channels'], num_blocks=c['resnet']['num_blocks'])
    dqn = DQN(version=version)
    brain.load_state_dict(state['mortal'])
    dqn.load_state_dict(state['current_dqn'])
    return brain.to(device).eval(), dqn.to(device).eval(), version, c['resnet']


def mortal_net_config(state_file):
    state = torch.load(state_file, weights_only=True, map_location='cpu')
    c = state['config']
    return dict(version=c['control'].get('version', 1), backbone='mortal',
                conv_channels=c['resnet']['conv_channels'], num_blocks=c['resnet']['num_blocks'])


def init_from_mortal(net: 'HikariNet', state_file, q_temperature=0.1):
    """Copy a Mortal v4 checkpoint into a ``backbone='mortal'`` HikariNet.

    The policy head starts as softmax(Q / q_temperature): Mortal's dueling head
    is ``q = v + a - mean(a)``, and v / mean(a) are constant over actions, so
    the advantage rows scaled by 1/T give exactly that policy."""
    assert net.backbone == 'mortal'
    brain, dqn, version, _ = load_mortal(state_file)
    assert version == 4 == net.version, 'only Mortal v4 checkpoints are supported'
    net.encoder.load_state_dict(brain.state_dict())
    w, b = dqn.net.weight.data, dqn.net.bias.data
    with torch.no_grad():
        net.policy_head.weight.copy_(w[1:] / q_temperature)
        net.policy_head.bias.copy_(b[1:] / q_temperature)
    return net


class MortalEnsemble(nn.Module):
    """Policy = sum_i w_i softmax(Q_i / T) over several Mortal checkpoints
    (equal weights unless ``weights`` is given; they are normalised). Used
    as the distillation teacher, as the KL anchor and as a table opponent.
    Exposes the same ``forward(obs, masks, with_aux)`` as HikariNet."""

    def __init__(self, state_files, q_temperature=0.1, device='cpu', weights=None):
        super().__init__()
        if weights is None:
            weights = [1.0] * len(state_files)
        if len(weights) != len(state_files) or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError(f'ensemble weights {weights} do not match {len(state_files)} checkpoints')
        total = float(sum(weights))
        self.weights = [w / total for w in weights]
        brains, dqns = [], []
        for f in state_files:
            brain, dqn, version, _ = load_mortal(f, device)
            brains.append(brain); dqns.append(dqn)
        self.brains = nn.ModuleList(brains)
        self.dqns = nn.ModuleList(dqns)
        self.version = version
        self.q_temperature = q_temperature
        self.requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, obs, masks=None, *, with_aux=False):
        assert masks is not None
        probs = 0
        for w, brain, dqn in zip(self.weights, self.brains, self.dqns):
            if w == 0:
                continue
            q = dqn(brain(obs), masks).float()
            probs = probs + w * (q / self.q_temperature).softmax(-1)
        logits = probs.log()
        return {'logits': logits.masked_fill(~masks, -torch.inf)}


class OracleCritic(nn.Module):
    """V(s, invisible): a perfect-information baseline, training-time only."""

    def __init__(self, *, version=4, dim=192, depth=4, heads=6):
        super().__init__()
        self.config = dict(version=version, dim=dim, depth=depth, heads=heads)
        in_channels = obs_shape(version)[0] + oracle_obs_shape(version)[0]
        self.encoder = TileTransformer(in_channels, dim, depth, heads, n_global=1)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, obs: Tensor, invisible_obs: Tensor) -> Tensor:
        _, glob = self.encoder(torch.cat((obs, invisible_obs), dim=1))
        return self.head(glob[:, 0]).squeeze(-1)


def belief_targets_full(invisible_obs: Tensor, version=4):
    """Like ``belief_targets`` plus the furiten flag: a dict with
    ``hand`` (B,3,34) long, ``tenpai`` (B,3), ``waits`` (B,3,34), ``furiten`` (B,3)
    and ``shanten`` (B,3) long."""
    assert version in (2, 3, 4)
    per_opp = 17
    rows = invisible_obs[:, :NUM_OPP * per_opp].view(-1, NUM_OPP, per_opp, NUM_TILES)
    return dict(
        hand=rows[:, :, 0:4].sum(2).round().long().clamp_(0, 4),
        tenpai=rows[:, :, 7, 0],
        waits=rows[:, :, 15],
        furiten=rows[:, :, 16, 0],
        shanten=rows[:, :, 7:14, 0].argmax(-1),
    )


def belief_targets(invisible_obs: Tensor, version=4):
    """Extract belief labels from Mortal's oracle observation.

    Layout per opponent (versions 2-4, 17 rows): 4 rows "has >= k copies",
    3 aka rows, 7 shanten one-hot rows, 1 shanten value row, 1 waits row,
    1 furiten row.
    """
    assert version in (2, 3, 4)
    per_opp = 17
    rows = invisible_obs[:, :NUM_OPP * per_opp].view(-1, NUM_OPP, per_opp, NUM_TILES)
    hand = rows[:, :, 0:4].sum(2).round().long().clamp_(0, 4)   # (B, 3, 34)
    tenpai = rows[:, :, 7, 0]                                   # shanten == 0
    waits = rows[:, :, 15]                                      # (B, 3, 34)
    return hand, tenpai, waits


def parameter_count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def parse_ensemble_spec(spec):
    """'a.pth@0.5,b.pth@0.25,c.pth@0.25' -> (files, weights); weights are
    None when no file carries an @weight suffix."""
    files, weights = [], []
    for part in spec.split(','):
        part = part.strip()
        head, sep, tail = part.rpartition('@')
        w = None
        if sep:
            try:
                w = float(tail)
            except ValueError:
                w = None
        if w is None:
            files.append(part); weights.append(None)
        else:
            files.append(head); weights.append(w)
    if all(w is None for w in weights):
        return files, None
    if any(w is None for w in weights):
        raise ValueError(f'ensemble spec {spec!r}: give a weight for every file or for none')
    return files, weights
