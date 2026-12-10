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


class HikariNet(nn.Module):
    def __init__(self, *, version=4, dim=256, depth=8, heads=8, dropout=0.0):
        super().__init__()
        self.version = version
        self.config = dict(version=version, dim=dim, depth=depth, heads=heads, dropout=dropout)
        in_channels = obs_shape(version)[0]
        # global token 0: policy/value, global token 1: belief
        self.encoder = TileTransformer(in_channels, dim, depth, heads, n_global=2, dropout=dropout)

        self.discard_head = nn.Linear(dim, 1)
        self.aka_head = nn.Linear(dim, 1)
        self.other_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, NUM_OTHER))
        self.value_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1 + 4))
        self.belief_tile_head = nn.Linear(dim, NUM_OPP * (HAND_CLASSES + 1))
        self.tenpai_head = nn.Linear(dim, NUM_OPP)

    def forward(self, obs: Tensor, masks: Optional[Tensor] = None, *, with_aux=True) -> Dict[str, Tensor]:
        tiles, glob = self.encoder(obs)
        g_pol, g_bel = glob[:, 0], glob[:, 1]

        discard = self.discard_head(tiles).squeeze(-1)                     # (B, 34)
        aka = self.aka_head(tiles[:, list(AKA_TILES)]).squeeze(-1)          # (B, 3)
        other = self.other_head(g_pol)                                      # (B, 9)
        logits = torch.cat((discard, aka, other), dim=-1)
        if masks is not None:
            logits = logits.masked_fill(~masks, -torch.inf)
        out = {'logits': logits}
        if not with_aux:
            return out

        v = self.value_head(g_pol)
        out['value'] = v[:, 0]
        out['rank_logits'] = v[:, 1:]
        b = obs.shape[0]
        bel = self.belief_tile_head(tiles).view(b, NUM_TILES, NUM_OPP, HAND_CLASSES + 1)
        out['hand_logits'] = bel[..., :HAND_CLASSES].permute(0, 2, 1, 3)   # (B, 3, 34, 5)
        out['wait_logits'] = bel[..., HAND_CLASSES].transpose(1, 2)        # (B, 3, 34)
        out['tenpai_logits'] = self.tenpai_head(g_bel)                      # (B, 3)
        return out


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
