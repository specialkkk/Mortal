# Hikari 反事实 rollout 标签 + 专家迭代（`hikari/prism.py`）

路线图第 2 项（Epsilon-Prism 的做法），复用 PR #2 的 `SearchBoard`。

## 为什么

自对弈 RL 每个决策只拿到一次抽样的局末结果，麻将里这个结果大部分是运气。Prism 把运气从标签里拿掉：
在记录下来的对局里，对一个决策的每个候选动作，**在同一副牌山、同样的对手手牌上**各打到局末
（4 家都用当前策略），用 GRP 的名次期望变化作为这个动作的价值。两个候选之间的差异主要来自动作本身。

**无偏**：录下来的对局本身就是「给定决策者观测时隐藏状态」的一个真实样本，所以在真实世界里 rollout
得到的候选价值，是「给定观测时该动作价值」的无偏样本。策略的输入里没有任何隐藏信息，只有标签用到了真实世界。

**降方差**：
* 共同随机数：同一个 rollout 编号的所有候选，每一步每个座位用同一组 Gumbel 噪声；
* 配对差分：优势 = 候选价值 − 先验加权平均，标准误按配对差算；
* 收缩：训练时用 `A·A²/(A² + c·se²)`，噪声大的标签自动趋近于 0（不改变策略）。

## 流程

```
label  记录的对局（自对弈 / 老师对局 / 人类 mjai 牌谱都行：牌山从完整牌谱重建，没摸到的牌随机洗）
       → 找策略拿不准的决策（top1 < 0.95，且至少 2 个动作概率 ≥ 0.03）：默认只标立直、副露和押引
         （有对手立直时的打牌）
       → 每个候选打 rollouts 次到局末，所有决策的所有 rollout 同步推进，每一步一次大批量前向
       → 压缩 .npz 分片（obs 用 float16）
train  在候选集合上，目标分布 = π_old(a)·exp(A(a)/τ)，用交叉熵蒸馏进策略；
       对起始网络的 KL 锚定保持其它动作分布不乱动；EMA
loop   当前 EMA 网络自对弈 → 标注 → 训练（保留最近 N 轮的标签），可中断续跑，定期对固定对手评估并保存 best.pth
```

## 用法（在 `mortal` 目录）

```bash
# 1) 给已有对局打标签（例如 gen-teacher 生成的老师对局；强烈建议给 GRP）
python -m hikari.prism label --ckpt runs/hikari_4090/best.pth --grp runs/hikari_4090/grp.pth \
    --logs runs/hikari_4090/teacher --out runs/prism/labels --rollouts 8 --top-k 3
# 2) 蒸馏
python -m hikari.prism train --ckpt runs/hikari_4090/best.pth --labels runs/prism/labels \
    --out runs/prism/prism.pth --epochs 2 --lr 1e-5 --tau 0.5
# 3) 或者直接循环
python -m hikari.prism loop --ckpt runs/hikari_4090/best.pth --grp runs/hikari_4090/grp.pth \
    --out runs/prism --games 64 --rollouts 8 --eval-opponent mortal:D:/majhongai/models/zeus.pth
```

也可以直接从 Mortal 权重开始：把 `--ckpt` 换成 `--mortal D:/majhongai/models/zeus.pth`。

主要参数：
* `--rollouts`（每个候选打几次，默认 8）、`--top-k`（默认 3）、`--trigger`、`--min-prob`、`--discards danger|all|none`（默认 `danger`：立直、副露总是标注，打牌只在有对手立直时标注，即押引）；
* `--max-depth N`：走 N 步后用价值头估值，快一个数量级，但只适合价值头训练过、并且给了 `--grp` 的权重；
* `--max-sims`：同时在跑的 rollout 数（显存 / 内存上限；结束的会立刻补新的）；
* `--tau`：优势的温度，单位与效用相同。用 GRP 名次分 `[6,3,0,-9]` 时 0.5 左右；不给 `--grp` 时效用是千点，建议 `--tau 2`；
* `--anchor-kl`：对起始网络的 KL 权重（默认 0.1）；`--player-names`：只标注这些名字的座位。

`metrics.jsonl` 里记录每轮的生成、标注、训练耗时，以及 `target_moved`（标签改变了多少比例的首选动作）
和 `target_agree`（训练后策略和标签首选一致的比例）。

### 为什么默认只标立直 / 副露 / 押引

开源实证（来自另一个调研线程）：TanyaoDojo 用反事实 rollout 做诊断，和强 AI 的差距集中在押引（约 −0.15）
和立直判断（约 −0.18），普通打牌几乎为 0；LLM_Mahjong 在 2M 参数小模型上把反事实优势用在所有决策上，
没有显著提升。所以默认把 rollout 预算集中在这三类决策上。注意 rollout 的延续本身是多步的
（后续每一步都由策略打到局末），所以「先押一张、之后再弃和」这类多步结果是包含在标签里的；需要更多分支时调大 `--rollouts`。

## 与其它部分的关系

* 和 ACH 自对弈互补：ACH 从「整局结果」学，Prism 从「同一牌山上的配对比较」学，噪声小得多，适合在关键决策上精修。
  `prism_loss(...)` 是独立函数，以后可以作为辅助损失直接加进 `train.py` 的自对弈步骤。
* 和推理时搜索的区别：搜索在实战时从信念头采样世界；Prism 在训练时用真实世界，把搜索的收益摊销进网络，实战不增加延迟。
* Epsilon-Prism 另有「运の精算」（按摸牌等事件做控制变量修正）进一步降方差，这里还没做，是下一步可加的。

## 测试

`python -m pytest hikari/test_prism.py -q`（CPU 约 3 分钟）：从完整牌谱重建牌山并重放，在 5 个含大量吃碰杠立直的
随机局上每个决策的观测逐位一致；相同候选在共同随机数下 rollout 结果完全相同；损失的方向和收缩；真实 arena
对局上的标注 + 训练（损失下降）；CLI 的 label / train / loop（含续跑）。
