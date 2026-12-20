# 时间对齐 MERT Bridge：设计提案

> 状态：**提案，尚未实施。** 本文定义对现有 `MERTBridge` 的架构替换；不更改 VA 控制模块、MERT 特征缓存格式、训练损失或推理路径。

## 1. 意图

当前 Bridge 将 MusicGen 的隐藏状态映射到按 5 秒窗口池化的 MERT 特征。它只有一次全局 query cross-attention：每个输出窗口 query 都可读取整段 MusicGen 时间序列。这个结构很轻，但没有把“第 `i` 个输出对应第 `i` 个 MERT 时间窗”的已知时间关系直接编码进模型。

本提案将 Bridge 改为**先按 MERT 窗口进行局部、时间对齐的汇聚，再在窗口序列上做轻量全局时序融合**。目标是让输出窗口先具有可解释的局部来源，再学习跨窗口的情绪、编配和动态变化；并避免为增加表达能力而盲目堆叠全局 cross-attention。

这是一项训练期监督模块的改动。生成时仍只使用 T5、VA Adapter、MusicGen 和 EnCodec 解码器；MERT 与 Bridge 不进入推理图。

## 2. 当前实现与问题边界

现有 `MERTBridge` 接收对齐的 MusicGen 隐状态 `H ∈ R^(B×K×T×D_lm)` 与有效位置 mask：

1. 在 codebook 维 `K` 上做 masked mean，得到 `[B, T, D_lm]`；
2. `LayerNorm + Linear(D_lm → 512)`；
3. `N` 个可学习 query 一次性对整个时间序列做单层、8-head cross-attention；
4. `LayerNorm + Linear(512 → D_mert)`，输出 `[B, N, D_mert]`。

默认的 30 秒输入和 5 秒 MERT 窗口给出 `N=6`。MERT target 已经是同一音频、同一时间划分得到的 `[B, 6, D_mert]`，但当前 query 与时间窗之间只靠训练自行建立对应关系。

本提案不认为全局 query cross-attention 错误；它的限制是，在当前约 1,000 首音乐的训练规模下，这种关系缺少直接的时间归纳偏置，也难以诊断每个窗口的监督是否确实来自对应音乐片段。

## 3. 目标与非目标

### 目标

- 保留每个 MERT 窗口与同一时间段 MusicGen 隐状态的明确、一阶对应关系。
- 在六个窗口之间保留有限的全局信息交换能力，用于刻画跨段情绪和音乐结构变化。
- 维持现有两阶段训练语义：先训练 Bridge，再冻结它训练 VA Adapter。
- 保持已有 MERT target、训练集归一化、Smooth L1 + cosine 损失和有效窗口 mask 的定义。
- 让深度成为显式、可消融的配置，而非隐含在新模块中。

### 非目标

- 不复制 LARA-Gen 的 Proxy Network；其 Transformer Decoder 仅是相关先例，不是实现约束。
- 不改动 `VATextAdapter`、情绪坐标表示、MusicGen 主干或生成 pipeline。
- 不在本改动中引入教师 MERT 项、teacher-logit KL 或生成音频穿过 MERT 的训练路径。
- 不将旧的一层 Bridge checkpoint 自动迁移到新结构。

## 4. 推荐架构：时间对齐汇聚 + 时序融合

设：

- `H ∈ R^(B×K×T×D_lm)`：按 codebook 和时间对齐的 MusicGen hidden states；
- `M_h ∈ {0,1}^(B×K×T)`：对应有效 token mask；
- `s`：`mert.window_seconds`，默认 5 秒；
- `N = ceil(duration / s)`：MERT 窗口数，默认 6；
- `H_b = 512`：Bridge hidden size；
- `D_mert`：由本地 MERT 模型决定的特征维度。

```text
H [B,K,T,D_lm]
  │
  ├─ codebook masked mean ──────────────────────────────► S [B,T,D_lm]
  │                                                        │
  │                                           LayerNorm + Linear(D_lm→H_b)
  │                                                        ▼
  │                                               X [B,T,H_b]
  │                                                        │
  └─ token 时间戳 / valid mask ──► 固定 5 秒窗口 masked pool
                                                           ▼
                                                 W [B,N,H_b], W_mask [B,N]
                                                           │
                                        TemporalFusionBlock × 2
                                     (window self-attention + FFN)
                                                           ▼
                                           LayerNorm + Linear(H_b→D_mert)
                                                           ▼
                                              M_hat [B,N,D_mert]
```

### 4.1 Codebook 汇聚

保持当前语义：对每一时间步，用 `M_h` 在 `K` 维进行 masked mean。只有至少一个有效 codebook 的时间步在结果序列中有效。

```text
S[b,t] = sum_k(M_h[b,k,t] * H[b,k,t]) / max(sum_k M_h[b,k,t], 1)
S_mask[b,t] = any_k M_h[b,k,t]
```

这一步不改变 AudioCraft 的 codebook pattern，也不把各 codebook 错当成独立音乐时间轴。

### 4.2 与 MERT 时间窗严格对齐的汇聚

MERT cache 已按物理秒数切分窗口；它是本设计的窗口边界真源。第 `i` 个窗口覆盖：

```text
[i * s, min((i + 1) * s, duration))
```

实现应抽取并由 MERT 特征提取和 Bridge 共同使用一个纯函数，将同一个物理时间区间映射到各自采样网格的帧范围：

```text
first = floor(start / valid_seconds * num_steps)
last  = ceil(end   / valid_seconds * num_steps)
range = [min(first, num_steps - 1), min(max(first + 1, last), num_steps))
```

`num_steps` 对 MERT 是 MERT feature frame 数，对 Bridge 是该样本的有效 MusicGen step 数；`valid_seconds` 必须来自缓存时在**重采样前**对源音频做的实际裁剪时长，并随 token feature payload 传入 batch。MERT 和 MusicGen 分支都从同一物理音频片段再各自重采样，不能用 padding 后的 30 秒长度、`row["duration"]` 的元数据近似值，或只按当前张量长度均分。这样两条路径共享相同的物理窗口 `[start, end)`，但各自保留其自然采样率和边界取整规则。

在 Bridge 的每个范围内对 `X` 进行 masked mean，得到 `W[:, i]`。`W_mask[:, i]` 由该窗口是否含至少一个有效 MusicGen 时间步确定；损失仍同时以缓存的 `mert_mask` 为准。

实现必须使用上述实际有效时长和批次的有效 token mask：短音频 padding 不得贡献任何池化结果或损失。对于不含有效音乐时间步的窗口，输出保持零并被 mask 排除。MERT 现有 `_window_pool` 应重构为调用该 helper 且数值结果不变；这不会改变 MERT cache schema 或重算既有 target。

这是一阶局部对应：第 `i` 个输出在进入时序融合前只能读取第 `i` 个 MERT 物理时间段的 MusicGen state。

### 4.3 `TemporalFusionBlock`

在 `N` 个窗口 token 上堆叠两个相同的 pre-norm 残差 block：

```text
U = mask(W + MultiheadSelfAttention(LayerNorm(W), key_padding_mask=~W_mask))
Y = mask(U + FFN(LayerNorm(U)))
```

其中 `FFN` 为 `H_b → 4H_b → H_b`，激活采用 GELU。自注意力使用 `num_heads=8`，并遵循与现有模块相同的全 padding 行保护和输出清零规则。

时间窗的位置由显式 window position embedding 提供，长度为 `N`。这不会取代固定窗口池化；它只让时序融合能区分开头、中段和结尾窗口。默认使用两层，是在小规模数据上保留全局建模能力和容量约束之间的工程起点，不是已经验证的最优深度。

原始全局 query cross-attention 不保留在 v1 设计中。原因是局部池化已经以更直接、可验证的方式提供了与目标窗口的时间对应；如未来出现“局部结构不足以表达全局主题”的证据，可新增一个带相对时间约束的局部—全局 cross-attention 变体作为独立消融，而不是在此版本中混入两个归纳偏置。

### 4.4 输出投影与损失

用 `LayerNorm(H_b) + Linear(H_b → D_mert)` 得到 `M_hat`。MERT target 仍以训练集拟合的均值/标准差归一化。

保持现有对齐损失：

```text
d(M_hat, M_target) = smooth_l1_weight · SmoothL1
                   + cosine_weight    · (1 - cosine_similarity)
```

仅在 `W_mask & mert_mask` 的有效窗口计算该损失。Bridge 阶段保持对情绪文本条件的 MusicGen hidden state 对齐 GT MERT；Adapter 阶段继续冻结 Bridge，对学生 hidden state 应用同一映射和目标定义。

## 5. 配置、版本与 checkpoint

建议为 Bridge 增加以下架构配置，和现有训练配置字段共存：

```json
"bridge": {
  "hidden_dim": 512,
  "num_heads": 8,
  "num_layers": 2,
  "ffn_multiplier": 4,
  "max_windows": 6,
  "dropout": 0.1,
  "temporal_alignment": "mert_window_pool"
}
```

`max_windows` 必须等于当前 `ceil(data.duration / mert.window_seconds)`；配置校验应在训练开始前拒绝不一致的设置。`dropout=0.1` 是本设计的默认正则化选择，属于实现者的建议起点，实验可将其设为 0 或在验证集上比较。

为获得实际 `valid_seconds`，冻结 T5/EnCodec token 的 `FeatureCache` payload 要增加该字段，并将其 cache schema identity 从 v1 升至 v2；旧 token cache 必须重新生成，不能假定 CSV 的时长字段等于实际解码、重采样和裁剪后的时长。MERT feature cache 的窗口语义和 payload 不变，无需因本改动重算；仅将其窗口索引计算重构为上述共享 helper，且应由测试证明输出 bitwise/数值等价。

新 Bridge checkpoint 应储存：

- `bridge_type: "temporal_mert_bridge_v2"`；
- 完整 Bridge settings；
- 由 duration、window_seconds、MusicGen frame rate 和 MERT feature identity 构成的时间对齐 identity；
- 现有 MERT normalizer、split identity、模型配置和训练状态。

载入时必须校验 `bridge_type` 与完整 settings。旧 checkpoint 没有该类型标记，必须给出清晰的不兼容错误并要求重新训练，而不能静默按名称或形状加载。最终 VA Adapter checkpoint 继续记录其 Bridge checkpoint 的不可变路径和 identity。

## 6. 验证要求

实施时至少增加以下自动化检查：

1. 给定具可辨识时间数值的 hidden states，窗口池化结果恰好等于相同物理时间窗的均值；Bridge 与 MERT 路径对同一 `(start, end, valid_seconds)` 使用相同的边界映射 helper。
2. 短音频、padding 和全 padding 行不会进入窗口均值、self-attention 或损失；无效输出保持零。
3. Bridge 输出形状为 `[B, N, D_mert]`，且 window position embedding 的长度检查有效。
4. Bridge 校准阶段只向 Bridge 写入梯度；Adapter 阶段只向 VA Adapter 写入梯度，Bridge、MusicGen、T5、EnCodec、MERT 均冻结。
5. 旧 Bridge checkpoint 和新 Bridge checkpoint 不能互相被静默加载。
6. `num_layers=1`、`2`、`3` 都可前向、反向并产生有限 loss；默认的两层配置具有预期参数数量。

真实 GPU 试验应固定数据 split、MERT checkpoint、种子、音频时长、损失权重和训练步数，至少比较：

| 组别 | 结构 | 用途 |
| --- | --- | --- |
| A | 当前单层全局 query Bridge | 现有基线 |
| B | 时间对齐池化 + 1 层 TemporalFusionBlock | 检验局部对齐本身 |
| C | 时间对齐池化 + 2 层 TemporalFusionBlock | 推荐候选 |
| D | 时间对齐池化 + 3 层 TemporalFusionBlock | 检验额外深度是否过拟合 |

选择不能只看 Bridge 的训练 loss。应依次报告 held-out Bridge MERT loss、第二阶段验证 CE/MERT、固定 prompt/seed VA 网格、置零 VA 与打乱 VA 对照，以及独立生成音频情绪评估或听评。

## 7. 实施顺序与未决边界

1. 将现有 Bridge 的 codebook/time 聚合拆成可单测的辅助函数；提取由 MERT 缓存和 Bridge 共用的物理时间窗—帧范围 helper，并把实际 `valid_seconds` 纳入 token feature payload/batch。
2. 实现 `TemporalFusionBlock` 和新 Bridge，增加配置和 checkpoint version guard。
3. 更新 Bridge 训练、Adapter 训练的加载校验和指标日志；不变更两阶段目标。
4. 先完成单 batch CUDA preflight，再依上述四组设计运行 Bridge 与下游 Adapter 消融。

本文明确的设计选择是“固定局部时间汇聚 + 两层窗口级时序融合”。是否在后续版本加入局部—全局 cross-attention，不属于本次实施范围，需由上述消融中发现局部结构的明确不足后再决定。
