# 阶段二 Teacher-MERT 蒸馏设计

> 状态：**已实施，待 CUDA/genmusic 环境验证。** 本文定义 MERT-bridge 路线的阶段二训练目标与实现边界。

## 1. 意图

本项目的主线不是让“中性文本 + VA”的学生单纯回归参考音频，而是让它替代带情绪词的文本条件：在相同音乐 token 上下文下，学生应表现得像情绪文本教师。

因此，阶段二的 MERT 项应是 **Student—Teacher MERT-space distillation**，而不是 Student—GT-audio-MERT regression。

这与 EmotiCrafter 的基本训练意图一致：使用中性 prompt 和 VA 构造情绪化条件，并使其逼近对应情绪 prompt 所代表的条件行为。这里不直接回归 T5 条件特征，也不在训练期采样、解码教师音频；而是使用经阶段一标定的 Bridge，在 MusicGen 隐藏状态的 MERT 坐标中进行师生对齐。

## 2. 记号与已有阶段一

- `x`：GT 音频；`y = EnCodec(x)`：GT 音频 token；
- `Z = normalize(MERT(x))`：按窗口池化、以训练集统计量归一化的 GT MERT 特征；
- `E_e`、`E_n`：情绪文本和中性文本经冻结 T5 得到的条件；
- `H_t = MusicGen(y, E_e).hidden`：情绪教师隐藏状态；
- `E_s = VAAdapter(E_n, VA)`，`H_s = MusicGen(y, E_s).hidden`：学生条件及其隐藏状态；
- `B`：将 MusicGen 隐藏状态映射到按物理时间窗口对齐的 MERT 坐标的 Bridge；
- `d`：有效窗口上的加权 Smooth L1 与余弦距离之和。

阶段一保持不变：冻结 MusicGen、T5、EnCodec 和 MERT，仅训练 Bridge：

\[
\mathcal L_{\mathrm{bridge}}=d(B(H_t),Z)
\]

这一步的作用是给 `B` 一个真实音频表征锚点，使 `B(H)` 的坐标具有 MERT 语义，而不是任意的可学习投影。

## 3. 当前实现的问题

当前阶段二为：

\[
\mathcal L_{\mathrm{stage2,current}}
=\operatorname{CE}(z_s,y)+\lambda_{\mathrm{mert}}d(B(H_s),Z)
\]

它将学生隐藏状态对齐到 GT 音频的 MERT 特征。该目标对真实音乐表征有直接监督，但阶段二不运行情绪教师，因此没有显式的“中性文本 + VA 应接近情绪文本条件”的蒸馏信号。

这一形式应作为 LARA-style 的 GT-MERT 对照，而不应作为本项目行为蒸馏主方法的阶段二目标。

## 4. 已确认的阶段二目标

阶段二冻结情绪教师、MusicGen、T5 和 Bridge，只训练 VA Adapter。MERT 编码器不参与阶段二；教师与学生共享真实 token 上下文 `y`，并以共同有效位置进入 Bridge：

\[
\hat Z_t=B(H_t),\qquad\hat Z_s=B(H_s)
\]

\[
\boxed{
\mathcal L_{\mathrm{stage2}}
=\operatorname{CE}(z_s,y)
+\lambda_{\mathrm{mert}}d\bigl(\hat Z_s,\operatorname{sg}[\hat Z_t]\bigr)
}
\]

`sg` 表示停止梯度。教师及 Bridge 不接收梯度；MERT 蒸馏项的梯度经学生 Bridge 输入和冻结 MusicGen 回传，最终只更新 VA Adapter。

两项职责是：

| 项 | 作用 | 监督来源 |
| --- | --- | --- |
| `CE(z_s, y)` | 保留对真实音乐 token 的预测能力 | GT EnCodec token |
| `d(B(H_s), sg(B(H_t)))` | 令中性文本 + VA 的隐藏表征逼近情绪 prompt 教师 | 冻结教师的 MERT-space 投影 |

GT 音频并未从训练中消失：它通过 token CE 约束学生，也通过阶段一 Bridge 校准定义 MERT 坐标。只是 GT MERT 特征 `Z` 不再直接作为阶段二 MERT 损失 target。

## 5. 术语边界

`B(H_t)` 应称为“教师的 MERT-space 投影”或“教师表征目标”，**不能**称为“教师生成音频的 MERT 特征”。

训练不会采样教师音频后再送入 MERT：这会引入采样随机性、极高开销且不具备当前链路所需的可微路径。这里的师生比较发生在共享真实 token 上下文下的隐藏状态层面。

EmotiCrafter 直接对齐的是中性+VA 映射后的 prompt 特征与情绪 prompt 特征；本设计使用 `B(H_s)` 对齐 `B(H_t)`，因而是其“条件行为靠近教师”思想在 MusicGen 隐藏表征层的实现，而不是原论文损失的逐项复现。

## 6. 已实施的修改

### 6.1 `emusic/engine.py`

修改 `student_mert_losses`：

1. 在 `torch.no_grad()` 下，使用 `batch["emotional"]` 和 `return_hidden=True` 运行教师，得到 teacher logits mask 与 `H_t`。
2. 保持现有“中性文本 + VA Adapter”学生前向，得到 `z_s` 与 `H_s`。
3. 构造共同的有效 token mask：
   `student.mask & teacher.mask & batch["valid_mask"]`；教师和学生送入 Bridge 时均使用该 mask。
4. 计算 `teacher_projection = B(H_t).detach()` 与 `student_projection = B(H_s)`。
5. Bridge 对教师和学生分别返回时间窗口 mask；在二者的交集上计算 `mert_alignment_loss(student_projection, teacher_projection, ...)`。这个 mask 已由 `valid_steps`、`valid_seconds` 和 Bridge checkpoint 中的物理窗口规则派生，不再依赖 GT MERT feature cache。
6. 返回 `ce`、`mert_teacher`、各自 Smooth L1/余弦分量、有效 token/window 计数和总损失。

即使 `B` 已被冻结，也要对教师投影显式 `detach()`，使 target 的语义和梯度边界可读。

### 6.2 `scripts/train_va_mert.py`

- 阶段二每个 batch 增加一次冻结教师前向；训练和验证使用同一个目标函数。
- 阶段二不再需要加载 `LocalMERT`、MERT feature cache 或将 GT MERT 特征加入 batch，因为 `Z` 只在阶段一使用。
- 仍读取并验证 Bridge checkpoint 的 MERT 配置、窗口规格和 Bridge 身份，确保 `B(H_t)` 与 `B(H_s)` 使用同一已标定坐标；阶段二无需实例化 `MERTNormalizer`。
- 训练日志、`history.json` 与 checkpoint 记录 `ce`、`mert_teacher`、Smooth L1、cosine、总损失、有效 token 和窗口数。

### 6.3 配置与 checkpoint

- `mert_training.lambda_mert` 保留其字段名，但语义改为 Teacher-MERT 蒸馏权重；默认值仍从 `1.0` 开始做 smoke test，不能宣称已优化。
- 在 `MERT_ARCHITECTURE` 或 checkpoint `objective` 字段中标识 `ce_plus_teacher_mert_v1`，使原 GT-MERT 阶段二 checkpoint 不可被静默恢复。
- 配置校验继续要求 `lambda_mert >= 0`；本方法要求它在正式训练时为正值。`lambda_mert=0` 仅用于 token-CE 消融。

### 6.4 文档与论文图

- 更新 README、MERT-bridge 设计说明与论文方法图：阶段二应画出情绪教师和学生两条分支经同一冻结 Bridge 后的 MERT-space 对齐，以及 Student—GT token CE。
- 推理图保持不变：仅 T5、VA Adapter、MusicGen 和 EnCodec 解码器参与生成。

## 7. 必要验证与实验

自动化测试至少覆盖：

1. 阶段二教师、Bridge 与 MusicGen 参数均无梯度；VA Adapter 的 V/A 编码器和输出投影有梯度。
2. Student—Teacher MERT 损失忽略由短音频、padding 或无效 token 产生的无效 Bridge 窗口；阶段二没有 GT MERT 特征，因此不再定义“NaN MERT target 窗口”行为。
3. 教师与学生使用相同有效 token mask 进入 Bridge。
4. 在 mock 设定下，教师和学生投影相同时 Teacher-MERT 损失为零（或数值容差内为零）。
5. 原 GT-MERT adapter checkpoint 因 objective 标识不匹配而拒绝恢复。

至少进行以下受控消融，保持 splits、Bridge checkpoint、随机种子和生成设置一致：

| 组别 | Token CE | Teacher-MERT | 用途 |
| --- | ---: | ---: | --- |
| A | ✓ | — | token-only 对照 |
| B | ✓ | ✓ | 已确认主方法 |
| C | ✓ | —（GT-MERT 替代） | 旧的 LARA-style GT-MERT 对照 |
| D | ✓ | ✓ + logits KL | 验证 MERT-space 蒸馏是否补充直接行为蒸馏 |

组 C 使用改动前、固定 commit 的 GT-MERT 训练器或已产出的 checkpoint 作为对照，不要求此次 Teacher-MERT 修改同时保留一条可配置的 GT-MERT 代码路径。组 D 不属于本次实现范围；若后续决定运行，需单独设计 KL 的权重、温度和日志字段后再实施。

除 held-out CE、Teacher-MERT 损失外，应评估固定 prompt/seed 的 VA 网格，正确/置零/打乱 VA 对照，以及独立情绪预测器或配对听评。损失下降不能单独证明连续 VA 控制有效。

## 8. 非目标

- 阶段二不把 Student—GT MERT 作为默认损失，也不与 Teacher-MERT 叠加。
- 阶段二不采样或解码教师/学生音频，不将生成音频输入 MERT。
- 本设计不自动加入 teacher-logit KL；它只作为消融 `D` 的候选，以检验其是否能补充 MERT-space 蒸馏。
- 本设计不直接复现 EmotiCrafter 的 prompt-feature regression；若需该路线，应独立设计 `E_s` 对 `E_e` 的条件空间损失与残差缩放策略。
