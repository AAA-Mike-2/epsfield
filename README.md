# ε-Field: Event-Triggered Precision Field

> A multimodal architecture that breaks the "ViT encoder + LLM stitching" paradigm: no vision encoder, no LLM backbone, no cross-modal projection layer. Multimodal inference is a **sparse event-driven inference process governed by a learnable precision field**.

This repository is a **proposal document** (no implementation code). All numbers are toy-level self-checks used to support falsifiability; they are not real training results.

---

## 0. One sentence

A set of **layered latent fields Z** is the only shared state; modalities interact with it only through **prediction-error events**. Modality decoders G_m reconstruct observations o_m from Z, the precision field Π_{m,l}=1/σ²_{m,l} weights each modality's residual, and only modalities whose weighted error exceeds a threshold trigger one update of Z by a shared recurrent kernel. Inference is "iteration driven by error events".

## 1. Architecture

| Component | Role | Key design |
|---|---|---|
| Layered latent field Z | The only shared state | No modality-specific latents; modalities interact only through Z |
| Modality decoders G_m | Predict each modality from Z | Predict o_m layer by layer; text via categorical distribution p_θ |
| Precision field Π_{m,l} | Reliability weight per modality × layer | **Π=1/σ²**, explicit heteroscedastic variance head, energy includes a log σ² term and a lower bound |
| Event router | Decides which modalities update | Trigger when ‖ε_{m,l}‖>τ, ε=Π·d; d is squared error or KL |
| Shared recurrent kernel F_θ | Parameter-shared iterative update | Z_{t+1}=Z_t−ηM_θ(Z_t)∇E_θ\|_S, M symmetric positive definite, E a scalar potential |

**Energy**:

E_θ(Z) = ½‖Z‖² + Σ_m [ ½Π_m d_m(o_m, G_m(Z)) − ½log Π_m ]

**Event routing**: ε_{m,l} = Π_{m,l} · d_{m,l}; modality m joins the gradient update at layer l when ‖ε_{m,l}‖ > τ.

**Halting**: PonderNet-style learned halting.

**Why this is not ViT+LLM stitching**: no modality-specific encoder compressing input into tokens; no autoregressive language-model backbone; no adapter projecting visual tokens into an LLM's vocabulary space. All modalities share the same latent field and the same recurrent kernel; modality differences live only in decoders G_m and precisions Π_m.

## 2. Training objective

L = Σ_m clamped modality likelihood + β·KL(q(Z)‖p(Z)) + γ·Σ‖ε‖·1[event] + λ·I_IB(o; Z)

- Clamped modality likelihood: gradients flow only through triggered modalities (untriggered modalities are treated as already satisfying constraints).
- KL term: keeps the latent posterior near the prior.
- Event cost γ: charges for the number of events, preventing Π from inflating to trigger too many events.
- Information-bottleneck term λ: suppresses memorization of modality-irrelevant information in Z.

## 3. Three theoretical pillars and their boundaries

### 3.1 Dense fixed-point equivalence (convex case)

If E_θ is L-smooth and μ-strongly convex and η<2/L, the weighted gradient of untriggered modalities is truncated by τ, so the event trajectory converges to an O(kτ/μ) neighborhood of the dense fixed point; as τ→0 it degenerates to dense inference. Counterexample: a rotation-only kernel with no fixed point (B=[[0,0.9],[−0.9,0]]) violates the condition, so potential parameterization is required.

### 3.2 Trigger statistic for discrete modalities: Fisher reducible error

Cross-entropy has an irreducible floor; thresholding CE directly makes events never fire. Use instead the Fisher-metric reducible error:

ρ = √(gᵀ F⁺ g)

The pseudoinverse F⁺ is mandatory. Numerical check: under reparameterization z'=Bz, ρ is invariant (6.258448992215622→6.258448992215612), while ‖F⁻¹g‖ changes from 5.220 to 19.582. When F is near-singular, add a null-space guard ‖g⊥‖ (decompose g=g∥+g⊥).

### 3.3 Precision does not collapse

Without the log term, gradient descent pushes Π to 0 and all events vanish. Toy check (d=[0.8,2.5], η=0.05, 2000 steps): free Π collapses from [1,1] to [1e-12,1e-12] with 0 events; adding the heteroscedastic log term converges to 1/d=[1.25,0.4]. Events depend only on the ordering of {logΠ_m+log d_m}, so only K−1 log-ratios need to be learned, anchored by calibration-set residual variance (500 samples give [4.268,0.389] vs. true [4.0,0.391]).

### 3.4 Non-convex extension (PL condition)

If E satisfies Polyak–Łojasiewicz with η≤1/L: on an event step E⁺−E*≤(1−ημ)(E−E*); on a non-event step ‖∇E‖≤τ implies E−E*≤τ²/(2μ). Hence E_K−E* ≤ max{(1−ημ)^K Δ0, τ²/(2μ)} — only an O(τ²/μ) neighborhood, not O(kτ/μ). Double-well toy E=½(z²−1)², z0=0.01, η=0.05: with τ=1e-3, after 4000 steps E=4.97e-7 (bound 5e-7 holds); with τ=0.01, |g(0.01)|=0.009999 does not exceed the threshold → 0 events and it stalls at E=0.5 (too large a threshold prevents startup). Annealed τ_k=τ0(1−ημ)^{k/2} reaches E=1.6e-12 in 400 steps (220 events).

### 3.5 Expressivity tax of the potential kernel

A one-step kernel J=−ηMH (M SPD) has purely real eigenvalues; a standard cross-modal attention Jacobian has complex eigenvalues (n=4, d=6: 3 pairs, max|imag|=0.0995), and the best one-step symmetric approximation has residual 0.695. k-step iteration can produce complex spectra, but shared-M/η k-step fits show no held-out Jacobian gain (0.359/0.357/0.357); zero residual is an over-parameterization artifact. Conclusion: keep the potential as an inductive bias, allow k-step iteration or augmented state, and run shared-M, η k-step ablations in experiments.

### 3.6 Binding capacity (open)

With a single shared vector Z and a **linear** readout, recovering n objects each with 16 attribute pairs needs d≥16ⁿ (d=256 still gives only ~0.48–0.645 accuracy). Slot-wise latents (16 dims per slot) decode perfectly. With a nonlinear random-feature decoder, however, a single vector d=8 recovers 1.000 — but this is on 256 training configurations with no held-out split, so it may be memorization. Verdict: linear-probe failure is not an architecture defect, and single-vector binding is not yet solved; test unseen attribute combinations, swapping/recombination, n>2 extrapolation, and parameter/FLOP-matched single-vector MLP vs. slot models before choosing.

## 4. Falsifiable predictions

- **P1**: At equal event count, ρ-triggered updates improve KL more than CE- or ‖g‖-triggered updates.
- **P2**: Under invertible reparameterization, the trigger sequence of ρ is invariant while that of ‖F⁻¹g‖ changes.
- **P3**: Free Π without anchoring collapses to zero; frozen statistical precision plus rank calibration preserves compute savings under heterogeneous noise.
- **P4**: On the 50%-missing-modality subset, precision-weighted triggering beats per-position MLP gating by ≥1.5 CIDEr with non-overlapping bootstrap CIs.
- **P5**: If routing uses only discrete-token residuals without logit-level routing, trigger localization AUC is near chance under staircase residuals.

## 5. Minimal discriminative experiment

Synthetic image-text bimodal task, ~100M parameters, four variants matched in parameters / FLOPs / event count:
1. Precision-weighted event routing (ε-Field)
2. Fixed steps + PonderNet halting
3. Fixed event-rate top-k
4. Random sparsity (same-sparsity mask)

Red-team add-on: on the synchronized bimodal synthetic task, perturb only modality A at a designated step t so that ‖Πd_A‖ crosses τ. Metrics: trigger-localization AUC, error decrease per event on the perturbed modality, cross-modal gain, and counterfactual damage from skipping the triggered event. Verdict: only if event routing's localization and causal damage significantly exceed the other three arms, and the gain scales with "event count" rather than "depth", does this support event adaptivity; if fixed event-rate reproduces it, it is merely a fixed budget.

## 6. Boundary with existing work

Not claimed: shared latents + modality decoders (MUNITE, arXiv:2610.09866); shared-weight iteration + learned halting (Universal Transformers, arXiv:1807.03819; PonderNet, arXiv:2107.05407); recurrent latent computation (dLoop, arXiv:2611.26275; SST V2, arXiv:2605.00206); native unified understanding-generation (SenseNova-U1, arXiv:2605.12500); energy-based inference (EBT, arXiv:2507.02092). Claimed only: **precision-weighted cross-modal prediction-error-triggered sparse event inference protocol**.

Precision-weighting context: Kendall & Gal 2017; Kirchdorfer et al. IJCV 2026 (UW-SO); Reliability-aware PoE arXiv:2610.29621.

## 7. Status and limitations

- All numbers are toy-level (d=8 linear Gaussian + softmax head, single seed); no real multimodal training.
- The symmetric constraint of the potential kernel, local minima in the non-convex case, and trigger stickiness under staircase residuals of discrete tokens are all untested on real tasks.
- Next: run the four-variant discriminative experiment in Section 5.

## Contents

- `README.md` — this document, full proposal (English main, Chinese supplement below).
- `docs/verification.md` — toy-level numerical self-check records.

## License

CC BY 4.0 (proposal text).

---

# 中文补充版（Chinese Supplement）

## 0. 一句话

用一组**分层隐场 Z** 作为唯一共享状态，各模态只通过**预测误差事件**与它交互：模态解码器 G_m 从 Z 重建模态观测 o_m，精度场 Π_{m,l}=1/σ²_{m,l} 加权各模态残差，误差超过阈值的模态才触发一次共享循环核更新 Z。推理即"误差事件驱动的迭代"。

## 1. 架构

| 组件 | 作用 | 关键设计 |
|---|---|---|
| 分层隐场 Z | 唯一共享状态 | 无模态专属潜变量；模态间只通过 Z 交互 |
| 模态解码器 G_m | 从 Z 预测各模态 | 逐层预测 o_m；文本用分类分布 p_θ |
| 精度场 Π_{m,l} | 模态×层级的可靠性权重 | **Π=1/σ²**，显式异方差方差头，能量含 log σ² 项并设下界 |
| 事件路由器 | 决定哪些模态参与更新 | 触发量 ‖ε_{m,l}‖>τ，ε=Π·d；d 为平方误差或 KL |
| 共享循环核 F_θ | 参数共享的迭代更新 | Z_{t+1}=Z_t−ηM_θ(Z_t)∇E_θ\|_S，M 对称正定，E 为标量势 |

**能量**：E_θ(Z) = ½‖Z‖² + Σ_m [ ½Π_m d_m(o_m, G_m(Z)) − ½log Π_m ]

**事件路由**：ε_{m,l} = Π_{m,l} · d_{m,l}，当 ‖ε_{m,l}‖ > τ 时模态 m 在第 l 层参与梯度更新。

**停机**：PonderNet 式学习停机。

**为什么不是 ViT+LLM 拼接**：没有模态专属编码器把输入压成 token；没有语言模型自回归主干；没有把视觉 token 投影进 LLM 词表空间的适配层。所有模态共享同一隐场与同一循环核，模态差异只体现在解码器 G_m 与精度 Π_m。

## 2. 训练目标

L = Σ_m 钳制模态似然 + β·KL(q(Z)‖p(Z)) + γ·Σ‖ε‖·1[event] + λ·I_IB(o; Z)

- 钳制模态似然：只对被触发模态回传梯度（未触发模态视为已满足约束）。
- KL 项：约束隐场后验接近先验。
- 事件代价项 γ：对事件数计费，防止 Π 被推大以触发过多事件。
- 信息瓶颈项 λ：抑制 Z 记忆无关模态信息。

## 3. 三条理论支柱与边界

### 3.1 稠密不动点等价（凸情形）

E_θ 为 L-光滑 μ-强凸，η<2/L，则未触发模态的加权梯度被 τ 截断，事件轨迹收敛到稠密不动点的 O(kτ/μ) 邻域；τ→0 退化为稠密推断。反例：只有旋转无不动点的核（B=[[0,0.9],[−0.9,0]]）不满足，必须势函数参数化。

### 3.2 离散模态的触发量：Fisher 可约误差

交叉熵有不可约地板，直接对 CE 设阈值会让事件永不触发。改用 Fisher 度量的可约误差 ρ=√(gᵀ F⁺ g)，必须用伪逆 F⁺。数值验证：重参数化 z'=Bz 下 ρ 不变（6.258448992215622→6.258448992215612），而 ‖F⁻¹g‖ 从 5.220 变到 19.582。近奇异 F 时再配零空间守门 ‖g⊥‖（分解 g=g∥+g⊥）。

### 3.3 精度不塌缩

无 log 项的 Π 会被梯度推向 0、事件全部消失。玩具实测（d=[0.8,2.5]，η=0.05，2000 步）：自由 Π 从 [1,1] 塌到 [1e-12,1e-12]，事件数 0；加异方差 log 项后收敛到 1/d=[1.25,0.4]。事件只依赖 {logΠ_m+log d_m} 的排序，故只需学 K−1 个对数比值，并用校准集残差方差锚定（500 样本估计 [4.268,0.389] 对真值 [4.0,0.391]）。

### 3.4 非凸推广（PL 条件）

若 E 满足 Polyak–Łojasiewicz，η≤1/L：事件步 E⁺−E*≤(1−ημ)(E−E*)；非事件步 ‖∇E‖≤τ ⇒ E−E*≤τ²/(2μ)。故 E_K−E* ≤ max{(1−ημ)^K Δ0, τ²/(2μ)}，只是 O(τ²/μ) 邻域，不是 O(kτ/μ)。双井玩具 E=½(z²−1)²、z0=0.01、η=0.05：τ=1e-3 时 4000 步后 E=4.97e-7（界 5e-7 成立）；τ=0.01 时 |g(0.01)|=0.009999 未超阈值 → 0 次事件、停在 E=0.5（阈值过大会不启动）。退火 τ_k=τ0(1−ημ)^{k/2} 后 400 步 E=1.6e-12（220 次事件）。

### 3.5 势函数核的表达力税

单步核 J=−ηMH（M 对称正定）特征值全实；标准跨模态注意力雅可比有复特征值（n=4,d=6 时 3 对，max|imag|=0.0995），单步最佳对称近似残差 0.695。k 步迭代可产生复谱，但共享 M/η 的 k 步拟合在留出 Jacobian 上无增益（0.359/0.357/0.357），零残差是过参数化假象。结论：保留势函数作归纳偏置，允许 k 步迭代或增广状态，实验须做共享 M、η 的 k 步消融。

### 3.6 绑定容量（未决）

单一共享向量 Z 配**线性**读出时，恢复 n 个物体（每个 16 种属性对）需 d≥16ⁿ（d=256 时准确率仅 ~0.48–0.645）；槽位化（每槽 16 维）线性解码完美。但用非线性随机特征解码器时，单向量 d=8 即可恢复 1.000——然而这是 256 个训练配置、无留出划分，可能是记忆。结论：线性探针失败不是架构缺陷，单向量绑定也未被证明解决；需在未见属性组合、交换/重组、n>2 外推、参数/算力匹配的单向量 MLP vs 槽位模型上比较后再定。

## 4. 可证伪预测

- **P1**：同事件数下，ρ 触发的 KL 改善优于 CE 与 ‖g‖ 触发。
- **P2**：可逆重参数化后 ρ 的触发序列不变，‖F⁻¹g‖ 的会变。
- **P3**：无锚定的自由 Π 在训练中塌缩至零；冻结统计精度+秩校准可保留异质噪声下的算力节省。
- **P4**：精度加权触发在模态缺失 50% 子集上，CIDEr 高于逐位置 MLP 门控 ≥1.5 分且 bootstrap CI 不重叠。
- **P5**：若只在离散 token 残差上路由、无 logit 级路由，阶梯残差下触发定位 AUC 接近随机。

## 5. 最小判别实验

合成图文双模态，~100M 参数，四变体同参数量/FLOPs/事件数：
1. 精度加权事件路由（ε-Field）
2. 固定步数 + PonderNet 早停
3. 固定事件率 top-k
4. 随机稀疏（同稀疏度掩码）

另加红队设计：同步双模态合成任务，指定步 t 只扰动模态 A 使 ‖Πd_A‖ 越过 τ；指标为触发定位 AUC、被扰动模态单位事件误差下降、跨模态增益、跳过触发事件的反事实损伤。判定：只有事件路由的触发定位与因果损伤显著高于其余三臂，且增益随"事件数"而非"深度"变化，才支持事件自适应；若固定事件率可复现，则只是固定预算。

## 6. 与现有工作的边界

不主张：共享潜变量+模态解码器（MUNITE, arXiv:2610.09866）；共享权重迭代+学习停机（Universal Transformers, arXiv:1807.03819；PonderNet, arXiv:2107.05407）；循环潜计算（dLoop, arXiv:2611.26275；SST V2, arXiv:2605.00206）；原生统一理解生成（SenseNova-U1, arXiv:2605.12500）；能量基推理（EBT, arXiv:2507.02092）。只主张：**精度加权跨模态预测误差触发的稀疏事件推断协议**。

精度加权相关：Kendall & Gal 2017；Kirchdorfer et al. IJCV 2026 (UW-SO)；Reliability-aware PoE arXiv:2610.29621。

## 7. 状态与局限

- 所有数值均为玩具级（d=8 线性高斯+softmax 头、单次种子），未做真实多模态训练。
- 势函数核的对称约束、非凸情形的局部极小问题、离散 token 阶梯残差的触发粘滞均未在真实任务上验证。
- 下一步：先跑第 5 节四变体判别实验。

## 许可

CC BY 4.0（方案文本）。
