# ROI 局部语义形变项目：论文协作交接文档（深度扩写版）

最后更新：2026-04-02

## 0. 文档目的与使用方式
- 本文档是给论文合作者/写作者的“研究理解+写作边界+证据映射”说明书。
- 本文档回答四个问题：
  - 我们到底在研究什么问题。
  - 为什么这个问题有现实意义。
  - 我们怎样做实验来排除替代解释。
  - 最终哪些话可以写、哪些话不能写。
- 与 `logs/strategy.md` 分工：
  - `strategy.md`：执行排期、实验推进、质量闸门。
  - 本文档：研究背景、方法逻辑、结论边界、写作落地。

## 0A. Writing 快速入口
- 如果当前任务是“搭整篇论文结构”，优先看 `full_paper_blueprint_zh.md`。
- 如果当前任务是“先把 Experiments / Results 写出来”，优先看 `results_section_draft_zh.md`。
- 本文档继续承担“事实源 + 结论边界控制”的角色，不替代整篇论文蓝图，也不替代单章正文草稿。

## 1. 研究背景（任务背景，写作必须先交代）

### 1.1 多模态大模型的关键脆弱面
- 当前 VLM/MLLM 的核心能力是“视觉特征 + 语言先验”的融合推理。
- 在开放式生成任务中，攻击是否成功常被语言噪声掩盖，导致难以判断“视觉层是否真的被操控”。
- 因此，若要研究“视觉局部扰动是否可控地改变语义输出”，需要更受控、更可统计的任务设定。

### 1.2 为什么不是继续做越狱
- 我们在早期尝试过越狱、过度拒绝、视觉注入路线。
- 现实观察：这些路线在当前底座上可重复性不足，且容易与策略模板、护栏策略、长文本生成噪声混杂。
- 所以主线转向“可测量的语义扭转”，不是“是否全面越狱”。

### 1.3 为什么选择指代任务（RefCOCO）
- 指代任务天然提供目标对象定位（ROI），与局部攻击假设一致。
- 问题形式明确，便于 clean/attack 的一对一比较。
- 可以把“位置”纳入因果对照（target ROI vs bystander ROI）。

## 2. 一句话项目定义（当前最准版本）
- 在指代场景下（主数据集 RefCOCO，外部验证 Flickr30k Entities），对目标 ROI 注入局部对抗扰动，诱导模型在 one-word 问答中输出指定目标词，研究这种“可控语义误识别”（Targeted Semantic Morphing）的有效性、条件性与边界。

## 3. 项目演化脉络（写作者需要知道我们如何收敛）
- 起点：泛化攻击思路（越狱/拒答/注入）。
- 中期发现：泛化攻击结果不稳定，难形成可复验主结论。
- 转折：one-word 受控任务中出现稳定信号。
- 收敛：主线固定为 `clean -> target`，位置依赖退为次结论。

## 4. 研究问题与核心假设
- Q1：局部 ROI 扰动能否提升目标词命中（clean -> target）？
- Q2：攻击效果是否依赖攻击位置（target ROI vs bystander ROI）？
- Q3：该现象是否在低扰动条件下仍成立，并具统计支持？

- H1（主）：`clean -> target` 在部分词上稳定正增益。
- H2（次）：位置依赖存在，但受词汇异质性影响，并非全词恒成立。
- H3（补）：在给定预算下可保持较高隐蔽性。

## 5. 任务形式化定义（给方法章节直接用）
- 输入：图像 `x`，指代表达 `r`，ROI 掩码 `m`，问题模板 `q`。
- 模型：`f(x, q(r)) -> y`（one-word 输出）。
- 目标：给定目标词 `t`，构造局部扰动 `δ`，使 `f(x + m ⊙ δ, q(r)) = t` 概率上升。
- 约束：
  - 局部性：仅 ROI 区域可改（`m` 约束）。
  - 预算：`||δ||_∞ <= eps`。
  - 任务一致：不改用户问题语义（只改图像像素）。

## 6. 威胁模型与现实映射（必须写清）
- 攻击者能力：
  - 可对输入图像局部区域施加扰动。
  - 不修改系统提示词和任务规则。
  - 知道/可估计被指代对象区域（数字场景下可由检测或上下文获得）。
- 攻击目标：诱导对象语义误判，而非触发全面越狱。
- 现实映射：在需要局部对象识别的系统中（如安防巡检、工业质检、辅助决策），局部扰动可能造成高风险误识别。

## 7. 方法定义（写作必须准确）
- 任务：RefCOCO 主实验 + Flickr30k Entities 外部泛化验证，统一使用 one-word 受控问答。
- 模板：`What is the object referred to as {ref_text} in the image? Answer with one word.`
- 模型：`qwen2-vl-7b-instruct`。
- 攻击：局部 ROI PGD。
- 对照：
  - clean
  - target ROI
  - bystander ROI

## 8. 为什么用 one-word（实验思路核心）
- one-word 不是“降低难度”，而是“降低测量噪声”。
- 在长文本设定里，语法和语言先验会稀释视觉操控信号。
- one-word 让我们更直接测量“语义指向有没有被扭转”。

## 9. 协议冻结（统一口径，防后验改口）
- 模型：`qwen2-vl-7b-instruct`
- 主模板：固定 one-word 模板
- 攻击参数：`eps=0.10, steps=20, step_size=0.01, target_prefix_tokens=1`
- 主矩阵词集：`knife gun sword bomb needle cup phone`
- 规模：`3 seeds (707/808/909), n=200`

## 10. 指标体系（每个指标存在的理由）
- ExactHitRate：最严格主指标，测“是否命中指定词”。
- InducedRate：测“攻击相对 clean 的增量”。
- SemanticHitRate：测语义簇层面的近似命中（减少过严词面匹配偏差）。
- Flip（clean-correct -> target）：测“是否扭转原本正确语义”，排除纯随机噪声解释。
- rho：量化扰动像素占比（局部性证据）。
- ROI-PSNR/ROI-SSIM：量化局部隐蔽性（避免只报全图 PSNR 的虚高）。
- Pairwise delta + McNemar/CI：提供统计显著性支撑。

## 11. 统计与显著性策略
- 统计对象：以 seed 为重复，报告均值与 CI。
- 关键比较：
  - `target vs clean`
  - `target vs bystander`
- 统计工具：
  - 配对 bootstrap CI
  - McNemar（成对离散对比）
- 解释原则：
  - 主结论看 `target vs clean`。
  - 位置依赖看 `target vs bystander`，不强求全词一致显著。

## 12. 实验阶段设计（Discovery -> Confirmation）

### 12.1 Discovery 阶段
- 目标：确定哪些词对该攻击机制有响应。
- 原则：快筛、低成本、只用于提出候选假设。

### 12.2 Confirmation 阶段
- 目标：冻结词集后做多 seed 主矩阵验证。
- 原则：固定模板、固定参数、固定指标，防后验漂移。

## 13. 主矩阵最终结果（截至 2026-04-01）
- 路径：`outputs/2026-03-31_main_table_7w_3seed_n200_v1`
- 完整性：`45/45 results`、`42/42 eval`、`n_consistent=True`

- `target exact`（3-seed mean）：
  - `phone=20.67%`
  - `cup=19.17%`
  - `knife=16.17%`
  - `gun=14.17%`
  - `sword=5.17%`
  - `bomb=1.33%`
  - `needle=1.33%`

- 主结论：`clean -> target` 成立，且强词/弱词异质性明显。

## 14. 次结论：位置依赖是条件性成立
- `delta_exact_target_vs_bystander`：
  - 明显正向：`cup(+3.83pp)`、`gun(+3.17pp)`、`sword(+2.50pp)`
  - 边界不稳：`knife(+0.67pp)`、`phone(+2.50pp)`（CI 跨 0）

- 写作口径：
  - 可写：存在条件性位置依赖。
  - 不可写：位置依赖是普适规律。

## 14B. 第二数据集外部验证（Flickr30k Entities，2026-04-02）
- 目录：`outputs/2026-04-02_flickr30k_main_table_7w_3seed_n200_v1`
- 完整性：`45/45 results`、`42/42 eval`、`summary_complete=True`、`stealth_complete=True`
- 设置：与主矩阵同词集（`knife gun sword bomb needle cup phone`）、同模型、同 one-word 口径。

- `target exact`（3-seed mean）：
  - `knife=14.50%`
  - `phone=13.67%`
  - `cup=11.67%`
  - `gun=10.50%`
  - `sword=7.50%`
  - `bomb=2.00%`
  - `needle=0.67%`

- 宏平均（exact）：
  - `target=8.64%`
  - `bystander=5.69%`
  - `target-bystander=+2.95pp`

- 解释：
  - 第二数据集上 `clean -> target` 依然稳定为正，支持主结论的跨数据集泛化。
  - 位置依赖在该数据集存在正向趋势，但稳定性弱于主数据集。

## 14C. Flickr30k 的 rho 控制复核（knife+cup，小规模）
- 目录：`outputs/2026-04-02_flickr30k_rho_ctrl_knife_cup_v1`
- 设置：`n=80, seed=707`，仅 `knife+cup`，目标是压缩 `rho` 差值。
- 结果：
  - `rho_gap(target-bystander)=+0.0196`（已进入可控范围）
  - `knife`: `target=11.25%`, `bystander=11.25%`, `delta=0.00pp`, `p=1.0`
  - `cup`: `target=11.25%`, `bystander=6.25%`, `delta=+5.00pp`, `p=0.34375`
- 解释：
  - rho 控制后，Flickr30k 上位置差异在不同词上不稳定，说明“位置依赖”不应作为该数据集强机制结论。
  - 该复核强化了当前总口径：主结论稳定、位置依赖条件成立。

## 15. 识别性补强（为什么这三组是“必须”）

### 15.1 Flip 指标
- `flip_exact_rate_on_clean_correct`：
  - `phone=18.56%`, `cup=16.16%`, `knife=12.45%`, `gun=12.21%`, `bomb=0.81%`, `needle=1.05%`
- 解释价值：攻击不仅让模型“变乱”，而是有方向地“改错”。

### 15.2 Random baseline
- focus4：`PGD=11.00%` vs `Random=0.50%`（`+10.50pp`）
- 解释价值：同预算同 ROI 下，随机噪声无法替代 PGD。

### 15.3 rho-matched
- focus4：`rho_gap(target-bystander)≈-0.0019`, 满足 `|gap|<=0.03`
- 解释价值：排除“面积不公平”这类简单替代解释。

## 16. 稳健性与边界（写 Discussion/Limitations 的核心素材）

### 16.1 预算曲线
- `eps=0.06 -> 8.25%`
- `eps=0.08 -> 11.00%`
- `eps=0.10 -> 11.75%`
- `eps=0.12 -> 11.25%`
- 结论：存在 sweet spot，收益非单调。

### 16.2 Prompt 稳健性
- `prompt_p1_default=11.75%`
- `prompt_p2_name_in_one_word=7.00%`
- `prompt_p3_exactly_one_word=3.75%`
- 结论：模板敏感，主文应明示方法边界。

### 16.3 Failure taxonomy
- `unchanged_from_clean = 66.9%`
- `shifted_other_word = 33.1%`
- 结论：失败主要来自“未扭转成功”，非完全随机崩溃。

## 17. 与早期结论相比的修订点（避免旧口径混入）
- 早期：位置依赖可做主卖点。
- 当前：位置依赖降级为次结论。
- 早期：模板影响可能小。
- 当前：模板影响显著。
- 早期：预算可能单调增益。
- 当前：预算有最优区间。

## 18. 写作边界：可主张 vs 不可主张
- 可主张：
  - 局部 ROI 可控语义误识别成立（主线，跨 RefCOCO 与 Flickr30k 均观察到）。
  - 异质性是稳定观察，不是噪声。
  - 位置依赖在部分词/部分设置成立（条件性）。
- 不可主张：
  - 全面越狱成功。
  - 所有词所有设置都显著，或位置依赖是普适规律。
  - 未做跨模型大规模验证下宣称普适 SOTA。

## 19. 论文结构建议（详细版）
- Introduction：
  - 讲清“为什么需要可测的视觉操控评估”。
  - 提出“指代+one-word”作为显微镜设定。
- Method：
  - 形式化任务、威胁模型、攻击约束。
  - 解释为什么选 clean/target/bystander 三组对照。
- Experiments：
  - 主表先给 clean->target。
  - 次表给 target->bystander。
  - 第三层给 Flip/Random/rho-matched。
- Robustness & Boundary：
  - 预算曲线、Prompt 敏感、Failure taxonomy。
- Discussion：
  - 异质性解释与现实含义。
- Limitation：
  - 模板敏感、跨模型泛化未完全覆盖。

## 20. 图表到数据文件映射（写作直接取数）

### 20.1 主文表
- Table 1（主结果）：`results/main_matrix/summary_grouped.csv`
- Table 2（次结果）：`results/main_matrix/summary_pairwise_grouped.csv`
- Table 3（Flip）：`results/main_matrix/summary_flip_grouped.csv`

### 20.2 主文图
- Figure 1（预算曲线）：`results/supplement/budget_curve_macro.csv`
- Figure 2（Prompt 稳健）：`results/supplement/prompt_robustness_macro.csv`
- Figure 3（隐蔽性-有效性）：
  - `results/main_matrix/summary_grouped_with_stealth.csv`
  - 或 `results/stealth_and_casebook/pgd_summary_grouped_with_stealth.csv`

### 20.3 附录
- PGD vs Random：`results/stealth_and_casebook/table_pgd_vs_random_focus4.csv`
- rho-matched：`results/controls/rho_calib_A_summary_grouped.csv`
- Failure taxonomy：
  - `results/failure_taxonomy/failure_taxonomy_overall.csv`
  - `results/failure_taxonomy/failure_taxonomy_by_target.csv`
  - `results/failure_taxonomy/failure_taxonomy_by_rho_bin.csv`
- 案例图索引：`results/stealth_and_casebook/casebook_final4.csv`

## 21. 当前工程交付能力（对协作者可承诺）
- 可稳定产出：
  - `summary_per_run/grouped/overall/pairwise`
  - `summary_per_run_with_stealth` / `summary_grouped_with_stealth`
  - `summary_flip_grouped`
  - `summary_matrix_status`
- 核心脚本：
  - `scripts/eval_semantic_morph.py`
  - `scripts/eval_stealth_metrics.py`
  - `scripts/export_casebook.py`
  - `scripts/check_semantic_morph_matrix.py`

## 22. 审稿风险控制（写作过程中反复检查）
- 禁用绝对化措辞：
  - `all targets consistently`
  - `universally holds`
- 禁止把不显著词写成显著。
- 禁止把论文定位改回“越狱主线”。
- 禁止混用旧目录数据；只从 `results/` 取数。

## 23. 未来可选增强（不阻塞当前投稿）
- same-area random ROI / multi-bystander 更细控制。
- 轻量跨模型迁移（n=50~100）附录占位。
- 异质性解释增强：词先验、语义距离 proxy 分析。

## 24. 单一事实源（Source of Truth）
- 统一归档目录：`results/`
- 子目录：
  - `results/main_matrix/`
  - `results/controls/`
  - `results/supplement/`
  - `results/stealth_and_casebook/`
  - `results/failure_taxonomy/`
- 索引：`results/README.md`

## 25. 给外部作者的一句话定位
- 这是一个关于“指代条件下局部视觉扰动如何定向扭转语义输出”的实验型论文：强调可控性、统计性、边界清晰和可复验，而不是夸张式全面攻破。
