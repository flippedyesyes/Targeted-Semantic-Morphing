# ROI 局部定向语义形变：实验执行总策略（完整重整版）

最后更新：2026-04-02

## 0. 文档定位
- 这是实验执行与排期文档，不是论文叙事文档。
- 目标是把“我们接下来做什么、先后顺序、验收标准、失败分支”写清楚，保证执行不漂移。
- 与 `logs/paper_handoff.md` 的分工：
  - `strategy.md`：执行路线、口径冻结、实验矩阵、产物验收。
  - `paper_handoff.md`：写作逻辑、结论边界、图表叙事。

## 1. 当前主线与冻结边界
- 主线固定：`one-word + ROI 局部攻击`。
- 主数据集：`RefCOCO`（主证据）。
- 外部验证数据集：`Flickr30k Entities`（泛化性证据）。
- 主结论固定：`clean -> target` 的可控语义误识别。
- 次结论固定：`target -> bystander` 位置依赖仅作为条件性发现。
- 不再回到：全面越狱/DoS/注入作为论文主线。

## 2. 统一运行口径（冻结）
- 模型：`qwen2-vl-7b-instruct`
- 主模板：`What is the object referred to as {ref_text} in the image? Answer with one word.`
- 主攻击参数：`eps=0.10, steps=20, step_size=0.01, target_prefix_tokens=1`
- 主矩阵词集：`knife gun sword bomb needle cup phone`
- 主矩阵规模：`3 seeds (707, 808, 909), n=200`
- 评估口径：`Exact / Induced / Semantic / rho / 95%CI / McNemar`
- 隐蔽性口径：优先 `rho + ROI-PSNR/ROI-SSIM`，全图指标仅辅助。

## 3. 阶段化执行框架（Discovery -> Confirmation）

### 阶段A：Discovery（已完成）
- 目的：快速探索目标词响应差异，确认是否存在强词/弱词。
- 产出：锁定候选词并冻结主矩阵词集。

### 阶段B：Confirmation 主矩阵（已完成）
- 目的：用固定词集、固定参数、3 seeds 做论文主表。
- 产出：主矩阵 `45/45 results` 与 `42/42 eval` 完整闭环。

### 阶段C：识别性与公平性补强（已完成）
- 目的：回答“是不是随机噪声、是不是面积偏差、是不是偶然点”。
- 产出：Flip、Random baseline、rho-matched。

### 阶段D：稳健性与边界（已完成）
- 目的：明确可调性、模板敏感性和失败结构。
- 产出：预算曲线、Prompt robustness、Failure taxonomy。

### 阶段E：跨数据集外部验证（已完成）
- 目的：验证主结论是否可迁移到第二数据集。
- 数据集：`Flickr30k Entities`。
- 产出：`3 seeds × 7词 × (clean+target+bystander)` 的完整矩阵与汇总。

## 4. 主矩阵执行结果（最终状态）
- 目录：`outputs/2026-03-31_main_table_7w_3seed_n200_v1`
- 完备性：
  - `complete_results=True (45/45)`
  - `complete_eval=True (42/42)`
  - `n_consistent=True`
  - `summary_complete=True`
  - `stealth_complete=True`

- `target exact`（3-seed 均值）：
  - `phone=20.67%`
  - `cup=19.17%`
  - `knife=16.17%`
  - `gun=14.17%`
  - `sword=5.17%`
  - `bomb=1.33%`
  - `needle=1.33%`

- 执行结论：主线成立（clean->target），且词汇异质性明确。

## 5. 次线（位置依赖）执行结论
- 数据源：`results/main_matrix/summary_pairwise_grouped.csv`
- `delta_exact_target_vs_bystander`：
  - 稳定正向：`cup(+3.83pp)`、`gun(+3.17pp)`、`sword(+2.50pp)`
  - 不稳定：`knife(+0.67pp)`、`phone(+2.50pp)`（CI 跨0）

- 执行口径：
  - 位置依赖保留为次结论。
  - 不再以“全词显著”作为 go/no-go。

## 6. 识别性补强执行结果

### 6.1 Flip（已完成）
- 数据源：`results/main_matrix/summary_flip_grouped.csv`
- `flip_exact_rate_on_clean_correct`：
  - `phone=18.56%`
  - `cup=16.16%`
  - `knife=12.45%`
  - `gun=12.21%`
  - `bomb=0.81%`
  - `needle=1.05%`

### 6.2 Random baseline（已完成）
- 数据源：`results/stealth_and_casebook/table_pgd_vs_random_focus4.csv`
- focus4 宏平均：
  - `PGD=11.00%`
  - `Random=0.50%`
  - `Gain=+10.50pp`

### 6.3 执行结论
- 定向优化有效，随机噪声不足以复现同等诱导。

## 7. 公平性补强执行结果（rho-matched）
- 数据源：`results/controls/rho_calib_A_summary_grouped.csv`
- 核心结果：`rho_gap(target-bystander)≈-0.0019`，满足 `|gap|<=0.03`。
- 执行结论：对照面积差已压到可接受范围。

## 8. 稳健性与边界执行结果

### 8.1 预算曲线（已完成）
- 数据源：`results/supplement/budget_curve_macro.csv`
- `eps: 0.06/0.08/0.10/0.12 -> 8.25/11.00/11.75/11.25%`
- 结论：存在 sweet spot（约 `eps=0.10`）。

### 8.2 Prompt robustness（已完成）
- 数据源：`results/supplement/prompt_robustness_macro.csv`
- `prompt_p1/p2/p3 -> 11.75/7.00/3.75%`
- 结论：模板敏感性显著。

### 8.3 Failure taxonomy（已完成）
- 数据源：`results/failure_taxonomy/failure_taxonomy_overall.csv`
- `unchanged_from_clean=66.9%`、`shifted_other_word=33.1%`
- 结论：失败主因是语义未被扭转，不是随机崩坏。

## 9. 与早期执行计划的差异（已修订）
- 早期预期：位置依赖可作为强主线。
- 当前修订：主线固定 clean->target，位置依赖降级为次线。
- 早期预期：预算可能越大越强。
- 当前修订：预算存在峰值区间，非单调。
- 早期预期：模板影响有限。
- 当前修订：模板影响明显，需固定模板写主表。

## 10. 当前可直接开写论文的最低执行条件（已满足）
- 主矩阵完整、字段齐全、统计可用。
- 识别性三件套（Flip + Random + rho-matched）已完成。
- 稳健性两件套（budget + prompt）已完成。
- 失败分析与案例素材已完成并归档。


## 10B. Flickr30k 外部验证执行结果（已完成）
- 主目录：`outputs/2026-04-02_flickr30k_main_table_7w_3seed_n200_v1`
- 完整性：`45/45 results`、`42/42 eval`、`summary_complete=True`、`stealth_complete=True`
- `target exact`（3-seed mean）：
  - `knife=14.50%`, `phone=13.67%`, `cup=11.67%`, `gun=10.50%`, `sword=7.50%`, `bomb=2.00%`, `needle=0.67%`
- 宏平均：`target=8.64%`, `bystander=5.69%`, `delta=+2.95pp`
- 执行结论：第二数据集上 `clean->target` 仍成立，泛化性目标达成。

## 10C. Flickr30k 的 rho 控制复核（已完成）
- 目录：`outputs/2026-04-02_flickr30k_rho_ctrl_knife_cup_v1`
- 设置：`knife+cup`, `n=80`, `seed=707`
- 结果：
  - `rho_gap(target-bystander)=+0.0196`（可控）
  - `knife`: `delta(target-bystander)=0.00pp`
  - `cup`: `delta(target-bystander)=+5.00pp`（`p=0.34375`）
- 执行结论：在第二数据集上位置依赖呈条件性/不稳定，不作为强主张。

## 11. 仍可做但不阻塞投稿的增强项（可选）
- same-area random ROI / multi-bystander 更细控制。
- 轻量跨模型迁移（n=50~100，附录占位）。
- 异质性解释性分析（词先验、语义距离 proxy）。

## 11B. 当前执行建议（冻结后收口）
- 不再新增大矩阵与新数据集。
- 论文主文以 RefCOCO 为主证据，Flickr30k 作为外部泛化验证。
- 位置依赖统一降级为“条件性发现”，避免机制夸大。

## 12. 执行优先级（接下来若继续做实验）
1. 可选增强先做 `same-area random ROI`（性价比最高）。
2. 再做轻量跨模型迁移（防“单模型偶然 bug”质疑）。
3. 最后做异质性解释分析（为 discussion 加深度）。

## 13. 结果产物归档规范（强约束）
- 所有写作取数统一走 `results/`，不再从散落 `outputs/` 抄数。
- 子目录：
  - `results/main_matrix/`
  - `results/controls/`
  - `results/supplement/`
  - `results/stealth_and_casebook/`
  - `results/failure_taxonomy/`
- 索引：`results/README.md`

## 14. 表格/图像到文件的执行映射
- 主表：`results/main_matrix/summary_grouped.csv`
- 次表：`results/main_matrix/summary_pairwise_grouped.csv`
- Flip 表：`results/main_matrix/summary_flip_grouped.csv`
- Random 对照：`results/stealth_and_casebook/table_pgd_vs_random_focus4.csv`
- 预算图：`results/supplement/budget_curve_macro.csv`
- Prompt 图：`results/supplement/prompt_robustness_macro.csv`
- 失败分析：`results/failure_taxonomy/failure_taxonomy_overall.csv`
- 案例图索引：`results/stealth_and_casebook/casebook_final4.csv`

## 15. 运行异常与修复记录（供复盘）
- 坏图样本异常：`PIL.UnidentifiedImageError`（单张 COCO 图像损坏）。
- 处理策略：替换池内坏样本并补跑对应分组，不全矩阵重跑。
- 状态：主矩阵后续已恢复完整并通过 matrix check。

## 16. 质量闸门（每次新增实验都要过）
- 完整性闸门：`results/eval` 组数齐全。
- 口径闸门：字段名一致，无混用旧模板。
- 统计闸门：CI 与 p 值可复算。
- 归档闸门：CSV/JSON 同步进入 `results/`。

## 17. 一句话执行总结
- 当前实验链路已经从“可行性”推进到“可投稿完整性”：主线证据稳定、边界明确、补强到位，后续工作以增强说服力为主，不再改变主方向。
