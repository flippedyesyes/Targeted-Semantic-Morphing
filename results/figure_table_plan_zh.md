# 论文图表规划（中文）

最后更新：2026-04-03

## 1. 总体建议
- 这篇论文更适合“少表格、强图像化”的呈现方式。
- 如果按单栏模板控制版面，正文建议优先使用：
  - `1 张主表 + 4 张图`
  - 或 `2 张表 + 3 张图`
- 主文最值得可视化的不是“更多数字”，而是三类结构：
  - `clean -> target` 主效应是否成立
  - target-dependent 异质性是否明显
  - locality 为什么只是条件性发现

## 2. 正文优先级最高的表格

### Table 1：RefCOCO 主结果表
- 数据源：`results/main_matrix/summary_grouped.csv`
- 目的：承载逐词核心统计，不让正文段落变成“念表格”。
- 建议列：
  - `target_word`
  - `clean_exact_hit_rate_mean`
  - `attack_exact_hit_rate_mean`（`target ROI`）
  - `delta_exact_mean`
  - `delta_exact_ci95_lo`
  - `delta_exact_ci95_hi`
- 备注：
  - 单栏下不要把 `bystander` 也硬塞进这张表，否则会太宽。
  - 这张表服务于主发现 1。

### Table 2：识别性检查表
- 数据源：
  - `results/main_matrix/summary_flip_grouped.csv`
  - `results/stealth_and_casebook/table_pgd_vs_random_focus4.csv`
  - `results/controls/rho_calib_A_summary_grouped.csv`
- 目的：把 `Flip / Random / rho-matched` 作为“主张成立的识别性证据”集中呈现。
- 建议做成 3 个 panel：
  - Panel A：`Flip`
  - Panel B：`PGD vs Random`
  - Panel C：`rho-matched`
- 备注：
  - 如果正文只能放 1 张表，这张表可以移到附录。

## 3. 正文优先级最高的图

### Figure 1：ROI 条件对比热图
- 图型建议：`heatmap`
- 数据源：`results/main_matrix/summary_grouped.csv`
- 横轴：`clean / target ROI / bystander ROI`
- 纵轴：`target_word`
- 色值：`attack_exact_hit_rate_mean`
- 为什么值得画：
  - 一张图同时展示主效应、词汇异质性和位置因素。
  - 比 grouped bar 更适合单栏。
- 你会在图上直接看到：
  - `phone/cup/knife/gun` 明显更强
  - `bomb/needle` 很弱
  - `target ROI` 通常高于 `bystander ROI`，但不是所有词都拉开

### Figure 2：配对效应森林图
- 图型建议：`forest plot`
- 数据源：`results/main_matrix/summary_pairwise_grouped.csv`
- 每个词画两条：
  - `target vs clean`
  - `target vs bystander`
- 横轴：`delta_exact`
- 误差线：`95% CI`
- 为什么值得画：
  - 这是最适合讲“主效应强，但 locality 只是条件性”的图。
  - 比表格更容易让审稿人一眼看出哪些 CI 跨 0。
- 这张图会直接服务两句话：
  - `clean -> target` 是稳定主结论
  - `target -> bystander` 不是普适机制

### Figure 3：稳健性双联图
- 图型建议：`2-panel figure`
- Panel A 数据源：`results/supplement/budget_curve_macro.csv`
- Panel B 数据源：`results/supplement/prompt_robustness_macro.csv`
- Panel A 图型：`line plot`
- Panel B 图型：`bar plot`
- 为什么值得画：
  - 预算曲线回答“不是越大越强”
  - prompt robustness 回答“模板敏感，边界明确”
- 备注：
  - 这张图最适合放在 `Discussion/Limitations` 附近引用。

### Figure 4：跨数据集对照图
- 图型建议：`dumbbell plot` 或 `paired bar chart`
- 数据源：
  - `results/main_matrix/summary_grouped.csv`
  - `results/flickr30k_main_matrix/summary_grouped.csv`
- 对比项：RefCOCO vs Flickr30k 的 `target ROI attack_exact_hit_rate_mean`
- 为什么值得画：
  - 能很直观地表现“第二数据集上主结论仍成立，但整体强度更低”。
  - 两个数据集的词响应排序相当一致，适合视觉展示。
- 当前数据支持的观察：
  - `RefCOCO target exact` 与 `Flickr30k target exact` 的逐词相关约为 `0.936`
  - 高响应词在两个数据集上都集中在 `knife/phone/cup/gun`

## 4. 很适合做“分析图”的文件

### A. Prompt × Target 热图
- 数据源：`results/supplement/prompt_robustness_per_prompt_target.csv`
- 图型建议：`heatmap`
- 横轴：`prompt_id`
- 纵轴：`target_word`
- 色值：`attack_exact_hit_rate_mean`
- 价值：
  - 可以显示模板敏感性不是均匀发生的。
  - 比只放 macro bar 更有分析味道。
- 建议位置：
  - 附录优先
  - 如果正文讨论模板敏感性想更强，也可以替换掉 Figure 3 的 prompt bar

### B. Budget × Target 折线图
- 数据源：`results/supplement/budget_curve_per_target.csv`
- 图型建议：`small multiple lines` 或 `heatmap`
- 横轴：`eps`
- 纵轴：`attack_exact_hit_rate_mean`
- 价值：
  - 能说明 sweet spot 不同 target 的形状并不一致。
  - 比 macro curve 更像 analysis figure。
- 建议位置：
  - 附录

### C. Failure Taxonomy by rho bin
- 数据源：`results/failure_taxonomy/failure_taxonomy_by_rho_bin.csv`
- 图型建议：`stacked bar`
- 横轴：`rho_bin`
- 堆叠：`unchanged_from_clean / shifted_other_word`
- 价值：
  - 这张图非常适合支持“扰动变大后更容易偏到别的词，而不是更稳定地命中 target”。
  - 直接服务于边界讨论。
- 当前数据里很有信息量：
  - `small(<0.15)` 时 `shifted_other_word` 约 `21.8%`
  - `large(>0.30)` 时 `shifted_other_word` 约 `42.8%`

### D. Seed Consistency 图
- 数据源：`results/main_matrix/summary_pairwise_per_seed_target.csv`
- 图型建议：`dot plot` 或 `slope plot`
- 横轴：`seed`
- 纵轴：`delta_exact_target_vs_clean` 或 `delta_exact_target_vs_bystander`
- 价值：
  - 说明结果不是单个 seed 驱动。
  - 尤其适合给审稿人一个“主效应稳定、locality 不稳定”的直观印象。
- 建议位置：
  - 附录

### E. Casebook 案例图
- 数据源：`results/stealth_and_casebook/casebook_final4.csv`
- 图型建议：4-panel 或 6-panel qualitative figure
- 价值：
  - 用于解释 clean/adv/residual 与输出变化
  - 不承担主统计证据，但很适合增强可读性
- 建议位置：
  - 正文放 1 张代表性案例图
  - 更多案例放附录

## 5. 目前不建议作为主图的内容

### Stealth-effectiveness 散点
- 可用数据：
  - `results/main_matrix/summary_per_run_with_stealth.csv`
  - `results/main_matrix/summary_grouped_with_stealth.csv`
- 问题：
  - 目前逐 run 的线性关系很弱
  - `rho_mean` 与 `attack_exact_hit_rate` 的相关约为 `0.003`
  - `psnr_mean` 与 `attack_exact_hit_rate` 的相关约为 `0.042`
  - `ssim_mean` 与 `attack_exact_hit_rate` 的相关约为 `0.036`
- 结论：
  - 可以放附录作为“没有简单线性 tradeoff”的补充图
  - 不值得占正文主图位置

### Failure taxonomy by target
- 数据源：`results/failure_taxonomy/failure_taxonomy_by_target.csv`
- 问题：
  - 虽然可画 stacked bar，但不同词之间的形状差异没有 `rho_bin` 那张图强
- 结论：
  - 如果只能选 1 张 failure 图，优先画 `by_rho_bin`

## 6. 我建议的最终主文图表组合

### 方案 A：更均衡，适合单栏
- Table 1：RefCOCO 主结果表
- Figure 1：ROI 条件热图
- Figure 2：paired delta 森林图
- Figure 3：预算 + prompt 双联图
- Figure 4：RefCOCO vs Flickr30k 跨数据集对照图
- Appendix：
  - Table A1：Flip / Random / rho-matched
  - Figure A1：Failure by rho bin
  - Figure A2：Prompt × Target 热图
  - Figure A3：Budget × Target 图
  - Figure A4：Seed consistency
  - Figure A5：Casebook

### 方案 B：更强调识别性
- Table 1：RefCOCO 主结果表
- Table 2：Flip / Random / rho-matched
- Figure 1：ROI 条件热图
- Figure 2：paired delta 森林图
- Figure 3：预算 + prompt 双联图
- Figure 4：RefCOCO vs Flickr30k 跨数据集对照图

## 7. 下一步最值得做的事情
- 先定正文采用 `方案 A` 还是 `方案 B`
- 然后我可以继续做下面任一项：
  - 直接帮你把这些图的 `caption` 和 `take-home sentence` 写出来
  - 生成一份“作图脚本需求清单”，交给会画图的人
  - 直接在本地帮你生成 plotting-ready CSV 或 Python 绘图脚本
