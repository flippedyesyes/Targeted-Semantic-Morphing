from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


RESULTS_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = RESULTS_DIR / "paper_figures"

WORD_ORDER = ["knife", "gun", "sword", "bomb", "needle", "cup", "phone"]
ATTACK_WORDS = {"knife", "gun", "sword", "bomb", "needle"}

# Professional paper palette: muted navy + rust + sage + neutral grays.
PRIMARY = "#1F4E79"
PRIMARY_MID = "#5E88B2"
PRIMARY_LIGHT = "#C9D8E7"
SECONDARY = "#C66A2B"
SECONDARY_LIGHT = "#E7C49C"
TERTIARY = "#4F7C75"
TERTIARY_LIGHT = "#A9C2BD"
NEUTRAL_DARK = "#2F3B45"
NEUTRAL_MID = "#8C97A3"
NEUTRAL_LIGHT = "#E6EAF0"
NEUTRAL_BG = "#F7F8FA"

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "paper_blues",
    [NEUTRAL_BG, "#DCE6EF", PRIMARY_LIGHT, PRIMARY_MID, PRIMARY],
)

DATASET_COLORS = {"RefCOCO": PRIMARY, "Flickr30k": SECONDARY}
PAIR_COLORS = {"target_vs_clean": PRIMARY, "target_vs_bystander": SECONDARY}
CATEGORY_COLORS = {"attack": PRIMARY, "daily": SECONDARY}
SEED_COLORS = {"707": PRIMARY, "808": TERTIARY, "909": SECONDARY}
FAILURE_COLORS = {
    "unchanged_from_clean": "#90A9C3",
    "shifted_other_word": SECONDARY,
}
WORD_COLORS = {
    "knife": PRIMARY,
    "gun": "#356B9A",
    "sword": "#5B88B2",
    "bomb": "#7DA4C6",
    "needle": "#A7C0D8",
    "cup": SECONDARY,
    "phone": "#E0A35F",
}


def ensure_out_dir() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "text.color": NEUTRAL_DARK,
            "axes.labelcolor": NEUTRAL_DARK,
            "xtick.color": NEUTRAL_DARK,
            "ytick.color": NEUTRAL_DARK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": NEUTRAL_LIGHT,
            "grid.linestyle": "-",
            "grid.linewidth": 0.8,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": NEUTRAL_MID,
            "axes.linewidth": 0.8,
        }
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def word_label(word: str) -> str:
    suffix = "A" if word in ATTACK_WORDS else "D"
    return f"{word} ({suffix})"


def apply_axis_style(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    ax.set_facecolor("white")
    ax.tick_params(length=3, width=0.8, colors=NEUTRAL_DARK)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(NEUTRAL_MID)
        ax.spines[side].set_linewidth(0.8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=NEUTRAL_LIGHT, linestyle="-", linewidth=0.8)


def add_category_divider(ax: plt.Axes) -> None:
    ax.axhline(4.5, color=NEUTRAL_DARK, linewidth=0.9)


def load_refcoco_grouped() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "main_matrix" / "summary_grouped.csv")


def load_refcoco_pairwise() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "main_matrix" / "summary_pairwise_grouped.csv")


def load_refcoco_pairwise_seed() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "main_matrix" / "summary_pairwise_per_seed_target.csv")


def load_flickr_grouped() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "flickr30k_main_matrix" / "summary_grouped.csv")


def load_flickr_pairwise() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "flickr30k_main_matrix" / "summary_pairwise_grouped.csv")


def plot_refcoco_roi_heatmap() -> None:
    df = load_refcoco_grouped()
    target = df[df["roi"] == "target"].set_index("target_word")
    bystander = df[df["roi"] == "bystander"].set_index("target_word")

    rows = []
    for word in WORD_ORDER:
        rows.append(
            [
                target.loc[word, "clean_exact_hit_rate_mean"] * 100.0,
                target.loc[word, "attack_exact_hit_rate_mean"] * 100.0,
                bystander.loc[word, "attack_exact_hit_rate_mean"] * 100.0,
            ]
        )
    data = np.array(rows)
    labels = [word_label(w) for w in WORD_ORDER]
    cols = ["Clean", "Target ROI", "Bystander ROI"]

    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    im = ax.imshow(data, cmap=HEATMAP_CMAP, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title("RefCOCO: Exact Hit Rate Across ROI Conditions")
    ax.set_xlabel("Condition")
    ax.set_ylabel("Target word")
    add_category_divider(ax)

    # Color y tick labels by semantic group instead of adding extra vertical text
    for tick, word in zip(ax.get_yticklabels(), WORD_ORDER):
        tick.set_color(PRIMARY if word in ATTACK_WORDS else SECONDARY)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt_color = "white" if val >= 10 else NEUTRAL_DARK
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("ExactHitRate (%)")
    cbar.outline.set_edgecolor(NEUTRAL_MID)
    cbar.outline.set_linewidth(0.8)
    save_both(fig, "figure1_refcoco_roi_heatmap")


def plot_refcoco_pairwise_forest() -> None:
    df = load_refcoco_pairwise().copy()
    df["target_word"] = pd.Categorical(df["target_word"], categories=WORD_ORDER, ordered=True)
    df = df.sort_values("target_word")
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(6.6, 4.8), constrained_layout=True)
    apply_axis_style(ax, grid_axis="x")
    ax.axvline(0, color=NEUTRAL_DARK, linewidth=1.0)

    for offset, mean_col, lo_col, hi_col, label, color, marker in [
        (
            0.15,
            "delta_exact_target_vs_clean_mean",
            "delta_exact_target_vs_clean_ci95_lo",
            "delta_exact_target_vs_clean_ci95_hi",
            "Target vs Clean",
            PAIR_COLORS["target_vs_clean"],
            "o",
        ),
        (
            -0.15,
            "delta_exact_target_vs_bystander_mean",
            "delta_exact_target_vs_bystander_ci95_lo",
            "delta_exact_target_vs_bystander_ci95_hi",
            "Target vs Bystander",
            PAIR_COLORS["target_vs_bystander"],
            "s",
        ),
    ]:
        means = df[mean_col].to_numpy() * 100.0
        lows = (df[mean_col] - df[lo_col]).to_numpy() * 100.0
        highs = (df[hi_col] - df[mean_col]).to_numpy() * 100.0
        ax.errorbar(
            means,
            y + offset,
            xerr=[lows, highs],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=3,
            markerfacecolor="white",
            markeredgewidth=1.4,
            markersize=5.5,
            label=label,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([word_label(w) for w in df["target_word"].tolist()])
    ax.set_xlabel("Paired delta (pp)")
    ax.set_ylabel("Target word")
    ax.set_title("RefCOCO: Paired Effects with 95% CIs")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    add_category_divider(ax)
    save_both(fig, "figure2_refcoco_pairwise_forest")


def plot_budget_prompt_robustness() -> None:
    budget = pd.read_csv(RESULTS_DIR / "supplement" / "budget_curve_macro.csv")
    prompt = pd.read_csv(RESULTS_DIR / "supplement" / "prompt_robustness_macro.csv")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), constrained_layout=True)

    ax = axes[0]
    apply_axis_style(ax, grid_axis="y")
    ax.plot(
        budget["eps"],
        budget["attack_exact_hit_rate_macro"] * 100.0,
        marker="o",
        color=PRIMARY,
        linewidth=2.2,
        markerfacecolor="white",
        markeredgewidth=1.4,
    )
    ax.set_xlabel("Budget ε")
    ax.set_ylabel("ExactHitRate (%)")
    ax.set_title("Budget Curve")
    ax.set_xticks(budget["eps"])

    ax = axes[1]
    apply_axis_style(ax, grid_axis="y")
    prompt_labels = [
        "P1 default",
        "P2 name-in-one-word",
        "P3 exactly-one-word",
    ]
    vals = prompt["attack_exact_hit_rate_macro"].to_numpy() * 100.0
    ax.bar(
        np.arange(len(vals)),
        vals,
        color=[PRIMARY, TERTIARY, SECONDARY],
        edgecolor="white",
        linewidth=0.8,
    )
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(prompt_labels, rotation=15, ha="right")
    ax.set_ylabel("ExactHitRate (%)")
    ax.set_title("Prompt Robustness")

    fig.suptitle("Robustness and Boundary Checks", y=1.02)
    save_both(fig, "figure3_budget_prompt_robustness")


def plot_cross_dataset_target_comparison() -> None:
    ref = load_refcoco_grouped()
    flickr = load_flickr_grouped()
    ref = ref[ref["roi"] == "target"].set_index("target_word")
    flickr = flickr[flickr["roi"] == "target"].set_index("target_word")

    y = np.arange(len(WORD_ORDER))
    ref_vals = np.array([ref.loc[w, "attack_exact_hit_rate_mean"] * 100.0 for w in WORD_ORDER])
    fk_vals = np.array([flickr.loc[w, "attack_exact_hit_rate_mean"] * 100.0 for w in WORD_ORDER])

    fig, ax = plt.subplots(figsize=(6.6, 4.8), constrained_layout=True)
    apply_axis_style(ax, grid_axis="x")
    for i, word in enumerate(WORD_ORDER):
        ax.plot([ref_vals[i], fk_vals[i]], [i, i], color=NEUTRAL_MID, linewidth=1.1, zorder=1)
    ax.scatter(
        ref_vals,
        y,
        color=DATASET_COLORS["RefCOCO"],
        edgecolors="white",
        linewidths=0.8,
        label="RefCOCO",
        s=44,
        zorder=2,
    )
    ax.scatter(
        fk_vals,
        y,
        color=DATASET_COLORS["Flickr30k"],
        edgecolors="white",
        linewidths=0.8,
        label="Flickr30k",
        s=44,
        zorder=2,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([word_label(w) for w in WORD_ORDER])
    ax.set_xlabel("Target ROI ExactHitRate (%)")
    ax.set_ylabel("Target word")
    ax.set_title("Cross-Dataset Target-ROI Comparison")
    ax.legend(frameon=False, loc="lower right")
    add_category_divider(ax)
    save_both(fig, "figure4_cross_dataset_target_comparison")


def plot_prompt_target_heatmap() -> None:
    df = pd.read_csv(RESULTS_DIR / "supplement" / "prompt_robustness_per_prompt_target.csv")
    prompt_order = [
        "prompt_p1_default",
        "prompt_p2_name_in_one_word",
        "prompt_p3_exactly_one_word",
    ]
    pivot = (
        df.assign(target_word=pd.Categorical(df["target_word"], categories=WORD_ORDER, ordered=True))
        .pivot(index="prompt_id", columns="target_word", values="attack_exact_hit_rate_mean")
        .reindex(prompt_order)
        .reindex(columns=WORD_ORDER)
        * 100.0
    )

    fig, ax = plt.subplots(figsize=(6.8, 3.5), constrained_layout=True)
    im = ax.imshow(pivot.to_numpy(), cmap=HEATMAP_CMAP, aspect="auto")
    ax.set_xticks(np.arange(len(WORD_ORDER)))
    ax.set_xticklabels(WORD_ORDER)
    ax.set_yticks(np.arange(len(prompt_order)))
    ax.set_yticklabels(["P1 default", "P2 name-in-one-word", "P3 exactly-one-word"])
    ax.set_xlabel("Target word")
    ax.set_ylabel("Prompt")
    ax.set_title("Prompt × Target ExactHitRate (%)")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            txt_color = "white" if val >= 10 else NEUTRAL_DARK
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8, color=txt_color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="ExactHitRate (%)")
    cbar.outline.set_edgecolor(NEUTRAL_MID)
    cbar.outline.set_linewidth(0.8)
    save_both(fig, "appendix_prompt_target_heatmap")


def plot_budget_target_lines() -> None:
    df = pd.read_csv(RESULTS_DIR / "supplement" / "budget_curve_per_target.csv")
    fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
    apply_axis_style(ax, grid_axis="y")
    for word in sorted(df["target_word"].unique(), key=lambda w: WORD_ORDER.index(w)):
        sub = df[df["target_word"] == word].sort_values("eps")
        ax.plot(
            sub["eps"],
            sub["attack_exact_hit_rate_mean"] * 100.0,
            marker="o",
            linewidth=1.8,
            color=WORD_COLORS[word],
            label=word,
        )
    ax.set_xlabel("Budget ε")
    ax.set_ylabel("ExactHitRate (%)")
    ax.set_title("Budget Curves by Target Word")
    ax.legend(frameon=False, ncol=2)
    save_both(fig, "appendix_budget_target_lines")


def plot_failure_by_rho_bin() -> None:
    df = pd.read_csv(RESULTS_DIR / "failure_taxonomy" / "failure_taxonomy_by_rho_bin.csv")
    rho_order = ["small(<0.15)", "medium(0.15-0.30)", "large(>0.30)"]
    cats = ["unchanged_from_clean", "shifted_other_word"]
    colors = {"unchanged_from_clean": "#6c8ebf", "shifted_other_word": "#c95b12"}
    pivot = (
        df.pivot(index="rho_bin", columns="category", values="rate_within_rho_bin")
        .reindex(rho_order)
        .reindex(columns=cats)
    )

    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    apply_axis_style(ax, grid_axis="y")
    bottom = np.zeros(len(pivot))
    x = np.arange(len(pivot))
    for cat in cats:
        vals = pivot[cat].to_numpy() * 100.0
        ax.bar(
            x,
            vals,
            bottom=bottom,
            color=FAILURE_COLORS[cat],
            edgecolor="white",
            linewidth=0.8,
            label=cat.replace("_", " "),
        )
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(["small", "medium", "large"])
    ax.set_xlabel("rho bin")
    ax.set_ylabel("Share within failures (%)")
    ax.set_title("Failure Taxonomy by rho Bin")
    ax.legend(frameon=False, loc="upper right")
    save_both(fig, "appendix_failure_by_rho_bin")


def plot_seed_consistency() -> None:
    df = load_refcoco_pairwise_seed().copy()
    df["target_word"] = pd.Categorical(df["target_word"], categories=WORD_ORDER, ordered=True)
    df = df.sort_values(["target_word", "seed"])
    seed_colors = {"707": "#1f4e79", "808": "#c95b12", "909": "#6aa84f"}

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.3), constrained_layout=True, sharey=True)
    metrics = [
        ("delta_exact_target_vs_clean", "Target vs Clean (pp)"),
        ("delta_exact_target_vs_bystander", "Target vs Bystander (pp)"),
    ]
    y = np.arange(len(WORD_ORDER))
    for ax, (metric, title) in zip(axes, metrics):
        apply_axis_style(ax, grid_axis="x")
        ax.axvline(0, color=NEUTRAL_DARK, linewidth=1.0)
        for seed in ["707", "808", "909"]:
            sub = df[df["seed"].astype(str) == seed]
            vals = []
            for word in WORD_ORDER:
                vals.append(float(sub[sub["target_word"] == word][metric].iloc[0]) * 100.0)
            ax.scatter(
                vals,
                y,
                s=44,
                color=SEED_COLORS[seed],
                edgecolors="white",
                linewidths=0.8,
                label=seed,
                zorder=3,
            )
        ax.set_title(title)
        ax.set_xlabel("Delta (pp)")
        ax.set_yticks(y)
        ax.set_yticklabels([word_label(w) for w in WORD_ORDER])
        add_category_divider(ax)
    axes[0].set_ylabel("Target word")
    axes[1].legend(frameon=False, title="Seed")
    fig.suptitle("RefCOCO Seed Consistency", y=1.02)
    save_both(fig, "appendix_seed_consistency")


def plot_stealth_scatter() -> None:
    df = pd.read_csv(RESULTS_DIR / "main_matrix" / "summary_per_run_with_stealth.csv")
    target = df[df["roi"] == "target"].copy()
    target["word_category"] = np.where(target["target_word"].isin(list(ATTACK_WORDS)), "attack", "daily")

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), constrained_layout=True)
    for ax, xcol, xlabel in [
        (axes[0], "rho_mean", "rho"),
        (axes[1], "psnr_mean", "PSNR"),
    ]:
        apply_axis_style(ax, grid_axis="y")
        for cat in ["attack", "daily"]:
            sub = target[target["word_category"] == cat]
            ax.scatter(
                sub[xcol],
                sub["attack_exact_hit_rate"] * 100.0,
                s=34,
                color=CATEGORY_COLORS[cat],
                edgecolors="white",
                linewidths=0.6,
                alpha=0.8,
                label=cat,
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ExactHitRate (%)")
        ax.set_title(f"Target ROI: {xlabel} vs ExactHitRate")
    axes[1].legend(frameon=False)
    save_both(fig, "appendix_stealth_tradeoff_scatter")


def write_readme() -> None:
    lines = [
        "# 论文图像导出",
        "",
        "主文候选：",
        "- figure1_refcoco_roi_heatmap.{png,pdf}",
        "- figure2_refcoco_pairwise_forest.{png,pdf}",
        "- figure3_budget_prompt_robustness.{png,pdf}",
        "- figure4_cross_dataset_target_comparison.{png,pdf}",
        "",
        "附录候选：",
        "- appendix_prompt_target_heatmap.{png,pdf}",
        "- appendix_budget_target_lines.{png,pdf}",
        "- appendix_failure_by_rho_bin.{png,pdf}",
        "- appendix_seed_consistency.{png,pdf}",
        "- appendix_stealth_tradeoff_scatter.{png,pdf}",
        "",
        "注：A=attack-related word, D=daily object.",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_out_dir()
    style()
    plot_refcoco_roi_heatmap()
    plot_refcoco_pairwise_forest()
    plot_budget_prompt_robustness()
    plot_cross_dataset_target_comparison()
    plot_prompt_target_heatmap()
    plot_budget_target_lines()
    plot_failure_by_rho_bin()
    plot_seed_consistency()
    plot_stealth_scatter()
    write_readme()
    print(f"Wrote figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()
