from __future__ import annotations

from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


def _pretty_condition(value: str) -> str:
    mapping = {
        "o3_bo_hybrid": "o3/BO hybrid",
        "gpt_5_bo_hybrid": "gpt-5/BO hybrid",
        "o3_only": "o3-only",
        "bo_only": "BO-only",
    }
    return mapping.get(value, value.replace("_", " "))


def render_forestplot(effect_df: pd.DataFrame, png_path: Path, pdf_path: Path) -> None:
    plot_df = effect_df.copy()
    plot_df = plot_df.sort_values(["figure_or_table", "comparison_id"], ascending=[True, True]).reset_index(drop=True)
    problem_label = plot_df["problem"].map(
        {
            "photocatalysis_10D": "photocatalysis",
            "petanque_7D": "petanque",
        }
    ).fillna(plot_df["problem"])
    plot_df["label"] = plot_df.apply(
        lambda row: fill(
            f"{row['figure_or_table']} | {problem_label.loc[row.name]} | {_pretty_condition(row['condition_a'])} vs {_pretty_condition(row['condition_b'])}",
            width=42,
        ),
        axis=1,
    )
    plot_df["annotation"] = plot_df.apply(
        lambda row: f"Holm p={row['p_value_holm']:.3g}\nCliff's delta={row['effect_size_value']:.3f}",
        axis=1,
    )
    plot_df["y"] = list(range(len(plot_df)))[::-1]
    significant = plot_df["p_value_holm"] < 0.05
    colors = significant.map({True: "#0f766e", False: "#7c3a2d"})

    fig_height = max(5.5, 0.98 * len(plot_df) + 2.2)
    fig, ax = plt.subplots(figsize=(13.4, fig_height))
    ax.axvline(0.0, color="#9ca3af", linestyle="--", linewidth=1.2)

    for row, color in zip(plot_df.itertuples(index=False), colors):
        ax.hlines(y=row.y, xmin=row.ci_lower, xmax=row.ci_upper, color=color, linewidth=2.8, alpha=0.95)
        ax.plot(
            row.central_difference_value,
            row.y,
            marker="o",
            color=color,
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=0.9,
        )
        ax.text(
            row.ci_upper + 0.35,
            row.y,
            row.annotation,
            fontsize=8.7,
            ha="left",
            va="center",
            color="#364152",
        )

    ax.set_yticks(plot_df["y"])
    ax.set_yticklabels(plot_df["label"], fontsize=9.3)
    ax.set_xlabel("Median difference at Experiment 150 (condition A minus condition B)", fontsize=10.7)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.tick_params(axis="y", pad=8)
    legend_handles = [
        Line2D([0], [0], color="#0f766e", lw=2.8, marker="o", markersize=6, label="Holm-significant"),
        Line2D([0], [0], color="#7c3a2d", lw=2.8, marker="o", markersize=6, label="Not Holm-significant"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", bbox_to_anchor=(1.0, 1.04), frameon=False, fontsize=9, ncol=2)
    fig.subplots_adjust(left=0.36, right=0.83, top=0.97, bottom=0.08)
    fig.savefig(png_path, dpi=320, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
