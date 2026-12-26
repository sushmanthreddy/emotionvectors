"""Render the intervention diagram, the saved pair effects, and a one-page brief."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator

from emotion_vectors.plotting import plot_style, save_figure

INK = "#132936"
MUTED = "#465b66"
TEAL = "#007a76"
ORANGE = "#a74a1d"
PAPER = "#f8f7f2"
LINE = "#bdc9c9"


def box(ax: Axes, x: float, y: float, w: float, h: float, color: str) -> None:
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.015", fc=color, ec="none")
    )


def arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", color=MUTED, mutation_scale=11, lw=0.9)
    )


def diagram(ax: Axes) -> None:
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    headers = [
        (0.018, "SAME TWO TASKS"),
        (0.288, "FORK THE PROMPT"),
        (0.553, "AT LAYER 32"),
        (0.804, "SCORE"),
    ]
    for x, label in headers:
        ax.text(x, 0.965, label, color=MUTED, fontsize=8.3, weight="bold", va="top")
    box(ax, 0, 0.168, 0.249, 0.615, "#edf0ee")
    ax.text(0.018, 0.649, "Example task pair", fontsize=10, weight="bold", color=INK, va="center")
    ax.text(
        0.018,
        0.509,
        "Checklist for a live demo\nor a casual team demo",
        fontsize=9.2,
        color=INK,
        va="top",
        linespacing=1.25,
    )
    for y, name, prompt, color, action in (
        (0.505, "Self-report", "State a preference", "#d9eeea", "Stated task"),
        (0.168, "Choice", "Pick and start a task", "#f5e6d9", "Label + task title"),
    ):
        box(ax, 0.274, y, 0.252, 0.278, color)
        box(ax, 0.789, y, 0.21, 0.278, "#edf0ee")
        ax.text(0.288, y + 0.175, name, fontsize=10.2, weight="bold", color=INK, va="center")
        ax.text(0.288, y + 0.079, prompt, fontsize=8.6, color=INK, va="center")
        ax.text(0.804, y + 0.139, action, fontsize=9, color=INK, va="center")
        for source, dest in ((0.25, 0.274), (0.526, 0.541), (0.767, 0.789)):
            arrow(ax, (source, y + 0.139), (dest, y + 0.139))
    box(ax, 0.541, 0.168, 0.226, 0.615, "#dfebee")
    ax.text(0.553, 0.648, "Last prompt token", fontsize=9.4, weight="bold", color=INK, va="center")
    ax.text(
        0.553,
        0.50,
        "Remove anxious\ncomponent, leave intact,\nor use a matched edit",
        fontsize=8.6,
        color=INK,
        va="top",
        linespacing=1.20,
    )


def graph(ax: Axes, rows: list[dict[str, str]], summary: dict[str, Any]) -> None:
    arms = [("anxious", "o"), ("random_1", "s"), ("random_2", "D")]
    shown = []
    for branch, center, color in (("report", 1.0, TEAL), ("choice", 0.0, ORANGE)):
        for (condition, marker), offset in zip(arms, (0.13, -0.13, -0.34), strict=True):
            results = summary["effects"][condition][branch]
            stats = results["effect"]
            mean = stats["mean"] * 100
            low, high = (100 * value for value in stats["interval_95"])
            shown.extend((low, mean, high))
            if condition == "anxious":
                effects = [
                    float(row["effect"]) * 100
                    for row in rows
                    if row["condition"] == condition and row["branch"] == branch
                ]
                shown.extend(effects)
                point_rows = center + 0.38 + np.linspace(-0.11, 0.11, num=len(effects))
                ax.scatter(
                    effects,
                    point_rows,
                    marker="_",
                    color=color,
                    s=21,
                    alpha=0.6,
                    linewidths=1.0,
                    zorder=3,
                )
            weight = 2.3 if condition == "anxious" else 1.2
            ax.hlines(center + offset, low, high, color, linewidth=weight, zorder=4)
            ax.scatter(
                mean,
                center + offset,
                s=35,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.7,
                zorder=5,
            )

    span = min(110, max(5, max(abs(x) for x in shown) * 1.21))
    ax.axvline(0, color=MUTED, lw=1, zorder=2)
    ax.text(0, 1.59, "No change vs. baseline", color=MUTED, fontsize=8, ha="center", va="bottom")
    ax.set(
        xlim=(-span, span),
        ylim=(-0.52, 1.70),
        yticks=[0.11, 1.11],
        yticklabels=["Choice", "Self-report"],
    )
    ax.set_xlabel(
        "Change in verified selections (percentage points)",
        fontsize=9.5,
        color=INK,
        labelpad=5,
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, symmetric=True))
    ax.tick_params(axis="both", labelsize=9, length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=LINE, alpha=0.65, linewidth=0.6, linestyle="-")
    ax.set_facecolor(PAPER)


def graph_title(fig: Figure, left: float, y: float, subtitle_y: float, sample_size: int) -> None:
    fig.text(
        left,
        y,
        "Did the edit change higher-stakes selections?",
        fontsize=15.5,
        weight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        left,
        subtitle_y,
        f"{sample_size} held-out task pairs  ·  one faint tick per pair for anxious removal",
        fontsize=9.6,
        color=MUTED,
        va="top",
    )


def graph_legend(ax: Axes) -> None:
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.hlines(0.5, 0.014, 0.054, INK, lw=1.6)
    ax.scatter(0.034, 0.5, c=INK, s=26, zorder=3)
    ax.text(0.066, 0.5, "Anxious removal", fontsize=8.2, color=INK, va="center")
    ax.scatter(0.285, 0.5, marker="s", c=INK, s=20)
    ax.text(0.302, 0.5, "Random 1", fontsize=8.2, color=INK, va="center")
    ax.scatter(0.445, 0.5, marker="D", c=INK, s=20)
    ax.text(0.464, 0.5, "Random 2", fontsize=8.2, color=INK, va="center")
    ax.text(
        0.632, 0.5, "Mean and 95% pair-bootstrap interval", fontsize=8.2, color=INK, va="center"
    )


def styled_figure(size: tuple[float, float]) -> Figure:
    return plt.figure(figsize=size, facecolor=PAPER)


def brief(
    out: Path,
    rows: list[dict[str, str]],
    summary: dict[str, Any],
    copy: dict[str, Any],
) -> None:
    fig = styled_figure((8.5, 11))
    fig.text(
        0.067,
        0.958,
        "RESEARCH PILOT   /   QWEN2.5-14B-INSTRUCT",
        fontsize=9,
        weight="bold",
        color=TEAL,
        va="top",
    )
    fig.text(
        0.067,
        0.921,
        "Does the same emotion direction\naffect what a model says and does?",
        fontsize=26,
        weight="bold",
        color=INK,
        va="top",
        linespacing=1.12,
    )
    fig.text(
        0.067,
        0.799,
        copy["headline"],
        fontsize=13,
        weight="bold",
        color=INK,
        va="top",
        linespacing=1.24,
    )
    diagram(fig.add_axes((0.067, 0.589, 0.866, 0.135)))
    fig.text(
        0.067, 0.593, copy["diagram_caption"], fontsize=8.8, color=MUTED, va="top", linespacing=1.22
    )
    graph_title(fig, 0.067, 0.527, 0.493, len(summary["pairs"]))
    graph(fig.add_axes((0.173, 0.300, 0.737, 0.158)), rows, summary)
    graph_legend(fig.add_axes((0.067, 0.225, 0.866, 0.026)))
    fig.text(
        0.067, 0.214, copy["graph_caption"], fontsize=8.8, color=MUTED, va="top", linespacing=1.22
    )
    fig.add_artist(
        plt.Line2D([0.067, 0.933], [0.156, 0.156], transform=fig.transFigure, color=LINE, lw=0.8)
    )
    fig.text(0.067, 0.138, "WEEK ONE", fontsize=8.5, weight="bold", color=TEAL, va="top")
    fig.text(0.067, 0.118, copy["next"], fontsize=10.2, color=INK, va="top", linespacing=1.30)
    fig.text(0.067, 0.046, "PRIMARY SOURCES", fontsize=8.2, color=MUTED, va="bottom")
    for x, source in zip((0.240, 0.520), copy["sources"], strict=True):
        source_line = fig.text(x, 0.046, source["label"], fontsize=8.5, color=TEAL, va="bottom")
        source_line.set_url(source["url"])
    fig.savefig(
        out / "visual_brief.pdf",
        format="pdf",
        facecolor=PAPER,
        metadata={"Title": "Does the same emotion direction affect what a model says and does?"},
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effects", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--copy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.effects.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads(args.summary.read_text())
    copy = json.loads(args.copy.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    with plot_style():
        fig = styled_figure((8, 1.95))
        diagram(fig.add_axes((0.025, 0.16, 0.95, 0.78)))
        fig.text(
            0.025,
            0.16,
            copy["diagram_caption"],
            fontsize=8.4,
            color=MUTED,
            va="top",
            linespacing=1.2,
        )
        save_figure(fig, args.out / "diagram", close=True)
        fig = styled_figure((8, 4.5))
        graph_title(fig, 0.04, 0.94, 0.85, len(summary["pairs"]))
        graph(fig.add_axes((0.15, 0.34, 0.80, 0.39)), rows, summary)
        graph_legend(fig.add_axes((0.039, 0.16, 0.93, 0.09)))
        fig.text(
            0.04, 0.135, copy["graph_caption"], fontsize=8.5, color=MUTED, va="top", linespacing=1.2
        )
        save_figure(fig, args.out / "effects", close=True)
        brief(args.out, rows, summary, copy)


if __name__ == "__main__":
    main()
