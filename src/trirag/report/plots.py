"""Heatmaps and summary figures (static PNGs for the README).

Colour rules: one-hue sequential ramp (light→dark blue) for magnitudes on a fixed 0–1 scale so
panels are comparable; the first three categorical slots for the three languages compared with
English; text in neutral inks, never in series colours.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from trirag.config import LANG_LABELS

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SEQ = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]  # slots 1–3 (validated all-pairs)
CMAP = LinearSegmentedColormap.from_list("trirag_seq", SEQ)

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.edgecolor": GRID,
        "font.size": 10,
        "axes.titlesize": 11,
    }
)


def _text_color(v: float) -> str:
    return "#ffffff" if v >= 0.55 else INK


def _heat(ax: Any, values: list[list[float | None]], langs: list[str], title: str) -> Any:
    labels = [LANG_LABELS[x] for x in langs]
    data = [[(v if v is not None else float("nan")) for v in row] for row in values]
    im = ax.imshow(data, cmap=CMAP, vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(langs)), labels, fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(len(langs)), labels, fontsize=8)
    ax.set_xlabel("corpus language")
    ax.set_ylabel("query language")
    ax.set_title(title, color=INK)
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            if v is not None:
                ax.text(
                    j, i, f"{v:.2f}", ha="center", va="center", color=_text_color(v), fontsize=9
                )
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    return im


def heatmap(matrix: dict[str, Any], system: str, mode: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=150)
    im = _heat(
        ax, matrix["values"], matrix["rows_query_lang"], f"{system} — {mode} ({matrix['metric']})"
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK_2, length=0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def heatmap_grid(
    matrices: dict[str, dict[str, Any]], systems: list[str], mode: str, path: Path, metric: str
) -> Path | None:
    systems = [s for s in systems if mode in matrices.get(s, {})]
    if not systems:
        return None
    ncol = min(4, len(systems))
    nrow = (len(systems) + ncol - 1) // ncol
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(3.3 * ncol, 3.2 * nrow + 0.6), dpi=150, squeeze=False
    )
    im = None
    for k, ax in enumerate(axes.flat):
        if k >= len(systems):
            ax.axis("off")
            continue
        m = matrices[systems[k]][mode]
        im = _heat(ax, m["values"], m["rows_query_lang"], systems[k])
        if k % ncol:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        if k < len(systems) - ncol:
            ax.set_xlabel("")
    fig.suptitle(
        f"Cross-lingual {metric}, {mode} mode (rows: query language, cols: corpus)",
        color=INK,
        fontsize=12,
    )
    if im is not None:
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=INK_2, length=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def language_gap_plot(
    gap: dict[str, dict[str, Any]], systems: list[str], mode: str, path: Path, metric: str
) -> Path | None:
    """Dot + 95% CI: monolingual score of each language minus English, per system."""
    systems = [s for s in systems if mode in gap.get(s, {})]
    if not systems:
        return None
    langs = list(gap[systems[0]][mode])
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(systems) + 1.4), dpi=150)
    offsets = {lang: (i - (len(langs) - 1) / 2) * 0.22 for i, lang in enumerate(langs)}
    for j, lang in enumerate(langs):
        ys, xs, lo, hi = [], [], [], []
        for i, s in enumerate(systems):
            d = gap[s][mode].get(lang)
            if d is None:
                continue
            ys.append(i + offsets[lang])
            xs.append(d["diff"])
            lo.append(d["diff"] - d["lo"])
            hi.append(d["hi"] - d["diff"])
        ax.errorbar(
            xs,
            ys,
            xerr=[lo, hi],
            fmt="o",
            ms=6,
            color=CAT[j % len(CAT)],
            ecolor=CAT[j % len(CAT)],
            elinewidth=2,
            capsize=0,
            label=f"{LANG_LABELS[lang]} − en",
        )
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_yticks(range(len(systems)), systems)
    ax.invert_yaxis()
    ax.set_xlabel(f"Δ {metric} vs English (monolingual, {mode}); 95% paired bootstrap CI")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(
        frameon=False, loc="lower left", ncol=len(langs), bbox_to_anchor=(0, 1.0), labelcolor=INK
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def preference_plot(pref: dict[str, Any], system: str, mode: str, path: Path) -> Path | None:
    """Share of found queries whose top-ranked gold version is in each language (mixed corpus)."""
    if mode not in pref.get(system, {}):
        return None
    per_q = pref[system][mode]
    qlangs = list(per_q)
    vlangs = list(next(iter(per_q.values()))["first_lang_share"])
    values: list[list[float | None]] = [
        [per_q[q]["first_lang_share"][v] for v in vlangs] for q in qlangs
    ]
    fig, ax = plt.subplots(figsize=(4.8, 4.0), dpi=150)
    im = ax.imshow(
        [[x if x is not None else float("nan") for x in r] for r in values],
        cmap=CMAP,
        vmin=0,
        vmax=1,
    )
    ax.set_xticks(range(len(vlangs)), [LANG_LABELS[v] for v in vlangs])
    ax.set_yticks(range(len(qlangs)), [LANG_LABELS[q] for q in qlangs])
    ax.set_xlabel("language of top-ranked gold version")
    ax.set_ylabel("query language")
    ax.set_title(f"{system} — mixed corpus, {mode}\n(share; uniform = 0.25)", color=INK)
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            if v is not None:
                ax.text(
                    j, i, f"{v:.2f}", ha="center", va="center", color=_text_color(v), fontsize=9
                )
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
