"""``trirag report``: analyses -> results.json, leaderboard.md, heatmaps/*.png."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trirag.config import Settings
from trirag.eval.analyses import run_all
from trirag.eval.runner import load_runs
from trirag.manifest import read_manifest, update_manifest
from trirag.report import json as json_report
from trirag.report import markdown, plots


def best_system(res: dict[str, Any], mode: str) -> str | None:
    rows = res["leaderboard"].get(mode) or []
    return rows[0]["system"] if rows else None


def build_report(settings: Settings, out: Path, runs_dir: Path | None = None) -> dict[str, Path]:
    runs = load_runs(runs_dir or settings.results_dir)
    res = run_all(runs, settings)
    manifest = read_manifest(settings.manifest_path)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    figures: dict[str, str] = {}
    pm = res["primary_metric"]
    for system, by_mode in res["crosslingual_matrix"].items():
        for mode, m in by_mode.items():
            p = plots.heatmap(m, system, mode, out / "heatmaps" / f"{system}__{mode}.png")
            written[f"heatmap:{system}:{mode}"] = p
    for mode in res["modes"]:
        g = plots.heatmap_grid(
            res["crosslingual_matrix"],
            res["systems"],
            mode,
            out / "heatmaps" / f"grid__{mode}.png",
            pm,
        )
        if g:
            figures[f"grid__{mode}"] = f"heatmaps/{g.name}"
            written[f"grid:{mode}"] = g
        lg = plots.language_gap_plot(
            res["language_gap"],
            [r["system"] for r in res["leaderboard"].get(mode, [])],
            mode,
            out / f"language_gap__{mode}.png",
            pm,
        )
        if lg:
            written[f"gap:{mode}"] = lg
        best = best_system(res, mode)
        if best:
            pp = plots.preference_plot(
                res["language_preference"],
                best,
                mode,
                out / f"language_preference__{best}__{mode}.png",
            )
            if pp:
                written[f"pref:{mode}"] = pp
    written["results.json"] = json_report.write(
        json_report.build(res, runs, settings, manifest), out / "results.json"
    )
    md = markdown.render(res, manifest, figures)
    (out / "leaderboard.md").write_text(md, encoding="utf-8", newline="\n")
    written["leaderboard.md"] = out / "leaderboard.md"
    update_manifest(
        settings.manifest_path,
        "report",
        {
            "out": str(out),
            "files": sorted(str(p) for p in written.values()),
            "primary_metric": pm,
            "systems": res["systems"],
            "modes": res["modes"],
        },
    )
    return written
