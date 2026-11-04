"""``results/leaderboard.md``: every table labelled with metric, mode, n and CI method."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from trirag.config import LANG_LABELS


def est(e: dict[str, Any] | None, digits: int = 3) -> str:
    if not e:
        return "–"
    return f"{e['mean']:.{digits}f} [{e['lo']:.{digits}f}, {e['hi']:.{digits}f}]"


def diff(d: dict[str, Any] | None, digits: int = 3) -> str:
    if not d:
        return "–"
    star = " *" if d.get("significant") else ""
    return f"{d['diff']:+.{digits}f} [{d['lo']:+.{digits}f}, {d['hi']:+.{digits}f}]{star}"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _ci_note(res: dict[str, Any]) -> str:
    b = res["bootstrap"]
    unit = "passages (cluster bootstrap)" if b["cluster_by_passage"] else "queries"
    return (
        f"95% CIs: {b['n_resamples']} bootstrap resamples over {unit}, seed {b['seed']}. "
        f"n = {res['n_queries']} queries ({res['n_passages']} passages) per language. "
        "`*` = CI excludes 0."
    )


def leaderboard_section(res: dict[str, Any], mode: str) -> str:
    pm = res["primary_metric"]
    rows = []
    for i, r in enumerate(res["leaderboard"].get(mode, []), start=1):
        rows.append(
            [
                str(i),
                f"`{r['system']}`",
                est(r["mono"]),
                est(r["xling"]),
                est(r["mixed_any"]),
                est(r["mixed_same"]),
                f"{r['mono_all']['recall@1']:.3f}"
                if r["mono_all"]["recall@1"] is not None
                else "–",
                f"{r['mono_all']['recall@10']:.3f}"
                if r["mono_all"]["recall@10"] is not None
                else "–",
            ]
        )
    head = [
        "#",
        "system",
        f"monolingual {pm}",
        f"cross-lingual {pm}",
        f"mixed, any-lang hit {pm}",
        f"mixed, same-lang hit {pm}",
        "mono R@1",
        "mono R@10",
    ]
    return table(head, rows)


def per_lang_section(res: dict[str, Any], mode: str) -> str:
    langs = res["langs"]
    rows = []
    for r in res["leaderboard"].get(mode, []):
        rows.append([f"`{r['system']}`"] + [est(r["mono_by_lang"].get(lang)) for lang in langs])
    return table(["system"] + [f"{LANG_LABELS[x]}→{LANG_LABELS[x]}" for x in langs], rows)


def matrix_section(res: dict[str, Any], mode: str) -> str:
    parts = []
    langs = res["langs"]
    for system, by_mode in res["crosslingual_matrix"].items():
        m = by_mode.get(mode)
        if not m:
            continue
        rows = []
        for i, q in enumerate(langs):
            cells = []
            for j, _c in enumerate(langs):
                v = m["values"][i][j]
                cells.append("–" if v is None else (f"**{v:.3f}**" if i == j else f"{v:.3f}"))
            rows.append([f"q={LANG_LABELS[q]}", *cells])
        parts.append(
            f"**{system}** ({m['metric']}, rows = query language, columns = corpus language, "
            f"n = {m['n']})\n\n" + table(["", *[LANG_LABELS[c] for c in langs]], rows)
        )
        drows = []
        for i, q in enumerate(langs):
            drows.append(
                [f"q={LANG_LABELS[q]}"]
                + [
                    ("–" if m["drop"][i][j] is None else diff(m["drop"][i][j]))
                    for j in range(len(langs))
                ]
            )
        parts.append(
            "Cross-lingual drop = monolingual(q→q) − cross-lingual(q→c), paired by qid:\n\n"
            + table(["", *[LANG_LABELS[c] for c in langs]], drows)
        )
    return "\n\n".join(parts)


def gap_section(res: dict[str, Any], mode: str) -> str:
    langs = res["langs"][1:]
    rows = []
    for system, by_mode in res["language_gap"].items():
        g = by_mode.get(mode)
        if not g:
            continue
        cells = []
        for lang in langs:
            d = g.get(lang)
            if d is None:
                cells.append("–")
                continue
            rel = f" ({100 * d['relative']:+.1f}%)" if d.get("relative") is not None else ""
            cells.append(diff(d) + rel)
        rows.append([f"`{system}`", *cells])
    return table(["system"] + [f"{LANG_LABELS[x]} − en" for x in langs], rows)


def script_section(res: dict[str, Any], mode: str) -> str:
    rows = []
    keys: list[str] = []
    for by_mode in res["script_gap"].values():
        if mode in by_mode:
            keys = list(by_mode[mode])
            break
    for system, by_mode in res["script_gap"].items():
        g = by_mode.get(mode)
        if g:
            rows.append([f"`{system}`", *[diff(g.get(k)) for k in keys]])
    return table(["system", *keys], rows) if rows else "_not available_"


def easy_hard_section(res: dict[str, Any]) -> str:
    keys: list[str] = []
    for v in res["easy_vs_hard"].values():
        keys = list(v)
        break
    rows = [[f"`{s}`", *[diff(v.get(k)) for k in keys]] for s, v in res["easy_vs_hard"].items()]
    return table(["system", *keys], rows) if rows else "_needs both easy and hard runs_"


def preference_section(res: dict[str, Any], mode: str) -> str:
    rows = []
    for system, by_mode in res["language_preference"].items():
        per_q = by_mode.get(mode)
        if not per_q:
            continue
        for ql, p in per_q.items():
            share = ", ".join(
                f"{LANG_LABELS[v]} {s:.2f}" if s is not None else f"{LANG_LABELS[v]} –"
                for v, s in p["first_lang_share"].items()
            )
            med = ", ".join(f"{LANG_LABELS[v]} {r:.0f}" for v, r in p["median_rank"].items())
            chi = f"{p['chi2_p']:.1e}" if "chi2_p" in p else "–"
            rows.append(
                [
                    f"`{system}`",
                    LANG_LABELS[ql],
                    f"{p['n_found']}/{p['n_queries']}",
                    est(p["same_lang_first"], 2),
                    share,
                    chi,
                    med,
                ]
            )
    head = [
        "system",
        "query",
        "found@10 / n",
        "same-lang version first [CI]",
        "top-ranked version language (share)",
        "χ² p vs uniform",
        "median rank of each version",
    ]
    return table(head, rows)


def mcnemar_section(res: dict[str, Any]) -> str:
    rows = [
        [
            t["family"],
            t["comparison"],
            f"{t['hits_a']:.3f} vs {t['hits_b']:.3f}",
            f"{t['only_a']}/{t['only_b']}",
            f"{t['p']:.2e}",
            f"{t['p_holm']:.2e}",
            "yes" if t["reject_0.05"] else "no",
        ]
        for t in res["mcnemar"]
    ]
    return table(
        [
            "family",
            "comparison",
            "R@k (a vs b)",
            "discordant a/b",
            "p",
            "p (Holm)",
            "reject at 0.05",
        ],
        rows,
    )


def model_cmp_section(res: dict[str, Any], mode: str) -> str:
    mc = res["model_comparison"].get(mode)
    if not mc:
        return "_needs ≥ 2 systems_"
    rows = [
        [f"`{mc['best']}` − `{o}`", diff(v.get("mono")), diff(v.get("mixed_any"))]
        for o, v in mc["vs"].items()
    ]
    return table(["comparison", "monolingual avg", "mixed any-lang avg"], rows)


def ablation_section(res: dict[str, Any], mode: str) -> str:
    rows = []
    for system, by_mode in res["opencc_ablation"].items():
        for label, v in by_mode.get(mode, {}).items():
            rows.append([f"`{system}`", label, diff(v["vs_unconverted"]), diff(v["vs_native"])])
    if not rows:
        return "_not run_"
    return table(
        [
            "system",
            "converted queries → corpus",
            "vs unconverted queries",
            "vs native-script queries",
        ],
        rows,
    )


def render(res: dict[str, Any], manifest: dict[str, Any], figures: dict[str, str]) -> str:
    pm = res["primary_metric"]
    out = [
        "# trilingual-rag-bench — leaderboard",
        "",
        "Generated by `trirag report` from `results/runs/*.json`; see `results/manifest.json` "
        "for dataset/model revisions, seeds and package versions.",
        "",
        _ci_note(res),
        "",
        "Hit definitions. **mono:** the passage with the matching parallel id in the corpus "
        "language. **mixed, any-lang hit:** any of the four language versions of the passage "
        "counts (rank among non-gold documents). **mixed, same-lang hit:** only the version in "
        "the query's language counts. Ties are broken against the gold document.",
        "",
    ]
    for mode in res["modes"]:
        n_docs = _n_docs(manifest, mode)
        out += [
            f"## Leaderboard — {mode} mode",
            "",
            f"Sorted by monolingual {pm} (mean over 4 languages). Cross-lingual = mean over the "
            "12 query≠corpus pairs. Mixed = mean over 4 query languages." + n_docs,
            "",
            leaderboard_section(res, mode),
            "",
            f"### Monolingual {pm} per language — {mode}",
            "",
            per_lang_section(res, mode),
            "",
            f"### Language gap vs English — {mode} ({pm}, mono L→L minus en→en)",
            "",
            gap_section(res, mode),
            "",
            f"### Script gap (zh-Hant − zh-Hans) — {mode} ({pm})",
            "",
            script_section(res, mode),
            "",
            f"### Language preference in the mixed corpus — {mode}",
            "",
            "Among queries whose passage is found in the top 10 (any language), the share whose "
            "top-ranked gold version is in each language (uniform expectation 0.25).",
            "",
            preference_section(res, mode),
            "",
            f"### Best system vs others — {mode} ({pm})",
            "",
            model_cmp_section(res, mode),
            "",
            f"### OpenCC script ablation — {mode} ({pm})",
            "",
            ablation_section(res, mode),
            "",
            f"### Cross-lingual matrices — {mode}",
            "",
        ]
        if f"grid__{mode}" in figures:
            out += [f"![cross-lingual heatmaps]({figures[f'grid__{mode}']})", ""]
        out += [matrix_section(res, mode), ""]
    out += [
        f"## Easy vs hard (easy − hard, {pm})",
        "",
        easy_hard_section(res),
        "",
        "## McNemar tests (declared family, Holm-corrected)",
        "",
        mcnemar_section(res),
        "",
    ]
    return "\n".join(out)


def _n_docs(manifest: dict[str, Any], mode: str) -> str:
    data = manifest.get("data", {})
    n_p = data.get("belebele", {}).get("stats", {}).get("n_passages")
    if not n_p:
        return ""
    if mode == "easy":
        return f" Corpus sizes: mono {n_p}, mixed {4 * n_p} documents."
    n_d = data.get("wikipedia", {}).get("n_distractors")
    if not n_d:
        return ""
    return f" Corpus sizes: mono {n_p + n_d}, mixed {4 * (n_p + n_d)} documents."
