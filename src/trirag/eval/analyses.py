"""Headline analyses (SPEC §5.2) computed from stored per-query ranks.

All comparisons are paired by query id (the run files store every vector in the same sorted
qid order, and :func:`_vec` re-checks it) and use the passage-cluster bootstrap from
:mod:`trirag.eval.stats`.

Declared McNemar family (Recall@``mcnemar_k`` hits, hard mode, Holm-corrected together):

* F1 language gap — for every system and L ∈ {id, zh-Hant, zh-Hans}: mono(L→L) vs mono(en→en)
* F2 script gap   — for every system: mono(zh-Hant→zh-Hant) vs mono(zh-Hans→zh-Hans)
* F3 model gap    — best vs runner-up system (by mono average), per query language,
  in the mixed corpus with same-language hits
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import chisquare

from trirag.config import LANG_LABELS, Settings
from trirag.eval.metrics import METRICS, per_query
from trirag.eval.stats import bootstrap_ci, holm, mcnemar_exact, paired_bootstrap

Runs = Mapping[tuple[str, str], Mapping[str, Any]]


class _Ctx:
    def __init__(self, runs: Runs, settings: Settings) -> None:
        if not runs:
            raise ValueError("no runs found; run `trirag run` first")
        self.runs = runs
        self.s = settings
        self.langs = list(settings.langs)
        first = next(iter(runs.values()))
        self.qids: list[str] = list(first["qids"])
        self.pids: list[str] = list(first["pids"])
        for key, r in runs.items():
            if list(r["qids"]) != self.qids:
                raise ValueError(f"run {key} is not aligned by qid with the others")
        self.systems = list(dict.fromkeys(s for s, _ in runs))
        self.modes = [m for m in ("easy", "hard") if any(k[1] == m for k in runs)]

    # -- vectors ---------------------------------------------------------------------------
    def has(self, system: str, mode: str, corpus: str, ql: str) -> bool:
        r = self.runs.get((system, mode))
        if r is None or corpus not in r["corpora"]:
            return False
        return ql in r["corpora"][corpus]["queries"]

    def aggregate(self, label: str, system: str, mode: str, metric: str) -> np.ndarray | None:
        if label == "mono":
            return self.mono_avg(system, mode, metric)
        if label == "xling":
            return self.xling_avg(system, mode, metric)
        if label == "mixed_any":
            return self.mixed_avg(system, mode, metric, "rank_any")
        if label == "mixed_same":
            return self.mixed_avg(system, mode, metric, "rank_same")
        raise ValueError(label)

    def ranks(self, system: str, mode: str, corpus: str, ql: str, key: str = "rank") -> np.ndarray:
        q = self.runs[(system, mode)]["corpora"][corpus]["queries"][ql]
        if corpus == "mixed" and key == "rank":
            key = "rank_any"
        return np.asarray(q[key], dtype=np.int64)

    def vec(
        self, system: str, mode: str, corpus: str, ql: str, metric: str, key: str = "rank"
    ) -> np.ndarray:
        v = per_query(metric, self.ranks(system, mode, corpus, ql, key))
        if v.shape[0] != len(self.qids):
            raise ValueError("per-query vector not aligned with qids")
        return v

    def boot(self, v: np.ndarray) -> dict[str, Any]:
        st = self.s.stats
        return bootstrap_ci(
            v, self.pids if st.cluster_by_passage else None, st.n_bootstrap, self.s.seed, st.ci
        ).as_dict()

    def pdiff(self, a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        st = self.s.stats
        d = paired_bootstrap(
            a, b, self.pids if st.cluster_by_passage else None, st.n_bootstrap, self.s.seed, st.ci
        )
        out = d.as_dict()
        out["significant"] = d.significant
        out["relative"] = (d.diff / d.mean_b) if d.mean_b else None
        return out

    # -- aggregates ------------------------------------------------------------------------
    def mono_avg(self, system: str, mode: str, metric: str) -> np.ndarray | None:
        vs = [
            self.vec(system, mode, f"mono:{lang}", lang, metric)
            for lang in self.langs
            if self.has(system, mode, f"mono:{lang}", lang)
        ]
        return np.mean(vs, axis=0) if len(vs) == len(self.langs) else None

    def xling_avg(self, system: str, mode: str, metric: str) -> np.ndarray | None:
        vs = [
            self.vec(system, mode, f"mono:{c}", q, metric)
            for q in self.langs
            for c in self.langs
            if q != c and self.has(system, mode, f"mono:{c}", q)
        ]
        n = len(self.langs) * (len(self.langs) - 1)
        return np.mean(vs, axis=0) if len(vs) == n else None

    def mixed_avg(self, system: str, mode: str, metric: str, key: str) -> np.ndarray | None:
        vs = [
            self.vec(system, mode, "mixed", q, metric, key)
            for q in self.langs
            if self.has(system, mode, "mixed", q)
        ]
        return np.mean(vs, axis=0) if len(vs) == len(self.langs) else None


def leaderboard(ctx: _Ctx) -> dict[str, list[dict[str, Any]]]:
    pm = ctx.s.primary_metric
    out: dict[str, list[dict[str, Any]]] = {}
    for mode in ctx.modes:
        rows = []
        for system in ctx.systems:
            if (system, mode) not in ctx.runs:
                continue
            row: dict[str, Any] = {"system": system, "mode": mode, "n_queries": len(ctx.qids)}
            for label in ("mono", "xling", "mixed_any", "mixed_same"):
                v = ctx.aggregate(label, system, mode, pm)
                row[label] = ctx.boot(v) if v is not None else None
                all_m: dict[str, float | None] = {}
                for m in METRICS:
                    x = ctx.aggregate(label, system, mode, m)
                    all_m[m] = float(x.mean()) if x is not None else None
                row[f"{label}_all"] = all_m
            row["mono_by_lang"] = {
                lang: ctx.boot(ctx.vec(system, mode, f"mono:{lang}", lang, pm))
                for lang in ctx.langs
                if ctx.has(system, mode, f"mono:{lang}", lang)
            }
            rows.append(row)
        rows.sort(key=lambda r: -(r["mono"]["mean"] if r["mono"] else -1.0))
        out[mode] = rows
    return out


def crosslingual_matrix(ctx: _Ctx, metric: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for system in ctx.systems:
        out[system] = {}
        for mode in ctx.modes:
            if (system, mode) not in ctx.runs:
                continue
            vals: list[list[float | None]] = []
            cis: list[list[list[float] | None]] = []
            drops: list[list[dict[str, Any] | None]] = []
            for q in ctx.langs:
                vrow: list[float | None] = []
                crow: list[list[float] | None] = []
                drow: list[dict[str, Any] | None] = []
                for c in ctx.langs:
                    if not ctx.has(system, mode, f"mono:{c}", q):
                        vrow.append(None)
                        crow.append(None)
                        drow.append(None)
                        continue
                    v = ctx.vec(system, mode, f"mono:{c}", q, metric)
                    e = ctx.boot(v)
                    vrow.append(e["mean"])
                    crow.append([e["lo"], e["hi"]])
                    if q != c and ctx.has(system, mode, f"mono:{q}", q):
                        mono = ctx.vec(system, mode, f"mono:{q}", q, metric)
                        drow.append(ctx.pdiff(mono, v))  # drop = monolingual - cross-lingual
                    else:
                        drow.append(None)
                vals.append(vrow)
                cis.append(crow)
                drops.append(drow)
            out[system][mode] = {
                "metric": metric,
                "rows_query_lang": ctx.langs,
                "cols_corpus_lang": ctx.langs,
                "values": vals,
                "ci": cis,
                "drop": drops,
                "n": len(ctx.qids),
            }
    return out


def language_gap(ctx: _Ctx, metric: str) -> dict[str, dict[str, dict[str, Any]]]:
    """mono(L→L) − mono(en→en), paired by qid."""
    ref = ctx.langs[0]
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for system in ctx.systems:
        out[system] = {}
        for mode in ctx.modes:
            if not ctx.has(system, mode, f"mono:{ref}", ref):
                continue
            base = ctx.vec(system, mode, f"mono:{ref}", ref, metric)
            out[system][mode] = {
                lang: ctx.pdiff(ctx.vec(system, mode, f"mono:{lang}", lang, metric), base)
                for lang in ctx.langs[1:]
                if ctx.has(system, mode, f"mono:{lang}", lang)
            }
    return out


def script_gap(ctx: _Ctx, metric: str) -> dict[str, dict[str, dict[str, Any]]]:
    """zh-Hant vs zh-Hans: as query+corpus, as corpus only, as query only (Hant − Hans)."""
    t, s = "zho_Hant", "zho_Hans"
    if t not in ctx.langs or s not in ctx.langs:
        return {}
    others = [lang for lang in ctx.langs if lang not in (t, s)]
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for system in ctx.systems:
        out[system] = {}
        for mode in ctx.modes:
            if (system, mode) not in ctx.runs:
                continue
            res: dict[str, Any] = {}

            def cmp(
                a: tuple[str, str], b: tuple[str, str], sys_: str = system, mode_: str = mode
            ) -> dict[str, Any] | None:
                """Paired diff of (corpus, query) a minus b; None if a run is missing."""
                if not (
                    ctx.has(sys_, mode_, f"mono:{a[0]}", a[1])
                    and ctx.has(sys_, mode_, f"mono:{b[0]}", b[1])
                ):
                    return None
                return ctx.pdiff(
                    ctx.vec(sys_, mode_, f"mono:{a[0]}", a[1], metric),
                    ctx.vec(sys_, mode_, f"mono:{b[0]}", b[1], metric),
                )

            pairs: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
                "monolingual": ((t, t), (s, s)),
            }
            for o in others:
                pairs[f"as_corpus[q={LANG_LABELS[o]}]"] = ((t, o), (s, o))
                pairs[f"as_query[c={LANG_LABELS[o]}]"] = ((o, t), (o, s))
            pairs["cross_script[Hant→Hans vs Hans→Hans]"] = ((s, t), (s, s))
            pairs["cross_script[Hans→Hant vs Hant→Hant]"] = ((t, s), (t, t))
            for key, (a, b) in pairs.items():
                d = cmp(a, b)
                if d is not None:
                    res[key] = d
            if not res:
                continue
            out[system][mode] = res
    return out


def easy_vs_hard(ctx: _Ctx, metric: str) -> dict[str, dict[str, dict[str, Any]]]:
    """How much the distractors cost: easy − hard, paired by qid."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    if not {"easy", "hard"} <= set(ctx.modes):
        return out
    for system in ctx.systems:
        if (system, "easy") not in ctx.runs or (system, "hard") not in ctx.runs:
            continue
        res: dict[str, Any] = {}
        for lang in ctx.langs:
            c = f"mono:{lang}"
            if ctx.has(system, "easy", c, lang) and ctx.has(system, "hard", c, lang):
                res[f"mono[{LANG_LABELS[lang]}]"] = ctx.pdiff(
                    ctx.vec(system, "easy", c, lang, metric),
                    ctx.vec(system, "hard", c, lang, metric),
                )
        for key in ("rank_any", "rank_same"):
            e = ctx.mixed_avg(system, "easy", metric, key)
            h = ctx.mixed_avg(system, "hard", metric, key)
            if e is not None and h is not None:
                res[f"mixed[{key.removeprefix('rank_')}]"] = ctx.pdiff(e, h)
        out[system] = res
    return out


def language_preference(ctx: _Ctx, k: int = 10) -> dict[str, dict[str, dict[str, Any]]]:
    """Mixed corpus: which language version of the gold passage ranks first?

    Among queries whose passage is found in the top ``k`` (any-language hit), count the language
    of the best-ranked version (ties split evenly) and compare with the uniform expectation via a
    chi-square goodness-of-fit test. Also reports the mean / median rank of each version.
    """
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for system in ctx.systems:
        out[system] = {}
        for mode in ctx.modes:
            per_q: dict[str, Any] = {}
            for ql in ctx.langs:
                if not ctx.has(system, mode, "mixed", ql):
                    continue
                q = ctx.runs[(system, mode)]["corpora"]["mixed"]["queries"][ql]
                vl = list(q["rank_by_lang"])
                r = np.array([q["rank_by_lang"][lang] for lang in vl], dtype=np.float64).T
                found = np.asarray(q["rank_any"]) <= k
                best = r == r.min(axis=1, keepdims=True)
                share = best / best.sum(axis=1, keepdims=True)
                counts = share[found].sum(axis=0)
                n_found = int(found.sum())
                same_idx = vl.index(ql)
                same_ind = share[found][:, same_idx]
                res: dict[str, Any] = {
                    "n_queries": int(r.shape[0]),
                    "n_found": n_found,
                    "k": k,
                    "first_lang_share": {
                        lang: (float(counts[j] / n_found) if n_found else None)
                        for j, lang in enumerate(vl)
                    },
                    "uniform": 1.0 / len(vl),
                    "same_lang_first": (
                        bootstrap_ci(
                            same_ind,
                            np.asarray(ctx.pids)[found] if ctx.s.stats.cluster_by_passage else None,
                            ctx.s.stats.n_bootstrap,
                            ctx.s.seed,
                            ctx.s.stats.ci,
                        ).as_dict()
                        if n_found
                        else None
                    ),
                    "mean_rank": {lang: float(r[:, j].mean()) for j, lang in enumerate(vl)},
                    "median_rank": {lang: float(np.median(r[:, j])) for j, lang in enumerate(vl)},
                }
                if n_found >= 5:
                    chi = chisquare(counts)
                    res["chi2"] = float(chi.statistic)
                    res["chi2_p"] = float(chi.pvalue)
                per_q[ql] = res
            if per_q:
                out[system][mode] = per_q
    return out


def model_comparison(ctx: _Ctx, metric: str) -> dict[str, Any]:
    """Best system (by mono average) vs every other system, paired by qid."""
    out: dict[str, Any] = {}
    for mode in ctx.modes:
        scored = [(s, v) for s in ctx.systems if (v := ctx.mono_avg(s, mode, metric)) is not None]
        if len(scored) < 2:
            continue
        scored.sort(key=lambda sv: -float(sv[1].mean()))
        best, best_v = scored[0]
        cmp: dict[str, Any] = {}
        for other, v in scored[1:]:
            entry: dict[str, Any] = {"mono": ctx.pdiff(best_v, v)}
            a = ctx.mixed_avg(best, mode, metric, "rank_any")
            b = ctx.mixed_avg(other, mode, metric, "rank_any")
            if a is not None and b is not None:
                entry["mixed_any"] = ctx.pdiff(a, b)
            cmp[other] = entry
        out[mode] = {"best": best, "runner_up": scored[1][0], "vs": cmp}
    return out


def mcnemar_family(ctx: _Ctx, comparisons: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The declared family of McNemar tests (module docstring), Holm-corrected together."""
    k = ctx.s.stats.mcnemar_k
    mode = "hard" if "hard" in ctx.modes else ctx.modes[0]
    metric = f"recall@{k}"
    tests: list[dict[str, Any]] = []

    def add(family: str, label: str, a: np.ndarray, b: np.ndarray) -> None:
        m = mcnemar_exact(a > 0, b > 0)
        tests.append(
            {
                "family": family,
                "comparison": label,
                "mode": mode,
                "metric": metric,
                "hits_a": float(a.mean()),
                "hits_b": float(b.mean()),
                **m.as_dict(),
            }
        )

    ref = ctx.langs[0]
    for system in ctx.systems:
        if not ctx.has(system, mode, f"mono:{ref}", ref):
            continue
        base = ctx.vec(system, mode, f"mono:{ref}", ref, metric)
        for lang in ctx.langs[1:]:
            if ctx.has(system, mode, f"mono:{lang}", lang):
                add(
                    "F1 language gap",
                    f"{system}: {LANG_LABELS[lang]} vs {LANG_LABELS[ref]}",
                    ctx.vec(system, mode, f"mono:{lang}", lang, metric),
                    base,
                )
        if ctx.has(system, mode, "mono:zho_Hant", "zho_Hant") and ctx.has(
            system, mode, "mono:zho_Hans", "zho_Hans"
        ):
            add(
                "F2 script gap",
                f"{system}: zh-Hant vs zh-Hans",
                ctx.vec(system, mode, "mono:zho_Hant", "zho_Hant", metric),
                ctx.vec(system, mode, "mono:zho_Hans", "zho_Hans", metric),
            )
    mc = comparisons.get(mode)
    if mc:
        best, second = mc["best"], mc["runner_up"]
        for ql in ctx.langs:
            if ctx.has(best, mode, "mixed", ql) and ctx.has(second, mode, "mixed", ql):
                add(
                    "F3 model gap",
                    f"{best} vs {second} (mixed, same-lang, q={LANG_LABELS[ql]})",
                    ctx.vec(best, mode, "mixed", ql, metric, "rank_same"),
                    ctx.vec(second, mode, "mixed", ql, metric, "rank_same"),
                )
    adj = holm([t["p"] for t in tests])
    for t, p in zip(tests, adj, strict=True):
        t["p_holm"] = p
        t["reject_0.05"] = p < 0.05
    return tests


def opencc_ablation(ctx: _Ctx, metric: str) -> dict[str, dict[str, Any]]:
    """Script conversion of queries (stretch): converted vs original cross-script queries."""
    out: dict[str, dict[str, Any]] = {}
    pairs = (
        ("zho_Hant@t2s", "zho_Hant", "zho_Hans"),
        ("zho_Hans@s2t", "zho_Hans", "zho_Hant"),
    )
    for system in ctx.systems:
        for mode in ctx.modes:
            res: dict[str, Any] = {}
            for label, src, tgt in pairs:
                c = f"mono:{tgt}"
                if not ctx.has(system, mode, c, label):
                    continue
                conv = ctx.vec(system, mode, c, label, metric)
                res[f"{label}→{tgt}"] = {
                    "vs_unconverted": ctx.pdiff(conv, ctx.vec(system, mode, c, src, metric)),
                    "vs_native": ctx.pdiff(conv, ctx.vec(system, mode, c, tgt, metric)),
                }
            if res:
                out.setdefault(system, {})[mode] = res
    return out


def run_all(runs: Runs, settings: Settings) -> dict[str, Any]:
    ctx = _Ctx(runs, settings)
    pm = settings.primary_metric
    comparisons = model_comparison(ctx, pm)
    return {
        "primary_metric": pm,
        "n_queries": len(ctx.qids),
        "n_passages": len(set(ctx.pids)),
        "systems": ctx.systems,
        "modes": ctx.modes,
        "langs": ctx.langs,
        "bootstrap": {
            "n_resamples": settings.stats.n_bootstrap,
            "ci": settings.stats.ci,
            "cluster_by_passage": settings.stats.cluster_by_passage,
            "seed": settings.seed,
        },
        "leaderboard": leaderboard(ctx),
        "crosslingual_matrix": crosslingual_matrix(ctx, pm),
        "language_gap": language_gap(ctx, pm),
        "script_gap": script_gap(ctx, pm),
        "easy_vs_hard": easy_vs_hard(ctx, pm),
        "language_preference": language_preference(ctx),
        "model_comparison": comparisons,
        "mcnemar": mcnemar_family(ctx, comparisons),
        "opencc_ablation": opencc_ablation(ctx, pm),
    }


def per_lang_metrics(
    runs: Runs, system: str, mode: str, corpus: str, langs: Sequence[str]
) -> dict[str, dict[str, float]]:
    """All metrics per query language for one corpus (used in detailed tables)."""
    r = runs[(system, mode)]["corpora"][corpus]["queries"]
    out: dict[str, dict[str, float]] = {}
    for ql in langs:
        if ql not in r:
            continue
        key = "rank_any" if corpus == "mixed" else "rank"
        ranks = np.asarray(r[ql][key])
        out[ql] = {m: float(per_query(m, ranks).mean()) for m in METRICS}
        if corpus == "mixed":
            same = np.asarray(r[ql]["rank_same"])
            out[ql].update({f"same_{m}": float(per_query(m, same).mean()) for m in METRICS})
    return out
