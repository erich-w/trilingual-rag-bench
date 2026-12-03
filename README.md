# trilingual-rag-bench

[![CI](https://github.com/erich-w/trilingual-rag-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/erich-w/trilingual-rag-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24787113.svg)](https://doi.org/10.5281/zenodo.24787113)

How well do open multilingual retrievers work across **English, Chinese (Traditional and
Simplified) and Bahasa Indonesia**, within one language, across languages and in a mixed-language
knowledge base? Measured on parallel Belebele data, with paired statistics.

<!-- FINDINGS:START -->
## Key findings

Hard mode (Belebele passages + 5,000 Wikipedia distractors per language), nDCG@10,
n = 900 questions (488 passages) per language, 95% passage-cluster bootstrap CIs, all
comparisons paired by question.

1. **The best monolingual models are not equally good across languages.** e5-base and bge-m3
   tie within a language (0.916 vs 0.915; difference −0.000 [−0.008, +0.008]). Across languages
   (mean of the 12 query≠corpus pairs) bge-m3 scores 0.848 [0.829, 0.866]: +0.066 [+0.054, +0.077]
   over e5-base and +0.022 [+0.008, +0.035] over gte-multi-base. BM25 falls from 0.795
   monolingual to 0.122 cross-lingual.
2. **Indonesian and Chinese trail English for every dense model; bge-m3 has the smallest gap.**
   Monolingual gap vs English: bge-m3 −0.018 to −0.024 (all CIs exclude 0); e5-base −0.033 to
   −0.039; gte-multi-base id −0.067 [−0.087, −0.049], zh-Hant −0.061 [−0.080, −0.042]; MiniLM
   −0.070 to −0.090. LaBSE matches English in Chinese but has the largest Indonesian gap,
   −0.104 [−0.128, −0.080].
3. **In a mixed-language corpus, cross-lingual strength costs same-language precision.** Among
   queries whose passage is in the top 10, e5-base ranks the query-language version first for
   100% (en) / 99.5% (id) / 91% (zh-Hant) / 83% (zh-Hans) of them (uniform would be 25%);
   bge-m3 for 79% / 66% / 68% / 87%; gte-multi-base for 63% / 54% / 98% / 83%. Same-language-hit
   nDCG@10 is therefore 0.085 [0.074, 0.096] lower for bge-m3 and 0.120 [0.107, 0.132] lower for
   gte-multi-base than for e5-base. LaBSE ranks the *Indonesian* version first for 60% of English
   queries.
4. **Script matters to BM25, hardly to the dense models.** BM25 (jieba) is worse on Traditional
   than Simplified (−0.088 [−0.115, −0.063]) and nearly fails across scripts (zh-Hant queries on the
   zh-Hans corpus: −0.494 vs native queries); converting the queries with OpenCC recovers +0.350
   [+0.315, +0.382]. Monolingual Hant−Hans for bge-m3 is +0.007 [−0.005, +0.018] and for e5-base
   −0.006 [−0.020, +0.007], and OpenCC conversion does not help them; gte-multi-base is the
   exception (−0.045 [−0.061, −0.030]).
5. **Distractors hurt weak models most.** Easy → hard costs e5-base 0.016–0.032 nDCG@10 per
   language, bge-m3 0.024–0.032, gte-multi-base 0.030–0.052, BM25 0.04–0.08, MiniLM 0.08–0.12 and
   LaBSE 0.10–0.16.

Easy-mode numbers, per-language tables, cross-lingual drops, language preference, the OpenCC
ablation and the McNemar family (Holm-corrected) are in [`results/leaderboard.md`](results/leaderboard.md).
<!-- FINDINGS:END -->

## What is measured

- **Data.** [Belebele](https://huggingface.co/datasets/facebook/belebele) `eng_Latn`,
  `ind_Latn`, `zho_Hant`, `zho_Hans`: the same passages and questions in all four variants.
  Passages are deduplicated (several questions share one) into a corpus keyed by a parallel id,
  and the id sets must be identical in every language (the build fails loudly otherwise).
  Queries are the questions (no answer options); the relevant document is the question's
  passage.
- **Corpora.** `mono:<lang>` (one language) and `mixed` (all four together). **Easy** = Belebele
  passages only; **hard** = + 5,000 Wikipedia chunks per language variant (seeded, roughly
  Belebele-length; zh chunks routed to Hant/Hans by read-only OpenCC script detection).
- **Systems.** BM25 (jieba for Chinese) and six dense models pinned in [`models.toml`](models.toml),
  each with its documented prompt format (e5: `query: ` / `passage: `). Exact cosine search in
  numpy; embeddings cached on disk.
- **Metrics.** Recall@1/5/10, MRR@10, nDCG@10 (headline). In the mixed corpus every table
  reports both an **any-language hit** (any version of the passage counts) and a
  **same-language hit** (only the query-language version counts). Ties count against the gold
  document.
- **Statistics.** Everything is paired by query id. 95% CIs from 2,000 bootstrap resamples over
  *passages* (questions sharing a passage are resampled together), fixed seed. McNemar's exact
  test on Recall@1 for a declared family of comparisons, Holm-corrected.

## Leaderboard

<!-- LEADERBOARD:START -->
Hard mode, nDCG@10 with 95% CIs, n = 900 per language. Corpus sizes: mono 5,488, mixed 21,952
documents. **mixed, any-lang hit**: any language version of the passage counts; **mixed,
same-lang hit**: only the query-language version counts.

| # | system | monolingual | cross-lingual | mixed, any-lang hit | mixed, same-lang hit | mono R@1 | mono R@10 |
|---|---|---|---|---|---|---|---|
| 1 | `bge-m3+bge-reranker-v2-m3` | 0.950 [0.937, 0.962] | 0.906 [0.890, 0.921] | 0.940 [0.925, 0.954] | 0.819 [0.803, 0.833] | 0.924 | 0.973 |
| 2 | `e5-base` | 0.916 [0.901, 0.930] | 0.783 [0.763, 0.802] | 0.914 [0.899, 0.929] | 0.891 [0.876, 0.906] | 0.864 | 0.964 |
| 3 | `bge-m3` | 0.915 [0.899, 0.930] | 0.848 [0.829, 0.866] | 0.900 [0.881, 0.917] | 0.806 [0.788, 0.823] | 0.861 | 0.965 |
| 4 | `e5-small` | 0.888 [0.871, 0.904] | 0.656 [0.635, 0.678] | 0.887 [0.870, 0.902] | 0.877 [0.859, 0.893] | 0.824 | 0.948 |
| 5 | `gte-multi-base` | 0.876 [0.859, 0.893] | 0.827 [0.808, 0.845] | 0.879 [0.861, 0.897] | 0.772 [0.753, 0.791] | 0.810 | 0.937 |
| 6 | `bm25` | 0.795 [0.774, 0.815] | 0.122 [0.109, 0.136] | 0.778 [0.756, 0.799] | 0.771 [0.749, 0.792] | 0.713 | 0.874 |
| 7 | `minilm-l12` | 0.723 [0.698, 0.748] | 0.674 [0.647, 0.699] | 0.695 [0.666, 0.721] | 0.495 [0.474, 0.516] | 0.615 | 0.833 |
| 8 | `labse` | 0.651 [0.624, 0.677] | 0.581 [0.554, 0.608] | 0.612 [0.583, 0.641] | 0.446 [0.422, 0.470] | 0.522 | 0.784 |

Ranks 2 and 3 (`e5-base`, `bge-m3`) are a statistical tie on the monolingual column (see
finding 1). Rank 1 is the stretch system: `bge-m3` retrieves, then the `bge-reranker-v2-m3`
cross-encoder reorders its top 20. It was run in hard mode only and is not part of the key
findings above, which compare the single-stage retrievers. Over plain `bge-m3` it gains +0.034
[+0.027, +0.043] monolingual and +0.041 [+0.032, +0.051] on the mixed corpus (any-language hit).

![Cross-lingual nDCG@10 heatmaps, hard mode](results/heatmaps/grid__hard.png)

![Monolingual gap vs English, hard mode](results/language_gap__hard.png)

Full tables (easy mode, per language, cross-lingual drops, script gap, language preference, easy
vs hard, McNemar with Holm correction): [`results/leaderboard.md`](results/leaderboard.md).
<!-- LEADERBOARD:END -->

## Run notes

- `gte-multi-base` ships custom modelling code that fails under transformers 5.x, so its job ran
  with transformers 4.57.6 (`extra_requirements` in `models.toml`); every other system ran with
  5.22.1. Exact versions per system are in `results/manifest.json`.
- `bge-m3` does not fit easy + hard in one 6-hour CI job on 2 vCPUs, so it ran in four staged jobs
  (easy; hard en+id; hard zh-Hant+zh-Hans; hard mixed). The embedding cache carries over between
  stages and partial run files are merged corpus by corpus (`trirag merge-runs`), with the data
  fingerprint and question order checked on every merge.
- `bge-m3+bge-reranker-v2-m3` was run locally on a GPU, not on the CI runners, so its runtime is
  not comparable with the figures under [Reproduce](#reproduce).

## Reproduce

```bash
uv sync --all-extras          # Python ≥ 3.10; torch comes with the `dense` extra
uv run trirag verify-hub      # check dataset/model facts against the Hub -> docs/hub_snapshot.json
uv run trirag data            # download Belebele + Wikipedia, build corpora, write manifest
uv run trirag run --models all --mode easy,hard   # prints texts to embed + runtime estimate first
uv run trirag report --out results/
```

<!-- RUNTIME:START -->
Measured on GitHub-hosted runners (2 vCPU, 7.9 GB RAM, CPU only), one job per system, easy +
hard: data build 1 min; BM25 1 min; MiniLM 22 min; e5-small 28 min; e5-base 1 h 34 min;
LaBSE 1 h 52 min; gte-multi-base 2 h 08 min; bge-m3 about 6 h of embedding, split into staged
jobs. About 25,500 texts are embedded per dense model;
reruns reuse the embedding cache. A GPU is much faster.
<!-- RUNTIME:END -->

The same pipeline runs on GitHub Actions: **Actions → Benchmark → Run workflow** (one CPU job
per system; results are committed to the branch). Every run records dataset and model revisions,
seeds, package versions and the data fingerprint in [`results/manifest.json`](results/manifest.json).

Other commands:

```bash
uv run trirag models                                   # configured systems and prompts
uv run trirag run --models bge-m3 --corpus mixed       # a subset of the grid
uv run trirag run --models bge-m3+bge-reranker-v2-m3 --mode hard --corpus mixed   # reranker
uv run trirag rag --llm ollama:qwen2.5:7b --limit 200  # Track B: RAG answering
uv run trirag cs --models all                          # Track C: code-switched queries
```

## Tracks B and C

- **Track B (RAG answering)** — closed-book vs oracle passage vs top-k retrieved passages
  (`mono` and `mixed`), per language, with any OpenAI-compatible endpoint (Ollama) or Claude.
  Answers are parsed strictly; unparseable outputs count as wrong and are reported. All calls are
  cached. Not run yet: it needs an LLM endpoint.
- **Track C (code-switched queries)** — loader, validator, worksheet export and paired
  evaluation are in place ([`docs/track_c.md`](docs/track_c.md)). `data/code_switched.jsonl`
  holds 45 LLM-drafted queries, all `verified: false`; no Track C result is reported until a
  native speaker has checked them.

## Limitations

- Belebele passages are translations from English sources, so the Indonesian and Chinese text is
  partly translationese, and the questions skew towards general-knowledge topics.
- There are relatively few unique passages (488). Hard mode reduces saturation but adds a small
  risk of false negatives when a Wikipedia distractor covers the same topic.
- Results depend on the pinned model revisions and may not transfer to other domains.
- Retrieval queries are reading-comprehension questions written *about* a passage, so they share
  more vocabulary with it than real user queries do; BM25 benefits most from this.
- Chinese distractors come from zh Wikipedia split by detected script, not from separate
  Traditional and Simplified sources; the Traditional pool reflects whichever Wikipedia articles
  were written in Traditional characters. Distractors are sampled from 2 seeded parquet shards
  per Wikipedia language, not from the whole dump.
- `minilm-l12` keeps its sentence-transformers default of 128 tokens and truncates 28% of all
  inputs it embeds (queries, passages and distractors together); LaBSE (256) truncates 0.1%, the e5 models
  none. MiniLM's scores partly reflect that limit. The gte-multi-base truncation rate was not
  recorded: its committed run re-scored from cached embeddings.
- The dataset and model facts were first taken from secondary sources and are checked
  mechanically against the Hub by `trirag verify-hub` before every run ([`docs/sources.md`](docs/sources.md), [`docs/hub_snapshot.json`](docs/hub_snapshot.json)).

## How it was built

Built with [Claude Code](https://claude.com/claude-code) as an AI pair programmer, working
from a written specification, with tests, strict type checks and CI as the bar for every
change. Commits written with Claude carry a `Co-Authored-By: Claude` trailer.

## Licences

| component | licence |
|---|---|
| this code | MIT ([`LICENSE`](LICENSE)) |
| Belebele (`facebook/belebele`) | CC BY-SA 4.0 |
| Wikipedia (`wikimedia/wikipedia`) | CC BY-SA 3.0 / GFDL |
| intfloat/multilingual-e5-small, -base | MIT |
| BAAI/bge-m3, BAAI/bge-reranker-v2-m3 | MIT / Apache-2.0 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | Apache-2.0 |
| sentence-transformers/LaBSE | Apache-2.0 |
| Alibaba-NLP/gte-multilingual-base | Apache-2.0 |
| rank-bm25, jieba, OpenCC | Apache-2.0, MIT, Apache-2.0 |

No dataset text is committed; only code, manifests and results (per-query ranks, metrics).

## Citation

```bibtex
@software{trilingual_rag_bench,
  title  = {trilingual-rag-bench: multilingual retrieval across English, Chinese (Hant/Hans) and Indonesian},
  author = {Erich},
  year   = {2026},
  url    = {https://github.com/erich-w/trilingual-rag-bench},
  doi    = {10.5281/zenodo.24787113}
}

@inproceedings{bandarkar-etal-2024-belebele,
  title     = {The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants},
  author    = {Bandarkar, Lucas and Liang, Davis and Muller, Benjamin and Artetxe, Mikel and Shukla, Satya Narayan and Husa, Donald and Goyal, Naman and Krishnan, Abhinandan and Zettlemoyer, Luke and Khabsa, Madian},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2024},
  pages     = {749--775}
}
```
