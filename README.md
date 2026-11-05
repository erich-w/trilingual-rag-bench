# trilingual-rag-bench

How well do open multilingual retrievers work across **English, Chinese (Traditional and
Simplified) and Bahasa Indonesia**, within one language, across languages and in a mixed-language
knowledge base? Measured on parallel Belebele data, with paired statistics.

<!-- FINDINGS:START -->
## Key findings

Hard mode (Belebele passages + 5,000 Wikipedia distractors per language), nDCG@10,
n = 900 questions (488 passages) per language, 95% passage-cluster bootstrap CIs, paired by
question. **Partial: 6 of 7 systems;** `bge-m3` is still running (see [Status](#status)).

1. **The best monolingual model is not the best cross-lingual one.** e5-base leads within a
   language (0.916 [0.901, 0.930]); gte-multi-base leads across languages (0.827 [0.808, 0.845]
   averaged over the 12 query≠corpus pairs, +0.044 [+0.031, +0.058] over e5-base). BM25 falls
   from 0.795 monolingual to 0.122 cross-lingual. e5-base's hardest pairs are Chinese queries
   against the Indonesian corpus (0.65 / 0.63, vs 0.90 / 0.91 monolingual).
2. **Indonesian and Chinese trail English for every dense model.** Monolingual gap vs English,
   e5-base: id −0.033 [−0.046, −0.021], zh-Hant −0.039 [−0.053, −0.026], zh-Hans −0.033
   [−0.046, −0.020]; gte-multi-base: id −0.067 [−0.087, −0.049], zh-Hant −0.061 [−0.080, −0.042];
   MiniLM −0.070 to −0.090. LaBSE is the exception for Chinese (≈ English) but has the largest
   Indonesian gap, −0.104 [−0.128, −0.080].
3. **In a mixed-language corpus, language-agnostic retrieval and same-language retrieval pull
   apart.** Among queries whose passage is in the top 10, e5-base ranks the query-language
   version first for 100% (en) and 99.5% (id) of them, and the same-script version for 91%
   (zh-Hant) / 83% (zh-Hans); uniform would be 25%. gte-multi-base does so for only 63% (en) and
   54% (id), so its same-language-hit score is 0.120 [0.107, 0.132] below e5-base although its
   any-language score is close. MiniLM: 40–45%. LaBSE ranks the *Indonesian* version first for
   60% of English queries.
4. **Script matters most to BM25.** BM25 (jieba) is worse on Traditional than Simplified
   (−0.088 [−0.115, −0.063]) and nearly fails across scripts (zh-Hant queries on the zh-Hans
   corpus: −0.494 vs native queries); OpenCC conversion of the queries recovers +0.350
   [+0.315, +0.382]. Among dense models the Hant−Hans gap is small for e5-base (−0.006
   [−0.020, +0.007]), LaBSE and MiniLM, but clear for gte-multi-base (−0.045 [−0.061, −0.030]).
5. **Distractors hurt weak models most.** Going from easy to hard costs e5-base 0.016–0.032
   nDCG@10 per language, gte-multi-base 0.030–0.052, BM25 0.04–0.08, MiniLM 0.08–0.12 and
   LaBSE 0.10–0.16.

Easy-mode numbers, per-language tables, cross-lingual drops, language preference and the McNemar
family are in [`results/leaderboard.md`](results/leaderboard.md).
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
| 1 | `e5-base` | 0.916 [0.901, 0.930] | 0.783 [0.763, 0.802] | 0.914 [0.899, 0.929] | 0.891 [0.876, 0.906] | 0.864 | 0.964 |
| 2 | `e5-small` | 0.888 [0.871, 0.904] | 0.656 [0.635, 0.678] | 0.887 [0.870, 0.902] | 0.877 [0.859, 0.893] | 0.824 | 0.948 |
| 3 | `gte-multi-base` | 0.876 [0.859, 0.893] | 0.827 [0.808, 0.845] | 0.879 [0.861, 0.897] | 0.772 [0.753, 0.791] | 0.810 | 0.937 |
| 4 | `bm25` | 0.795 [0.774, 0.815] | 0.122 [0.109, 0.136] | 0.778 [0.756, 0.799] | 0.771 [0.749, 0.792] | 0.713 | 0.874 |
| 5 | `minilm-l12` | 0.723 [0.698, 0.748] | 0.674 [0.647, 0.699] | 0.695 [0.666, 0.721] | 0.495 [0.474, 0.516] | 0.615 | 0.833 |
| 6 | `labse` | 0.651 [0.624, 0.677] | 0.581 [0.554, 0.608] | 0.612 [0.583, 0.641] | 0.446 [0.422, 0.470] | 0.522 | 0.784 |

![Cross-lingual nDCG@10 heatmaps, hard mode](results/heatmaps/grid__hard.png)

![Monolingual gap vs English, hard mode](results/language_gap__hard.png)

Full tables (easy mode, per language, cross-lingual drops, script gap, language preference, easy
vs hard, McNemar with Holm correction): [`results/leaderboard.md`](results/leaderboard.md).
<!-- LEADERBOARD:END -->

## Status

| system | status |
|---|---|
| bm25, e5-small, e5-base, minilm-l12, labse | done (both modes) |
| gte-multi-base | done (both modes), run with transformers 4.57.6 because its remote code fails under 5.x (`extra_requirements` in `models.toml`; versions in the manifest) |
| bge-m3 | running in stages: a full easy + hard pass does not fit in one 6-hour job on 2-vCPU runners |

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
LaBSE 1 h 52 min; gte-multi-base 2 h 08 min; bge-m3 over 6 h (staged). About 25,500 texts are embedded per dense model;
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
  evaluation are in place ([`docs/track_c.md`](docs/track_c.md)); the query set itself must be
  written or verified by a native speaker, and `data/code_switched.jsonl` is empty until then.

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
- The dataset and model facts were checked against secondary sources while developing, and
  then mechanically against the Hub by `trirag verify-hub` (see [`docs/sources.md`](docs/sources.md)).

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
  author = {erich-w},
  year   = {2026},
  url    = {https://github.com/erich-w/trilingual-rag-bench}
}

@inproceedings{bandarkar-etal-2024-belebele,
  title     = {The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants},
  author    = {Bandarkar, Lucas and Liang, Davis and Muller, Benjamin and Artetxe, Mikel and Shukla, Satya Narayan and Husa, Donald and Goyal, Naman and Krishnan, Abhinandan and Zettlemoyer, Luke and Khabsa, Madian},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2024},
  pages     = {749--775}
}
```
