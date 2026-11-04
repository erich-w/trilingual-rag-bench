# Sources: datasets and models

CLAUDE.md requires checking config names, field names, licences and prompt formats on the
Hugging Face Hub before coding against them. **The development container for this repository
could not reach `huggingface.co`** (blocked by its network policy), so the facts below were
checked against the best reachable secondary sources (official GitHub repositories and widely
used evaluation harnesses that load these exact Hub repos). Every item is then re-checked
mechanically against the Hub by `trirag verify-hub`, which writes `docs/hub_snapshot.json`;
the benchmark run refuses to start if `models.toml` disagrees with the snapshot (see
`trirag.retrieval.registry.check_against_snapshot`).

Status legend: **secondary** = verified from a secondary source only; **hub** = confirmed by
`docs/hub_snapshot.json`.

## Belebele — `facebook/belebele`

| item | value | source | status |
|---|---|---|---|
| configs | one per FLORES-200 code; we use `eng_Latn`, `ind_Latn`, `zho_Hant`, `zho_Hans` | lm-evaluation-harness `lm_eval/tasks/belebele/belebele_<lang>.yaml` (`dataset_name: zho_Hant`, …) | secondary |
| split | `test` (900 rows per config) | lm-eval `test_split: test`; mteb `_EVAL_SPLIT = "test"`; Belebele README "900 questions per language variant" | secondary |
| fields | `link`, `question_number`, `flores_passage`, `question`, `mc_answer1`–`mc_answer4`, `correct_answer_num` (1-indexed string), `dialect`, `ds` | facebookresearch/belebele README "Formatting details"; lm-eval template uses `flores_passage`, `question`, `mc_answer1..4`, `correct_answer_num` (`['1','2','3','4'].index(...)`); mteb uses `link`, `flores_passage`, `question` | secondary |
| passages | 488 distinct passages, 1–2 questions each | Belebele README | secondary |
| passage identity | "`link` and `split` uniquely identify a passage; + `question_number` a question" (README). The Hub rows do not carry the FLORES split, so we number distinct passage texts per link (`link#k`) and assert identical id sets across languages | Belebele README; `src/trirag/data/belebele.py` | secondary |
| licence | CC BY-SA 4.0 | mteb task metadata `license="cc-by-sa-4.0"`; Belebele README/paper | secondary |
| revision | resolved to a commit sha at `trirag data` time and recorded in `results/manifest.json` | — | — |

Notes
- `correct_answer_num` is the same index across translations in Belebele's design; we report
  the number of cross-language mismatches in the manifest (`answer_index_mismatch_vs_reference`)
  rather than assume it.
- mteb's `BelebeleRetrieval` keys passages by `link` alone and deduplicates questions by text.
  We do neither: a link can hold two passages, and two different questions can share wording.

## Wikipedia distractors — `wikimedia/wikipedia`

| item | value | source | status |
|---|---|---|---|
| configs | `20231101.en`, `20231101.id`, `20231101.zh` | several public loaders (e.g. chardet `scripts/data_sources.py` uses `wikimedia/wikipedia` with `20231101.<lang>`) | secondary |
| split / fields | `train`; `id`, `url`, `title`, `text` | same | secondary (confirmed by a successful CI data build) |
| sampling | 2 parquet shards per config drawn with the seed, a seeded row sample inside each (4 × the needed count), read in 1,000-row batches. The `datasets` streaming reader was dropped after it exhausted the 7.9 GB CI runner within 40 s | `trirag.data.distractors.sample_wikipedia_articles`; files recorded in the manifest | — |
| licence | CC BY-SA 3.0 / GFDL (Wikipedia text licence) | Wikipedia | secondary |
| zh script | zh Wikipedia stores each article in the script its editors used (mixed). We assign chunks to `zho_Hant` / `zho_Hans` by OpenCC script detection (≥ 95 % script-specific characters); text is never converted | design decision | — |

## Models

Revisions are pinned in `models.toml`. Values below come from the model cards as mirrored in
mteb's model registry (`mteb/models/model_implementations/{e5,bge,gte,sentence_transformers}_models.py`,
which pins the same Hub revisions and records licence, prompts, pooling-relevant metadata and
max tokens). Status: **secondary** until `docs/hub_snapshot.json` confirms them; `trirag verify-hub`
exits non-zero on any disagreement in revision, licence, pooling or sentence-transformers prompts.

| system | Hub id | revision | prompts (query / passage) | pooling | max_length used | licence |
|---|---|---|---|---|---|---|
| e5-small | `intfloat/multilingual-e5-small` | `fd1525a9` | `query: ` / `passage: ` (mteb `model_prompts`; the model card asks for these prefixes) | mean | 512 | MIT |
| e5-base | `intfloat/multilingual-e5-base` | `d13f1b27` | `query: ` / `passage: ` | mean | 512 | MIT |
| bge-m3 | `BAAI/bge-m3` | `5617a9f6` | none (mteb `use_instructions=False`; card: no instruction needed for retrieval) | CLS (dense output) | 512 (supports 8192) | MIT |
| minilm-l12 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `e8f8c211` | none | mean | 128 (ST default; truncation reported) | Apache-2.0 |
| labse | `sentence-transformers/LaBSE` | `e34fab64` | none | CLS (+Dense, Normalize) | 256 (ST default) | Apache-2.0 |
| gte-multi-base | `Alibaba-NLP/gte-multilingual-base` | `ca1791e0` | none (mteb `use_instructions=False`); needs `trust_remote_code` | CLS | 512 (supports 8192) | Apache-2.0 |

Notes
- The wrapper asserts at load time that the sentence-transformers Pooling module matches the
  declared `pooling`, and every run records how many inputs exceeded `max_length` tokens.
- Prompts are applied by `DenseRetriever.prefixed`; `tests/test_dense.py` checks that e5 inputs
  carry `query: ` / `passage: ` and that other models get the raw text.
- BM25: `rank-bm25` (Apache-2.0), `jieba` (MIT) for both Chinese scripts, lowercase `\w+` for
  English and Indonesian; optional Sastrawi stemming (`PySastrawi`, MIT) for Indonesian.
- `Alibaba-NLP/gte-multilingual-base` loads custom modelling code through `trust_remote_code`;
  its `config.json` `auto_map` points at a separate code repository, which is not covered by the
  weights `revision` pin unless the `auto_map` entry itself names a revision. Treat this model's
  numbers as slightly less reproducible than the others.
- Not done: a GitHub Pages leaderboard (stretch). The repository is private, and Pages for private
  repositories needs a paid GitHub plan; `results/leaderboard.md` renders on GitHub directly.
