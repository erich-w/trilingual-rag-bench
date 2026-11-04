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
| split / fields | `train`; `id`, `url`, `title`, `text` | same | secondary |
| licence | CC BY-SA 3.0 / GFDL (Wikipedia text licence) | Wikipedia | secondary |
| zh script | zh Wikipedia stores each article in the script its editors used (mixed). We assign chunks to `zho_Hant` / `zho_Hans` by OpenCC script detection (≥ 95 % script-specific characters); text is never converted | design decision | — |

## Models

See `models.toml` for the declared prompts / pooling / max length and the table in the README
for licences. Details per model are recorded in `models.toml` comments and confirmed by
`trirag verify-hub`.
