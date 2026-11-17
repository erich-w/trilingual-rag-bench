# Track C — code-switched queries

Natural mixed-language questions (Indonesian–English, Chinese–English, Indonesian–Chinese)
mapped to Belebele passages, evaluated like Track A and compared, paired by question, with the
same questions' monolingual versions.

## Status

`data/code_switched.jsonl` holds **45 LLM-drafted queries, none verified** (15 each of `id-en`,
`zh-en` and `id-zh`; `"author": "draft-llm (Claude), needs native-speaker check"`). The queries
must be written or verified by a native speaker (SPEC §5.5); an LLM may draft them, but drafts
stay `"verified": false` and only a human flips that flag. `trirag cs` uses verified rows only
unless `--include-unverified` is passed, and every output states how many rows were verified,
so Track C has no reportable result until a native speaker has checked the drafts.

## Workflow

1. `uv run trirag data` (needs Hugging Face access).
2. `uv run trirag cs-template --n 60` writes `data/code_switched_worksheet.jsonl` (local only, it
   contains dataset text): a seeded sample of questions with their en / id / zh-Hant / zh-Hans
   versions and the English passage.
3. For each worksheet row write one or more code-switched queries (aim for 30–60 in total,
   balanced over the three mixes) and append them to `data/code_switched.jsonl`:

   ```json
   {"qid": "cs-001", "query": "Kapan library itu pertama kali dibuka?", "mix": "id-en",
    "parallel_id": "<parallel_id from the worksheet>", "source_qid": "<source_qid>",
    "author": "<your name or handle>", "verified": true}
   ```

   - `mix`: `id-en`, `zh-en` or `id-zh`
   - `source_qid` is optional but needed for the paired comparison with monolingual questions
   - write queries the way people actually type them (mixed script, loanwords, no forced
     alternation); keep Traditional/Simplified as you would naturally write them
4. `uv run trirag cs --models all --mode hard` writes `results/code_switched/results__hard.{md,json}`.

The query text itself is original work by the author and may be committed (it is not Belebele
text). Validation (`trirag.data.code_switched.load_code_switched`) rejects unknown mixes,
unknown passage ids, duplicate ids and non-boolean `verified` values.
