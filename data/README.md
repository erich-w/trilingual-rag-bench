# data/

Downloaded and processed dataset text lives here and is **not committed** (see `.gitignore`).
`trirag data` writes `data/corpus/*.jsonl`; reruns are reproducible from the revisions recorded
in `results/manifest.json`.

The only committed file is `code_switched.jsonl` (Track C code-switched queries: currently
LLM drafts, all `verified: false`, awaiting a native-speaker check; see `docs/track_c.md`).
