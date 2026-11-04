"""Benchmark settings (pydantic).

Defaults live here; a ``trirag.toml`` in the working directory can override any field, and the
CLI can override a few common ones. Nothing about individual models lives here: models are
declared in ``models.toml`` (see :mod:`trirag.retrieval.registry`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on 3.10 only
    import tomli as tomllib

Lang = Literal["eng_Latn", "ind_Latn", "zho_Hant", "zho_Hans"]
Mode = Literal["easy", "hard"]

#: The four Belebele language variants, in display order.
LANGS: tuple[str, ...] = ("eng_Latn", "ind_Latn", "zho_Hant", "zho_Hans")
MODES: tuple[Mode, ...] = ("easy", "hard")

#: Short labels used in tables and plots.
LANG_LABELS: dict[str, str] = {
    "eng_Latn": "en",
    "ind_Latn": "id",
    "zho_Hant": "zh-Hant",
    "zho_Hans": "zh-Hans",
}

#: Tokeniser family per language (BM25).
LANG_FAMILY: dict[str, Literal["latin", "zh"]] = {
    "eng_Latn": "latin",
    "ind_Latn": "latin",
    "zho_Hant": "zh",
    "zho_Hans": "zh",
}


class BelebeleSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_id: str = "facebook/belebele"
    #: Pinned commit sha of the dataset repo. "main" is resolved to a sha at download time and
    #: the resolved sha is written to the manifest.
    revision: str = "main"
    split: str = "test"


class WikipediaSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_id: str = "wikimedia/wikipedia"
    revision: str = "main"
    #: HF config per Belebele language variant. Both Chinese variants draw from zh Wikipedia and
    #: are separated by script detection (text is never converted).
    configs: dict[str, str] = Field(
        default_factory=lambda: {
            "eng_Latn": "20231101.en",
            "ind_Latn": "20231101.id",
            "zho_Hant": "20231101.zh",
            "zho_Hans": "20231101.zh",
        }
    )
    #: Number of distractor passages per language variant (hard mode).
    n_distractors: int = 5000
    #: Candidate articles drawn per config = candidate_factor x n_distractors x (variants sharing
    #: the config). Not every article yields a usable chunk or a clean script, so draw extra.
    candidate_factor: int = 4
    #: Parquet shards drawn (seeded) per config; rows are sampled inside them.
    n_shards: int = 2
    #: Minimum script purity for assigning a zh chunk to Hant or Hans.
    script_purity: float = 0.95
    #: Minimum number of script-specific characters required to classify a zh chunk.
    script_min_specific: int = 5


class StatsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_bootstrap: int = 2000
    ci: float = 0.95
    #: Resample whole passages (questions sharing a passage are not independent).
    cluster_by_passage: bool = True
    #: Recall@k used for McNemar tests.
    mcnemar_k: int = 1


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_dir: Path = Path("data")
    cache_dir: Path = Path(".cache/trirag")
    results_dir: Path = Path("results")
    models_file: Path = Path("models.toml")
    seed: int = 20240901
    langs: tuple[Lang, ...] = ("eng_Latn", "ind_Latn", "zho_Hant", "zho_Hans")
    ks: tuple[int, ...] = (1, 5, 10)
    #: Headline metric for leaderboard / heatmaps.
    primary_metric: str = "ndcg@10"
    belebele: BelebeleSettings = Field(default_factory=BelebeleSettings)
    wikipedia: WikipediaSettings = Field(default_factory=WikipediaSettings)
    stats: StatsSettings = Field(default_factory=StatsSettings)

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def manifest_path(self) -> Path:
        return self.results_dir / "manifest.json"


def load_settings(path: Path | None = None) -> Settings:
    """Load settings, applying overrides from ``trirag.toml`` if present."""
    path = path if path is not None else Path("trirag.toml")
    if path.exists():
        with path.open("rb") as fh:
            return Settings.model_validate(tomllib.load(fh))
    return Settings()
