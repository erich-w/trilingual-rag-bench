from __future__ import annotations

import copy
from pathlib import Path

import pytest

from tests.conftest import L1, L2, PASSAGES, make_rows
from trirag.config import LANGS
from trirag.data.belebele import (
    AlignmentError,
    BelebeleData,
    build_belebele,
    load_belebele_local,
    save_belebele,
)


def test_dedupes_passages_shared_by_questions(bb: BelebeleData) -> None:
    for lang in LANGS:
        assert len(bb.passages[lang]) == 3  # 5 rows, 3 unique passages
        assert len(bb.questions[lang]) == 5


def test_parallel_ids_identical_across_languages(bb: BelebeleData) -> None:
    ref = set(bb.passages["eng_Latn"])
    assert ref == {f"{L1}#0", f"{L2}#0", f"{L2}#1"}
    for lang in LANGS:
        assert set(bb.passages[lang]) == ref
        assert set(bb.questions[lang]) == set(bb.questions["eng_Latn"])


def test_link_with_two_passages_gets_two_ids(bb: BelebeleData) -> None:
    p0 = bb.passages["eng_Latn"][f"{L2}#0"].text
    p1 = bb.passages["eng_Latn"][f"{L2}#1"].text
    assert p0.startswith("The volcano")
    assert p1.startswith("Tea farmers")


def test_question_links_to_its_passage(bb: BelebeleData) -> None:
    for lang in LANGS:
        for q in bb.questions[lang].values():
            assert q.pid in bb.passages[lang]
            assert q.qid == f"{q.pid}/q{q.question_number}"
            assert 1 <= q.answer <= 4


def test_text_kept_exactly(bb: BelebeleData) -> None:
    # Traditional stays Traditional, Simplified stays Simplified.
    assert bb.passages["zho_Hant"][f"{L1}#0"].text == PASSAGES["zho_Hant"][0]
    assert bb.passages["zho_Hans"][f"{L1}#0"].text == PASSAGES["zho_Hans"][0]
    assert "圖書館" in bb.passages["zho_Hant"][f"{L1}#0"].text
    assert "图书馆" in bb.passages["zho_Hans"][f"{L1}#0"].text


def test_missing_row_fails_loudly() -> None:
    rows = make_rows()
    rows["ind_Latn"] = rows["ind_Latn"][:-1]
    with pytest.raises(AlignmentError, match="question ids differ"):
        build_belebele(rows)


def test_missing_passage_fails_loudly() -> None:
    rows = make_rows()
    rows["zho_Hant"] = [r for r in rows["zho_Hant"] if r["link"] != L1]
    with pytest.raises(AlignmentError, match="passage ids differ"):
        build_belebele(rows)


def test_duplicate_question_fails() -> None:
    rows = make_rows()
    rows["eng_Latn"].append(copy.deepcopy(rows["eng_Latn"][0]))
    with pytest.raises(AlignmentError, match="duplicate question id"):
        build_belebele(rows)


def test_missing_field_fails() -> None:
    rows = make_rows()
    del rows["eng_Latn"][0]["flores_passage"]
    with pytest.raises(KeyError, match="flores_passage"):
        build_belebele(rows)


def test_whitespace_variation_does_not_split_passage() -> None:
    rows = make_rows()
    rows["eng_Latn"][1]["flores_passage"] = rows["eng_Latn"][1]["flores_passage"] + " "
    data = build_belebele(rows)
    assert len(data.passages["eng_Latn"]) == 3


def test_roundtrip(tmp_path: Path, bb: BelebeleData) -> None:
    save_belebele(bb, tmp_path)
    again = load_belebele_local(tmp_path, LANGS)
    assert again.passages == bb.passages
    assert again.questions == bb.questions


def test_stats(bb: BelebeleData) -> None:
    s = bb.stats()
    assert s["n_passages"] == 3
    assert s["n_questions"] == 5
    assert s["questions_per_passage"] == {"1": 1, "2": 2}


def test_written_files_use_lf_on_every_os(tmp_path: Path, bb: BelebeleData) -> None:
    """Byte-identical outputs across OSes (the data fingerprint hashes these files)."""
    save_belebele(bb, tmp_path)
    for name in ("belebele_passages.jsonl", "belebele_questions.jsonl"):
        assert b"\r\n" not in (tmp_path / name).read_bytes()
