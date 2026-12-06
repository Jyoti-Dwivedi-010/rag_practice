"""Fast tests: no models, no LLM, no network. These run in CI on every push."""

from app.config import settings
from app.ingest import load_file, split_words
from app.retrieval import rrf, tokenize
from app.schemas import Chunk, Hit
from app.validate import check_citations, evidence_gate


def _hit(score: float, n: int = 0) -> Hit:
    return Hit(chunk=Chunk(chunk_id=f"doc::{n:04d}", doc="doc.txt", location="1. Intro", text="x"),
               rerank_score=score)


def test_split_words_overlaps_and_reaches_the_end():
    text = " ".join(str(i) for i in range(100))
    parts = split_words(text, size=40, overlap=10)
    assert parts[0].split()[-10:] == parts[1].split()[:10]
    assert parts[-1].split()[-1] == "99"


def test_load_txt_keeps_section_headings(tmp_path):
    f = tmp_path / "policy.txt"
    f.write_text("1. Intro\nhello world\n2. Scope\nmore text here\n")
    chunks = load_file(f)
    assert [c.location for c in chunks] == ["1. Intro", "2. Scope"]
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_tokenize_keeps_requirement_ids_whole():
    assert "fr-07" in tokenize("What does FR-07 require?")


def test_rrf_rewards_items_found_by_both_retrievers():
    scores = rrf([[1, 2, 3], [3, 1, 4]])
    assert max(scores, key=scores.get) == 1
    assert scores[3] > scores[2]


def test_gate_refuses_when_best_score_is_low():
    ok, reason = evidence_gate([_hit(settings.min_rerank_score - 1)])
    assert not ok and "below threshold" in reason


def test_gate_passes_relevant_evidence():
    assert evidence_gate([_hit(settings.min_rerank_score + 5)])[0]


def test_invented_citation_is_flagged():
    label_map = {"S1": _hit(5.0, 1)}
    valid, invalid = check_citations(["S1", "S9", "S1"], label_map)
    assert [c.chunk_id for c in valid] == ["doc::0001"]
    assert invalid == ["S9"]
