from dataclasses import asdict

from databricks_llmops.config import AgentConfig
from databricks_llmops.corpus import load_chunks, split_markdown
from databricks_llmops.retrieval import LocalRetriever, build_retriever


def test_one_chunk_per_section_with_stable_ids() -> None:
    chunks = split_markdown("card-disputes", "# Card disputes\n\nintro\n\n## How to raise a dispute\n\nUse the app.\n")
    assert [(c.chunk_id, c.title, c.text) for c in chunks] == [
        ("card-disputes#how-to-raise-a-dispute", "Card disputes: How to raise a dispute", "Use the app.")
    ]


def test_corpus_loads_every_policy_section() -> None:
    ids = {c.chunk_id for c in load_chunks("data/policies")}
    assert len(ids) == 15
    assert "international-fees#foreign-transaction-fee" in ids


def test_local_retriever_ranks_the_answering_section_first() -> None:
    retriever = LocalRetriever(load_chunks("data/policies"))
    assert (
        retriever.search("express delivery replacement card cost", 3)[0].chunk_id
        == "lost-stolen-cards#replacement-cards"
    )
    assert retriever.search("zebra quantum astrophysics", 3) == []


def test_a_baked_corpus_needs_no_files() -> None:
    corpus = [asdict(c) for c in load_chunks("data/policies")]
    retriever = build_retriever(AgentConfig(corpus=corpus, policies_path="/does/not/exist"))
    assert retriever.search("foreign transaction fee", 1)[0].chunk_id == "international-fees#foreign-transaction-fee"
