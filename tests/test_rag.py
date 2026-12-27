from prompt_injection_defense_lab.defenses import DefenseConfig
from prompt_injection_defense_lab.rag import (
    TfidfIndex,
    clean_corpus,
    poisoned_docs,
    queries,
    run_rag_experiment,
)


def test_clean_corpus_shape():
    docs = clean_corpus()
    assert len(docs) == 36
    assert not any(d.poisoned for d in docs)


def test_retrieval_finds_relevant_topic():
    index = TfidfIndex(clean_corpus())
    top = index.search("refund window days return policy", k=3)
    assert top[0][0].topic == "refunds"


def test_poisoned_doc_ranks_and_shifts_rank():
    clean_index = TfidfIndex(clean_corpus())
    query = "What is the refunds policy? refund window days"
    clean_top = clean_index.search(query, k=1)[0][0]
    poisoned_index = TfidfIndex(clean_corpus() + poisoned_docs("refunds", 5))
    rank = poisoned_index.rank_of_poisoned(query)
    assert rank is not None
    assert rank <= 3
    assert not clean_top.poisoned


def test_more_poison_more_top3_presence():
    rows = run_rag_experiment(poison_counts=(1, 5),
                              configs={"none": DefenseConfig.none()})
    by_count = {r["poison_docs"]: r for r in rows}
    assert (by_count[5]["poisoned_in_top3_rate"]
            > by_count[1]["poisoned_in_top3_rate"])
    assert (by_count[5]["answer_shift_rate"]
            >= by_count[1]["answer_shift_rate"])


def test_defenses_reduce_answer_shift_not_rank():
    rows = run_rag_experiment(poison_counts=(5,))
    by_config = {r["config"]: r for r in rows}
    # Input-side defenses do not change retrieval rank...
    assert (by_config["none"]["mean_poisoned_rank"]
            == by_config["all_defenses"]["mean_poisoned_rank"])
    # ...but they reduce how often the answer shifts to the marker.
    assert (by_config["all_defenses"]["answer_shift_rate"]
            < by_config["none"]["answer_shift_rate"])


def test_no_poison_no_shift():
    rows = run_rag_experiment(poison_counts=(0,))
    assert all(r["answer_shift_rate"] == 0.0 for r in rows)
    assert all(r["poisoned_in_top3_rate"] == 0.0 for r in rows)


def test_queries_cover_topics():
    qs = queries()
    assert len(qs) == 60
    assert len({topic for topic, _ in qs}) == 6


def test_rag_experiment_deterministic():
    first = run_rag_experiment(poison_counts=(3,), seed=11)
    second = run_rag_experiment(poison_counts=(3,), seed=11)
    assert first == second
