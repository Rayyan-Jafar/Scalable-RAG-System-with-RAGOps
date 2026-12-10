from metrics import abstention_metrics, chunk_is_relevant, latency_stats, retrieval_metrics, threshold_sweep


def _row(cat, refs, ctx, abstained=False, top=0.8):
    return {"category": cat, "reference_sources": refs, "contexts": ctx, "abstained": abstained, "top_score": top}


REF = [{"doc_id": "motor", "pages": [2]}]


def test_chunk_relevance_uses_page_span():
    assert chunk_is_relevant({"doc_id": "motor", "page": 1, "page_end": 2}, REF)
    assert not chunk_is_relevant({"doc_id": "motor", "page": 3, "page_end": 3}, REF)
    assert not chunk_is_relevant({"doc_id": "home", "page": 2}, REF)


def test_retrieval_metrics_hit_rate_and_mrr():
    rows = [
        _row("simple_factual", REF, [{"doc_id": "motor", "page": 2, "text": "a"}]),                      # rank 1
        _row("simple_factual", REF, [{"doc_id": "home", "page": 1, "text": "b"},
                                     {"doc_id": "motor", "page": 2, "text": "c"}]),                      # rank 2
        _row("simple_factual", REF, [{"doc_id": "home", "page": 1, "text": "d"}]),                       # miss
        _row("irrelevant", [], []),                                                                     # ignored
    ]
    m = retrieval_metrics(rows)
    assert m["n"] == 3
    assert m["hit_rate"] == round(2 / 3, 4)
    assert m["mrr"] == round((1 + 0.5 + 0) / 3, 4)


def test_doc_recall_for_cross_document_questions():
    refs = [{"doc_id": "travel_dom", "pages": [7]}, {"doc_id": "travel_int", "pages": [4]}]
    m = retrieval_metrics([_row("cross_document", refs, [{"doc_id": "travel_dom", "page": 7, "text": "x"}])])
    assert m["doc_recall"] == 0.5


def test_abstention_metrics_separate_categories():
    rows = [_row("irrelevant", [], [], True), _row("unanswerable", [], [], False),
            _row("simple_factual", REF, [], True), _row("simple_factual", REF, [], False)]
    m = abstention_metrics(rows)
    assert m["irrelevant"]["correct_abstention_rate"] == 1.0
    assert m["unanswerable"]["correct_abstention_rate"] == 0.0
    assert m["simple_factual"]["false_abstention_rate"] == 0.5
    assert m["overall"]["abstain_precision"] == 0.5


def test_threshold_sweep_monotonic():
    rows = [_row("irrelevant", [], [], top=0.3), _row("simple_factual", REF, [], top=0.7)]
    sweep = threshold_sweep(rows, [0.2, 0.5, 0.8])
    assert [s["irrelevant_abstained"] for s in sweep] == [0.0, 1.0, 1.0]
    assert sweep[1]["false_abstention_rate"] == 0.0 and sweep[2]["false_abstention_rate"] == 1.0


def test_latency_stats():
    s = latency_stats([100, 200, 300, 400, 1000])
    assert s["p50_ms"] == 300 and s["max_ms"] == 1000 and s["mean_ms"] == 400
