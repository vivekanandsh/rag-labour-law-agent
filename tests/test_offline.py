import json
from pathlib import Path

import yaml

from app import evaluation as ev
from app.corpus import chunk, load_documents
from app.pipeline import Pipeline

ROOT = Path(__file__).parent.parent
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())


def test_every_key_fact_exists_in_its_source():
    docs = {d["source"]: d["text"].lower() for d in load_documents()}
    for q in json.loads((ROOT / "evaluation_questions.json").read_text()):
        for fact in q["key_facts"]:
            assert any(fact.lower() in docs[s] for s in q["sources"]), fact


def test_section_chunks_keep_the_act_title():
    assert all(" > " in c["text"].splitlines()[0] for c in chunk(load_documents(), "section"))


def test_metrics():
    assert ev.mrr([0, 1]) == 0.5 and ev.ndcg([1, 0]) == 1.0 and ev.precision([1, 0]) == 0.5
    assert ev.rouge_l("a b c", "a b c") == 1.0


def test_number_check():
    context = "15 days per year, divided by 26. Ceiling 20 lakh."
    question = "Wages 26000, 6 years"
    good = "Calculation: 26000 * 15 / 26 * 6 = 90,000\nYou get 90,000."
    assert ev.unsupported_numbers(good, context, question) == []
    assert ev.unsupported_numbers("Calculation: 26000 * 15 / 26 * 6 = 99,000", context, question)
    assert ev.unsupported_numbers("The ceiling is 30 lakh.", context, question) == [30.0]


def run(pipeline, question):
    """Mirror of app/graph.py so routing can be tested without LangGraph."""
    state = {"question": question}
    step = lambda node: state.update(getattr(pipeline, node)(state))
    step("retrieve"); step("evaluate_search")
    while pipeline.route_search(state) == "retrieve":
        step("retrieve"); step("evaluate_search")
    step("generate"); step("evaluate_answer")
    while pipeline.route_answer(state) == "generate":
        step("generate"); step("evaluate_answer")
    step("finalize")
    return state


def fake(answer, relevant):
    def llm(prompt):
        if prompt.startswith("Which passages"):
            return json.dumps({"relevant": relevant})
        if prompt.startswith("Check the answer"):
            return '{"supported_claims": 2, "unsupported_claims": 0, "relevant": 1}'
        return answer
    chunks = [{"text": "Ceiling is 20 lakh.", "source": "gratuity.md", "page": 1, "section": "Max"}]
    return Pipeline(lambda q, k: chunks, llm, CONFIG)


def test_good_answer_passes():
    state = run(fake("The ceiling is 20 lakh.", [1]), "max gratuity?")
    assert state["answer_passed"] and state["sources"] and state["search_tries"] == 1


def test_wrong_figure_is_retried_then_blocked():
    state = run(fake("The ceiling is 30 lakh.", [1]), "max gratuity?")
    assert state["answer_tries"] == 2 and "could not produce" in state["answer"]


def test_irrelevant_retrieval_retries_then_abstains():
    state = run(fake("unused", []), "paternity leave?")
    assert state["search_tries"] == 2 and state["answer"] == ev.ABSTAIN and not state["sources"]
