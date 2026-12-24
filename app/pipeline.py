"""Graph nodes and routing. The retriever and LLM are injected, so this is testable offline."""
import json
import re

from app import evaluation as ev

ANSWER_PROMPT = """You answer questions on Indian labour law using ONLY the context.

Rules:
1. State the threshold and every eligibility condition or exception that applies.
2. If the answer depends on a fact the user did not give (service length, employment type,
   headcount, wages, number of children), say which fact and how the answer changes.
3. Quote figures exactly as in the context. Show any arithmetic on its own line as
   Calculation: <numbers and operators only> = <result>
4. Cite sources as [file.md: Section].
5. If the context does not answer the question, reply exactly: {abstain}
6. This is information, not legal advice.

Context:
{context}

Question: {question}
{extra}"""

STRICT = ("Your previous draft failed verification: {why}. Use only statements and figures "
          "that appear in the context.")


def parse_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


def context_text(chunks):
    return "\n\n".join(f"[{c['source']}: {c.get('section') or 'page ' + str(c['page'])}]\n{c['text']}"
                       for c in chunks)


class Pipeline:
    def __init__(self, search, llm, config):
        """search(query, k) -> [chunk dict]; llm(prompt) -> str."""
        self.search, self.llm, self.config = search, llm, config

    def retrieve(self, state):
        retry = state.get("search_tries", 0) > 0
        k = self.config["retrieval"]["retry_top_k" if retry else "top_k"]
        query = state["question"]
        if retry:
            query = self.llm("Rewrite as one search query using Indian labour code terms. "
                             f"Return only the query.\n{query}").strip() or query
        return {"context": self.search(query, k), "search_tries": state.get("search_tries", 0) + 1}

    def evaluate_search(self, state):
        chunks = state["context"]
        listing = "\n\n".join(f"Passage {i}:\n{c['text']}" for i, c in enumerate(chunks, 1))
        verdict = parse_json(self.llm(
            "Which passages help answer the question? Reply only with JSON "
            f'{{"relevant": [passage numbers]}}.\nQuestion: {state["question"]}\n\n{listing}'))
        chosen = verdict.get("relevant", [])
        rel = [int(i in chosen) for i in range(1, len(chunks) + 1)]
        scores = {"mrr": ev.mrr(rel), "precision": ev.precision(rel), "ndcg": ev.ndcg(rel)}
        passed = all(scores[m] >= self.config["thresholds"][m] for m in scores)
        return {"search_scores": scores, "search_passed": passed,
                "relevant_chunks": [c for c, r in zip(chunks, rel) if r]}

    def route_search(self, state):
        if state["search_passed"] or state["search_tries"] > self.config["retries"]["search"]:
            return "generate"
        return "retrieve"

    def generate(self, state):
        if not state["relevant_chunks"]:
            return {"answer": ev.ABSTAIN, "answer_tries": state.get("answer_tries", 0) + 1}
        why = state.get("failure", "")
        answer = self.llm(ANSWER_PROMPT.format(
            abstain=ev.ABSTAIN, context=context_text(state["relevant_chunks"]),
            question=state["question"], extra=STRICT.format(why=why) if why else ""))
        return {"answer": answer.strip(), "answer_tries": state.get("answer_tries", 0) + 1}

    def evaluate_answer(self, state):
        answer = state["answer"]
        if answer.startswith(ev.ABSTAIN):
            return {"answer_scores": {"abstained": 1}, "answer_passed": True, "failure": ""}
        context = context_text(state["relevant_chunks"])
        verdict = parse_json(self.llm(
            "Check the answer against the context. Reply only with JSON "
            '{"supported_claims": int, "unsupported_claims": int, "relevant": 0 or 1}. '
            "A dropped eligibility condition that makes a statement wrong counts as unsupported.\n"
            f"Question: {state['question']}\nContext:\n{context}\nAnswer:\n{answer}"))
        supported = verdict.get("supported_claims", 0)
        unsupported = verdict.get("unsupported_claims", 0)
        total = supported + unsupported
        bad = ev.unsupported_numbers(answer, context, state["question"])
        scores = {"grounding": 100 * supported / total if total else 0.0,
                  "fp": 100 * unsupported / total if total else 100.0,
                  "relevance": int(verdict.get("relevant", 0)), "unsupported_numbers": bad}
        limits = self.config["thresholds"]
        reasons = []
        if scores["grounding"] < limits["grounding"]:
            reasons.append("grounding too low")
        if scores["fp"] > limits["fp"]:
            reasons.append("unsupported claims")
        if not scores["relevance"]:
            reasons.append("does not answer the question")
        if bad:
            reasons.append(f"figures not in the sources {bad}")
        return {"answer_scores": scores, "answer_passed": not reasons, "failure": "; ".join(reasons)}

    def route_answer(self, state):
        if state["answer_passed"] or state["answer_tries"] > self.config["retries"]["answer"]:
            return "finalize"
        return "generate"

    def finalize(self, state):
        """Never return an answer that failed verification."""
        if not state["answer_passed"]:
            return {"answer": "I could not produce an answer that passes verification against the "
                              "documents. Please check the official text or ask a professional.",
                    "sources": []}
        if state["answer"].startswith(ev.ABSTAIN):
            return {"sources": []}
        return {"sources": [{"source": c["source"], "page": c["page"], "section": c.get("section", "")}
                            for c in state["relevant_chunks"]]}
