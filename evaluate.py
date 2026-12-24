"""Run experiments.

python evaluate.py lexical      chunking comparison with TF-IDF retrieval (no downloads or API key)
python evaluate.py embeddings   old vs new embedding model x chunking (downloads models)
python evaluate.py answers      full agent: ROUGE, fuzzy, grounding, abstention (needs API key)
"""
import json
import sys
from statistics import mean

import yaml

from app import evaluation as ev
from app.corpus import chunk, load_documents

QUESTIONS = json.load(open("evaluation_questions.json"))
CONFIG = yaml.safe_load(open("config.yaml"))


def search_report(search, k=CONFIG["retrieval"]["top_k"]):
    rows = []
    for q in (q for q in QUESTIONS if q["sources"]):
        chunks = search(q["question"], k)
        rel = [ev.is_relevant(c, q["sources"], q["key_facts"]) for c in chunks]
        rows.append((ev.mrr(rel), ev.ndcg(rel), ev.precision(rel), ev.recall(chunks, q["key_facts"])))
    return dict(zip(("MRR", "NDCG", "Precision", "Recall"), (round(mean(c), 3) for c in zip(*rows))))


def tfidf_search(chunks):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(c["text"] for c in chunks)

    def search(query, k):
        scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
        return [chunks[i] for i in scores.argsort()[::-1][:k]]
    return search


def main(mode):
    docs = load_documents()
    c = CONFIG["chunking"]
    sets = {name: chunk(docs, name, c["chunk_size"], c["chunk_overlap"]) for name in ("fixed", "section")}
    if mode == "lexical":
        for name, chunks in sets.items():
            print(name, "chunks:", len(chunks), search_report(tfidf_search(chunks)))
    elif mode == "embeddings":
        from app.retrieval import build_store, embeddings, searcher
        for model in (CONFIG["embeddings"]["baseline_model_name"], CONFIG["embeddings"]["model_name"]):
            encoder = embeddings(model)
            for name, chunks in sets.items():
                print(model, name, len(chunks), search_report(searcher(build_store(chunks, encoder))))
    elif mode == "answers":
        from app.agent import RAGAgent
        agent = RAGAgent()
        for q in QUESTIONS:
            r = agent.query(q["question"])
            if q["reference"] is None:
                print(q["question"], "| abstained:", r["answer"].startswith(ev.ABSTAIN))
                continue
            a, ref = r["answer"], q["reference"]
            print(q["question"], "|", {"rouge1": round(ev.rouge_n(a, ref, 1), 2),
                  "rouge2": round(ev.rouge_n(a, ref, 2), 2), "rougeL": round(ev.rouge_l(a, ref), 2),
                  "fuzzy": round(ev.fuzzy(a, ref)), "search": r["search_scores"],
                  "answer": r["answer_scores"]})
            print("   ", a)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
