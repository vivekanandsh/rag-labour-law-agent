# Project report: Labour Law RAG Agent

## Use case
Labour codes on wages, provident fund, gratuity, maternity benefit and working hours (India).
Entitlements turn on exact thresholds and conditions, so answers must come from retrieved text.

## Knowledge base
Five curated summaries in `data/docs/`: wages, working hours and leave, provident fund, gratuity,
maternity benefit. One per topic, organised by section so each rule stays with its conditions.
They are summaries, not statute text, compiled from web sources that include secondary commentary.
Check them against the official texts before relying on them.

## Embedding model
| | Model | Dimension |
| --- | --- | --- |
| Old | all-MiniLM-L6-v2 | 384 |
| New | BAAI/bge-small-en-v1.5 | 384 |

Reason for the choice: it is trained for retrieval with a separate query instruction, runs locally
and keeps the same dimension.

**Comparison: NOT YET RUN.** Run `python evaluate.py embeddings` and record MRR, NDCG, precision
and recall here. Keep the old model if the new one does not do better.

## Chunking comparison
Measured with TF-IDF retrieval (a lexical stand-in, not the embedding model), 13 answerable
questions, top_k = 4.

| Strategy | Size / overlap | Chunks | MRR | NDCG | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fixed | 1000 / 200 chars | 11 | 0.846 | 0.886 | 0.308 | 1.000 |
| section (selected) | by `##` heading, max 1500 / 200 | 31 | 0.814 | 0.841 | 0.231 | 0.923 |

Fixed-size scored higher on every metric here. It has only 11 large chunks, so top 4 returns over
a third of the corpus, which flatters recall. `section` is selected for section-level citations and
because it does not cut a rule from its conditions. This is a design judgement, not a measured win:
confirm it with the embedding run and switch `chunking.strategy` if fixed is still ahead.

## Workflow
```
retrieve -> evaluate_search -> generate -> evaluate_answer -> finalize
   ^             |                ^              |
   +--- retry ---+                +---- retry ---+
```

## Search evaluation
At run time an LLM judges each retrieved passage, giving MRR, precision and NDCG. Offline, labelled
key facts give ground truth and add recall.

## Answer evaluation
At run time: grounding %, unsupported-claim % (FP), relevance, and a code check that every figure
appears in the retrieved text or the question, or is a correctly computed `Calculation:` line.
Offline against reference answers: ROUGE-1, ROUGE-2, ROUGE-L, fuzzy.

The number check catches invented figures. It cannot catch a real figure attached to the wrong rule;
that depends on the LLM judge.

## Retry strategy
| Failure | Retry (once) | If it still fails |
| --- | --- | --- |
| MRR < 0.8, NDCG < 0.8 or precision < 0.25 | rewrite query, top_k 4 -> 8 | answer only from passages judged relevant; abstain if none |
| Grounding < 80, FP > 10, not relevant, or unverified figure | stricter prompt naming the failure | withhold the answer |

The precision threshold is low because usually only one section answers a question.

## Test set
`evaluation_questions.json`: 16 questions, 3 of them not answerable from the documents.

## Verification status
- Passed: 7 offline tests (chunking, metrics, number check, retry routing with a fake model).
- Not run: LangGraph wiring, FAISS, embedding models, OpenAI calls, Streamlit UI.
- The routing tests use a plain-Python mirror of `app/graph.py`.

## Example answers and scores
**NOT YET RUN.** Run `python evaluate.py answers` and paste three results here.

## Limitations and future work
- Summaries should be replaced or supplemented with official Gazette texts.
- Central law only; state rules differ.
- Not covered: ESI, employee compensation, industrial relations, tax on gratuity or PF.
- Add a gratuity and PF calculator, and a re-ranker.
