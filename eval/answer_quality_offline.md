# Answer quality (offline, 36 questions)

Answers: none · judge: none · retrieval: Default (config.yaml): dense tfidf-char(3-5) @ memory, bm25 BM25Retriever

| Faithfulness | Answer relevancy | Citations valid | Cites a correct ticket |
|---|---|---|---|
| – | – | 1.000 | 0.972 |

Faithfulness and answer relevancy need an LLM judge: `python -m eval.answer_quality --llm gemini --limit 8`.
