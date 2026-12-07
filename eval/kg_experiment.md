# Knowledge graph 2.0 experiment

Extractor: data/extractions/gliner_small_browser.jsonl; link threshold 0.85.

| Condition | Ontology names | Hard hybrid R@5 | Hard hybrid Hit@1 | Hard graph-only R@5 | Std hybrid R@5 | Diagnose recall@3 EN | Diagnose recall@3 DE | Diagnose top-1 |
|---|---|---|---|---|---|---|---|---|
| full | 265 | 0.950 | 0.917 | 0.950 | 0.986 | 1.000 | 1.000 | 0.926 |
| canonical | 54 | 0.594 | 0.833 | 0.056 | 0.819 | 0.222 | 0.074 | 0.185 |
| auto | 85 | 0.594 | 0.833 | 0.139 | 0.764 | 0.167 | 0.074 | 0.148 |
| reviewed | 83 | 0.594 | 0.833 | 0.139 | 0.833 | 0.222 | 0.148 | 0.204 |

## Candidates and review

- Model candidates: 99 (31 proposed synonyms, 68 proposed new entities).
- Proposed synonyms that the hand-written ontology confirms: 39%.
- Simulated expert: 12 approved, 17 re-pointed to another entity, 70 rejected.

## Entity extraction on incident tickets (reference: hand-written ontology)

| Setup | Precision | Recall | F1 |
|---|---|---|---|
| canonical dictionary | 1.000 | 0.197 | 0.329 |
| canonical plus model | 0.573 | 0.387 | 0.462 |
