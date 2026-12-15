# Architecture

## Shape

One request flows through a fixed pipeline. Each stage is a separate module, and
each records a step in the trace with its input, its output and its duration.

```
question
  -> planner            src/agent.js        terms, answer type, tool plan
  -> memory             src/memory.js       follow-up resolution against the session
  -> search_corpus      src/bm25.js         BM25 over sentences, top 5
       (retry_search)   src/bm25.js         drop rarest term once if nothing matched
  -> check_answerable   src/answerability.js  p(answer exists in corpus) -> may refuse here
  -> extract_candidates src/candidates.js   spans up to 5 tokens, 200 per sentence
  -> score_candidates   src/scorer.js       pairwise logistic ranker, 21 features
  -> verify_evidence    src/verifier.js     four independent checks
  -> decide             src/agent.js        answer, or refuse with a named reason
```

## Why two models

A span ranker answers "which of these spans is most answer-like". Asked of a
question the corpus cannot answer, it still returns its least bad span, because
ranking has no notion of "none of these". That is why refusal is decided by a
second, question-level model over retrieval evidence (max BM25, coverage of
question terms, rank gap between the first two sentences, question length and
type), and why the span ranker only runs after that gate passes.

Both models are trained by scripts in `training/` using the same feature code the
browser runs, so there is no train/serve skew: `src/features.js` and
`src/answerability.js` are imported by both the trainer and the app.

## Models

- **Span ranker** (`model.json`): pairwise logistic, RankNet-style loss over
  (positive span, sampled negative) pairs from the same question. 21 features:
  IDF overlap with the evidence sentence, coverage of question terms in the span,
  span length, position, BM25 rank score, answer-type match, numeric cue,
  adjacency to a question term, negation mismatch, stopword fraction, top-sentence
  flag, capitalisation, chunk boundary, cue word before the span, proximity of
  question terms to the span, overlap between span and question, and four
  interaction terms.
- **Answerability model** (`answerability.json`): pointwise logistic over 12
  question-level features derived from retrieval.

Both are exported as JSON with weights, mean and standard deviation, and applied
in the page with a dot product. No runtime training, no libraries.

## Failure handling

- Empty retrieval: retry once with the rarest term dropped, then refuse with
  `no_evidence`.
- Below the answerability threshold: refuse with `no_answer_in_corpus`.
- Below the span margin threshold: refuse with `margin_below_threshold`.
- Top span too close to its rivals: refuse with `low_margin_gap`.
- Any verifier check failing: refuse with `verifier_failed: <checks>`.
- The loop is bounded (`MAX_STEPS`), and each step is timed in the trace.

## Evaluation protocol

`training/evaluate.mjs` runs the shipped agent over the SQuAD 2.0 dev questions in
slices and writes per-question rows: decision, answer, evidence sentence, span
margin, answerability score, margin gap, EM and F1. `training/analyze.mjs` splits
those rows by index into a calibration half (threshold selection only) and a
report half (every published number), and writes `eval.json`.

The weights never see dev data. The calibration half never contributes to the
published numbers. The app loads the same `eval.json` and renders it, so the page
and the write-up cannot drift apart.
