# TraceQA

A corpus-grounded question answering agent that runs entirely in the browser: it
searches a bundled corpus, ranks answer spans with a model it trained itself,
checks the evidence, and either answers with the sentence it used or refuses with
a named reason. Every step is written to a trace you can read.

## What it does

- **Plans** the question into terms and an expected answer type.
- **Searches** a bundled corpus with BM25, retrying once with the rarest term
  dropped if nothing matches.
- **Gates on answerability**: a separate question-level model decides whether the
  corpus appears to contain an answer at all. This is what the refusal path rests
  on, because a span ranker will always return its least bad span.
- **Extracts** candidate spans of up to five tokens from the retrieved sentences.
- **Ranks** them with a pairwise-trained logistic model (RankNet-style pairs).
- **Verifies** the winner with independent checks: not the question echoed back,
  right answer type, evidence sentence covers the question, no unmatched negation,
  margin above threshold.
- **Decides**: answer with the evidence sentence, or refuse with a reason such as
  `no_answer_in_corpus`, `margin_below_threshold`, `low_margin_gap`, or
  `verifier_failed: <checks>`.
- **Remembers** the session, so a short follow-up inherits the previous subject.

Everything is static: no server, no API keys, no model download at query time.

## Results (measured, not estimated)

SQuAD 2.0 development split, 11,873 questions. Model weights are fitted on the
train split only. The threshold is calibrated on one half of the dev questions
and the numbers below come from the other half (5,936 questions) through the
shipped agent code in `src/agent.js`, with a fresh session memory per question.

| Metric | Value |
| --- | --- |
| Evidence sentence contains the gold answer (all answerable) | 66.6% |
| Evidence accuracy when it answers | 88.4% |
| Questions answered | 10.5% of answerable questions |
| Exact match on answered | 24.5% |
| Token F1 on answered | 37.6% |
| Unanswerable questions refused | 93.0% |
| Decision accuracy | 47.9% |
| **Always-refuse baseline** | **50.1%** |

**Decision accuracy does not beat refusing every question.** The refusal gate is
not yet good enough to be worth more than silence, and span extraction is the
weak link: when the agent answers it usually cites the right sentence but often
lifts the wrong words out of it. The full sweep, per-type table and sample errors
are on the Evaluation page and in `eval.json`.

What is already strong: evidence selection (88.4% of answers cite a sentence that
contains the answer) and refusal of questions the corpus cannot answer (93.0%).

These numbers predate the question-type fix: `questionType` returned `other` for
every question, so the verifier's answer-type check never fired and the feature it
feeds was constant in training. The classifier is fixed in `src/tokenize.js` and
covered by `tests/question-type.test.mjs`; the weights and thresholds are unchanged,
so this table is stale until the evaluation is re-run with the fixed feature.

## Repository layout

```
index.html, app.js, styles.css   the app (ES modules, no build step)
src/agent.js                     the loop: plan, tools, verify, decide, trace
src/bm25.js                      retrieval over sentences
src/candidates.js                span candidate generation
src/features.js                  the 21 features, shared by training and the app
src/scorer.js                    span ranker inference
src/answerability.js             question-level answerability model
src/verifier.js                  independent evidence checks
src/memory.js                    session memory and follow-up resolution
src/config.js                    retrieval settings shared by training and app
training/build_corpus.mjs        builds corpus.json from the dataset
training/train.mjs               trains the span ranker -> model.json
training/train_answerability.mjs trains the answerability model -> answerability.json
training/evaluate.mjs            runs the shipped agent over a slice of dev
training/analyze.mjs             calibration split, report split, eval.json
model.json, answerability.json   trained weights (small JSON, no runtime fitting)
corpus-part-1..6.json            the bundled corpus, shipped in six parts
eval.json                        the measured results shown in the app
```

## Run it locally

Any static server works:

```
python3 -m http.server 8000
# open http://localhost:8000
```

Retraining (Node 20+, no dependencies):

```
node training/build_corpus.mjs
node training/train_answerability.mjs
node training/train.mjs
node training/evaluate.mjs 0 4000
node training/evaluate.mjs 4000 8000
node training/evaluate.mjs 8000 20000
node training/analyze.mjs
```

The dataset files `train-v2.0.json` and `dev-v2.0.json` from
<https://rajpurkar.github.io/SQuAD-explorer/> go in `data/` and are not committed.

## Data, credits and disclosure

- Corpus and evaluation data: **SQuAD 2.0** (Rajpurkar, Jia and Liang, 2018),
  licensed **CC BY-SA 4.0**. The bundled `corpus.json` is a derivative of the
  development paragraphs and keeps that licence. Answers and labels are not
  shipped in the bundle.
- No third-party models, libraries or APIs are used at runtime. The two models are
  logistic models trained by the scripts in `training/`.
- **AI assistance**: the code, the models, the evaluation and this write-up were
  produced by an AI assistant (Instinct) working on M J Anthony's behalf for the
  Zyrelyx Global AI Hackathon. Nothing here was hand-written by him or reviewed by
  him line by line.
- The build window is honest: this repository and every file in it were created
  after the hackathon's submission window opened, on 2026-12-15.

## Known limits

- Span extraction is the weak link (24.5% exact match on answered questions).
- The answerability gate is better than chance but not good enough to beat
  always-refusing on the decision metric.
- The corpus is 1,204 paragraphs; retrieval over a much larger corpus would need
  an index rather than a linear scan.
- Features are lexical and shallow: no parser, no entity tagger, no embeddings.
