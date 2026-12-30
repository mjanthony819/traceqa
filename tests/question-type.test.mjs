/*
 * The question-type classifier and the verifier check that rests on it.
 * Run: node --test tests/*.test.mjs
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { questionType } from '../src/tokenize.js';
import { buildIndex } from '../src/bm25.js';
import { loadModel } from '../src/scorer.js';
import { createAgent } from '../src/agent.js';
import { createMemory } from '../src/memory.js';

const readJson = (p) => JSON.parse(fs.readFileSync(new URL(p, import.meta.url), 'utf8'));

test('the leading wh-word decides the question type', () => {
  // Every one of these came back as "other" while the classifier looked for the
  // first non-stopword token, because the wh-words are themselves stopwords.
  const cases = [
    ['Who wrote the Declaration of Independence?', 'person'],
    ['Whom did she marry?', 'person'],
    ['Where is the Eiffel Tower?', 'place'],
    ['When was the treaty signed?', 'date'],
    ['What year did the war end?', 'date'],
    ['Why did the empire fall?', 'reason'],
    ['How many people live in Paris?', 'number'],
    ['How much did it cost?', 'number'],
  ];
  for (const [q, expected] of cases) {
    assert.equal(questionType(q), expected, `${q} should be ${expected}`);
  }
});

test('a question with no wh-word stays "other"', () => {
  for (const q of ['Name the capital of France.', 'List two causes of the war.', 'How tall is Everest?', 'Which river is the longest?']) {
    assert.equal(questionType(q), 'other', q);
  }
});

test('a person question is not answered with a bare verb from the evidence', () => {
  // End-to-end: this question used to be answered "alter" because the type check
  // never ran (question type was always "other"), so nothing stopped a verb from
  // winning. It must not be answered that way any more.
  const parts = [1, 2, 3, 4, 5, 6].map((i) => readJson(`../corpus-part-${i}.json`));
  const index = buildIndex(parts.flatMap((p) => p.docs));
  const model = loadModel(readJson('../model.json'));
  const answerModel = readJson('../answerability.json');
  const ev = readJson('../eval.json');
  model.threshold = ev.margin_threshold;
  answerModel.threshold = ev.answerability_threshold;
  const agent = createAgent({ index, model, answerModel, gapThreshold: ev.gap_threshold, memory: createMemory() });
  const result = agent.ask('who wrote the declaration of independence');
  assert.notEqual(result.answer, 'alter', 'the bare verb "alter" must not be the answer');
  const plan = result.trace.find((s) => s.step === 'plan');
  assert.equal(plan.output.questionType, 'person', 'the planner must see a person question');
});
