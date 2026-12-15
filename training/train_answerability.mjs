// Trains the question-level answerability classifier on the SQuAD 2.0 train
// split: given only what retrieval returned, is an answer present?
import fs from 'node:fs';
import { buildIndex, search } from '../src/bm25.js';
import { contentTokens, questionType } from '../src/tokenize.js';
import { answerabilityFeatures, ANSWERABILITY_FEATURES } from '../src/answerability.js';
import { TOP_SENTENCES } from '../src/config.js';

const SAMPLE_EVERY = 20;
const data = JSON.parse(fs.readFileSync('data/train-v2.0.json', 'utf8'));

const items = [];
data.data.forEach((art, ai) => art.paragraphs.forEach((p) => p.qas.forEach((qa) => items.push({ ai, qa }))));
items.sort((a, b) => (a.qa.id < b.qa.id ? -1 : 1));
const sample = items.filter((_, i) => i % SAMPLE_EVERY === 0);

const cache = new Map();
const rows = [];
for (const item of sample) {
  if (!cache.has(item.ai)) {
    const art = data.data[item.ai];
    cache.set(item.ai, buildIndex(art.paragraphs.map((p, k) => ({ id: `${item.ai}#${k}`, text: p.context }))));
  }
  const index = cache.get(item.ai);
  const qTerms = [...new Set(contentTokens(item.qa.question).map((t) => t.norm))];
  const results = search(index, qTerms, TOP_SENTENCES);
  const x = answerabilityFeatures({ index, qTerms, qType: questionType(item.qa.question), results });
  if (!x) continue;
  rows.push({ x, y: item.qa.is_impossible ? 0 : 1, id: item.qa.id });
}

const nFeat = ANSWERABILITY_FEATURES.length;
const mean = new Array(nFeat).fill(0);
const std = new Array(nFeat).fill(0);
for (const r of rows) for (let i = 0; i < nFeat; i++) mean[i] += r.x[i];
for (let i = 0; i < nFeat; i++) mean[i] /= rows.length;
for (const r of rows) for (let i = 0; i < nFeat; i++) std[i] += (r.x[i] - mean[i]) ** 2;
for (let i = 0; i < nFeat; i++) std[i] = Math.sqrt(std[i] / rows.length) || 1;
const zs = (x) => x.map((v, i) => (v - mean[i]) / std[i]);

const isVal = (id) => parseInt(id.slice(-4), 16) % 100 < 18;
const train = rows.filter((r) => !isVal(r.id)).map((r) => ({ x: zs(r.x), y: r.y }));
const val = rows.filter((r) => isVal(r.id)).map((r) => ({ x: zs(r.x), y: r.y }));

const pos = train.filter((r) => r.y === 1).length;
const wPos = Math.min(train.length / (2 * pos), 10);
let W = new Array(nFeat).fill(0);
let b = 0;
const l2 = 1e-4;
let seed = 5;
const rand = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };

for (let ep = 0; ep < 25; ep++) {
  for (let i = train.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [train[i], train[j]] = [train[j], train[i]];
  }
  const lr = 0.3 / (1 + ep * 0.25);
  for (let s0 = 0; s0 < train.length; s0 += 256) {
    const gW = new Array(nFeat).fill(0);
    let gb = 0;
    const end = Math.min(s0 + 256, train.length);
    for (let k = s0; k < end; k++) {
      const r = train[k];
      let s = b;
      for (let i = 0; i < nFeat; i++) s += W[i] * r.x[i];
      const p = 1 / (1 + Math.exp(-s));
      const err = (p - r.y) * (r.y ? wPos : 1);
      for (let i = 0; i < nFeat; i++) gW[i] += err * r.x[i];
      gb += err;
    }
    const m = end - s0;
    for (let i = 0; i < nFeat; i++) W[i] -= lr * (gW[i] / m + l2 * W[i]);
    b -= lr * (gb / m);
  }
}

const score = (x) => {
  let s = b;
  for (let i = 0; i < nFeat; i++) s += W[i] * x[i];
  return 1 / (1 + Math.exp(-s));
};

let best = { t: 0.5, acc: -1 };
for (let t = 0.05; t <= 0.96; t += 0.01) {
  const acc = val.filter((r) => (r.y === 1 ? score(r.x) >= t : score(r.x) < t)).length / val.length;
  if (acc > best.acc) best = { t: Number(t.toFixed(2)), acc };
}
const valPos = val.filter((r) => r.y === 1).length;
const valNeg = val.length - valPos;

const model = {
  kind: 'answerability_logistic',
  version: 1,
  feature_names: ANSWERABILITY_FEATURES,
  weights: W.map((v) => Number(v.toFixed(6))),
  bias: Number(b.toFixed(6)),
  mean: mean.map((v) => Number(v.toFixed(6))),
  std: std.map((v) => Number(v.toFixed(6))),
  threshold: best.t,
  trained_on: { dataset: 'SQuAD 2.0 train split (CC BY-SA 4.0)', questions: train.length, positives: pos },
  validation: {
    questions: val.length,
    answerable: valPos,
    unanswerable: valNeg,
    accuracy: Number(best.acc.toFixed(4)),
    always_abstain_baseline: Number((valNeg / val.length).toFixed(4)),
    threshold: best.t,
  },
};
fs.writeFileSync('build/answerability.json', JSON.stringify(model));
console.log(JSON.stringify(model.validation));
