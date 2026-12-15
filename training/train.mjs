// Trains the answer ranker: a pairwise (RankNet-style) logistic model over the
// features in src/features.js. Every positive span is compared against sampled
// negatives from the same question, so the objective is "rank the right span
// above the others" rather than "is this span an answer in isolation".
// Node runs the same modules the browser runs, so there is no train/serve skew.
import fs from 'node:fs';
import { buildIndex, search } from '../src/bm25.js';
import { generateSpans } from '../src/candidates.js';
import { featurize, FEATURE_NAMES } from '../src/features.js';
import { contentTokens, questionType } from '../src/tokenize.js';
import { TOP_SENTENCES, SPANS_PER_SENTENCE } from '../src/config.js';

const SAMPLE_EVERY = 20;
const MAX_NEG_PER_Q = 50;
const MAX_HARD_PER_Q = 12;
const PAIRS_PER_POS = 8;

const norm = (s) => s.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').replace(/\s+/g, ' ').trim();

function main() {
  const data = JSON.parse(fs.readFileSync('data/train-v2.0.json', 'utf8'));
  const indexCache = new Map();
  const questions = [];

  const items = [];
  data.data.forEach((art, ai) => {
    art.paragraphs.forEach((p, k) => p.qas.forEach((qa) => items.push({ ai, k, qa })));
  });
  items.sort((a, b) => (a.qa.id < b.qa.id ? -1 : 1));
  const sample = items.filter((_, i) => i % SAMPLE_EVERY === 0);

  for (const item of sample) {
    if (!indexCache.has(item.ai)) {
      const art = data.data[item.ai];
      indexCache.set(item.ai, buildIndex(art.paragraphs.map((p, k) => ({ id: `${item.ai}#${k}`, text: p.context }))));
    }
    const index = indexCache.get(item.ai);
    const q = item.qa;
    const qTerms = [...new Set(contentTokens(q.question).map((t) => t.norm))];
    const qType = questionType(q.question);
    let results = search(index, qTerms, TOP_SENTENCES);
    const docId = `${item.ai}#${item.k}`;
    const gold = q.is_impossible ? null : norm(q.answers[0].text);
    if (gold) {
      const gs = index.sentences.find(
        (s) => s.docId === docId && q.answers[0].answer_start >= s.start && q.answers[0].answer_start < s.end,
      );
      if (gs && !results.some((r) => r.sentence.id === gs.id)) results = [...results, { sentence: gs, score: 0 }];
    }
    if (!results.length) continue;
    const maxScore = results[0].score;

    const pos = [];
    const neg = [];
    const hard = [];
    results.forEach(({ sentence, score }, rank) => {
      for (const span of generateSpans(sentence, SPANS_PER_SENTENCE)) {
        const x = featurize({ qTerms, qType, sentence, span, sentenceScore: score, maxScore, rank, index });
        const spanNorm = norm(span.text);
        if (gold && spanNorm === gold) pos.push(x);
        else if (gold && gold.includes(spanNorm) && spanNorm.length > 2) hard.push(x);
        else neg.push(x);
      }
    });
    questions.push({ id: q.id, impossible: q.is_impossible, pos, neg, hard });
  }

  const all = [];
  for (const q of questions) all.push(...q.pos, ...q.neg, ...q.hard);
  const nFeat = FEATURE_NAMES.length;
  const mean = new Array(nFeat).fill(0);
  const std = new Array(nFeat).fill(0);
  for (const x of all) for (let i = 0; i < nFeat; i++) mean[i] += x[i];
  for (let i = 0; i < nFeat; i++) mean[i] /= all.length;
  for (const x of all) for (let i = 0; i < nFeat; i++) std[i] += (x[i] - mean[i]) ** 2;
  for (let i = 0; i < nFeat; i++) std[i] = Math.sqrt(std[i] / all.length) || 1;
  const zs = (x) => x.map((v, i) => (v - mean[i]) / std[i]);

  const isVal = (qid) => parseInt(qid.slice(-4), 16) % 100 < 18;
  const trainQ = questions.filter((q) => !isVal(q.id));
  const valQ = questions.filter((q) => isVal(q.id));

  let seed = 11;
  const rand = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
  const pairs = [];
  for (const q of trainQ) {
    if (!q.pos.length) continue;
    const pool = q.neg.concat(q.hard);
    if (!pool.length) continue;
    for (const p of q.pos) {
      for (let k = 0; k < PAIRS_PER_POS; k++) pairs.push({ p: zs(p), n: zs(pool[Math.floor(rand() * pool.length)]) });
    }
  }

  let W = new Array(nFeat).fill(0);
  const l2 = 1e-4;
  const epochs = 12;
  const batch = 256;
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = pairs.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [pairs[i], pairs[j]] = [pairs[j], pairs[i]];
    }
    const lr = 0.25 / (1 + ep * 0.4);
    for (let s0 = 0; s0 < pairs.length; s0 += batch) {
      const gW = new Array(nFeat).fill(0);
      const end = Math.min(s0 + batch, pairs.length);
      for (let k = s0; k < end; k++) {
        const { p, n } = pairs[k];
        let d = 0;
        for (let i = 0; i < nFeat; i++) d += W[i] * (p[i] - n[i]);
        const w = 1 / (1 + Math.exp(d));
        for (let i = 0; i < nFeat; i++) gW[i] += w * (n[i] - p[i]);
      }
      const m = end - s0;
      for (let i = 0; i < nFeat; i++) W[i] -= lr * (gW[i] / m + l2 * W[i]);
    }
  }

  const margin = (x) => {
    const z = zs(x);
    let s = 0;
    for (let i = 0; i < nFeat; i++) s += W[i] * z[i];
    return s;
  };

  const valRows = valQ.map((q) => ({
    impossible: q.impossible,
    best: Math.max(...q.neg.map(margin), ...q.hard.map(margin), ...q.pos.map(margin)),
  }));
  let pick = { t: 0, acc: -1 };
  for (let t = -6; t <= 12; t += 0.25) {
    const acc = valRows.filter((r) => (r.impossible ? r.best < t : r.best >= t)).length / valRows.length;
    if (acc > pick.acc) pick = { t: Number(t.toFixed(2)), acc };
  }

  const model = {
    kind: 'pairwise_logistic_ranker',
    version: 2,
    feature_names: FEATURE_NAMES,
    weights: W.map((v) => Number(v.toFixed(6))),
    bias: 0,
    mean: mean.map((v) => Number(v.toFixed(6))),
    std: std.map((v) => Number(v.toFixed(6))),
    threshold: pick.t,
    trained_on: {
      dataset: 'SQuAD 2.0 train split (CC BY-SA 4.0)',
      questions: trainQ.length,
      candidate_rows: all.length,
      positives: questions.reduce((a, q) => a + q.pos.length, 0),
      pairs: pairs.length,
      sample_rule: `every ${SAMPLE_EVERY}th training question by id`,
      epochs, batch, learning_rate: 0.25, l2,
    },
    validation: { questions: valRows.length, decision_accuracy: Number(pick.acc.toFixed(4)), threshold: pick.t },
  };
  fs.mkdirSync('build', { recursive: true });
  fs.writeFileSync('build/model.json', JSON.stringify(model));
  console.log(JSON.stringify({
    questions: trainQ.length,
    rows: all.length,
    positives: model.trained_on.positives,
    pairs: pairs.length,
    val_questions: valRows.length,
    threshold: pick.t,
    val_decision_accuracy: pick.acc,
    weights: Object.fromEntries(FEATURE_NAMES.map((n, i) => [n, Number(W[i].toFixed(3))])),
  }, null, 1));
}

main();
