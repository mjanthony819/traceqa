// Phase 1 of evaluation: runs the shipped agent (src/agent.js) over a slice of
// the SQuAD 2.0 development split and writes raw per-question rows.
// Usage: node training/evaluate.mjs <start> <end>
import fs from 'node:fs';
import { buildIndex } from '../src/bm25.js';
import { loadModel } from '../src/scorer.js';
import { createAgent } from '../src/agent.js';
import { createMemory } from '../src/memory.js';

const norm = (s) => (s || '').toLowerCase().replace(/[^a-z0-9\s]/g, ' ').replace(/\s+/g, ' ').trim();
const toks = (s) => norm(s).split(' ').filter(Boolean);

function f1(pred, gold) {
  const p = toks(pred);
  const g = toks(gold);
  if (!p.length || !g.length) return 0;
  const pool = new Map();
  for (const w of g) pool.set(w, (pool.get(w) || 0) + 1);
  let same = 0;
  for (const w of p) {
    const c = pool.get(w) || 0;
    if (c > 0) { same += 1; pool.set(w, c - 1); }
  }
  if (!same) return 0;
  const prec = same / p.length;
  const rec = same / g.length;
  return (2 * prec * rec) / (prec + rec);
}

const start = Number(process.argv[2] || 0);
const end = Number(process.argv[3] || 1e9);

const corpus = JSON.parse(fs.readFileSync('build/corpus.json', 'utf8'));
const model = loadModel(JSON.parse(fs.readFileSync('build/model.json', 'utf8')));
const answerModel = JSON.parse(fs.readFileSync('build/answerability.json', 'utf8'));
const dev = JSON.parse(fs.readFileSync('data/dev-v2.0.json', 'utf8'));
const index = buildIndex(corpus.docs);

const rows = [];
let i = 0;
const t0 = Date.now();
for (const art of dev.data) {
  for (const p of art.paragraphs) {
    for (const qa of p.qas) {
      if (i < start || i >= end) { i += 1; continue; }
      i += 1;
      const agent = createAgent({ index, model, answerModel, memory: createMemory() });
      const r = agent.ask(qa.question);
      const golds = qa.answers.map((a) => a.text);
      const evidence = r.evidence ? r.evidence.sentence : null;
      const evNorm = norm(evidence || '');
      const evHit = qa.is_impossible ? 0 : (golds.some((g) => evNorm.includes(norm(g)) && norm(g).length > 1) ? 1 : 0);
      rows.push({
        ev: evHit,
        evText: evidence ? evidence.slice(0, 220) : null,
        id: qa.id, q: qa.question, impossible: qa.is_impossible, decision: r.decision,
        answer: r.answer, gold: golds[0], p: r.confidence, z: r.margin, pa: r.pAnswer, gap: r.marginGap === undefined ? null : r.marginGap,
        em: qa.is_impossible ? 0 : (golds.some((g) => norm(g) === norm(r.answer || '')) ? 1 : 0),
        f1: qa.is_impossible ? 0 : Math.max(...golds.map((g) => f1(r.answer || '', g))),
        reason: r.reason, steps: r.steps, qType: r.qType,
      });
    }
  }
}
fs.writeFileSync(`build/rows-${start}.json`, JSON.stringify(rows));
console.log(JSON.stringify({ start, end, rows: rows.length, seconds: Math.round((Date.now() - t0) / 1000) }));
