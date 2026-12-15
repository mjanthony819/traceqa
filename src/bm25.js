// Okapi BM25 over sentences. Same implementation for training and inference.

import { tokenize, STOPWORDS } from './tokenize.js';

const K1 = 1.4;
const B = 0.75;

export function splitSentences(text) {
  // Simple, deterministic sentence splitter: break on . ! ? followed by a
  // space and a capital, and keep the character offsets.
  const out = [];
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '.' || c === '!' || c === '?') {
      const next = text.slice(i + 1, i + 3);
      if (/^\s+[A-Z"“']/.test(next) || i === text.length - 1) {
        const raw = text.slice(start, i + 1);
        if (raw.trim()) out.push({ text: raw.trim(), start, end: i + 1 });
        start = i + 1;
      }
    }
  }
  if (start < text.length) {
    const raw = text.slice(start);
    if (raw.trim()) out.push({ text: raw.trim(), start, end: text.length });
  }
  return out;
}

export function buildIndex(docs) {
  // docs: [{id, text, meta}]  -> index over their sentences
  const sentences = [];
  for (const d of docs) {
    const parts = splitSentences(d.text);
    parts.forEach((p, k) => {
      const toks = tokenize(p.text);
      sentences.push({
        id: `${d.id}s${String(k).padStart(2, '0')}`,
        docId: d.id,
        text: p.text,
        start: p.start,
        end: p.end,
        tokens: toks,
        dl: toks.length,
        meta: d.meta || null,
      });
    });
  }
  const df = new Map();
  for (const s of sentences) {
    const seen = new Set();
    for (const t of s.tokens) {
      if (STOPWORDS.has(t.norm)) continue;
      if (seen.has(t.norm)) continue;
      seen.add(t.norm);
      df.set(t.norm, (df.get(t.norm) || 0) + 1);
    }
  }
  const N = sentences.length;
  const idf = new Map();
  for (const [term, n] of df) idf.set(term, Math.log(1 + (N - n + 0.5) / (n + 0.5)));
  const avgdl = sentences.reduce((a, s) => a + s.dl, 0) / Math.max(1, N);
  return { sentences, idf, avgdl, N, maxIdf: Math.log(1 + (N + 0.5) / 0.5) };
}

export function idfOf(index, term) {
  return index.idf.get(term) || index.maxIdf;
}

export function bm25(index, sentence, queryTerms) {
  const tf = new Map();
  for (const t of sentence.tokens) {
    if (STOPWORDS.has(t.norm)) continue;
    tf.set(t.norm, (tf.get(t.norm) || 0) + 1);
  }
  let score = 0;
  const seen = new Set();
  for (const q of queryTerms) {
    if (seen.has(q)) continue;
    seen.add(q);
    const f = tf.get(q);
    if (!f) continue;
    const idf = idfOf(index, q);
    score += idf * ((f * (K1 + 1)) / (f + K1 * (1 - B + (B * sentence.dl) / index.avgdl)));
  }
  return score;
}

export function search(index, queryTerms, k = 12) {
  const scored = [];
  for (const s of index.sentences) {
    const sc = bm25(index, s, queryTerms);
    if (sc > 0) scored.push({ sentence: s, score: sc });
  }
  scored.sort((a, b) => b.score - a.score || (a.sentence.id < b.sentence.id ? -1 : 1));
  return scored.slice(0, k);
}
