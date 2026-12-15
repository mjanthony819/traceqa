// Question-level answerability model. This answers a different question from the
// span ranker: "does this corpus appear to contain an answer at all?". It is what
// the abstain path rests on, because a span ranker will always return its least
// bad span whether or not the evidence exists.

import { idfOf } from './bm25.js';
import { isStopword, isCapitalised } from './tokenize.js';

export const ANSWERABILITY_FEATURES = [
  'log_max_bm25',
  'log_mean_top3_bm25',
  'idf_coverage_best_sentence',
  'all_terms_in_best_sentence',
  'rank_gap',
  'log_question_terms',
  'terms_present_in_top5',
  'log_best_sentence_length',
  'log_mean_top5_bm25',
  'best_sentence_has_name',
  'is_person_question',
  'is_numeric_question',
];

export function answerabilityFeatures({ index, qTerms, qType, results }) {
  if (!results.length) return null;
  const scores = results.map((r) => r.score);
  const best = results[0].sentence;
  const bestNorms = new Set(best.tokens.filter((t) => !isStopword(t)).map((t) => t.norm));
  let idfTotal = 0;
  let idfHit = 0;
  let present = 0;
  for (const term of qTerms) {
    const w = idfOf(index, term);
    idfTotal += w;
    if (bestNorms.has(term)) idfHit += w;
    if (results.some((r) => r.sentence.tokens.some((t) => t.norm === term))) present += 1;
  }
  const top3 = scores.slice(0, 3);
  const top5 = scores.slice(0, 5);
  const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
  const hasName = best.tokens.some((t, i) => isCapitalised(t) && i > 0);

  return [
    Math.log(1 + scores[0]),
    Math.log(1 + mean(top3)),
    idfTotal > 0 ? idfHit / idfTotal : 0,
    qTerms.length && qTerms.every((t) => bestNorms.has(t)) ? 1 : 0,
    scores.length > 1 && scores[0] > 0 ? (scores[0] - scores[1]) / scores[0] : 0,
    Math.log(1 + qTerms.length),
    qTerms.length ? present / qTerms.length : 0,
    Math.log(1 + best.tokens.length),
    Math.log(1 + mean(top5)),
    hasName ? 1 : 0,
    qType === 'person' ? 1 : 0,
    qType === 'number' || qType === 'date' ? 1 : 0,
  ];
}

export function scoreAnswerability(model, raw) {
  let z = model.bias;
  for (let i = 0; i < raw.length; i++) z += model.weights[i] * ((raw[i] - model.mean[i]) / (model.std[i] || 1));
  return { z, p: 1 / (1 + Math.exp(-z)) };
}
