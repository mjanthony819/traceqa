// Feature extraction for the answer verifier. This module is the single source
// of truth for both training (Node) and inference (browser): the trainer imports
// it, and the exported model records these exact feature names and order.

import { isStopword, isCapitalised, isNumberish, isMonth, isPronoun, isNegation } from './tokenize.js';
import { idfOf } from './bm25.js';
import { spanTokens, isPronounSpan } from './candidates.js';

export const FEATURE_NAMES = [
  'idf_overlap_sentence',
  'question_coverage_span',
  'log_span_len',
  'span_position',
  'bm25_rank_score',
  'type_match',
  'has_number',
  'adjacent_to_question_term',
  'negation_mismatch',
  'stopword_fraction',
  'top_sentence',
  'capitalised_entity',
  'chunk_boundary',
  'cue_before',
  'proximity',
  'span_overlaps_question',
  'after_question_cue',
  'proximity_x_type',
  'proximity_x_capital',
  'type_x_capital',
  'proximity_x_notquestion',
];

const CUE_TOKENS = new Set(['is', 'was', 'are', 'were', 'be', 'been', 'of', 'in', 'at', 'on', 'by', 'from', 'to', 'as', 'called', 'named', 'known']);

const PLACE_PREPS = new Set(['in', 'at', 'near', 'from', 'to', 'across', 'throughout', 'outside', 'inside']);

export function typeMatch(qType, sentence, span) {
  const toks = spanTokens(sentence, span);
  const cap = toks.some((t, k) => isCapitalised(t) && !(k === 0 && span.startTok === 0));
  const hasNum = toks.some(isNumberish);
  const hasMonth = toks.some(isMonth);
  switch (qType) {
    case 'person':
      return cap || isPronounSpan(sentence, span) ? 1 : 0;
    case 'place': {
      if (cap) return 1;
      // Proximity: IDF-weighted closeness of question terms to the candidate span.
  // A question word sitting just beside a chunk is the classic cue for the
  // answer chunk, and distance decays smoothly so ties are rare.
  let proxNum = 0;
  for (const term of qTerms) {
    const w = idfOf(index, term);
    let best = Infinity;
    for (let k = 0; k < sentence.tokens.length; k++) {
      if (sentence.tokens[k].norm !== term) continue;
      const d = k < span.startTok ? span.startTok - k : k > span.endTok ? k - span.endTok : 0;
      if (d < best) best = d;
      if (best === 0) break;
    }
    if (best !== Infinity) proxNum += w * Math.exp(-best / 4);
  }
  const proximity = qIdf > 0 ? proxNum / qIdf : 0;

  const prev = sentence.tokens[span.startTok - 1];
      return prev && PLACE_PREPS.has(prev.norm) ? 1 : 0;
    }
    case 'date':
      return hasNum || hasMonth ? 1 : 0;
    case 'number':
      return hasNum ? 1 : 0;
    default:
      return 1;
  }
}

export function sentenceHasNegation(sentence) {
  return sentence.tokens.some(isNegation);
}

// input: {qTerms:[str], qType, sentence, span, sentenceScore, maxScore, rank, index}
export function featurize(input) {
  const { qTerms, qType, sentence, span, sentenceScore, maxScore, rank, index } = input;
  const sentNorms = new Set(sentence.tokens.filter((t) => !isStopword(t)).map((t) => t.norm));
  const spanToks = spanTokens(sentence, span);
  const spanNorms = new Set(spanToks.filter((t) => !isStopword(t)).map((t) => t.norm));

  let qIdf = 0;
  let hitIdf = 0;
  let hits = 0;
  for (const term of qTerms) {
    const w = idfOf(index, term);
    qIdf += w;
    if (sentNorms.has(term)) {
      hitIdf += w;
      hits += 1;
    }
  }
  const overlap = qIdf > 0 ? hitIdf / qIdf : 0;
  const coverage = qTerms.length ? countSpanHits(qTerms, spanNorms) / qTerms.length : 0;

  let adjacent = 0;
  for (let k = Math.max(0, span.startTok - 3); k < span.startTok; k++) {
    if (qTerms.includes(sentence.tokens[k].norm)) { adjacent = 1; break; }
  }
  const stopFraction = spanToks.filter((t) => isStopword(t)).length / spanToks.length;
  const capEntity = isCapitalised(spanToks[0]) && span.startTok > 0 ? 1 : 0;

  // Proximity: IDF-weighted closeness of question terms to the candidate span.
  // A question word sitting just beside a chunk is the classic cue for the
  // answer chunk, and distance decays smoothly so ties are rare.
  let proxNum = 0;
  for (const term of qTerms) {
    const w = idfOf(index, term);
    let best = Infinity;
    for (let k = 0; k < sentence.tokens.length; k++) {
      if (sentence.tokens[k].norm !== term) continue;
      const d = k < span.startTok ? span.startTok - k : k > span.endTok ? k - span.endTok : 0;
      if (d < best) best = d;
      if (best === 0) break;
    }
    if (best !== Infinity) proxNum += w * Math.exp(-best / 4);
  }
  const proximity = qIdf > 0 ? proxNum / qIdf : 0;

  const prev = sentence.tokens[span.startTok - 1];
  const next = sentence.tokens[span.endTok + 1];
  const tm = typeMatch(qType, sentence, span);
  const boundary = (!prev || isStopword(prev)) && (!next || isStopword(next)) ? 1 : 0;
  const cue = prev && CUE_TOKENS.has(prev.norm) ? 1 : 0;

  return [
    overlap,
    coverage,
    Math.log(1 + span.len),
    sentence.tokens.length > 1 ? span.startTok / (sentence.tokens.length - 1) : 0,
    maxScore > 0 ? sentenceScore / maxScore : 0,
    tm,
    spanToks.some(isNumberish) ? 1 : 0,
    adjacent,
    sentenceHasNegation(sentence) ? 1 : 0,
    stopFraction,
    rank === 0 ? 1 : 0,
    capEntity,
    boundary,
    cue,
    proximity,
    spanNorms.size ? countSpanHits(qTerms, spanNorms) / spanNorms.size : 0,
    prev && qTerms.includes(prev.norm) ? 1 : 0,
    proximity * tm,
    proximity * capEntity,
    tm * capEntity,
    proximity * (spanNorms.size ? 1 - countSpanHits(qTerms, spanNorms) / spanNorms.size : 1),
  ];
}

function countSpanHits(qTerms, spanNorms) {
  let n = 0;
  for (const t of qTerms) if (spanNorms.has(t)) n += 1;
  return n;
}
