// The verifier is deliberately separate from the learned scorer: the scorer says
// "this span looks like an answer", the verifier says "and the evidence actually
// supports it". Every check is reported, passing or failing, so the trace shows
// why a decision was made.

import { typeMatch, sentenceHasNegation } from './features.js';
import { isStopword } from './tokenize.js';

export function verify({ question, qType, qTerms, sentence, span, z, threshold }) {
  const checks = [];
  const spanNorm = span.text.toLowerCase().replace(/\s+/g, ' ').trim();
  const qNorm = question.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').replace(/\s+/g, ' ').trim();

  checks.push({
    name: 'not_a_question_echo',
    ok: spanNorm !== qNorm,
    detail: 'the answer is not just a copy of the question',
  });

  checks.push({
    name: 'type_matches_question',
    ok: typeMatch(qType, sentence, span) === 1,
    detail: `question type "${qType}" vs span "${span.text}"`,
  });

  const sentNorms = new Set(sentence.tokens.filter((t) => !isStopword(t)).map((t) => t.norm));
  const covered = qTerms.filter((t) => sentNorms.has(t)).length;
  checks.push({
    name: 'evidence_sentence_mentions_question',
    ok: qTerms.length === 0 ? false : covered >= 1 && covered / qTerms.length >= 0.34,
    detail: `${covered}/${qTerms.length} question terms appear in the evidence sentence`,
  });

  checks.push({
    name: 'no_unmatched_negation',
    ok: !(sentenceHasNegation(sentence) && !/\bnot\b|\bno\b|\bnever\b/.test(qNorm)),
    detail: 'the evidence is not negated while the question is not',
  });

  checks.push({
    name: 'margin_above_threshold',
    ok: z >= threshold,
    detail: `scorer margin ${z.toFixed(2)} vs threshold ${threshold.toFixed(2)}`,
  });

  const failed = checks.filter((c) => !c.ok);
  return { pass: failed.length === 0, checks, failed: failed.map((c) => c.name) };
}
