// The agent loop. It plans, calls tools, scores candidates, verifies the winner,
// and abstains when the evidence does not hold up. Every step is appended to a
// trace that the UI renders, so a decision can be audited rather than trusted.

import { search, idfOf } from './bm25.js';
import { generateSpans } from './candidates.js';
import { contentTokens, questionType } from './tokenize.js';
import { scoreCandidate } from './scorer.js';
import { verify } from './verifier.js';
import { createMemory, resolveFollowUp, record } from './memory.js';
import { answerabilityFeatures, scoreAnswerability } from './answerability.js';
import { TOP_SENTENCES, SPANS_PER_SENTENCE, MAX_STEPS } from './config.js';

export function createAgent({ index, model, answerModel = null, gapThreshold = 0, memory = createMemory(), clock = () => Date.now() }) {
  function ask(question) {
    const started = clock();
    const trace = [];
    let n = 0;
    const step = (name, tool, input, output, t0) => {
      n += 1;
      trace.push({ n, step: name, tool, input, output, ms: Math.round(clock() - t0) });
    };

    let t = clock();
    const terms = [...new Set(contentTokens(question).map((x) => x.norm))];
    const qType = questionType(question);
    const resolved = resolveFollowUp(question, terms, memory);
    const plan = ['search_corpus', 'extract_candidates', 'score_candidates', 'verify_evidence', 'decide'];
    if (resolved.inherited) plan.unshift('resolve_followup');
    step('plan', 'planner', { question }, { questionType: qType, terms: resolved.terms, plan }, t);

    if (resolved.inherited) {
      t = clock();
      step('resolve_followup', 'memory', { question, inheritedFrom: resolved.from }, { terms: resolved.terms }, t);
    }

    const qTerms = resolved.terms;
    let t0 = clock();
    let results = search(index, qTerms, TOP_SENTENCES);
    step('search_corpus', 'bm25_search', { terms: qTerms, k: TOP_SENTENCES },
      { hits: results.length, top: results.slice(0, 3).map((r) => ({ id: r.sentence.id, score: Number(r.score.toFixed(3)), text: r.sentence.text.slice(0, 160) })) }, t0);

    if (!results.length && qTerms.length > 1) {
      t0 = clock();
      const rarest = qTerms.slice().sort((a, b) => idfOf(index, b) - idfOf(index, a))[0];
      const broadened = qTerms.filter((x) => x !== rarest);
      results = search(index, broadened, TOP_SENTENCES);
      step('retry_search', 'bm25_search', { dropped: rarest, terms: broadened }, { hits: results.length }, t0);
      qTerms.splice(0, qTerms.length, ...broadened);
    }

    if (!results.length) {
      const out = finish(question, terms, qTerms, qType, null, 0, 'abstain', 'no_evidence', trace, started);
      return out;
    }

    // Gate on answerability before spending anything on span scoring: the span
    // ranker always returns its least bad span, so "is there an answer here at
    // all?" has to be answered by a separate model.
    let pAnswer = null;
    if (answerModel) {
      const tA = clock();
      const feats = answerabilityFeatures({ index, qTerms, qType, results });
      if (feats) {
        const a = scoreAnswerability(answerModel, feats);
        pAnswer = Number(a.p.toFixed(4));
        step('check_answerable', 'answerability_model', { terms: qTerms }, {
          pAnswer, threshold: answerModel.threshold,
          features: Object.fromEntries(answerModel.feature_names.map((n, i) => [n, Number(feats[i].toFixed(3))])),
        }, tA);
        if (a.p < answerModel.threshold) {
          return finish(question, terms, qTerms, qType, null, null, 'abstain', 'no_answer_in_corpus', trace, started, null, [], pAnswer);
        }
      }
    }

    const maxScore = results[0].score;
    t0 = clock();
    const candidates = [];
    results.forEach(({ sentence, score }, rank) => {
      for (const span of generateSpans(sentence, SPANS_PER_SENTENCE)) {
        candidates.push({ sentence, span, score, rank });
      }
    });
    step('extract_candidates', 'span_extractor', { sentences: results.length, perSentence: SPANS_PER_SENTENCE }, { candidates: candidates.length }, t0);

    t0 = clock();
    const scored = candidates.map((c) => {
      const { z, p, raw } = scoreCandidate(model, {
        qTerms, qType, sentence: c.sentence, span: c.span, sentenceScore: c.score, maxScore, rank: c.rank, index,
      });
      return { ...c, z, p, raw };
    }).sort((a, b) => b.z - a.z).slice(0, 5);
    step('score_candidates', 'verifier_model', { candidates: candidates.length }, {
      top: scored.slice(0, 3).map((c) => ({ span: c.span.text, margin: Number(c.z.toFixed(2)), sentenceId: c.sentence.id })),
    }, t0);

    const best = scored[0];
    const medianZ = scored.length > 1 ? scored[Math.floor(scored.length / 2)].z : best.z;
    const marginGap = Number((best.z - medianZ).toFixed(3));
    t0 = clock();
    const verdict = verify({
      question, qType, qTerms, sentence: best.sentence, span: best.span, z: best.z, threshold: model.threshold,
    });
    step('verify_evidence', 'verifier', { span: best.span.text, sentenceId: best.sentence.id }, verdict, t0);

    t0 = clock();
    let decision = 'answer';
    let reason = 'evidence passed every check';
    if (best.z < model.threshold) { decision = 'abstain'; reason = 'margin_below_threshold'; }
    else if (marginGap < gapThreshold) { decision = 'abstain'; reason = 'low_margin_gap'; }
    else if (!verdict.pass) { decision = 'abstain'; reason = `verifier_failed: ${verdict.failed.join(', ')}`; }
    step('decide', 'policy', { margin: Number(best.z.toFixed(2)), threshold: model.threshold, verifierPass: verdict.pass }, { decision, reason }, t0);

    const turn = finish(question, terms, qTerms, qType, best, best.z, decision, reason, trace, started, verdict, scored, pAnswer);
    turn.marginGap = marginGap;
    return turn;
  }

  function finish(question, terms, qTerms, qType, best, z, decision, reason, trace, started, verdict = null, scored = [], pAnswer = null) {
    const turn = {
      question,
      terms,
      qType,
      decision,
      reason,
      answer: decision === 'answer' ? best.span.text : null,
      margin: z === null ? null : Number(z.toFixed(3)),
      confidence: z === null ? null : Number((1 / (1 + Math.exp(-z))).toFixed(4)),
      pAnswer,
      evidence: best ? { sentenceId: best.sentence.id, sentence: best.sentence.text, startChar: best.span.startChar, endChar: best.span.endChar, docId: best.sentence.docId } : null,
      alternatives: scored.slice(1, 4).map((c) => ({ span: c.span.text, margin: Number(c.z.toFixed(2)) })),
      verifier: verdict,
      trace,
      steps: trace.length,
      capped: trace.length >= MAX_STEPS,
      ms: Math.round(clock() - started),
    };
    record(memory, turn);
    return turn;
  }

  return { ask, memory, model, answerModel, index };
}
