// Phase 2 of evaluation. Two splits of the SQuAD 2.0 dev rows:
//   calibration half - used only to pick the abstention threshold
//   report half      - untouched, and the only numbers we publish
// The model weights are fitted on the train split; the dev split never touches
// training in any form.
import fs from 'node:fs';

const rows = ['build/rows-0.json', 'build/rows-4000.json', 'build/rows-8000.json']
  .flatMap((f) => JSON.parse(fs.readFileSync(f, 'utf8')))
  .sort((a, b) => (a.id < b.id ? -1 : 1));
const model = JSON.parse(fs.readFileSync('build/model.json', 'utf8'));

const calib = rows.filter((_, i) => i % 2 === 0);
const report = rows.filter((_, i) => i % 2 === 1);

const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
const answered = (rs, t) => rs.filter((r) => r.z !== null && r.z >= t);

function metricsAt(rs, t) {
  const ans = rs.filter((r) => !r.impossible);
  const imp = rs.filter((r) => r.impossible);
  const aA = answered(ans, t);
  const aI = imp.filter((r) => r.z === null || r.z < t);
  const correct = aA.filter((r) => r.em === 1).length + aI.length;
  return {
    threshold: Number(t.toFixed(2)),
    answerable_answered: Number((aA.length / ans.length).toFixed(3)),
    em_on_answered: Number(mean(aA.map((r) => r.em)).toFixed(3)),
    f1_on_answered: Number(mean(aA.map((r) => r.f1)).toFixed(3)),
    unanswerable_abstained: Number((aI.length / imp.length).toFixed(3)),
    decision_accuracy: Number((correct / rs.length).toFixed(3)),
  };
}

// Operating point: best decision accuracy on the calibration half, subject to a
// coverage floor so the published point is a usable system rather than one that
// abstains on everything. The full curve is published alongside it.
function decide(rs, pa, t) {
  return rs.filter((r) => r.pa !== null && r.pa >= pa && r.z !== null && r.z >= t);
}
function jointMetrics(rs, pa, t) {
  const ans = rs.filter((r) => !r.impossible);
  const imp = rs.filter((r) => r.impossible);
  const aA = decide(ans, pa, t);
  const aI = imp.filter((r) => !(r.pa !== null && r.pa >= pa && r.z !== null && r.z >= t));
  const correct = aA.filter((r) => r.em === 1).length + aI.length;
  return {
    answerability_threshold: Number(pa.toFixed(2)),
    margin_threshold: Number(t.toFixed(2)),
    answerable_answered: Number((aA.length / ans.length).toFixed(3)),
    em_on_answered: Number(mean(aA.map((r) => r.em)).toFixed(3)),
    f1_on_answered: Number(mean(aA.map((r) => r.f1)).toFixed(3)),
    unanswerable_abstained: Number((aI.length / imp.length).toFixed(3)),
    decision_accuracy: Number((correct / rs.length).toFixed(3)),
  };
}

function decide3(rs, pa, t, g) {
  return rs.filter((r) => r.pa !== null && r.pa >= pa && r.z !== null && r.z >= t && r.gap !== null && r.gap >= g);
}
function metrics3(rs, pa, t, g) {
  const ans = rs.filter((r) => !r.impossible);
  const imp = rs.filter((r) => r.impossible);
  const aA = decide3(ans, pa, t, g);
  const aI = imp.filter((r) => !(r.pa !== null && r.pa >= pa && r.z !== null && r.z >= t && r.gap !== null && r.gap >= g));
  const correct = aA.filter((r) => r.em === 1).length + aI.length;
  return {
    answerability_threshold: Number(pa.toFixed(2)),
    margin_threshold: Number(t.toFixed(2)),
    gap_threshold: Number(g.toFixed(2)),
    answerable_answered: Number((aA.length / ans.length).toFixed(3)),
    em_on_answered: Number(mean(aA.map((r) => r.em)).toFixed(3)),
    f1_on_answered: Number(mean(aA.map((r) => r.f1)).toFixed(3)),
    unanswerable_abstained: Number((aI.length / imp.length).toFixed(3)),
    decision_accuracy: Number((correct / rs.length).toFixed(3)),
  };
}

const COVERAGE_FLOOR = 0.1;
let argmax = { pa: 0.5, t: 0, g: 0, acc: -1 };
let best = { pa: 0.5, t: 0, g: 0, acc: -1 };
for (let pa = 0.3; pa <= 0.951; pa += 0.05) {
  for (let t = -4; t <= 16.001; t += 1) {
    for (let g = 0; g <= 8.001; g += 0.5) {
      const m = metrics3(calib, pa, t, g);
      if (m.decision_accuracy > argmax.acc) argmax = { pa: Number(pa.toFixed(2)), t: Number(t.toFixed(2)), g: Number(g.toFixed(2)), acc: m.decision_accuracy };
      if (m.answerable_answered >= COVERAGE_FLOOR && m.decision_accuracy > best.acc) {
        best = { pa: Number(pa.toFixed(2)), t: Number(t.toFixed(2)), g: Number(g.toFixed(2)), acc: m.decision_accuracy };
      }
    }
  }
}
const argmaxPoint = metrics3(report, argmax.pa, argmax.t, argmax.g);

const curve = [];
for (let g = 0; g <= 8.001; g += 0.5) curve.push(metrics3(report, best.pa, best.t, g));
const paCurve = [];
for (let pa = 0.3; pa <= 0.96; pa += 0.05) paCurve.push(jointMetrics(report, pa, best.t));

const ans = report.filter((r) => !r.impossible);
const imp = report.filter((r) => r.impossible);
const aA = decide3(ans, best.pa, best.t, best.g);
const aI = imp.filter((r) => !(r.pa !== null && r.pa >= best.pa && r.z !== null && r.z >= best.t && r.gap !== null && r.gap >= best.g));

const byType = {};
const isAnswered = (r) => r.pa !== null && r.pa >= best.pa && r.z !== null && r.z >= best.t && r.gap !== null && r.gap >= best.g;
for (const r of report) {
  const t = (byType[r.qType] = byType[r.qType] || { n: 0, answered: 0, em: 0, f1: 0, impossible: 0, abstained: 0, ev: 0 });
  t.n += 1;
  if (r.impossible) { t.impossible += 1; if (!isAnswered(r)) t.abstained += 1; }
  else {
    if (r.ev === 1) t.ev += 1;
    if (isAnswered(r)) { t.answered += 1; t.em += r.em; t.f1 += r.f1; }
  }
}
const typeTable = Object.fromEntries(Object.entries(byType).map(([k, v]) => [k, {
  n: v.n,
  answered: v.answered,
  em_on_answered: v.answered ? Number((v.em / v.answered).toFixed(3)) : 0,
  f1_on_answered: v.answered ? Number((v.f1 / v.answered).toFixed(3)) : 0,
  unanswerable: v.impossible,
  abstained_unanswerable: v.abstained,
}]));

const reasons = {};
for (const r of report) {
  if (isAnswered(r)) continue;
  const k = r.reason.split(':')[0];
  reasons[k] = (reasons[k] || 0) + 1;
}

const result = {
  dataset: 'SQuAD 2.0 development split (CC BY-SA 4.0)',
  protocol: {
    weights_fitted_on: 'SQuAD 2.0 train split only',
    threshold_calibration: `chosen on ${calib.length} dev questions (even index)`,
    reported_on: `${report.length} dev questions (odd index), untouched by training and by threshold selection`,
    candidate_set: 'top 5 BM25 sentences, spans up to 5 tokens, 200 per sentence',
  },
  operating_rule: 'calibration-half maximum of decision accuracy subject to answering at least 10% of answerable questions; the unconstrained optimum is also published',
  argmax_point: argmaxPoint,
  answerability_threshold: best.pa,
  margin_threshold: best.t,
  gap_threshold: best.g,
  questions: report.length,
  answerable: ans.length,
  unanswerable: imp.length,
  answered: aA.length,
  answer_rate: Number((aA.length / report.length).toFixed(3)),
  em_on_answered: Number(mean(aA.map((r) => r.em)).toFixed(4)),
  f1_on_answered: Number(mean(aA.map((r) => r.f1)).toFixed(4)),
  em_overall_answerable: Number((ans.filter((r) => r.pa >= best.pa && r.z >= best.t && r.gap >= best.g && r.em === 1).length / ans.length).toFixed(4)),
  unanswerable_abstention_rate: Number((aI.length / imp.length).toFixed(4)),
  false_abstention_on_answerable: Number((ans.filter((r) => !(r.pa >= best.pa && r.z >= best.t && r.gap >= best.g)).length / ans.length).toFixed(4)),
  decision_accuracy: Number(((aA.filter((r) => r.em === 1).length + aI.length) / report.length).toFixed(4)),
  evidence_accuracy_answerable: Number((ans.filter((r) => r.ev === 1).length / ans.length).toFixed(4)),
  evidence_accuracy_when_answered: Number((aA.filter((r) => r.ev === 1).length / Math.max(1, aA.length)).toFixed(4)),
  always_abstain_baseline: Number((imp.length / report.length).toFixed(4)),
  abstain_reasons: Object.entries(reasons),
  curve,
  answerability_curve: paCurve,
  by_type: typeTable,
  sample_errors: aA.filter((r) => r.em === 0).slice(0, 15).map((r) => ({ q: r.q, answer: r.answer, gold: r.gold, margin: r.z })),
  sample_abstentions: ans.filter((r) => !(r.pa >= best.pa && r.z >= best.t && r.gap >= best.g)).slice(0, 8).map((r) => ({ q: r.q, gold: r.gold, margin: r.z, reason: r.reason })),
  model_validation: model.validation,
  model: { kind: model.kind, features: model.feature_names.length, trained_on: model.trained_on },
};
fs.writeFileSync('build/eval.json', JSON.stringify(result, null, 1));
console.log(JSON.stringify({ ...result, curve: curve, sample_errors: result.sample_errors.slice(0, 5) }, null, 1));
