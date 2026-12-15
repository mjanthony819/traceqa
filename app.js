// TraceQA - the whole agent runs in this page. No server, no API keys.
import { buildIndex } from './src/bm25.js';
import { loadModel } from './src/scorer.js';
import { createAgent } from './src/agent.js';
import { createMemory } from './src/memory.js';

const $ = (id) => document.getElementById(id);
const state = { agent: null, eval: null, memory: createMemory(), turns: [] };

const SAMPLES = [
  'In what country is Normandy located?',
  'Who was the duke in the battle of Hastings?',
  'When did Beyonce start becoming popular?',
  'What is the capital of Australia?',
];

function setStatus(text) { $('status').textContent = text; }

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

// The corpus ships as six part files (the upload route we use has a per-file
// limit). A single corpus.json is used instead when it is present, which is what
// you get if you rebuild it locally.
const CORPUS_PARTS = [1, 2, 3, 4, 5, 6].map((i) => `corpus-part-${i}.json`);

async function loadCorpus() {
  const single = await fetch('corpus.json').catch(() => null);
  if (single && single.ok) return single.json();
  const parts = await Promise.all(CORPUS_PARTS.map((p) => fetch(p).then((r) => r.json())));
  return { source: parts[0].source, docs: parts.flatMap((p) => p.docs) };
}

async function load() {
  const [corpus, modelJson, answerJson, evalJson] = await Promise.all([
    loadCorpus(),
    fetch('model.json').then((r) => r.json()),
    fetch('answerability.json').then((r) => r.json()),
    fetch('eval.json').then((r) => r.json()).catch(() => null),
  ]);
  state.eval = evalJson;
  const t0 = performance.now();
  const index = buildIndex(corpus.docs);
  const buildMs = Math.round(performance.now() - t0);

  const model = loadModel(modelJson);
  if (evalJson) {
    model.threshold = evalJson.margin_threshold;
    answerJson.threshold = evalJson.answerability_threshold;
  }
  state.agent = createAgent({
    index, model, answerModel: answerJson,
    gapThreshold: evalJson ? evalJson.gap_threshold : 0,
    memory: state.memory,
  });
  setStatus(`Ready. ${corpus.docs.length} paragraphs indexed (${index.sentences.length} sentences, ${buildMs} ms).`);
  renderEval();
}

function renderTrace(trace) {
  const ol = $('trace');
  ol.innerHTML = '';
  for (const s of trace) {
    const li = document.createElement('li');
    li.innerHTML = `
      <div><span class="stepname">${s.n}. ${escapeHtml(s.step)}</span><span class="tool">${escapeHtml(s.tool)}</span><span class="ms">${s.ms} ms</span></div>
      <details><summary>input and output</summary><pre>${escapeHtml(JSON.stringify({ input: s.input, output: s.output }, null, 1))}</pre></details>`;
    ol.appendChild(li);
  }
}

function renderResult(turn) {
  const el = $('result');
  el.classList.remove('empty');
  const badge = turn.decision === 'answer'
    ? '<span class="badge answer">ANSWER</span>'
    : '<span class="badge abstain">ABSTAIN</span>';
  const answer = turn.answer
    ? `<div class="answer">${escapeHtml(turn.answer)}</div>`
    : '<div class="answer"><span class="none">No answer given.</span></div>';
  let evidence = '';
  if (turn.evidence) {
    const s = turn.evidence.sentence;
    const a = turn.evidence.startChar;
    const b = turn.evidence.endChar;
    const marked = a >= 0 && b > a && b <= s.length
      ? `${escapeHtml(s.slice(0, a))}<mark>${escapeHtml(s.slice(a, b))}</mark>${escapeHtml(s.slice(b))}`
      : escapeHtml(s);
    evidence = `<div class="evidence">${marked}</div>`;
  }
  const meta = [];
  if (turn.pAnswer !== null && turn.pAnswer !== undefined) meta.push(`answerability ${turn.pAnswer.toFixed(3)}`);
  if (turn.margin !== null && turn.margin !== undefined) meta.push(`span margin ${turn.margin.toFixed(2)}`);
  if (turn.marginGap !== undefined) meta.push(`margin gap ${turn.marginGap.toFixed(2)}`);
  meta.push(`${turn.steps} steps, ${turn.ms} ms`);
  el.innerHTML = `${badge}${answer}${evidence}
    <div class="reason">Reason: <code>${escapeHtml(turn.reason)}</code></div>
    <div class="meta">${escapeHtml(meta.join(' . '))}</div>`;
}

function renderSession() {
  const ol = $('turns');
  ol.innerHTML = '';
  for (const t of state.turns.slice(-8)) {
    const li = document.createElement('li');
    li.innerHTML = `<span class="muted">${escapeHtml(t.question)}</span> &rarr; ${t.decision === 'answer' ? `<strong>${escapeHtml(t.answer)}</strong>` : '<span class="muted">refused</span>'}`;
    ol.appendChild(li);
  }
}

function ask() {
  const q = $('q').value.trim();
  if (!q || !state.agent) return;
  $('go').disabled = true;
  const t0 = performance.now();
  try {
    const turn = state.agent.ask(q);
    state.turns.push(turn);
    renderResult(turn);
    renderTrace(turn.trace);
    renderSession();
    setStatus(`Answered in ${Math.round(performance.now() - t0)} ms.`);
  } catch (err) {
    setStatus(`Error: ${err.message}`);
  } finally {
    $('go').disabled = false;
  }
}

const pct = (x) => `${(x * 100).toFixed(1)}%`;

function renderEval() {
  const e = state.eval;
  if (!e) {
    $('evalbody').innerHTML = '<p class="muted">eval.json was not found next to the app.</p>';
    return;
  }
  $('evalnote').textContent = `${e.dataset}. ${e.protocol.weights_fitted_on}; the threshold was calibrated on ${e.protocol.threshold_calibration}; these numbers are from ${e.protocol.reported_on}.`;
  const rows = [
    ['Questions reported', e.questions, ''],
    ['Answerable / unanswerable', `${e.answerable} / ${e.unanswerable}`, ''],
    ['Questions answered', e.answered, `${pct(e.answer_rate)} of all questions`],
    ['Evidence sentence contains the gold answer', pct(e.evidence_accuracy_answerable), 'all answerable questions'],
    ['Evidence accuracy when it answers', pct(e.evidence_accuracy_when_answered), 'answered questions only'],
    ['Exact match on answered', pct(e.em_on_answered), 'strict'],
    ['Token F1 on answered', pct(e.f1_on_answered), ''],
    ['Unanswerable questions refused', pct(e.unanswerable_abstention_rate), ''],
    ['Answerable questions refused', pct(e.false_abstention_on_answerable), 'false refusals'],
    ['Decision accuracy', pct(e.decision_accuracy), 'answered-and-right, or refused-and-unanswerable'],
    ['Always-refuse baseline', pct(e.always_abstain_baseline), 'refuse every question'],
  ];
  const table = `<table><thead><tr><th>Metric</th><th class="num">Value</th><th>Note</th></tr></thead><tbody>
    ${rows.map(([k, v, n]) => `<tr><td>${escapeHtml(k)}</td><td class="num">${escapeHtml(v)}</td><td class="muted">${escapeHtml(n)}</td></tr>`).join('')}
  </tbody></table>`;

  const verdict = e.decision_accuracy >= e.always_abstain_baseline
    ? `Decision accuracy ${pct(e.decision_accuracy)} beats the always-refuse baseline ${pct(e.always_abstain_baseline)}.`
    : `Decision accuracy ${pct(e.decision_accuracy)} does NOT beat the always-refuse baseline ${pct(e.always_abstain_baseline)}. The refusal gate is not yet worth more than refusing everything, and we publish that rather than hide it.`;

  const curve = `<h3>Margin-gap sweep</h3>
    <table><thead><tr><th class="num">Gap</th><th class="num">Answerable answered</th><th class="num">EM</th><th class="num">F1</th><th class="num">Unanswerable refused</th><th class="num">Decision acc.</th></tr></thead><tbody>
    ${e.curve.filter((_, i) => i % 2 === 0).map((c) => `<tr><td class="num">${c.gap_threshold}</td><td class="num">${pct(c.answerable_answered)}</td><td class="num">${pct(c.em_on_answered)}</td><td class="num">${pct(c.f1_on_answered)}</td><td class="num">${pct(c.unanswerable_abstained)}</td><td class="num">${pct(c.decision_accuracy)}</td></tr>`).join('')}
    </tbody></table>`;

  const types = `<h3>By question type</h3>
    <table><thead><tr><th>Type</th><th class="num">Questions</th><th class="num">Answered</th><th class="num">EM on answered</th><th class="num">Evidence acc.</th></tr></thead><tbody>
    ${Object.entries(e.by_type).map(([k, v]) => `<tr><td>${escapeHtml(k)}</td><td class="num">${v.n}</td><td class="num">${v.answered}</td><td class="num">${pct(v.em_on_answered)}</td><td class="num">${pct(v.evidence_accuracy)}</td></tr>`).join('')}
    </tbody></table>`;

  const errors = `<h3>Where it goes wrong</h3>
    <table><thead><tr><th>Question</th><th>Answered</th><th>Gold</th></tr></thead><tbody>
    ${e.sample_errors.slice(0, 8).map((x) => `<tr><td>${escapeHtml(x.q)}</td><td>${escapeHtml(x.answer)}</td><td class="muted">${escapeHtml(x.gold)}</td></tr>`).join('')}
    </tbody></table>`;

  $('evalbody').innerHTML = `<div class="callout">${escapeHtml(verdict)}</div>${table}${curve}${types}${errors}`;
}

function wire() {
  $('go').addEventListener('click', ask);
  $('q').addEventListener('keydown', (ev) => { if (ev.key === 'Enter') ask(); });
  for (const s of SAMPLES) {
    const b = document.createElement('button');
    b.className = 'chip';
    b.textContent = s;
    b.addEventListener('click', () => { $('q').value = s; ask(); });
    $('samples').appendChild(b);
  }
  for (const tab of document.querySelectorAll('.tab')) {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t === tab));
      document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${tab.dataset.view}`));
    });
  }
}

wire();
load().catch((err) => setStatus(`Failed to load: ${err.message}`));
