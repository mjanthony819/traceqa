// Tokenisation shared by training and the browser app.
// Everything here is deterministic and dependency-free so the same code runs
// under Node (training/evaluation) and in the browser (inference).

export const STOPWORDS = new Set(('a an the and or but if then than that this these those of in on at to for from by with without into onto over under about as is are was were be been being do does did doing have has had having it its it\'s he she they them his her their you your i we our us not no nor so such can could should would may might must will shall there here what which who whom whose when where why how many much more most other some any each few own same too very s t just also only').split(' '));

const MONTHS = new Set(('january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec').split(' '));
const NUMBER_WORDS = new Set(('one two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion half dozen').split(' '));
const PRONOUNS = new Set(('he she they it him her them his hers their its').split(' '));

export function normalise(tok) {
  return tok
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9'\-]/g, '')
    .replace(/^['\-]+|['\-]+$/g, '');
}

// Returns tokens with character offsets into `text`.
export function tokenize(text) {
  const out = [];
  const re = /[\p{L}\p{N}][\p{L}\p{N}'\-]*/gu;
  let m;
  while ((m = re.exec(text)) !== null) {
    const raw = m[0];
    const norm = normalise(raw);
    if (!norm) continue;
    out.push({ raw, norm, start: m.index, end: m.index + raw.length, i: out.length });
  }
  return out;
}

export function contentTokens(text) {
  return tokenize(text).filter((t) => !STOPWORDS.has(t.norm) && t.norm.length > 1);
}

export function isStopword(tok) {
  return STOPWORDS.has(tok.norm);
}

export function isCapitalised(tok) {
  return /^[A-Z]/.test(tok.raw);
}

export function isNumberish(tok) {
  return /[0-9]/.test(tok.raw) || NUMBER_WORDS.has(tok.norm);
}

export function isMonth(tok) {
  return MONTHS.has(tok.norm);
}

export function isPronoun(tok) {
  return PRONOUNS.has(tok.norm);
}

export function isNegation(tok) {
  return tok.norm === 'not' || tok.norm === 'no' || tok.norm === 'never' || tok.norm === 'nobody' || tok.norm === 'none';
}

// Question type from the first content word, with light patterns for
// "how many" / "in what country" style phrasings.
// The wh-words are stopwords, so they can never be "the first content token":
// look for one among the leading words instead. Reading them from the stopword
// filter made every question type come back as "other", which quietly disabled
// the verifier's answer-type check.
const WH_WORDS = new Set(['who', 'whom', 'whose', 'where', 'when', 'what', 'why', 'how', 'which']);

export function questionType(question) {
  const toks = tokenize(question);
  const low = question.toLowerCase();
  if (/^how many|^how much|^what number/.test(low)) return 'number';
  const head = toks.slice(0, 4).find((t) => WH_WORDS.has(t.norm));
  if (!head) return 'other';
  switch (head.norm) {
    case 'who': case 'whom': case 'whose': return 'person';
    case 'where': return 'place';
    case 'when': return 'date';
    case 'what': return /year|date|day|month|time/.test(low) ? 'date' : 'other';
    case 'why': return 'reason';
    case 'how': return /how many|how much/.test(low) ? 'number' : 'other';
    case 'which': return 'other';
    default: return 'other';
  }
}
