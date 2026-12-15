// Candidate span generation. A candidate is a contiguous run of tokens inside
// one retrieved sentence that starts and ends on a content word.

import { isStopword, isPronoun } from './tokenize.js';

const MAX_SPAN = 5;

export function generateSpans(sentence, limit = 160) {
  const toks = sentence.tokens;
  const spans = [];
  for (let i = 0; i < toks.length; i++) {
    for (let len = 1; len <= MAX_SPAN && i + len <= toks.length; len++) {
      const last = toks[i + len - 1];
      // A span must end on a content word and contain at least one, but it may
      // start on a function word ("in the late 1990s" is a real SQuAD answer).
      if (isStopword(last)) continue;
      let hasContent = false;
      for (let k = i; k <= i + len - 1; k++) {
        if (!isStopword(toks[k])) { hasContent = true; break; }
      }
      if (!hasContent) continue;
      const text = sentence.text.slice(toks[i].start, last.end);
      spans.push({
        sentenceId: sentence.id,
        startTok: i,
        endTok: i + len - 1,
        len,
        text,
        startChar: toks[i].start,
        endChar: last.end,
      });
      if (spans.length >= limit) return spans;
    }
  }
  return spans;
}

export function spanTokens(sentence, span) {
  return sentence.tokens.slice(span.startTok, span.endTok + 1);
}

export function isPronounSpan(sentence, span) {
  return span.len === 1 && isPronoun(sentence.tokens[span.startTok]);
}
