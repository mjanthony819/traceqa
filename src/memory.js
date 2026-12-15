// Session memory. Holds the turns of one conversation and lets a follow-up
// question inherit the subject of the previous one. Nothing leaves the browser:
// the store is a plain object, and the app persists it to localStorage.

export function createMemory() {
  return { turns: [], lastQuestion: null, lastAnswer: null, lastTerms: [] };
}

const FOLLOWUP_RE = /^(and|what about|how about|why|when|where|who|which|how|did|was|is|are)\b/i;
const REFERENTIAL_RE = /\b(it|its|they|their|them|he|his|him|she|her|this|that|these|those|there)\b/i;

export function isFollowUp(question, memory) {
  if (!memory.lastQuestion) return false;
  const words = question.trim().split(/\s+/);
  return (words.length <= 6 && FOLLOWUP_RE.test(question)) || REFERENTIAL_RE.test(question);
}

export function resolveFollowUp(question, terms, memory) {
  if (!isFollowUp(question, memory)) return { terms, inherited: false, from: null };
  const merged = [...new Set([...terms, ...memory.lastTerms])];
  return { terms: merged, inherited: true, from: memory.lastQuestion };
}

export function record(memory, turn) {
  memory.turns.push(turn);
  if (memory.turns.length > 20) memory.turns.shift();
  memory.lastQuestion = turn.question;
  memory.lastTerms = turn.terms;
  if (turn.answer) memory.lastAnswer = turn.answer;
  return memory;
}
