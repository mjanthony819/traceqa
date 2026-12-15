// Builds the bundled corpus the browser app searches, from the SQuAD 2.0
// development set. Only the paragraphs are exported; answers stay in the
// evaluation step and never reach the client bundle.
import fs from 'node:fs';

const dev = JSON.parse(fs.readFileSync('data/dev-v2.0.json', 'utf8'));
const docs = [];
let n = 0;
for (const art of dev.data) {
  art.paragraphs.forEach((p, i) => {
    n += 1;
    docs.push({
      id: `p${String(n).padStart(4, '0')}`,
      title: art.title,
      text: p.context.replace(/\s+/g, ' ').trim(),
    });
  });
}
fs.mkdirSync('build', { recursive: true });
fs.writeFileSync('build/corpus.json', JSON.stringify({ source: 'SQuAD 2.0 dev (CC BY-SA 4.0)', docs }));
const chars = docs.reduce((a, d) => a + d.text.length, 0);
console.log(JSON.stringify({ paragraphs: docs.length, chars, questions: dev.data.reduce((a, art) => a + art.paragraphs.reduce((b, p) => b + p.qas.length, 0), 0) }));
