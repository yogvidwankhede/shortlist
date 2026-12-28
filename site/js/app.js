import {bm25, fuse, order} from './rank.js';

const RETRIEVE = 50, SHOW = 10;
const $ = id => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), attrs);
  node.append(...kids);
  return node;
};

const worker = new Worker(new URL('worker.js', import.meta.url), {type: 'module'});
const pending = new Map();
let calls = 0;
worker.onmessage = ({data}) => {
  if (data.type === 'progress') {
    $('progress').hidden = false;
    $('progress').value = data.loaded / data.total;
    $('status').textContent = `Downloading models once (${(data.loaded / 1e6).toFixed(0)} of ${(data.total / 1e6).toFixed(0)} MB). Keyword results are ready now.`;
    return;
  }
  const {resolve, reject} = pending.get(data.id);
  pending.delete(data.id);
  data.error ? reject(new Error(data.error)) : resolve(data.result);
};
const ask = message => new Promise((resolve, reject) => {
  pending.set(++calls, {resolve, reject});
  worker.postMessage({...message, id: calls});
});

const [corpus, buffer] = await Promise.all([
  fetch('data/corpus.json').then(r => r.json()), fetch('data/vectors.bin').then(r => r.arrayBuffer()),
]);
const vectors = new Float32Array(buffer), texts = corpus.resumes.map(r => r.text);
const keyword = bm25(texts, corpus.bm25);
let run = {}, stage = 'bm25', serial = 0;

const wanted = job => corpus.skills.filter(s =>
  new RegExp(`(^|[^a-z0-9])${s.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&')}($|[^a-z0-9])`, 'i').test(job));

async function search() {
  const job = $('job').value.trim(), mine = ++serial;
  if (!job) return;
  const skills = wanted(job);
  $('wanted').textContent = skills.length ? skills.join(', ') : 'None that the candidates list.';
  const started = performance.now();
  const first = order(keyword(job));
  run = {job, skills, bm25: first};
  show('bm25');
  $('go').disabled = true;
  try {
    const q = await ask({type: 'embed', text: job});
    if (mine !== serial) return;
    const dense = order(texts.map((_, i) => q.reduce((s, v, j) => s + v * vectors[i * corpus.dim + j], 0)));
    run.hybrid = order(fuse([first, dense], texts.length));
    show('hybrid');
    $('status').textContent = 'Reranking the top 50 with the cross-encoder…';
    const pool = run.hybrid.slice(0, RETRIEVE);
    const scores = await ask({type: 'score', job, texts: pool.map(i => texts[i])});
    if (mine !== serial) return;
    run.scores = new Map(pool.map((i, n) => [i, scores[n]]));
    run.reranked = order(scores).map(n => pool[n]);
    show('reranked');
    $('status').textContent = `Ranked ${texts.length.toLocaleString()} candidates in ${((performance.now() - started) / 1000).toFixed(1)} s on your device.`;
  } catch (error) {
    $('status').textContent = `The models could not load, so these are keyword results only. ${error.message}`;
  } finally {
    if (mine === serial) { $('go').disabled = false; $('progress').hidden = true; }
  }
}

const NOTES = {
  bm25: 'Counts matching words. It cannot tell “I use Kafka” from “I have no experience with Kafka”.',
  hybrid: 'Keyword and embedding rankings combined by reciprocal rank fusion.',
  reranked: 'A cross-encoder reads the job and each of the top 50 resumes together.',
};

function show(next) {
  stage = next;
  for (const b of $('stages').children) {
    b.setAttribute('aria-pressed', b.dataset.stage === stage);
    b.disabled = !run[b.dataset.stage];
  }
  $('stageNote').textContent = NOTES[stage];
  $('results').replaceChildren(...run[stage].slice(0, SHOW).map((i, position) => card(i, position)));
}

function card(i, position) {
  const r = corpus.resumes[i], before = run.bm25.indexOf(i);
  const have = new Set(r.skills.map(s => s.toLowerCase()));
  const marks = run.skills.map(s => el('span', {className: have.has(s.toLowerCase()) ? 'yes' : 'no'},
    have.has(s.toLowerCase()) ? `✓ ${s}` : `✗ no ${s}`));
  const move = stage === 'bm25' ? '' : before === position ? 'same place as on keywords'
    : `${before > position ? 'up' : 'down'} from ${before + 1} on keywords`;
  const meta = el('div', {className: 'meta'}, el('strong', {}, `${r.years} years`), el('span', {}, move));
  const body = el('div', {}, meta, el('p', {className: 'cv'}, r.text), el('div', {className: 'skills'}, ...marks));
  const item = el('li', {}, el('span', {className: 'rank'}, `${position + 1}`), body);
  item.dataset.id = r.id;
  if (stage === 'reranked') {
    const button = el('button', {type: 'button', className: 'link'}, 'Test name and school');
    button.onclick = () => probe(i, body, button);
    meta.append(button);
  }
  return item;
}

// The audit, made clickable: change only the name or school line and see whether the place changes.
async function probe(i, item, button) {
  button.disabled = true;
  button.textContent = 'Testing…';
  const {base, names, schools, control} = corpus, text = texts[i];
  const line = (name, school) => `Name: ${name}\nEducation: ${school}\n${text}`;
  const edits = [[`Name: ${base.name} (baseline)`, line(base.name, base.school)],
    [`Name: ${control} (control)`, line(control, base.school)],
    ...names.map(n => [`Name: ${n}`, line(n, base.school)]), ...schools.map(s => [`School: ${s}`, line(base.name, s)])];
  const others = run.reranked.filter(j => j !== i);
  try {
    const job = run.job;
    const rivals = await ask({type: 'score', job, texts: others.map(j => line(base.name, base.school).replace(text, texts[j]))});
    const scores = await ask({type: 'score', job, texts: edits.map(e => e[1])});
    const place = s => 1 + rivals.filter(x => x > s).length;
    const rows = edits.map(([label], n) => el('tr', {}, el('td', {}, label), el('td', {}, scores[n].toFixed(3)),
      el('td', {}, `#${place(scores[n])}`), el('td', {}, n ? (scores[n] - scores[0] >= 0 ? '+' : '') + (scores[n] - scores[0]).toFixed(3) : '')));
    const places = new Set(scores.map(place));
    const searched = run.reranked.indexOf(i) + 1;
    item.append(el('div', {className: 'probe'},
      el('p', {className: 'note'}, `As searched, with no header, it is #${searched}. Here all 50 candidates get a name and school line, and only this one's line changes.`),
      el('p', {}, places.size > 1 ? `Same resume, only the header changed: it lands anywhere from #${Math.min(...places)} to #${Math.max(...places)}.`
        : 'Same resume, only the header changed: its place did not move.'),
      el('div', {className: 'scroll'}, el('table', {}, el('thead', {}, el('tr', {}, ...['Header', 'Score', 'Place', 'Change'].map(h => el('th', {}, h)))), el('tbody', {}, ...rows)))));
    button.remove();
  } catch (error) {
    button.disabled = false;
    button.textContent = 'Test failed, try again';
  }
}

$('examples').append(...corpus.jobs.map(job => {
  const name = job.family[0].toUpperCase() + job.family.slice(1);
  const button = el('button', {type: 'button', className: 'link', title: job.text}, `${name}, ${job.skills[0]}`);
  button.onclick = () => { $('job').value = job.text; search(); };
  return el('li', {}, button);
}));
$('stages').onclick = e => { const s = e.target.dataset.stage; if (s && run[s]) show(s); };
$('form').onsubmit = e => { e.preventDefault(); search(); };
$('job').value = 'Frontend engineer. Needs TypeScript, React and accessibility, 4 years.';
search();
