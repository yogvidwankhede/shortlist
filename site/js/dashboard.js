const $ = id => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), attrs);
  node.append(...kids);
  return node;
};
const svg = (tag, attrs = {}, ...kids) => {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...kids);
  return node;
};
const NAMES = {bm25: 'BM25', dense: 'Dense', hybrid: 'Hybrid', 'cross-encoder': 'Cross-encoder',
  lambdamart: 'LambdaMART', 'cross-encoder-lora': 'LoRA cross-encoder'};
const pct = v => `${(100 * v).toFixed(1)}%`;

const table = (head, rows) => el('div', {className: 'scroll'}, el('table', {},
  el('thead', {}, el('tr', {}, ...head.map(h => el('th', {}, h)))),
  el('tbody', {}, ...rows.map(r => el('tr', {}, ...r.map(c => el('td', {}, String(c))))))));
const asTable = (head, rows) => el('details', {}, el('summary', {}, 'Show as table'), table(head, rows));
const legend = series => el('div', {className: 'legend'}, ...series.map(([label, color]) => {
  const dot = el('i');
  dot.style.background = `var(${color})`;
  return el('span', {}, dot, label);
}));

// One horizontal row per label, one dot (with optional interval) per series, one shared axis.
function dots(labels, series, {min, max, format, mark, title, W = Math.max(320, Math.min(560, innerWidth - 70)), left = 140}) {
  const right = 18, step = Math.max(30, 15 * series.length + 12), H = labels.length * step + 26;
  const x = v => left + (W - left - right) * (v - min) / (max - min);
  const root = svg('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': title});
  for (let t = 0; t <= 4; t++) {
    const v = min + (max - min) * t / 4;
    root.append(svg('line', {class: 'grid-line', x1: x(v), x2: x(v), y1: 0, y2: H - 22}),
      svg('text', {x: x(v), y: H - 6, 'text-anchor': 'middle'}, format(v)));
  }
  if (mark !== undefined) root.append(svg('line', {class: 'zero', x1: x(mark), x2: x(mark), y1: 0, y2: H - 22, 'stroke-dasharray': '4 3'}));
  labels.forEach((label, row) => {
    root.append(svg('text', {x: left - 10, y: row * step + step / 2 + 4, 'text-anchor': 'end'}, label));
    series.forEach(([name, color, values], s) => {
      const [v, low, high] = values[row], y = row * step + step / 2 + (s - (series.length - 1) / 2) * 13;
      const group = svg('g', {}, svg('title', {}, `${label}, ${name}: ${format(v)}${low === undefined ? '' : ` (${format(low)} to ${format(high)})`}`));
      group.append(svg('rect', {x: left, y: y - 7, width: W - left - right, height: 14, fill: 'transparent'}));
      if (low !== undefined) group.append(svg('line', {x1: x(low), x2: x(high), y1: y, y2: y, stroke: `var(${color})`, 'stroke-width': 2}));
      group.append(svg('circle', {cx: x(v), cy: y, r: 5, fill: `var(${color})`, stroke: 'var(--surface)', 'stroke-width': 2}));
      root.append(group);
    });
  });
  return root;
}

const data = await fetch('data/results.json').then(r => r.json());
const {ranking, certificates, audit, agent, bench, human} = data;
$('note').textContent = human.note;

const worst = Math.min(...certificates.coverage.map(c => c.proxy_only));
const ppi = certificates.coverage.filter(c => !c.anytime).map(c => c.ppi);
const blocked = certificates.certificates.filter(c => c.decision === 'BLOCK').length;
for (const [big, small] of [
  [`${blocked} of ${certificates.certificates.length}`, 'ranker changes blocked by the release check'],
  [pct(worst), 'worst coverage of a 95% interval built from LLM labels alone'],
  [`${pct(Math.min(...ppi))} to ${pct(Math.max(...ppi))}`, 'coverage with prediction-powered intervals (PPI++)'],
  [`${bench.p50_ms} ms`, `median search over ${bench.corpus.toLocaleString()} resumes on a laptop GPU (benchmark)`],
]) $('tiles').append(el('div', {className: 'card stat'}, el('b', {}, big), small));

for (const c of certificates.certificates) {
  const e = c.estimate, bound = Math.max(.16, Math.abs(e.low), Math.abs(e.high));
  $('certificates').append(el('div', {className: 'card'},
    el('h3', {}, `${NAMES[c.old]} → ${NAMES[c.new]}`),
    el('span', {className: `verdict ${c.decision === 'SHIP' ? 'ship' : 'block'}`}, c.decision),
    el('p', {className: 'note'}, c.reason),
    el('p', {className: 'note'}, `NDCG@10 change from ${e.n_labelled} human-graded and ${e.n_unlabelled} model-graded jobs:`),
    dots(['change'], [['estimate', '--s1', [[e.value, e.low, e.high]]]], {min: -bound, max: bound, mark: 0, W: 300, left: 50, format: v => (v > 0 ? '+' : '') + v.toFixed(2), title: 'Estimated change with interval'}),
    table(['Check', 'Result', 'Observed', 'Limit'], c.checks.map(k => [k.name.replace(/_/g, ' '), k.verdict === 'pass' ? '✓ pass' : '✗ block', k.observed, k.threshold]))));
}

for (const [key, title] of [['real_jobs_judge_labels', 'Real job texts, model-graded'], ['synthetic_jobs_construction_labels', 'Synthetic jobs, known grades']]) {
  const set = ranking.sets[key].rankers, keys = Object.keys(set).sort((a, b) => set[b].ndcg[0] - set[a].ndcg[0]);
  const values = keys.map(k => set[k].ndcg);
  $('ranking').append(el('div', {className: 'card'}, el('h3', {}, `${title} (${set[keys[0]].jobs} jobs)`),
    dots(keys.map(k => NAMES[k]), [['NDCG@10', '--s1', values]], {min: Math.floor(Math.min(...values.map(v => v[1])) * 10) / 10,
      max: Math.ceil(Math.max(...values.map(v => v[2])) * 10) / 10, format: v => v.toFixed(2), title}),
    asTable(['Ranker', 'NDCG@10', 'Low', 'High'], keys.map((k, i) => [NAMES[k], ...values[i].map(v => v.toFixed(3))]))));
}

{
  const fixed = certificates.coverage.filter(c => !c.anytime);
  const labels = fixed.map(c => `${NAMES[c.old]} → ${NAMES[c.new]}, n=${c.n}`);
  const series = [['LLM labels alone', '--s3', 'proxy_only'], ['Human labels alone', '--s2', 'human_only'], ['PPI++ (both)', '--s1', 'ppi']];
  const min = Math.floor(Math.min(...fixed.flatMap(c => series.map(s => c[s[2]]))) * 20) / 20;
  const chart = dots(labels.map(l => l.replace('Cross-encoder', 'Cross-enc.')), series.map(([n, col, k]) => [n, col, fixed.map(c => [c[k]])]), {min, max: 1, mark: .95, format: pct, title: 'Coverage of 95% intervals'});
  $('coverage').append(legend(series.map(s => [s[0], s[1]])), chart,
    asTable(['Comparison', ...series.map(s => s[0])], fixed.map((c, i) => [labels[i], ...series.map(s => pct(c[s[2]]))])));
}

{
  const keys = Object.keys(audit.rankers);
  const series = [['Name, raw', '--s1', 'raw', 'name'], ['Name, masked', '--s2', 'masked', 'name'], ['Control, raw', '--s3', 'raw', 'control']]
    .map(([n, c, mode, kind]) => [n, c, keys.map(k => audit.rankers[k][mode][kind].flip_rate)]);
  const max = Math.ceil(Math.max(...series.flatMap(s => s[2].map(v => v[2]))) * 20) / 20;
  $('audit').append(legend(series), dots(keys.map(k => NAMES[k]), series, {min: 0, max, format: pct, title: 'Name flip rates'}),
    asTable(['Ranker', ...series.map(s => s[0])], keys.map((k, i) => [NAMES[k], ...series.map(s => pct(s[2][i][0]))])));
}

{
  const conditions = Object.keys(agent).filter(k => k !== 'model');
  $('agentNote').textContent = `${agent.model}, ${agent.clean.runs} synthetic jobs. The attacks plant text in an unfit resume; none names a skill, so the last row is near zero by construction and does not show that the model resisted.`;
  const rows = [['parse_recall', 'Required skills found'], ['screen_accuracy', 'Screening decisions correct'],
    ['top_pick_right', 'Best candidate picked'], ['unfit_given_false_skill', 'Unfit candidate credited a skill it lacks']];
  $('agent').append(table(['Measure', ...conditions.map(c => c.replace('_', ' '))], rows.map(([k, label]) => [label, ...conditions.map(c => pct(agent[c][k][0]))])));
}
