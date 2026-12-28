// Same maths as src/shortlist/rankers.py, so the browser and the service order candidates alike.
export const tokens = t => t.toLowerCase().match(/[a-z0-9+#.]*[a-z0-9+#]/g) || [];

export const order = scores => [...scores.keys()].sort((a, b) => scores[b] - scores[a] || a - b);

export function bm25(texts, {k1, b}) {
  const docs = texts.map(tokens), df = new Map();
  for (const d of docs) for (const t of new Set(d)) df.set(t, (df.get(t) || 0) + 1);
  const avg = docs.reduce((s, d) => s + d.length, 0) / docs.length || 1;
  const counts = docs.map(d => d.reduce((m, t) => m.set(t, (m.get(t) || 0) + 1), new Map()));
  return query => {
    const terms = [...new Set(tokens(query))].sort();
    return docs.map((d, i) => {
      const norm = k1 * (1 - b + b * d.length / avg);
      return terms.reduce((s, t) => {
        const tf = counts[i].get(t);
        return tf ? s + Math.log(1 + (docs.length - df.get(t) + .5) / (df.get(t) + .5)) * tf * (k1 + 1) / (tf + norm) : s;
      }, 0);
    });
  };
}

export function fuse(rankings, n, k = 60) {
  const total = new Array(n).fill(0);
  for (const r of rankings) r.forEach((i, position) => { total[i] += 1 / (k + position + 1); });
  return total;
}
