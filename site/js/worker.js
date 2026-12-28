import {AutoModelForSequenceClassification, AutoTokenizer, pipeline}
  from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5';

const files = new Map();
const progress_callback = p => {
  if (p.status !== 'progress' || !p.total) return;
  files.set(p.file, [p.loaded, p.total]);
  const [loaded, total] = [...files.values()].reduce((a, v) => [a[0] + v[0], a[1] + v[1]], [0, 0]);
  self.postMessage({type: 'progress', loaded, total});
};
const options = {dtype: 'q8', progress_callback};
const load = async () => {
  const embed = await pipeline('feature-extraction', 'Xenova/bge-small-en-v1.5', options);
  const name = 'Xenova/ms-marco-MiniLM-L-6-v2';
  const tokenizer = await AutoTokenizer.from_pretrained(name, {progress_callback});
  const cross = await AutoModelForSequenceClassification.from_pretrained(name, options);
  return {embed, tokenizer, cross};
};
let models;

async function score(job, texts) {
  const {tokenizer, cross} = await models, out = [];
  for (let i = 0; i < texts.length; i += 10) {
    const batch = texts.slice(i, i + 10);
    const inputs = tokenizer(batch.map(() => job), {text_pair: batch, padding: true, truncation: true});
    out.push(...(await cross(inputs)).logits.tolist().map(row => row[0]));
  }
  return out;
}

self.onmessage = async ({data}) => {
  try {
    models ||= load();
    const {embed} = await models;
    let result = null;
    if (data.type === 'embed') result = Array.from((await embed(data.text, {pooling: 'cls', normalize: true})).data);
    if (data.type === 'score') result = await score(data.job, data.texts);
    self.postMessage({type: 'done', id: data.id, result});
  } catch (error) {
    models = undefined;
    self.postMessage({type: 'done', id: data.id, error: String(error)});
  }
};
