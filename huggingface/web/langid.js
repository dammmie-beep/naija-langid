// naija-langid in JavaScript: a reimplementation of the scikit-learn pipeline in
// src/model/pipeline.py, using the files written by `python -m src.model.export_web`.
// tests/test_web_export.py checks that it matches the Python model.
//
// Strings are handled as Unicode code points (Array.from), as Python does, and
// whitespace / word-character classes follow Python's definitions rather than
// JavaScript's, so that text is cleaned and split identically.

// Python's str.isspace() / re's \s for str patterns.
const WS = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const URL_RE = new RegExp(`https?://[^${WS}]+|www\\.[^${WS}]+`, "gu");
const MENTION_RE = /@[\p{L}\p{N}_]+/gu;          // Python's \w: letters, digits, underscore
const SPACE_RE = new RegExp(`[${WS}]+`, "gu");
const TRIM_RE = new RegExp(`^[${WS}]+|[${WS}]+$`, "gu");

// src/model/pipeline.py: clean_text
export function cleanText(text) {
  let t = String(text).normalize("NFC").toLowerCase();
  t = t.replace(URL_RE, " ").replace(MENTION_RE, " ");
  return t.replace(SPACE_RE, " ").replace(TRIM_RE, "");
}

// scikit-learn's _char_wb_ngrams: pad each word with spaces, take n-grams within it.
export function charWbNgrams(text, minN, maxN) {
  const grams = [];
  for (const word of text.split(" ")) {
    if (!word) continue;
    const w = Array.from(" " + word + " ");
    for (let n = minN; n <= maxN; n++) {
      let offset = 0;
      grams.push(w.slice(offset, offset + n).join(""));
      while (offset + n < w.length) {
        offset += 1;
        grams.push(w.slice(offset, offset + n).join(""));
      }
      if (offset === 0) break;   // word shorter than n: no longer n-grams either
    }
  }
  return grams;
}

export class LangId {
  constructor(meta, vocab, buffer) {
    const F = meta.n_features, C = meta.classes.length;
    const data = new Float32Array(buffer);
    if (data.length !== F * (C + 1) + C || vocab.length !== F) {
      throw new Error("model files do not match meta.json");
    }
    this.classes = meta.classes;
    this.minN = meta.ngram_range[0];
    this.maxN = meta.ngram_range[1];
    this.index = new Map(vocab.map((g, i) => [g, i]));
    this.idf = data.subarray(0, F);
    this.coef = data.subarray(F, F + C * F);
    this.intercept = data.subarray(F + C * F);
    this.F = F;
  }

  static async load(baseUrl = ".") {
    const get = (f) => fetch(`${baseUrl}/${f}`).then((r) => {
      if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`);
      return r;
    });
    const [meta, vocab, buffer] = await Promise.all([
      get("meta.json").then((r) => r.json()),
      get("vocab.json").then((r) => r.json()),
      get("model.bin").then((r) => r.arrayBuffer()),
    ]);
    return new LangId(meta, vocab, buffer);
  }

  // Probability for each class, in this.classes order.
  predictProba(text) {
    const counts = new Map();
    for (const g of charWbNgrams(cleanText(text), this.minN, this.maxN)) {
      const i = this.index.get(g);
      if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
    }
    // Sublinear TF-IDF (1 + ln tf) * idf, then L2 normalisation.
    let norm = 0;
    const feats = [];
    for (const [i, c] of counts) {
      const v = (1 + Math.log(c)) * this.idf[i];
      feats.push([i, v]);
      norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    const scores = Array.from(this.intercept, (b, k) => {
      let s = b;
      const row = k * this.F;
      for (const [i, v] of feats) s += this.coef[row + i] * (v / norm);
      return s;
    });
    const max = Math.max(...scores);
    const exps = scores.map((s) => Math.exp(s - max));
    const total = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / total);
  }

  predict(text) {
    const p = this.predictProba(text);
    const k = p.indexOf(Math.max(...p));
    return { lang: this.classes[k], confidence: p[k], probs: Object.fromEntries(this.classes.map((c, i) => [c, p[i]])) };
  }
}
