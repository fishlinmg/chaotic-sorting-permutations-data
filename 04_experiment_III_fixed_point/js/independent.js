// WP1 E6 独立复核：只依据 预登记_WP1.md 第 1 节的文字实现，不参照 Python 代码。
// 刻意采用不同算法：逐个种子暴力迭代（不按首状态化简、不利用镜像对称），字符串键 Map 去重。
// 用法：node --max-old-space-size=1500 independent.js > ../records/E6_js.jsonl
'use strict';

const W = 12, M = 2 ** W, R0 = 3.99;

// ---- 映射与量化：中点解码 x=(s+1/2)/2^w，binary64 计算，向下取整
const logisticStep = r => s => { const x = (s + 0.5) / M; return Math.floor(r * x * (1 - x) * M); };
const sawStep = s => { const x = (s + 0.5) / M; const y = 3 * x; return Math.floor((y - Math.floor(y)) * M); };
function table(step) { const t = new Int32Array(M); for (let s = 0; s < M; s++) { const v = step(s); if (v < 0 || v >= M) throw new Error('range'); t[s] = v; } return t; }

// ---- 字节读出 floor((2s+1)·10^14 / 2^(w+1)) mod 256，用 BigInt 精确计算后查表
const BYTE = new Uint8Array(M);
for (let s = 0; s < M; s++) BYTE[s] = Number(((2n * BigInt(s) + 1n) * 10n ** 14n / (2n ** BigInt(W + 1))) % 256n);

// ---- 一个种子的观测：先预热 burn 步，再取 n 个（第一个观测是第 burn+1 次迭代之后）
function observe(T, seed, burn, n) {
  let s = seed; for (let i = 0; i < burn; i++) s = T[s];
  const o = new Int32Array(n); for (let i = 0; i < n; i++) { s = T[s]; o[i] = s; } return o;
}
// 稳定排序：值相同按时刻先后。键为“第 k 小的值所在时刻”的序列。
function permKey(o) {
  const idx = Array.from(o, (_, i) => i).sort((a, b) => (o[a] - o[b]) || (a - b));
  return String.fromCharCode(...idx);
}
const byteKey = o => String.fromCharCode(...Array.from(o, s => BYTE[s]));
const stateKey = o => String(o[0]);

// ---- 统计（分位数用线性插值：位置 q·(N−1)）
function quantile(sorted, q) {
  const pos = q * (sorted.length - 1), i = Math.floor(pos), f = pos - i;
  return f === 0 ? sorted[i] : sorted[i] + f * (sorted[i + 1] - sorted[i]);
}
function stats(sizes) {
  sizes = sizes.filter(v => v > 0);
  const keys = sizes.reduce((a, b) => a + b, 0);
  const cls = Float64Array.from(sizes).sort();
  const perKey = new Float64Array(keys); let k = 0;
  for (const v of sizes) for (let j = 0; j < v; j++) perKey[k++] = v;
  perKey.sort();
  return { keys, classes: sizes.length, log2_loss: Math.log2(keys / sizes.length),
           seed_median: quantile(perKey, 0.5), seed_p90: quantile(perKey, 0.9),
           class_median: quantile(cls, 0.5), class_p90: quantile(cls, 0.9), max_size: cls[cls.length - 1] };
}
// classOf[key] 为类号；mirrorOf(key) 返回镜像键（同 r 下 s ↔ M−1−s）
function report(classOf, nClasses, mirrorOf) {
  const size = new Array(nClasses).fill(0); for (const c of classOf) size[c]++;
  const orb = new Array(nClasses).fill(0); let same = 0, split = 0;
  for (let k = 0; k < classOf.length; k++) {
    const m = mirrorOf(k), c = classOf[k];
    if (classOf[m] === c) same++;
    if (k < m) { if (classOf[m] === c) orb[c]++; else { orb[c]++; orb[classOf[m]]++; split++; } }
  }
  return { ...stats(size), mirror: { shared_fraction: same / classOf.length, split_pairs: split, stats_mod_mirror: stats(orb) } };
}
function dedup(nKeys, keyOf) {
  const map = new Map(), classOf = new Int32Array(nKeys);
  for (let k = 0; k < nKeys; k++) { const key = keyOf(k); let c = map.get(key); if (c === undefined) { c = map.size; map.set(key, c); } classOf[k] = c; }
  return [classOf, map.size];
}
const out = o => process.stdout.write(JSON.stringify(o) + '\n');
const PARTS = process.argv.slice(2), want = p => PARTS.length === 0 || PARTS.includes(p);

// ---- E1，w=12
if (want('E1')) {
  const T = table(logisticStep(R0));
  for (const burn of [0, 1, 2, 4, 8, 16, 32, 100, 500, 1000]) for (const n of [8, 16, 32, 64, 256]) {
    const obs = []; for (let s = 0; s < M; s++) obs.push(observe(T, s, burn, n));
    const res = {};
    for (const [layer, f] of [['state', stateKey], ['byte', byteKey], ['perm', permKey]]) {
      const [cls, nc] = dedup(M, k => f(obs[k]));
      res[layer] = report(cls, nc, k => M - 1 - k);
    }
    out({ part: 'E1', config: { map: 'logistic', r: R0, w: W, burn, n }, result: res });
  }
}

// ---- E4，w=12，网格 G_8、G_10；键 (r, s)，全部种子
if (want('E4')) for (const k of [8, 10]) {
  const rs = []; for (let i = 0; i < 4096; i += 4096 >> k) rs.push((159744 + i) / 40960);
  const Ts = rs.map(r => table(logisticStep(r)));
  const N = rs.length * M;
  const mirrorOf = key => { const ri = Math.floor(key / M), s = key % M; return ri * M + (M - 1 - s); };
  for (const n of [8, 16, 32, 64]) for (const [layer, f] of [['state', null], ['byte', byteKey], ['perm', permKey]]) {
    if (layer === 'state' && n !== 8) continue;
    const keyOf = layer === 'state'
      ? key => { const ri = Math.floor(key / M); return ri + ':' + Ts[ri][key % M]; }
      : key => { const ri = Math.floor(key / M); return f(observe(Ts[ri], key % M, 0, n)); };
    const [cls, nc] = dedup(N, keyOf);
    const res = report(cls, nc, mirrorOf);
    // 能由多于一个 r 产生的类
    const firstR = new Int32Array(nc).fill(-1), multi = new Uint8Array(nc);
    for (let key = 0; key < N; key++) { const c = cls[key], ri = Math.floor(key / M); if (firstR[c] < 0) firstR[c] = ri; else if (firstR[c] !== ri) multi[c] = 1; }
    res.multi_r_classes = multi.reduce((a, b) => a + b, 0);
    out({ part: 'E4', config: { map: 'logistic', w: W, grid: k, n, layer, burn: 0 }, result: res });
  }
}

// ---- E3，w=12：全部种子第一个长度 n 窗口出现过的序模式
if (want('E3')) for (const [name, p, step] of [['logistic', 3.99, logisticStep(3.99)], ['logistic', 4.0, logisticStep(4.0)], ['sawtooth3', null, sawStep]]) {
  const T = table(step), res = {};
  for (let n = 3; n <= 12; n++) {
    const set = new Set(); for (let s = 0; s < M; s++) set.add(permKey(observe(T, s, 0, n)));
    const d = { N: set.size };
    if (n <= 6) d.patterns = [...set].map(k => Array.from(k, ch => ch.charCodeAt(0))).sort((a, b) => a.join(',') < b.join(',') ? -1 : 1);
    res[n] = d;
  }
  out({ part: 'E3', config: { part: 'fixed', map: name, param: p, w: W }, result: res });
}
