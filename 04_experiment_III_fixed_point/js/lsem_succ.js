// LSEM 定点后继数组（node 的 Math.exp / Math.sin），供 E0 与 numpy 对比。用法：node lsem_succ.js w alpha
const w = +process.argv[2], a = +process.argv[3], M = 2 ** w, out = new Array(M);
for (let s = 0; s < M; s++) {
  const x = (s + 0.5) / M;
  const y = ((a + Math.exp(x - a)) * x * (Math.exp(a + x) - Math.sin(Math.PI * x))) % 1; // JS % 与 C fmod 同语义
  out[s] = Math.floor(y * M);
}
console.log(JSON.stringify(out));
