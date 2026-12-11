"""连续映射（非浮点）下最短禁止序模式长度的精确计算（2026-11-13，只描述，不进正式表格）。

用途：核对 WP2 F3 的两条观察
  - 锯齿 Nx mod 1：最短禁止长度 N+2，且恰缺 6 个（Elizalde 2009, Prop. 3.3）；
  - Chebyshev T_N：最短缺失长度 N+1（WP2 F3 在 binary64 长轨道上观察到，N=2..6）。

方法：两个映射都与 θ∈[0,1] 上 N 个满分支的分段线性映射共轭——
  锯齿：F(θ) = Nθ − k（每支递增）；
  Chebyshev：T_N(cos πθ) = cos(Nπθ)，对应折叠映射，第 k 支在 k 偶时递增、k 奇时递减；
  共轭 h(θ) = (cos πθ + 1)/2 严格递减，只把每个模式换成补模式，缺失模式个数不变。
在长度 L−1 的每个符号柱集上，θ_t = a_t θ₀ + b_t 都是仿射的；序关系只在两条直线相交处改变，
所以在柱集内相邻交点之间各取中点，即可精确列出该柱集上出现的全部严格序模式。全部用 Fraction。

用法：python wp2/exact_forbidden_lengths.py
"""
from fractions import Fraction
from itertools import permutations
import sys


def branch(kind, N, k):
    """第 k 支：θ' = s·N·θ + c，返回 (斜率, 截距)。"""
    if kind == "sawtooth" or k % 2 == 0:
        return N, -k
    return -N, k + 1


def realized(kind, N, L):
    """长度 L 的全部可实现严格序模式（以名次元组表示）。"""
    out = set()
    one = Fraction(1)

    def dfs(a, b, lo, hi, depth, lines):
        # lines: [(a_t, b_t)]，t = 0..depth；θ₀ ∈ (lo, hi)
        if depth == L - 1:
            cuts = {lo, hi}
            for i in range(L):
                for j in range(i + 1, L):
                    ai, bi = lines[i]
                    aj, bj = lines[j]
                    if ai != aj:
                        t = Fraction(bj - bi) / (ai - aj)
                        if lo < t < hi:
                            cuts.add(t)
            cs = sorted(cuts)
            for u, v in zip(cs, cs[1:]):
                m = (u + v) / 2
                vals = [ai * m + bi for ai, bi in lines]
                order = sorted(range(L), key=lambda t: vals[t])
                rank = [0] * L
                for r, t in enumerate(order):
                    rank[t] = r
                out.add(tuple(rank))
            return
        # 当前点 θ_depth = a·θ₀ + b，按它落在哪一支细分 θ₀ 区间
        for k in range(N):
            # 需要 k/N < aθ₀+b < (k+1)/N
            e0 = (Fraction(k, N) - b) / a
            e1 = (Fraction(k + 1, N) - b) / a
            l2, h2 = max(lo, min(e0, e1)), min(hi, max(e0, e1))
            if l2 >= h2:
                continue
            s, c = branch(kind, N, k)
            na, nb = s * a, s * b + c
            dfs(na, nb, l2, h2, depth + 1, lines + [(na, nb)])

    dfs(1, 0, Fraction(0), one, 0, [(1, 0)])
    return out


def main():
    rows = []
    for kind, Ns in (("sawtooth", (2, 3, 4, 5)), ("chebyshev", (2, 3, 4, 5, 6))):
        for N in Ns:
            res = []
            for L in range(3, N + 3):
                total = 1
                for i in range(2, L + 1):
                    total *= i
                miss = total - len(realized(kind, N, L))
                res.append((L, miss))
                if miss and kind == "chebyshev":
                    break
            first = next((L for L, m in res if m), None)
            rows.append((kind, N, first, dict(res)))
            print(f"{kind:9s} N={N}: 各长度缺失数 {dict(res)}；最短缺失长度 {first}", flush=True)
    ok = all(f == N + 2 and r[N + 2] == 6 for k, N, f, r in rows if k == "sawtooth") and \
        all(f == N + 1 for k, N, f, r in rows if k == "chebyshev")
    print("锯齿 N+2 且恰缺 6 个、Chebyshev N+1：" + ("全部成立" if ok else "不全成立"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
