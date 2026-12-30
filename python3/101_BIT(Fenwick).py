# ==============================================================================
# BIT (Fenwick Tree) — 0-indexed 版
# ------------------------------------------------------------------------------
# 概要:
#   1点加算 (更新) と区間和 (累積演算) をともに O(log N) で処理するデータ構造。
#   入出力の添字はすべて 0-indexed、区間は半開区間 [l, r) で扱う。
#   (内部配列 data はビット演算を簡潔・高速にするため 1-indexed で保持)
#
# 収録クラス:
#   - BIT     : 逆元を持つ可換な二項演算 (アーベル群) に対応した汎用版
#   - BIT_add : 通常の整数加算に特化した高速・軽量版
#
# 外部依存: なし (標準組み込みのみ)
# ==============================================================================


class BIT:
    # --------------------------------------------------------------------------
    # [クラス] BIT (汎用版: 逆元を持つ可換な演算に対応 / 0-indexed)
    #
    # 使い方 / 使用例:
    #   # 例1: 通常加算 (デフォルト引数)
    #   bit = BIT(5)
    #   bit.construct([1, 2, 3, 4, 5])  # [1, 2, 3, 4, 5] を設定 (0-indexed)
    #   bit.add(1, 10)                  # 1番目 (値 2) に 10 を加算 -> 12
    #   s = bit.apply(0, 3)             # 半開区間 [0, 3) = A[0]+A[1]+A[2] -> 16
    #   v = bit.el[1]                   # 1番目の現在値 -> 12
    #
    #   # 例2: 乗算 (mod 998244353)
    #   MOD = 998244353
    #   bit_m = BIT(5, op=lambda x, y: (x * y) % MOD,
    #               inv=lambda x: pow(x, MOD - 2, MOD), ie=1)
    #   bit_m.construct([2, 3, 4, 5, 6])
    #   p = bit_m.apply(0, 3)           # 2 * 3 * 4 = 24
    #
    # 注意点:
    #   - 0-indexed (添字は 0 <= i < n、区間は半開区間 [l, r))
    #   - op は結合律・可換律を満たし、単位元 ie と逆元 inv を持つ必要がある
    #   - add は上書きではなく「演算による加算 (合成)」である点に注意
    # --------------------------------------------------------------------------

    # __init__(n, op, inv, ie)
    #   入力:
    #     n   : int (要素数, >= 0)
    #     op  : callable(x, y) -> z (可換かつ結合的な二項演算, 既定: 加算)
    #     inv : callable(x) -> -x   (逆元を返す関数, 既定: 符号反転)
    #     ie  : 演算 op の単位元 (既定: 0)
    #   出力: なし
    #   依存: なし
    def __init__(self, n, op=lambda x, y: x + y, inv=lambda x: -x, ie=0):
        self.n = n
        self.op = op
        self.ie = ie
        self.inv = inv
        self.el = [ie] * n
        self.data = [ie] * (n + 1)

    # add(i, x)
    #   概要: i 番目 (0-indexed) の要素に x を演算 op で加算する。O(log n)
    #   入力: i (int, 0 <= i < n), x (加算する値)
    #   出力: なし (self.el[i] および内部配列 self.data を更新)
    #   依存: self.op
    #   使用例: bit.add(2, 5)
    def add(self, i, x):
        if i < 0 or i >= self.n:
            raise IndexError(f"BIT index out of range: {i} (expected 0..{self.n - 1})")
        op = self.op
        self.el[i] = op(self.el[i], x)
        data = self.data
        n = self.n
        i += 1
        while i <= n:
            data[i] = op(data[i], x)
            i += i & -i

    # _obtain(i) [内部関数]
    #   概要: 半開区間 [0, i) (0-indexed) の累積演算結果を返す。O(log n)
    #   入力: i (int, 0 <= i <= n; i <= 0 なら単位元 self.ie)
    #   出力: 0 番目から i - 1 番目までの演算結果
    #   依存: self.op, self.ie
    def _obtain(self, i):
        if i <= 0:
            return self.ie
        if i > self.n:
            i = self.n
        data = self.data
        op = self.op
        ans = self.ie
        while i > 0:
            ans = op(data[i], ans)
            i -= i & -i
        return ans

    # apply(l, r)
    #   概要: 半開区間 [l, r) (0-indexed) の演算結果を返す。O(log n)
    #   入力: l (int), r (int) (l >= r の空区間では単位元 self.ie を返す)
    #   出力: 区間 [l, r) の演算結果
    #   依存: self._obtain, self.op, self.inv, self.ie
    #   使用例: bit.apply(1, 4)  # A[1], A[2], A[3] の演算結果
    def apply(self, l, r):
        if l >= r:
            return self.ie
        return self.op(self.inv(self._obtain(l)), self._obtain(r))

    # construct(A)
    #   概要: 0-indexed の配列 A で BIT を初期構築する (既存値はリセット)。O(n)
    #   入力: A (list / sequence; 長さが n を超える場合は先頭 n 要素のみ使用)
    #   出力: なし
    #   依存: self.op, self.ie
    #   使用例: bit.construct([1, 2, 3, 4, 5])
    def construct(self, A):
        n = self.n
        ie = self.ie
        op = self.op
        el = [ie] * n
        data = [ie] * (n + 1)
        m = min(n, len(A))
        for i in range(m):
            val = A[i]
            el[i] = val
            data[i + 1] = val
        for i in range(1, n + 1):
            j = i + (i & -i)
            if j <= n:
                data[j] = op(data[j], data[i])
        self.el = el
        self.data = data


class BIT_add:
    # --------------------------------------------------------------------------
    # [クラス] BIT_add (加算専用・高速版 / 0-indexed)
    #
    # 使い方 / 使用例:
    #   bit = BIT_add(5)
    #   bit.construct([1, 2, 3, 4, 5])
    #   bit.add(2, 7)       # 2番目 (値 3) に 7 を加算
    #   s = bit.apply(0, 5) # [0, 5) = 全要素の和 -> 22
    #
    # 注意点:
    #   - 0-indexed (添字は 0 <= i < n、区間は半開区間 [l, r))
    #   - 通常の数値加算 (+) 専用。self.el は保持しない。
    # --------------------------------------------------------------------------

    # __init__(n)
    #   入力: n (int, 要素数 >= 0)
    #   出力: なし
    #   依存: なし
    def __init__(self, n):
        self.n = n
        self.data = [0] * (n + 1)

    # add(i, x)
    #   概要: i 番目 (0-indexed) に x を加算する。O(log n)
    #   入力: i (int, 0 <= i < n), x (int/float)
    #   出力: なし
    #   依存: なし
    #   使用例: bit.add(1, 5)
    def add(self, i, x):
        if i < 0 or i >= self.n:
            raise IndexError(f"BIT_add index out of range: {i} (expected 0..{self.n - 1})")
        data = self.data
        n = self.n
        i += 1
        while i <= n:
            data[i] += x
            i += i & -i

    # _obtain(i) [内部関数]
    #   概要: 半開区間 [0, i) (0-indexed) の総和を返す。O(log n)
    #   入力: i (int)
    #   出力: 0 番目から i - 1 番目までの総和
    #   依存: なし
    def _obtain(self, i):
        if i <= 0:
            return 0
        if i > self.n:
            i = self.n
        data = self.data
        ans = 0
        while i > 0:
            ans += data[i]
            i -= i & -i
        return ans

    # apply(l, r)
    #   概要: 半開区間 [l, r) (0-indexed) の総和を返す。O(log n)
    #   入力: l (int), r (int) (l >= r の空区間では 0 を返す)
    #   出力: 区間 [l, r) の総和
    #   依存: self._obtain
    #   使用例: bit.apply(1, 4)
    def apply(self, l, r):
        if l >= r:
            return 0
        return self._obtain(r) - self._obtain(l)

    # construct(A)
    #   概要: 0-indexed の配列 A で BIT を初期構築する (既存値はリセット)。O(n)
    #   入力: A (list / sequence)
    #   出力: なし
    #   依存: なし
    #   使用例: bit.construct([1, 2, 3, 4, 5])
    def construct(self, A):
        n = self.n
        data = [0] * (n + 1)
        m = min(n, len(A))
        for i in range(m):
            data[i + 1] = A[i]
        for i in range(1, n + 1):
            j = i + (i & -i)
            if j <= n:
                data[j] += data[i]
        self.data = data
