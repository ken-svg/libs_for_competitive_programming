# ==============================================================================
# BIT (Fenwick Tree)
# ------------------------------------------------------------------------------
# 概要:
#   1点加算 (更新) と区間和 (累積演算) をともに O(log N) で処理するデータ構造。
#   すべての添字は 1-indexed で扱う。
#
# 収録クラス:
#   - BIT     : 逆元を持つ可換な二項演算 (アーベル群) に対応した汎用版
#   - BIT_add : 通常の整数加算に特化した高速・軽量版
#
# 外部依存: なし (標準組み込みのみ)
#
# 主な修正点:
#   1. BIT._obtain: 初期値が 0 に固定されていたバグを self.ie に修正
#      (乗算 mod p など単位元が 0 以外の演算で破綻していた問題を解消)
#   2. BIT.apply / BIT_add.apply: l >= r (空区間) のときに逆元演算で
#      不正値が返るバグを修正 (単位元 self.ie / 0 を返す)
#   3. BIT.add / BIT_add.add: i <= 0 を渡した場合の無限ループを防止
#   4. BIT.construct / BIT_add.construct: 既存データを初期化してから
#      O(N) で構築するよう改善し、len(A) > n でも安全に動作するよう修正
# ==============================================================================


class BIT:
    # --------------------------------------------------------------------------
    # [クラス] BIT (汎用版: 逆元を持つ可換な演算に対応)
    #
    # 使い方 / 使用例:
    #   # 例1: 通常加算 (デフォルト引数)
    #   bit = BIT(5)
    #   bit.construct([1, 2, 3, 4, 5])  # 1-indexed で [1, 2, 3, 4, 5] を設定
    #   bit.add(2, 10)                  # 2番目に 10 を加算 -> 要素は 12
    #   s = bit.apply(1, 4)             # 半開区間 [1, 4) = 1..3 番目の和 -> 16
    #   v = bit.el[2]                   # 2番目の現在値 -> 12
    #
    #   # 例2: 乗算 (mod 998244353)
    #   MOD = 998244353
    #   bit_m = BIT(5, op=lambda x, y: (x * y) % MOD,
    #               inv=lambda x: pow(x, MOD - 2, MOD), ie=1)
    #   bit_m.construct([2, 3, 4, 5, 6])
    #   p = bit_m.apply(1, 4)           # 2 * 3 * 4 = 24
    #
    # 注意点:
    #   - 1-indexed (添字は 1 <= i <= n)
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
        self.el = [ie] * (n + 1)
        self.data = [ie] * (n + 1)

    # add(i, x)
    #   概要: i 番目 (1-indexed) の要素に x を演算 op で加算する。O(log n)
    #   入力: i (int, 1 <= i <= n), x (加算する値)
    #   出力: なし (self.el[i] および内部配列 self.data を更新)
    #   依存: self.op
    #   使用例: bit.add(3, 5)
    def add(self, i, x):
        if i <= 0 or i > self.n:
            raise IndexError(f"BIT index out of range: {i} (expected 1..{self.n})")
        op = self.op
        self.el[i] = op(self.el[i], x)
        data = self.data
        n = self.n
        while i <= n:
            data[i] = op(data[i], x)
            i += i & -i

    # _obtain(i) [内部関数]
    #   概要: 閉区間 [1, i] の累積演算結果を返す。O(log n)
    #   入力: i (int, 0 <= i <= n; i <= 0 なら単位元 self.ie)
    #   出力: 1 番目から i 番目までの演算結果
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
    #   概要: 半開区間 [l, r) (1-indexed) の演算結果を返す。O(log n)
    #   入力: l (int), r (int) (l >= r の空区間では単位元 self.ie を返す)
    #   出力: 区間 [l, r) の演算結果
    #   依存: self._obtain, self.op, self.inv, self.ie
    #   使用例: bit.apply(2, 5)  # 2, 3, 4 番目の演算結果
    def apply(self, l, r):
        if l >= r:
            return self.ie
        return self.op(self.inv(self._obtain(l - 1)), self._obtain(r - 1))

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
        self.el = [ie] * (n + 1)
        data = [ie] * (n + 1)
        m = min(n, len(A))
        for i in range(m):
            val = A[i]
            self.el[i + 1] = val
            data[i + 1] = val
        for i in range(1, n + 1):
            j = i + (i & -i)
            if j <= n:
                data[j] = op(data[j], data[i])
        self.data = data


class BIT_add:
    # --------------------------------------------------------------------------
    # [クラス] BIT_add (加算専用・高速版)
    #
    # 使い方 / 使用例:
    #   bit = BIT_add(5)
    #   bit.construct([1, 2, 3, 4, 5])
    #   bit.add(3, 7)       # 3番目に 7 を加算
    #   s = bit.apply(1, 6) # [1, 6) = 全要素の和 -> 22
    #
    # 注意点:
    #   - 1-indexed (添字は 1 <= i <= n)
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
    #   概要: i 番目 (1-indexed) に x を加算する。O(log n)
    #   入力: i (int, 1 <= i <= n), x (int/float)
    #   出力: なし
    #   依存: なし
    #   使用例: bit.add(2, 5)
    def add(self, i, x):
        if i <= 0 or i > self.n:
            raise IndexError(f"BIT_add index out of range: {i} (expected 1..{self.n})")
        data = self.data
        n = self.n
        while i <= n:
            data[i] += x
            i += i & -i

    # _obtain(i) [内部関数]
    #   概要: 閉区間 [1, i] の総和を返す。O(log n)
    #   入力: i (int)
    #   出力: 1 番目から i 番目までの総和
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
    #   概要: 半開区間 [l, r) (1-indexed) の総和を返す。O(log n)
    #   入力: l (int), r (int) (l >= r の空区間では 0 を返す)
    #   出力: 区間 [l, r) の総和
    #   依存: self._obtain
    #   使用例: bit.apply(2, 5)
    def apply(self, l, r):
        if l >= r:
            return 0
        return self._obtain(r - 1) - self._obtain(l - 1)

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
