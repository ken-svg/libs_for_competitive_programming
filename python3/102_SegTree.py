# ==============================================================================
# SegTree (非再帰セグメント木)
# ------------------------------------------------------------------------------
# 概要:
#   モノイド (結合律を満たす二項演算 op と単位元 ie) に対して、
#   1点更新・区間演算・セグ木上の二分探索をすべて O(log N) で処理する。
#   入出力の添字はすべて 0-indexed、区間は半開区間 [l, r)。
#
# 収録クラス:
#   - SegTree
#
# 外部依存: なし (標準組み込みのみ)
# ==============================================================================


class SegTree:
    # --------------------------------------------------------------------------
    # [クラス] SegTree (0-indexed 非再帰セグメント木)
    #
    # 使い方 / 使用例:
    #   # 例1: 区間最小値 (デフォルト op=min, ie=10**20)
    #   st = SegTree(5)
    #   st.construct([5, 3, 4, 1, 2])
    #   st.apply(0, 3)                  # min(5, 3, 4) -> 3
    #   st.update(3, 10)                # 3番目を 10 に更新 -> [5, 3, 4, 10, 2]
    #   st.bisect(lambda x: x >= 3, 0)  # [0, r) の最小値が 3 以上となる最大の r -> 4
    #   st.bisect_r(lambda x: x >= 3, 4)# [l, 4) の最小値が 3 以上となる最小の l -> 0
    #
    #   # 例2: 区間和
    #   st_sum = SegTree(5, op=lambda x, y: x + y, ie=0)
    #   st_sum.construct([1, 2, 3, 4, 5])
    #   st_sum.apply(1, 4)              # 2 + 3 + 4 = 9
    # --------------------------------------------------------------------------

    # __init__(n, op=min, ie=10**20)
    #   入力:
    #     n  : int (要素数, >= 0)
    #     op : callable(x, y) -> z (結合律を満たす二項演算, 既定: min)
    #     ie : 演算 op の単位元 (既定: 10**20)
    #   出力: なし
    #   依存: なし
    def __init__(self, n, op=min, ie=10**20):
        self.n = n
        self.size = 1 << (n - 1).bit_length() if n > 0 else 1
        self.ie = ie
        self.el = [ie] * n
        self.op = op
        self.data = [ie] * (2 * self.size)

    # construct(A)
    #   概要: 初期配列 A からセグメント木を O(N) で構築する。
    #   入力: A (list / sequence; 長さが n を超える場合は先頭 n 要素を使用)
    #   出力: なし
    #   依存: self.op, self.ie
    #   使用例: st.construct([3, 1, 4, 1, 5])
    def construct(self, A):
        n = min(self.n, len(A))
        ie = self.ie
        size = self.size
        op = self.op
        data = self.data
        self.el[:n] = A[:n]
        if n < self.n:
            self.el[n:] = [ie] * (self.n - n)
        data[size : size + n] = A[:n]
        if n < size:
            data[size + n : 2 * size] = [ie] * (size - n)
        for i in range(size - 1, 0, -1):
            j = i << 1
            data[i] = op(data[j], data[j + 1])

    # update(i, x)
    #   概要: i 番目 (0-indexed) の要素を x に上書き更新する。O(log N)
    #   入力: i (int, 0 <= i < n), x (新しい値)
    #   出力: なし
    #   依存: self.op
    #   使用例: st.update(2, 7)
    def update(self, i, x):
        self.el[i] = x
        size = self.size
        op = self.op
        data = self.data
        i += size
        data[i] = x
        while i > 1:
            p = data[i >> 1]
            v = op(data[i - 1], data[i]) if i & 1 else op(data[i], data[i + 1])
            if p == v:
                break
            data[i >> 1] = v
            i >>= 1

    # apply(l, r)
    #   概要: 半開区間 [l, r) (0-indexed) の演算結果を返す。O(log N)
    #   入力: l (int), r (int) (l >= r の空区間では単位元 self.ie を返す)
    #   出力: 区間 [l, r) の演算結果
    #   依存: self.op, self.ie
    #   使用例: st.apply(1, 4)
    def apply(self, l, r):
        if l >= r:
            return self.ie
        size = self.size
        op = self.op
        data = self.data
        r += size
        l += size
        ans_lt = ans_rt = self.ie
        while r - l > 1:
            if l & 1:
                ans_lt = op(ans_lt, data[l])
                l += 1
            if r & 1:
                ans_rt = op(data[r - 1], ans_rt)
                r -= 1
            r >>= 1
            l >>= 1
        if r - l == 1:
            return op(op(ans_lt, data[l]), ans_rt)
        return op(ans_lt, ans_rt)

    # bisect(cond, l=0)
    #   概要: cond(apply(l, r)) が True となる最大の r (l <= r <= n) を返す。O(log N)
    #   前提:
    #     - cond(apply(l, r)) が r について単調 (True ... True, False ... False)
    #     - cond(self.ie) == True
    #   入力: cond (callable(val) -> bool), l (int, 左端, 既定: 0)
    #   出力: int (最大の r)
    #   依存: self.apply, self.op, self.ie
    #   使用例: st.bisect(lambda x: x >= 3, l=1)
    def bisect(self, cond, l=0):
        v = self.apply(l, self.size)
        if cond(v):
            return self.n

        size = self.size
        op = self.op
        data = self.data
        now_val = self.ie
        now = l + size
        while now & 1 == 0:
            now >>= 1

        while True:
            if cond(op(now_val, data[now])):
                now_val = op(now_val, data[now])
                now += 1
                while now & 1 == 0:
                    now >>= 1
            else:
                if now >= size:
                    return now - size
                now <<= 1

    # bisect_r(cond, r=None)
    #   概要: cond(apply(l, r)) が True となる最小の l (0 <= l <= r) を返す。O(log N)
    #   前提:
    #     - cond(apply(l, r)) が l について単調 (False ... False, True ... True)
    #     - cond(self.ie) == True
    #   入力: cond (callable(val) -> bool), r (int, 右端, 省略時は self.n)
    #   出力: int (最小の l)
    #   依存: self.apply, self.op, self.ie
    #   使用例: st.bisect_r(lambda x: x >= 3, r=5)
    def bisect_r(self, cond, r=None):
        if r is None:
            r = self.n
        v = self.apply(0, r)
        if cond(v):
            return 0

        size = self.size
        op = self.op
        data = self.data
        now_val = self.ie
        if r == size:
            now = 1
        else:
            now = r + size
            while now & 1 == 0:
                now >>= 1
            now -= 1

        while True:
            if cond(op(data[now], now_val)):
                now_val = op(data[now], now_val)
                while now & 1 == 0:
                    now >>= 1
                now -= 1
            else:
                if now >= size:
                    return now - size + 1
                now = (now << 1) + 1

    # __str__()
    #   概要: セグメント木を階層構造のテキストとして整形して返す (デバッグ用)。
    #   入力: なし
    #   出力: str
    #   依存: なし
    def __str__(self):
        ans = ["SegmentTree : "]

        def rec(l, r, p, d):
            if r - l > 1:
                c = (r + l) // 2
                rec(l, c, p * 2, d + 1)
            ans.append("_" + "______" * d + "[{:}, {:}) : {:}".format(l, r, self.data[p]))
            if r - l > 1:
                c = (r + l) // 2
                rec(c, r, p * 2 + 1, d + 1)

        rec(0, self.size, 1, 0)
        return "\n".join(ans)
