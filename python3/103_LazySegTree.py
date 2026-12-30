# ==============================================================================
# LazySegTree (非再帰・遅延評価セグメント木)
# ------------------------------------------------------------------------------
# 概要:
#   作用付きモノイドに対して、区間作用 (action)・区間集約 (apply)・
#   セグ木上の二分探索 (bisect / bisect_r) をすべて O(log N) で処理する。
#   入出力の添字はすべて 0-indexed、区間は半開区間 [l, r)。
#
# 収録クラス:
#   - LazySegTree
#
# 外部依存: なし (標準組み込みのみ)
# ==============================================================================


class LazySegTree:
    # --------------------------------------------------------------------------
    # [クラス] LazySegTree (0-indexed 非再帰遅延セグメント木)
    #
    # 演算の定義 (重要: 合成順序に注意):
    #   - op(x, y)   : データ同士の二項演算 (単位元 ie)
    #   - act(x, f)  : データ x に作用 f を適用した結果
    #   - cp(f, g)   : 先に作用 f を適用し、次に作用 g を適用する合成作用
    #                  すなわち act(act(x, f), g) == act(x, cp(f, g))
    #   - ic         : 作用の恒等元 (act(x, ic) == x)
    #
    # 使い方 / 使用例:
    #   # 例: 区間加算 + 区間最小値
    #   lst = LazySegTree(
    #       n=5,
    #       op=min, ie=10**18,
    #       cp=lambda f, g: f + g, ic=0,
    #       act=lambda x, f: x + f
    #   )
    #   lst.construct([5, 3, 4, 1, 2])
    #   lst.action(1, 4, 10)               # [1, 4) に +10 -> [5, 13, 14, 11, 2]
    #   lst.apply(0, 4)                    # min(5, 13, 14, 11) -> 5
    #   lst.bisect(lambda x: x >= 5, 0)    # 4
    #   lst.bisect_r(lambda x: x >= 5, 4)  # 0
    # --------------------------------------------------------------------------

    # __init__(n, op, ie, cp, ic, act)
    #   入力:
    #     n   : int (要素数, >= 0)
    #     op  : callable(x, y) -> z (データ演算)
    #     ie  : op の単位元
    #     cp  : callable(f, g) -> h (作用の合成: f の後に g を適用)
    #     ic  : 作用の恒等元
    #     act : callable(x, f) -> y (データ x への作用 f の適用)
    #   出力: なし
    #   依存: なし
    def __init__(self, n, op, ie, cp, ic, act):
        self.n = n
        self.size = 1 << (n - 1).bit_length() if n > 0 else 1
        self.op = op
        self.ie = ie
        self.data = [ie] * (2 * self.size)
        self.cp = cp
        self.ic = ic
        self.act = act
        self.lazy = [ic] * self.size

    # construct(A)
    #   概要: 初期配列 A から遅延セグメント木を O(N) で構築する (遅延タグもリセット)。
    #   入力: A (list / sequence; 長さが n を超える場合は先頭 n 要素を使用)
    #   出力: なし
    #   依存: self.op, self.ie, self.ic
    #   使用例: lst.construct([1, 2, 3, 4, 5])
    def construct(self, A):
        n = min(self.n, len(A))
        size = self.size
        op = self.op
        ie = self.ie
        data = self.data
        self.lazy = [self.ic] * size
        data[size : size + n] = A[:n]
        if n < size:
            data[size + n : 2 * size] = [ie] * (size - n)
        for i in range(size - 1, 0, -1):
            j = i << 1
            data[i] = op(data[j], data[j + 1])

    # _push(now) [内部関数]
    #   概要: ノード now に溜まった遅延作用を左右の子へ 1 段伝播させる。O(1)
    #   入力: now (int, 1 <= now < self.size)
    #   出力: なし
    #   依存: self.act, self.cp, self.ic
    def _push(self, now):
        lazy_now = self.lazy[now]
        if lazy_now == self.ic:
            return
        lazy = self.lazy
        data = self.data
        cp = self.cp
        act = self.act

        des = now << 1
        data[des] = act(data[des], lazy_now)
        data[des + 1] = act(data[des + 1], lazy_now)
        if des < self.size:
            lazy[des] = cp(lazy[des], lazy_now)
            lazy[des + 1] = cp(lazy[des + 1], lazy_now)
        lazy[now] = self.ic

    # _pop(now) [内部関数]
    #   概要: 左右の子の値からノード now の data を再計算する。O(1)
    #   入力: now (int, 1 <= now < self.size)
    #   出力: なし
    #   依存: self.op
    def _pop(self, now):
        data = self.data
        data[now] = self.op(data[now << 1], data[(now << 1) + 1])

    # _upd(now, x) [内部関数]
    #   概要: ノード now に作用 x を適用し、内部ノードなら lazy に合成する。O(1)
    #   入力: now (int, 1 <= now < 2*self.size), x (作用)
    #   出力: なし
    #   依存: self.act, self.cp
    def _upd(self, now, x):
        self.data[now] = self.act(self.data[now], x)
        if now < self.size:
            self.lazy[now] = self.cp(self.lazy[now], x)

    # action(l, r, x)
    #   概要: 半開区間 [l, r) (0-indexed) の全要素に作用 x を適用する。O(log N)
    #   入力: l (int), r (int), x (作用; l >= r のときは何もしない)
    #   出力: なし
    #   依存: self._push, self._upd, self._pop
    #   使用例: lst.action(1, 4, 10)
    def action(self, l, r, x):
        if l >= r:
            return
        _push = self._push
        row_num = self.size.bit_length()
        l += self.size
        r += self.size

        # 1. 伝播 (トップダウン)
        l_now = 1
        r_now = 2
        for d in range(row_num - 1):
            sft = row_num - 1 - d
            if l != l_now << sft:
                _push(l_now)
            if r != r_now << sft:
                _push(r_now - 1)
            l_now <<= 1
            r_now <<= 1
            if (l >> (sft - 1)) != l_now:
                l_now += 1
            if ((r - 1) >> (sft - 1)) != r_now - 1:
                r_now -= 1

        # 2. 作用 (ボトムアップ)
        _pop = self._pop
        _upd = self._upd
        l2 = l
        r2 = r
        while l2 < r2:
            if l2 & 1:
                _upd(l2, x)
                l2 += 1
            if r2 & 1:
                _upd(r2 - 1, x)
                r2 -= 1
            l2 >>= 1
            r2 >>= 1

        # 3. 祖先ノードの再計算
        for d in range(row_num - 2, -1, -1):
            sft = row_num - 1 - d
            if l != (l >> sft) << sft:
                _pop(l >> sft)
            if r != (r >> sft) << sft:
                _pop((r - 1) >> sft)

    # apply(l, r)
    #   概要: 半開区間 [l, r) (0-indexed) の集約結果を返す。O(log N)
    #   入力: l (int), r (int) (l >= r の空区間では単位元 self.ie を返す)
    #   出力: 区間 [l, r) の演算結果
    #   依存: self._push, self.op, self.ie
    #   使用例: lst.apply(0, 5)
    def apply(self, l, r):
        if l >= r:
            return self.ie
        _push = self._push
        row_num = self.size.bit_length()
        l += self.size
        r += self.size

        # 1. 伝播 (トップダウン)
        l_now = 1
        r_now = 2
        for d in range(row_num - 1):
            sft = row_num - 1 - d
            if l != l_now << sft:
                _push(l_now)
            if r != r_now << sft:
                _push(r_now - 1)
            l_now <<= 1
            r_now <<= 1
            if (l >> (sft - 1)) != l_now:
                l_now += 1
            if ((r - 1) >> (sft - 1)) != r_now - 1:
                r_now -= 1

        # 2. 集約 (ボトムアップ)
        op = self.op
        data = self.data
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
    #     - cond(apply(l, r)) が r について単調
    #     - cond(self.ie) == True
    #   入力: cond (callable(val) -> bool), l (int, 左端, 既定: 0)
    #   出力: int (最大の r)
    #   依存: self.apply, self._push, self.op, self.ie
    #   使用例: lst.bisect(lambda x: x >= 5, l=0)
    def bisect(self, cond, l=0):
        v = self.apply(l, self.size)
        if cond(v):
            return self.n

        size = self.size
        op = self.op
        data = self.data
        _push = self._push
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
                _push(now)
                now <<= 1

    # bisect_r(cond, r=None)
    #   概要: cond(apply(l, r)) が True となる最小の l (0 <= l <= r) を返す。O(log N)
    #   前提:
    #     - cond(apply(l, r)) が l について単調
    #     - cond(self.ie) == True
    #   入力: cond (callable(val) -> bool), r (int, 右端, 省略時は self.n)
    #   出力: int (最小の l)
    #   依存: self.apply, self._push, self.op, self.ie
    #   使用例: lst.bisect_r(lambda x: x >= 5, r=5)
    def bisect_r(self, cond, r=None):
        if r is None:
            r = self.n
        v = self.apply(0, r)
        if cond(v):
            return 0

        size = self.size
        op = self.op
        data = self.data
        _push = self._push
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
                _push(now)
                now = (now << 1) + 1

    # __str__()
    #   概要: 遅延セグメント木の状態 (値と未伝播の遅延作用) をテキスト出力 (デバッグ用)。
    #   入力: なし
    #   出力: str
    #   依存: なし
    def __str__(self):
        ans = ["LazySegmentTree : "]

        def rec(l, r, p, d):
            if r - l > 1:
                c = (r + l) // 2
                rec(l, c, p * 2, d + 1)
            if p < self.size and self.lazy[p] != self.ic:
                ans.append(
                    "_" + "______" * d + "[{:}, {:}) : {:} (act:{:})".format(l, r, self.data[p], self.lazy[p])
                )
            else:
                ans.append("_" + "______" * d + "[{:}, {:}) : {:}".format(l, r, self.data[p]))
            if r - l > 1:
                c = (r + l) // 2
                rec(c, r, p * 2 + 1, d + 1)

        rec(0, self.size, 1, 0)
        return "\n".join(ans)
