# ==============================================================================
# BitVector / WaveletMatrix
# ------------------------------------------------------------------------------
# 概要:
#   非負整数列に対する区間 k 番目最小値 (quantile)・区間内の値域個数 (rangefreq)・
#   出現回数 (rank)・k 回目の出現位置 (select) を O(log(max A)) で処理する。
#   ※ すべての区間・位置は 0-indexed の「閉区間 [s, e] / [0, pos]」である点に注意。
#
# 収録クラス:
#   - BitVector     : 0/1 配列に対する rank / select を O(1) で処理
#   - WaveletMatrix : 非負整数列に対する各種クエリを処理 (BitVector に依存)
#
# 外部依存: collections.defaultdict
# 参考例: https://atcoder.jp/contests/abc324/submissions/46641103
# ==============================================================================

from collections import defaultdict as dft


class BitVector:
    # --------------------------------------------------------------------------
    # [クラス] BitVector (0/1 列の rank / select)
    #
    # 使い方 / 使用例:
    #   bv = BitVector([0, 1, 1, 0, 1])
    #   bv.rank(1, 3)   # A[0..3] に含まれる 1 の個数 -> 2
    #   bv.rank(0, 3)   # A[0..3] に含まれる 0 の個数 -> 2
    #   bv.select(1, 3) # 3番目 (1-indexed) の 1 の位置 -> 4
    #   bv.select(0, 5) # 存在しない -> None
    # --------------------------------------------------------------------------

    # __init__(A)
    #   入力: A (0 または 1 からなる sequence)
    #   出力: なし
    #   依存: なし
    def __init__(self, A):
        self.len_A = len(A)
        self.R1 = R1 = [0]
        self.S0 = S0 = []
        self.S1 = S1 = []
        for i, a in enumerate(A):
            if a == 0:
                S0.append(i)
                R1.append(R1[-1])
            else:
                S1.append(i)
                R1.append(R1[-1] + 1)

    # rank(target, pos)
    #   概要: 閉区間 A[0..pos] (pos を含む) に含まれる target (0 or 1) の個数を返す。O(1)
    #   入力: target (0 or 1), pos (int; pos < 0 なら 0)
    #   出力: int (個数)
    #   依存: なし
    def rank(self, target, pos):
        if pos < 0 or self.len_A == 0:
            return 0
        if pos >= self.len_A:
            pos = self.len_A - 1
        if target:
            return self.R1[pos + 1]
        return pos + 1 - self.R1[pos + 1]

    # select(target, num)
    #   概要: num 番目 (1-indexed) に出現する target (0 or 1) の 0-indexed 位置を返す。O(1)
    #   入力: target (0 or 1), num (int, 1-indexed)
    #   出力: int (位置; 存在しないまたは num <= 0 の場合は None)
    #   依存: なし
    def select(self, target, num):
        if num <= 0:
            return None
        if target:
            if num > len(self.S1):
                return None
            return self.S1[num - 1]
        if num > len(self.S0):
            return None
        return self.S0[num - 1]


class WaveletMatrix:
    # --------------------------------------------------------------------------
    # [クラス] WaveletMatrix (非負整数列向け・メモリより簡潔さ優先の実装)
    #
    # 依存: BitVector, collections.defaultdict
    #
    # 使い方 / 使用例:
    #   wm = WaveletMatrix([3, 1, 4, 1, 5, 9, 2, 6])
    #   wm[2]                    # 元の配列の 2 番目 -> 4
    #   wm.rank(1, 4)            # A[0..4] の 1 の個数 -> 2
    #   wm.select(1, 2)          # 2番目の 1 の位置 -> 3
    #   wm.quantile(1, 5, 2)     # A[1..5] = [1,4,1,5,9] で 2番目に小さい値 -> 1
    #   wm.lowerfreq(1, 5, 5)    # A[1..5] で 5 未満の個数 -> 3 (1, 4, 1)
    #   wm.rangefreq(1, 5, 2, 6) # A[1..5] で 2 <= a < 6 の個数 -> 2 (4, 5)
    #
    # 注意点:
    #   - 配列 A の要素はすべて非負整数 (a >= 0) であること。
    #   - 添字の区間 [s, e] や [0, pos] はすべて 0-indexed の「閉区間」。
    #   - k (quantile) と num (select) は 1-indexed。
    # --------------------------------------------------------------------------

    # __init__(A)
    #   概要: 非負整数列 A から Wavelet Matrix を構築する。O(N log(max A))
    #   入力: A (非負整数の sequence)
    #   出力: なし
    #   依存: BitVector, collections.defaultdict
    def __init__(self, A):
        self.len_A = len(A)
        self.A0 = [a for a in A]
        self.BV = BV = []
        self.TH = TH = []
        if not A:
            self.sigma = 0
            self.A_sorted = []
            self.A_sorted_pos = dft(int)
            return

        self.sigma = max(1, max(A).bit_length())
        cur = self.A0
        for b in range(self.sigma - 1, -1, -1):
            B_now = [(a >> b) & 1 for a in cur]
            A_next_0 = []
            A_next_1 = []
            for a, bit in zip(cur, B_now):
                if bit:
                    A_next_1.append(a)
                else:
                    A_next_0.append(a)

            BV.append(BitVector(B_now))
            TH.append(len(A_next_0))
            cur = A_next_0 + A_next_1

        self.A_sorted = [a for a in cur]
        self.A_sorted_pos = A_sorted_pos = dft(int)
        for i, a in enumerate(cur):
            if a in A_sorted_pos:
                continue
            A_sorted_pos[a] = i

    # __getitem__(i)
    #   概要: 元の配列の i 番目 (0-indexed) の要素を返す。O(1)
    #   入力: i (int)
    #   出力: int (A[i])
    #   依存: なし
    def __getitem__(self, i):
        return self.A0[i]

    # rank(target, pos)
    #   概要: 閉区間 A[0..pos] に含まれる target の個数を返す。O(log(max A))
    #   入力: target (int), pos (int, 0-indexed 閉区間右端; pos < 0 なら 0)
    #   出力: int (出現回数)
    #   依存: BitVector.rank
    def rank(self, target, pos):
        if target not in self.A_sorted_pos or pos < 0 or self.len_A == 0:
            return 0
        if pos >= self.len_A:
            pos = self.len_A - 1
        i = 0
        BV = self.BV
        TH = self.TH
        for b in range(self.sigma - 1, -1, -1):
            t = (target >> b) & 1
            pos = TH[i] * t + BV[i].rank(t, pos) - 1
            i += 1
        return pos - self.A_sorted_pos[target] + 1

    # select(target, num)
    #   概要: num 番目 (1-indexed) に出現する target の 0-indexed 位置を返す。O(log(max A))
    #   入力: target (int), num (int, 1-indexed)
    #   出力: int (位置; 存在しない場合は -1)
    #   依存: BitVector.select
    def select(self, target, num):
        if num <= 0 or target not in self.A_sorted_pos:
            return -1
        pos = self.A_sorted_pos[target] + num - 1
        if pos >= self.len_A or self.A_sorted[pos] != target:
            return -1
        BV = self.BV
        TH = self.TH
        i = -1
        for b in range(self.sigma):
            if pos is None or pos >= self.len_A:
                return -1
            t = (target >> b) & 1
            pos = BV[i].select(t, pos - TH[i] * t + 1)
            i -= 1
        if pos is None or pos >= self.len_A or self.A0[pos] != target:
            return -1
        return pos

    # quantile(s, e, k)
    #   概要: 閉区間 A[s..e] の中で k 番目 (1-indexed) に小さい値を返す。O(log(max A))
    #   入力: s (int, 左端), e (int, 右端, 含む), k (int, 1 <= k <= e - s + 1)
    #   出力: int (k 番目に小さい値; 範囲外の場合は None)
    #   依存: BitVector.rank
    def quantile(self, s, e, k):
        if self.len_A == 0 or s < 0 or e >= self.len_A or not (0 < k <= e - s + 1):
            return None
        pos_l = s - 1
        pos_r = e
        BV = self.BV
        TH = self.TH
        k -= 1
        i = 0
        for b in range(self.sigma - 1, -1, -1):
            c0 = BV[i].rank(0, pos_r) - BV[i].rank(0, pos_l)
            if k >= c0:
                k -= c0
                t = 1
            else:
                t = 0
            pos_l = TH[i] * t + BV[i].rank(t, pos_l) - 1
            pos_r = TH[i] * t + BV[i].rank(t, pos_r) - 1
            i += 1
        return self.A_sorted[pos_l + k + 1]

    # lowerfreq(s, e, y)
    #   概要: 閉区間 A[s..e] に含まれる「y 未満 (< y)」の要素数を返す。O(log(max A))
    #   入力: s (int, 左端), e (int, 右端, 含む), y (int, 上限値・含まない)
    #   出力: int (個数)
    #   依存: BitVector.rank
    def lowerfreq(self, s, e, y):
        if self.len_A == 0 or y <= 0:
            return 0
        if s < 0:
            s = 0
        if e >= self.len_A:
            e = self.len_A - 1
        if s > e:
            return 0
        if y >= 1 << self.sigma:
            return e - s + 1
        pos_l = s - 1
        pos_r = e
        i = 0
        BV = self.BV
        TH = self.TH
        ans = 0
        for b in range(self.sigma - 1, -1, -1):
            t = (y >> b) & 1
            if t:
                ans += BV[i].rank(0, pos_r) - BV[i].rank(0, pos_l)
            pos_l = TH[i] * t + BV[i].rank(t, pos_l) - 1
            pos_r = TH[i] * t + BV[i].rank(t, pos_r) - 1
            i += 1
        return ans

    # rangefreq(s, e, x, y)
    #   概要: 閉区間 A[s..e] に含まれる「x 以上 y 未満 (x <= a < y)」の要素数を返す。O(log(max A))
    #   入力: s (int, 左端), e (int, 右端, 含む), x (int, 下限・含む), y (int, 上限・含まない)
    #   出力: int (個数)
    #   依存: self.lowerfreq
    def rangefreq(self, s, e, x, y):
        if x >= y:
            return 0
        return self.lowerfreq(s, e, y) - self.lowerfreq(s, e, x)
