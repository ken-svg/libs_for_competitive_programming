# ==============================================================================
# Sparse_Table (Disjoint Sparse Table)
# ------------------------------------------------------------------------------
# 概要:
#   静的配列に対する半群演算 (結合律を満たす任意の二項演算 op; 冪等性不要)
#   の区間クエリ [l, r) を、前計算 O(N log N) / クエリ O(1) で処理する。
#
# 収録クラス:
#   - Sparse_Table
#
# 外部依存: なし (標準組み込みのみ)
# ==============================================================================

class Sparse_Table:
    # --------------------------------------------------------------------------
    # [クラス] Sparse_Table (Disjoint Sparse Table)
    #
    # 使い方 / 使用例:
    #   # 例1: 区間最小値 (デフォルト op=min)
    #   st = Sparse_Table([3, 1, 4, 1, 5, 9])
    #   ans = st.apply(1, 5)  # min([1, 4, 1, 5]) -> 1
    #
    #   # 例2: 非可換・非冪等な半群演算 (文字列結合や行列積など)
    #   st_s = Sparse_Table(["a", "b", "c", "d"], op=lambda x, y: x + y)
    #   s = st_s.apply(1, 4)  # "bcd"
    #
    # 注意点:
    #   - 0-indexed、半開区間 [l, r)
    #   - 静的配列専用 (後から要素を更新することはできない)
    #   - op は結合律 op(op(a, b), c) == op(a, op(b, c)) を満たす必要がある
    # --------------------------------------------------------------------------

    # __init__(A, op=min)
    #   概要: 配列 A と半群演算 op から Disjoint Sparse Table を構築する。O(N log N)
    #   入力:
    #     A  : list / sequence (元配列)
    #     op : callable(x, y) -> z (結合律を満たす二項演算, 既定: min)
    #   出力: なし
    #   依存: なし
    def __init__(self, A, op=min):
        self.A = list(A)
        self.op = op
        n = len(self.A)
        if n == 0:
            self.N = 0
            self.V = []
            return
        self.N = N = 1 << (n - 1).bit_length()
        V = self.A + [None] * (N - n)
        step = 4
        while step <= N:
            half = step >> 1
            D = V[:N]
            for section in range(0, n, step):
                section_half = section | half
                if section_half >= n:
                    break
                # 左半分: section_half - 1 から section へ向かって後ろ向きに累積
                for i in range(section_half - 2, section - 1, -1):
                    D[i] = op(D[i], D[i + 1])
                # 右半分: section_half から min(section + step, n) - 1 へ前向きに累積
                end = section + step
                if end > n:
                    end = n
                for i in range(section_half + 1, end):
                    D[i] = op(D[i - 1], D[i])
            V.extend(D)
            step <<= 1
        self.V = V

    # apply(l, r)
    #   概要: 半開区間 [l, r) (0-indexed) の演算結果を返す。O(1)
    #   入力: l (int), r (int) (0 <= l <= r <= len(A))
    #   出力: 区間 [l, r) の演算結果 (l >= r の空区間のときは None)
    #   依存: self.op
    #   使用例: st.apply(0, 3)  # A[0], A[1], A[2] の演算結果
    def apply(self, l, r):
        r -= 1
        if l > r:
            return None
        if l == r:
            return self.A[l]
        c = (l ^ r).bit_length() - 1
        return self.op(self.V[(c * self.N) | l], self.V[(c * self.N) | r])
