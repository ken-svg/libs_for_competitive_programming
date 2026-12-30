# ==============================================================================
# UnionFind / WeightedUnionFind / PartiallyPersistentUnionFind
# ------------------------------------------------------------------------------
# 概要:
#   素集合データ構造 (Disjoint Set Union) 3種類を収録。
#   すべて 0-indexed (頂点番号 0 <= x < n)。
#
# 収録クラス:
#   - UnionFind                   : 標準の Union-Find (経路圧縮 + ランク結合)
#   - WeightedUnionFind           : ポテンシャル (重み差) 付き Union-Find (群に対応)
#   - PartiallyPersistentUnionFind: 部分永続 Union-Find (過去時刻 t の状態照会に対応)
#
# 外部依存: なし (標準組み込みのみ)

class UnionFind:
    # --------------------------------------------------------------------------
    # [クラス] UnionFind (標準版)
    #
    # 使い方 / 使用例:
    #   uf = UnionFind(5)
    #   uf.merge(0, 1)    # True (0 と 1 を結合)
    #   uf.same(0, 1)     # True
    #   uf.size(0)        # 2
    #   uf.find(1)        # 0 と 1 の代表元 (root)
    # --------------------------------------------------------------------------

    # __init__(n)
    #   入力: n (int, 頂点数)
    #   出力: なし
    #   依存: なし
    def __init__(self, n):
        self.parent = [-1] * n  # 根では (-成分サイズ), それ以外では親頂点番号
        self.rank = [0] * n     # 木の深さの上限

    # find(x)
    #   概要: 頂点 x が属する連結成分の根を返す (経路圧縮あり)。償却 O(α(n))
    #   入力: x (int, 0 <= x < n)
    #   出力: int (根の頂点番号)
    #   依存: なし
    def find(self, x):
        par = self.parent
        root = x
        while par[root] >= 0:
            root = par[root]
        while par[x] >= 0:
            nxt = par[x]
            par[x] = root
            x = nxt
        return root

    # same(x, y)
    #   概要: 頂点 x と y が同じ連結成分に属するかを判定する。償却 O(α(n))
    #   入力: x (int), y (int)
    #   出力: bool
    #   依存: self.find
    def same(self, x, y):
        return self.find(x) == self.find(y)

    # merge(x, y)
    #   概要: 頂点 x と y の連結成分を結合する。償却 O(α(n))
    #   入力: x (int), y (int)
    #   出力: bool (新しく結合されたら True、既に同じ成分なら False)
    #   依存: self.find
    def merge(self, x, y):
        find = self.find
        x = find(x)
        y = find(y)
        if x == y:
            return False
        rank = self.rank
        par = self.parent
        if rank[x] > rank[y]:
            x, y = y, x
        par[y] += par[x]
        par[x] = y
        if rank[x] == rank[y]:
            rank[y] += 1
        return True

    # size(x)
    #   概要: 頂点 x を含む連結成分の頂点数を返す。償却 O(α(n))
    #   入力: x (int)
    #   出力: int (成分サイズ)
    #   依存: self.find
    def size(self, x):
        return -self.parent[self.find(x)]


class WeightedUnionFind:
    # --------------------------------------------------------------------------
    # [クラス] WeightedUnionFind (重み付き / ポテンシャル付き Union-Find)
    #
    # 関係式の定義:
    #   weight[y] = op(weight[x], w)
    #   (加算のときは weight[y] = weight[x] + w、すなわち weight[y] - weight[x] = w)
    #   非可換群 (置換・可逆行列など) でも正しく動作する。
    #
    # 使い方 / 使用例:
    #   wuf = WeightedUnionFind(4)
    #   wuf.merge(0, 1, 5)        # weight[1] = weight[0] + 5 -> True
    #   wuf.merge(1, 2, 3)        # weight[2] = weight[1] + 3 -> True
    #   wuf.contradict(0, 2, 8)   # False (矛盾なし)
    #   wuf.contradict(0, 2, 7)   # True  (矛盾あり)
    #   root, dw = wuf.find(2)    # weight[2] = weight[root] + dw
    #   wuf.size(0)               # 3
    # --------------------------------------------------------------------------

    # __init__(n, op, inv_op, ie)
    #   入力:
    #     n      : int (頂点数)
    #     op     : callable(a, b) -> c (群の二項演算, 既定: 加算)
    #     inv_op : callable(a) -> a^-1 (逆元関数, 既定: 符号反転)
    #     ie     : 単位元 (既定: 0)
    #   出力: なし
    #   依存: なし
    def __init__(self, n, op=lambda x, y: x + y, inv_op=lambda x: -x, ie=0):
        self.parent = [-1] * n
        self.rank = [0] * n
        self.op = op
        self.inv_op = inv_op
        self.ie = ie
        self.weight_dif = [ie] * n  # 自分 = op(親, weight_dif[自分])

    # find(x)
    #   概要: x の根 root と、weight[x] = op(weight[root], dw) となる dw を返す。
    #   入力: x (int, 0 <= x < n)
    #   出力: tuple (root, dw)
    #   依存: self.op, self.ie
    def find(self, x):
        par = self.parent
        op = self.op
        ie = self.ie
        weight_dif = self.weight_dif
        if par[x] < 0:
            return x, ie
        y, dw = self.find(par[x])
        # weight[x] = op(weight[par[x]], weight_dif[x])
        #           = op(op(weight[y], dw), weight_dif[x])
        #           = op(weight[y], op(dw, weight_dif[x]))
        dw = op(dw, weight_dif[x])
        par[x] = y
        weight_dif[x] = dw
        return y, dw

    # same(x, y)
    #   概要: x と y が同じ連結成分に属するか判定する。
    #   入力: x (int), y (int)
    #   出力: bool
    #   依存: self.find
    def same(self, x, y):
        return self.find(x)[0] == self.find(y)[0]

    # contradict(x, y, w)
    #   概要: weight[y] = op(weight[x], w) が既存の情報と矛盾するか判定する。
    #   入力: x (int), y (int), w (重み差)
    #   出力: bool (矛盾すれば True、矛盾なければ False)
    #   依存: self.find, self.op
    def contradict(self, x, y, w):
        px, dwx = self.find(x)
        py, dwy = self.find(y)
        if px != py or dwy == self.op(dwx, w):
            return False
        return True

    # merge(x, y, w)
    #   概要: weight[y] = op(weight[x], w) となるよう x と y の成分を結合する。
    #         既に同じ成分の場合は何もせず False を返す (矛盾チェックは contradict を使用)。
    #   入力: x (int), y (int), w (重み差)
    #   出力: bool (新しく結合されたら True、既に同じ成分なら False)
    #   依存: self.find, self.op, self.inv_op
    def merge(self, x, y, w):
        find = self.find
        op = self.op
        inv_op = self.inv_op
        x, dwx = find(x)
        y, dwy = find(y)
        if x == y:
            return False
        w = op(op(dwx, w), inv_op(dwy))
        rank = self.rank
        par = self.parent
        if rank[y] > rank[x]:
            x, y = y, x
            w = inv_op(w)
        par[x] += par[y]
        par[y] = x
        self.weight_dif[y] = w
        if rank[x] == rank[y]:
            rank[x] += 1
        return True

    # size(x)
    #   概要: 頂点 x を含む連結成分の頂点数を返す。
    #   入力: x (int)
    #   出力: int (成分サイズ)
    #   依存: self.find
    def size(self, x):
        return -self.parent[self.find(x)[0]]


class PartiallyPersistentUnionFind:
    # --------------------------------------------------------------------------
    # [クラス] PartiallyPersistentUnionFind (部分永続 Union-Find)
    #
    # 概要:
    #   過去のある時刻 t における連結成分の代表元やサイズを O(log N) で照会できる。
    #   初期時刻は 0。merge が実際に成分を結合したときのみ time_now が 1 進む。
    #   (既に同じ成分だった merge では時刻は進まない)
    #
    # 使い方 / 使用例:
    #   ppuf = PartiallyPersistentUnionFind(4)
    #   ppuf.merge(0, 1)  # True (time_now: 0 -> 1)
    #   ppuf.merge(1, 2)  # True (time_now: 1 -> 2)
    #   ppuf.find(0, 1) == ppuf.find(2, 1)  # False (時刻1では未連結)
    #   ppuf.find(0, 2) == ppuf.find(2, 2)  # True  (時刻2では連結)
    #   ppuf.size(0, 1)   # 2
    #   ppuf.size(0, 2)   # 3
    # --------------------------------------------------------------------------

    # __init__(N)
    #   入力: N (int, 頂点数)
    #   出力: なし
    #   依存: なし
    def __init__(self, N):
        self.N = N
        self.par = [-1] * N           # 根なら -1、そうでなければ [親頂点, 結合直前の時刻]
        self.num = [[1] for _ in range(N)]
        self.num_ver = [[0] for _ in range(N)]
        self.rank = [0] * N
        self.time_now = 0             # 初期時刻は 0

    # find_now(x)
    #   概要: 現時点 (self.time_now) での x の根を返す。O(log N)
    #   入力: x (int, 0 <= x < N)
    #   出力: int (根の頂点番号)
    #   依存: なし
    def find_now(self, x):
        par = self.par
        p = x
        while par[p] != -1:
            p, _ = par[p]
        return p

    # find(x, t)
    #   概要: 時刻 t における x の根を返す。O(log N)
    #   入力: x (int, 0 <= x < N), t (int, 0 <= t <= time_now)
    #   出力: int (時刻 t での根の頂点番号)
    #   依存: なし
    def find(self, x, t):
        par = self.par
        p = x
        while par[p] != -1:
            pp, tp = par[p]
            if tp >= t:
                break
            p = pp
        return p

    # merge(x, y)
    #   概要: 現時点の x と y の成分を結合し、実際に結合された場合のみ時刻を 1 進める。O(log N)
    #   入力: x (int), y (int)
    #   出力: bool (新しく結合され時刻が進んだら True、既に同じ成分なら False)
    #   依存: self.find_now
    def merge(self, x, y):
        par = self.par
        rank = self.rank

        x = self.find_now(x)
        y = self.find_now(y)
        if x == y:
            return False

        rx, ry = rank[x], rank[y]
        if rx > ry:
            x, y = y, x
            rx, ry = ry, rx

        par[x] = [y, self.time_now]
        self.time_now += 1
        if rx == ry:
            rank[y] = ry + 1

        num_new = self.num[x][-1] + self.num[y][-1]
        self.num_ver[y].append(self.time_now)
        self.num[y].append(num_new)

        return True

    # size(x, t)
    #   概要: 時刻 t において x を含む連結成分の頂点数を返す。O(log N)
    #   入力: x (int, 0 <= x < N), t (int, 0 <= t <= time_now)
    #   出力: int (成分サイズ; t が範囲外の場合は False)
    #   依存: self.find
    def size(self, x, t):
        if not (0 <= t <= self.time_now):
            return False
        x = self.find(x, t)
        num_ver_x = self.num_ver[x]

        lt = 0
        rt = len(num_ver_x)
        while rt - lt > 1:
            ct = (rt + lt) // 2
            if num_ver_x[ct] > t:
                rt = ct
            else:
                lt = ct

        return self.num[x][lt]
