# ==============================================================================
# LinkedList (双方向連結リスト・辞書実装)
# ------------------------------------------------------------------------------
# 概要:
#   値そのものをキーとして前後のポインタを辞書 (left, right) で管理する
#   双方向連結リスト。任意の要素の前後への挿入・削除を O(1) で行える。
#
# 収録クラス:
#   - LinkedList
#
# 外部依存: なし (標準組み込みのみ)
#
# 注意点 (前提条件):
#   - 値を辞書キーにするため、要素は「重複なし・ハッシュ可能・None 以外」であること。
# ==============================================================================

class LinkedList:
    # --------------------------------------------------------------------------
    # [クラス] LinkedList
    #
    # 使い方 / 使用例:
    #   ll = LinkedList([1, 2, 3])
    #   ll.append(4)          # 末尾に 4 を追加 -> [1, 2, 3, 4]
    #   ll.append(10, l=2)    # 2 の右に 10 を挿入 -> [1, 2, 10, 3, 4]
    #   ll.appendleft(0)      # 先頭に 0 を追加 -> [0, 1, 2, 10, 3, 4]
    #   ll.appendleft(9, r=3) # 3 の左に 9 を挿入 -> [0, 1, 2, 10, 9, 3, 4]
    #   ll.pop(10)            # 要素 10 を削除 -> [0, 1, 2, 9, 3, 4]
    #   ll.pop()              # 末尾要素 (4) を削除 -> [0, 1, 2, 9, 3]
    #   print(list(ll))       # [0, 1, 2, 9, 3]
    #   print(len(ll))        # 5
    # --------------------------------------------------------------------------

    # __init__(A=None)
    #   概要: 初期配列 A (省略時は空) から双方向連結リストを構築する。O(|A|)
    #   入力: A (sequence / None; 各要素は一意・ハッシュ可能・None 以外)
    #   出力: なし
    #   依存: なし
    def __init__(self, A=None):
        if A is None:
            A = []
        self.head = A[0] if A else None
        self.tail = A[-1] if A else None
        self.len = len(A)
        self.left = {}
        self.right = {}
        if A:
            for i in range(len(A) - 1):
                a = A[i]
                b = A[i + 1]
                self.right[a] = b
                self.left[b] = a
            self.left[self.head] = None
            self.right[self.tail] = None

    # append(v, l=None)
    #   概要: 要素 l の右隣に v を挿入する。l=None のときは末尾に追加。O(1)
    #   入力: v (追加する値, リスト内に未存在), l (挿入位置の左隣要素, 既定: 末尾)
    #   出力: なし
    #   依存: なし
    #   使用例: ll.append(5) / ll.append(5, l=2)
    def append(self, v, l=None):
        if self.len == 0:
            self.left[v] = None
            self.right[v] = None
            self.head = v
            self.tail = v
            self.len = 1
            return

        if l is None:
            l = self.tail
        r = self.right[l]
        self.right[l] = v
        self.right[v] = r
        self.left[v] = l
        if r is not None:
            self.left[r] = v
        else:  # l == self.tail
            self.tail = v

        self.len += 1

    # appendleft(v, r=None)
    #   概要: 要素 r の左隣に v を挿入する。r=None のときは先頭に追加。O(1)
    #   入力: v (追加する値, リスト内に未存在), r (挿入位置の右隣要素, 既定: 先頭)
    #   出力: なし
    #   依存: なし
    #   使用例: ll.appendleft(0) / ll.appendleft(0, r=2)
    def appendleft(self, v, r=None):
        if self.len == 0:
            self.left[v] = None
            self.right[v] = None
            self.head = v
            self.tail = v
            self.len = 1
            return

        if r is None:
            r = self.head
        l = self.left[r]
        self.left[r] = v
        self.left[v] = l
        self.right[v] = r
        if l is not None:
            self.right[l] = v
        else:  # r == self.head
            self.head = v

        self.len += 1

    # pop(v=None)
    #   概要: 指定した要素 v をリストから削除する。v=None のときは末尾要素を削除。O(1)
    #   入力: v (削除する要素; 省略時は self.tail)
    #   出力: なし (元実装の戻り値 None を維持。空リストでの呼び出しは IndexError)
    #   依存: なし
    #   使用例: ll.pop(3) / ll.pop()
    def pop(self, v=None):
        if self.len == 0:
            raise IndexError("pop from empty LinkedList")
        if v is None:
            v = self.tail
        l = self.left[v]
        r = self.right[v]
        if self.head == v:
            self.head = r
        if self.tail == v:
            self.tail = l

        if l is not None:
            self.right[l] = r
        if r is not None:
            self.left[r] = l
        del self.left[v]
        del self.right[v]

        self.len -= 1

    # __list__()
    #   概要: 先頭から末尾までの要素を Python の list として返す。O(N)
    #   入力: なし
    #   出力: list (要素列)
    #   依存: なし (なお組み込み list(ll) は __iter__ を使用する)
    def __list__(self):
        A = []
        now = self.head
        while now is not None:
            A.append(now)
            now = self.right[now]
        return A

    # __str__()
    #   概要: リストの文字列表現を返す。O(N)
    #   入力: なし
    #   出力: str
    #   依存: self.__iter__ (組み込み list(self) 経由)
    def __str__(self):
        return str(list(self))

    # __iter__()
    #   概要: 先頭から末尾へ順に要素を生成するイテレータ。O(N)
    #   入力: なし
    #   出力: generator
    #   依存: なし
    def __iter__(self):
        now = self.head
        while now is not None:
            yield now
            now = self.right[now]

    # __len__()
    #   概要: 現在の要素数を返す。O(1)
    #   入力: なし
    #   出力: int
    #   依存: なし
    def __len__(self):
        return self.len
