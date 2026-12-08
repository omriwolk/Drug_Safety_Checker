"""
============================================================
DATA STRUCTURES AND ALGORITHMS (implemented from scratch)
============================================================

    HashTable        Separate-chaining hash map (str or int keys),
                     polynomial rolling string hash, Fibonacci
                     integer hash, automatic resizing.
    HashSet          Set of unique keys built on HashTable.
    LinkedQueue      FIFO queue built on a singly linked list.
    UndirectedGraph  Weighted undirected graph; each vertex keeps its
                     adjacency list in a HashTable (O(1) edge lookup).
    insertion_sort   Stable, in-place sort for small arrays.
    merge_sort       Stable O(n log n) sort for large arrays.
    binary_search    Search in a sorted array.
    lower_bound      First position >= target in a sorted array.

Python's dict / set / deque / sorted are deliberately NOT used
inside these structures.
"""

from typing import Any, Callable, Iterator, Optional   # type hints only


# ============================================================
# 1. HASH TABLE
# ============================================================

class HashTable:
    """
    Key -> value map using separate chaining.

    Each bucket is None or a list of entries [hash, key, value].
    The hash is stored in the entry so resizing never recomputes it,
    and most non-matching entries are rejected by a cheap integer
    comparison before the key itself is compared.

    Capacity is always a power of two, so the bucket index is
    hash & (capacity - 1) instead of a slower modulo.
    """

    __slots__ = ("_buckets", "_size")   # fixed attributes: less memory per table

    _BASE = 131                         # polynomial string-hash base (odd, > alphabet size)
    _MASK = (1 << 64) - 1               # keeps hashes within 64 bits
    _FIBONACCI = 0x9E3779B97F4A7C15     # 2^64 / golden ratio, spreads integer keys
    _MAX_LOAD_FACTOR = 0.75             # resize when entries > 75% of buckets

    def __init__(self, capacity: int = 8) -> None:
        size = 8                        # minimum number of buckets
        while size < capacity:          # round requested capacity up...
            size <<= 1                  # ...to the next power of two
        self._buckets: list = [None] * size   # all buckets start empty
        self._size = 0                  # number of stored keys

    # ---------------- hashing ----------------

    @staticmethod
    def hash_key(key) -> int:
        """
        str: polynomial rolling hash over the UTF-8 bytes,
             h = (...((b0*B + b1)*B + b2)...) mod 2^64      O(L)
        int: Fibonacci (multiplicative) hashing              O(1)
        A final xor-shift mixes high bits into the low bits,
        because the bucket index uses only the low bits.
        """
        mask = HashTable._MASK          # local variable: faster inside the loop

        if isinstance(key, int):                        # integer key
            h = (key * HashTable._FIBONACCI) & mask     # multiply and keep 64 bits
        elif isinstance(key, str):                      # string key
            h = 0                                       # start value
            base = HashTable._BASE                      # local copy of the base
            for byte in key.encode("utf-8"):            # every byte of the string
                h = (h * base + byte) & mask            # Horner step: h*B + byte
        else:                                           # any other key type
            raise TypeError("HashTable keys must be str or int.")

        return h ^ (h >> 32)            # mix high half into low half

    def _find(self, key) -> Optional[list]:
        h = self.hash_key(key)                              # hash once
        bucket = self._buckets[h & (len(self._buckets) - 1)]  # bucket = low bits of hash
        if bucket is not None:                              # bucket has entries
            for entry in bucket:                            # scan the chain
                if entry[0] == h and entry[1] == key:       # cheap hash check, then key
                    return entry                            # found: return [h, key, value]
        return None                                         # not present

    # ---------------- operations ----------------

    def put(self, key, value) -> bool:
        """Insert or update. Returns True if the key was new."""
        h = self.hash_key(key)                      # hash the key
        index = h & (len(self._buckets) - 1)        # bucket index
        bucket = self._buckets[index]               # current chain (or None)

        if bucket is None:                          # empty bucket
            self._buckets[index] = [[h, key, value]]  # start a new chain
        else:                                       # bucket already has entries
            for entry in bucket:                    # look for the same key
                if entry[0] == h and entry[1] == key:
                    entry[2] = value                # existing key: update value
                    return False                    # not a new key
            bucket.append([h, key, value])          # new key: append to chain

        self._size += 1                             # one more key stored
        if self._size > len(self._buckets) * self._MAX_LOAD_FACTOR:  # too full?
            self._resize(len(self._buckets) * 2)    # double the bucket array
        return True                                 # key was new

    def get(self, key, default: Any = None) -> Any:
        entry = self._find(key)                     # locate the entry
        return default if entry is None else entry[2]  # value or default

    def contains(self, key) -> bool:
        return self._find(key) is not None          # True if the key exists

    def remove(self, key) -> bool:
        """Delete a key. Returns True if it was present."""
        h = self.hash_key(key)                      # hash the key
        index = h & (len(self._buckets) - 1)        # bucket index
        bucket = self._buckets[index]               # chain at that index

        if bucket is None:                          # nothing stored there
            return False

        for position, entry in enumerate(bucket):   # scan chain with positions
            if entry[0] == h and entry[1] == key:   # matching entry
                bucket.pop(position)                # remove it from the chain
                if not bucket:                      # chain became empty
                    self._buckets[index] = None     # free the empty list
                self._size -= 1                     # one key fewer
                return True

        return False                                # key not in chain

    def _resize(self, new_capacity: int) -> None:
        """Rehash every entry into a table of new_capacity buckets."""
        old_buckets = self._buckets                 # keep the old array
        self._buckets = [None] * new_capacity       # new, larger empty array
        mask = new_capacity - 1                     # new index mask

        for bucket in old_buckets:                  # every old chain
            if bucket is None:                      # skip empty buckets
                continue
            for entry in bucket:                    # every entry in the chain
                index = entry[0] & mask             # stored hash: no rehashing needed
                target = self._buckets[index]       # destination chain
                if target is None:
                    self._buckets[index] = [entry]  # first entry in that bucket
                else:
                    target.append(entry)            # add to existing chain

    # ---------------- iteration ----------------

    def items(self) -> Iterator[tuple]:
        for bucket in self._buckets:                # every bucket
            if bucket is not None:                  # with entries
                for entry in bucket:                # every entry
                    yield entry[1], entry[2]        # (key, value)

    def keys(self) -> Iterator:
        for key, _ in self.items():                 # reuse items()
            yield key

    def values(self) -> Iterator:
        for _, value in self.items():               # reuse items()
            yield value

    def __len__(self) -> int:
        return self._size                           # len(table)

    def __contains__(self, key) -> bool:
        return self.contains(key)                   # "key in table"

    def __iter__(self) -> Iterator:
        return self.keys()                          # "for key in table"


# ============================================================
# 2. HASH SET
# ============================================================

class HashSet:
    """Set of unique keys, backed by HashTable."""

    __slots__ = ("_table",)                         # single attribute

    def __init__(self, items=None) -> None:
        self._table = HashTable()                   # keys stored with value True
        if items is not None:                       # optional initial items
            for item in items:
                self.add(item)

    def add(self, item) -> bool:
        """Add an item. Returns True if it was not already present."""
        return self._table.put(item, True)          # put() reports whether it was new

    def contains(self, item) -> bool:
        return self._table.contains(item)           # O(1) average membership

    def remove(self, item) -> bool:
        return self._table.remove(item)             # delete if present

    def __len__(self) -> int:
        return len(self._table)                     # number of items

    def __contains__(self, item) -> bool:
        return self.contains(item)                  # "item in set"

    def __iter__(self) -> Iterator:
        return self._table.keys()                   # iterate items


# ============================================================
# 3. QUEUE (singly linked list)
# ============================================================

class _Node:
    __slots__ = ("value", "next")                   # value + link to next node

    def __init__(self, value) -> None:
        self.value = value                          # stored item
        self.next: Optional["_Node"] = None         # no successor yet


class LinkedQueue:
    """
    FIFO queue. Enqueue at the tail, dequeue at the head: both O(1).
    (A Python list's pop(0) would be O(n), because it shifts elements.)
    """

    __slots__ = ("_head", "_tail", "_size")

    def __init__(self) -> None:
        self._head: Optional[_Node] = None          # first node (next to leave)
        self._tail: Optional[_Node] = None          # last node (most recent)
        self._size = 0                              # number of nodes

    def enqueue(self, value) -> None:
        node = _Node(value)                         # wrap the value in a node
        if self._tail is None:                      # queue was empty
            self._head = node                       # node is also the head
        else:
            self._tail.next = node                  # link after the current tail
        self._tail = node                           # node becomes the new tail
        self._size += 1

    def dequeue(self):
        if self._head is None:                      # nothing to remove
            raise IndexError("dequeue from an empty queue")
        node = self._head                           # take the first node
        self._head = node.next                      # advance the head
        if self._head is None:                      # queue is now empty
            self._tail = None                       # so there is no tail either
        self._size -= 1
        return node.value                           # return the stored item

    def peek(self):
        if self._head is None:
            raise IndexError("peek at an empty queue")
        return self._head.value                     # look without removing

    def is_empty(self) -> bool:
        return self._head is None                   # empty when there is no head

    def __len__(self) -> int:
        return self._size


# ============================================================
# 4. UNDIRECTED WEIGHTED GRAPH
# ============================================================

class UndirectedGraph:
    """
    Undirected weighted graph (adjacency-list representation).

    The vertex -> adjacency-list mapping is a HashTable, and each
    adjacency list is itself a HashTable (neighbour -> edge weight).
    This keeps the O(V + E) space of an adjacency list while giving
    O(1) average edge lookup like an adjacency matrix.

    The 'weight' can be any object (here: a file index or an
    Interaction record carrying its severity).
    """

    __slots__ = ("_adjacency", "_edge_count")

    def __init__(self) -> None:
        self._adjacency = HashTable()               # vertex -> HashTable(neighbour -> weight)
        self._edge_count = 0                        # number of undirected edges

    def _neighbour_table(self, vertex, create: bool) -> Optional[HashTable]:
        table = self._adjacency.get(vertex)         # adjacency list of the vertex
        if table is None and create:                # missing and allowed to create
            table = HashTable()                     # new empty adjacency list
            self._adjacency.put(vertex, table)      # register the vertex
        return table

    def add_vertex(self, vertex) -> None:
        self._neighbour_table(vertex, create=True)  # creates it if missing

    def add_edge(self, u, v, weight: Any = None) -> None:
        """Add (or update) the undirected edge u-v."""
        if self._neighbour_table(u, create=True).put(v, weight):  # u -> v
            self._edge_count += 1                   # count only new edges
        self._neighbour_table(v, create=True).put(u, weight)      # v -> u (undirected)

    def get_edge(self, u, v, default: Any = None) -> Any:
        """Weight of edge u-v, or default if there is no such edge."""
        table = self._adjacency.get(u)              # u's adjacency list
        if table is None:                           # u is not a vertex
            return default
        return table.get(v, default)                # O(1) average lookup of v

    def has_vertex(self, vertex) -> bool:
        return self._adjacency.contains(vertex)

    def neighbours(self, vertex) -> Iterator[tuple]:
        """Yield (neighbour, weight) pairs."""
        table = self._adjacency.get(vertex)
        if table is not None:
            yield from table.items()                # every adjacent vertex

    def degree(self, vertex) -> int:
        table = self._adjacency.get(vertex)
        return 0 if table is None else len(table)   # number of neighbours, O(1)

    def vertices(self) -> Iterator:
        return self._adjacency.keys()               # all vertices

    @property
    def vertex_count(self) -> int:
        return len(self._adjacency)

    @property
    def edge_count(self) -> int:
        return self._edge_count


# ============================================================
# 5. SORTING AND SEARCHING
# ============================================================

def insertion_sort(items: list, before: Callable[[Any, Any], bool]) -> None:
    """
    Stable in-place insertion sort.

    before(a, b) returns True when a must come before b.
    O(n^2) worst case, O(n) when already (nearly) sorted, O(1) extra space.
    Used for small arrays (patients, a prescription's ingredients).
    """
    for i in range(1, len(items)):                  # items[0..i-1] is already sorted
        current = items[i]                          # item to insert
        j = i - 1                                   # start comparing to its left
        while j >= 0 and before(current, items[j]): # strictly before: keeps stability
            items[j + 1] = items[j]                 # shift larger item right
            j -= 1
        items[j + 1] = current                      # drop item into the gap


def merge_sort(items: list, before: Callable[[Any, Any], bool]) -> list:
    """
    Stable merge sort; returns a new sorted list.

    before(a, b) returns True when a must come before b.
    O(n log n) time in all cases, O(n) extra space.
    Used for large arrays (thousands of ingredient names), where
    insertion sort's O(n^2) would be too slow.
    """
    if len(items) <= 1:                             # base case: already sorted
        return list(items)

    middle = len(items) // 2                        # split point
    left = merge_sort(items[:middle], before)       # sort left half recursively
    right = merge_sort(items[middle:], before)      # sort right half recursively

    merged = []                                     # output list
    i = j = 0                                       # read positions in left/right

    while i < len(left) and j < len(right):         # both halves have items
        if before(right[j], left[i]):               # right strictly first...
            merged.append(right[j])                 # ...take from right
            j += 1
        else:                                       # ties go left: stable
            merged.append(left[i])
            i += 1

    merged.extend(left[i:])                         # leftovers of left half
    merged.extend(right[j:])                        # leftovers of right half
    return merged


def binary_search(sorted_items: list, target) -> int:
    """Index of target in an ascending list, or -1. O(log n)."""
    low, high = 0, len(sorted_items) - 1            # search the whole list
    while low <= high:                              # range not empty
        middle = (low + high) // 2                  # middle position
        value = sorted_items[middle]
        if value == target:                         # found
            return middle
        if value < target:                          # target is to the right
            low = middle + 1
        else:                                       # target is to the left
            high = middle - 1
    return -1                                       # not present


def lower_bound(sorted_items: list, target) -> int:
    """
    Index of the first item >= target in an ascending list
    (len(sorted_items) if none). Binary search, O(log n).
    """
    low, high = 0, len(sorted_items)                # half-open range [low, high)
    while low < high:                               # range not empty
        middle = (low + high) // 2
        if sorted_items[middle] < target:           # answer is right of middle
            low = middle + 1
        else:                                       # middle could be the answer
            high = middle
    return low                                      # first position >= target