from __future__ import annotations

import functools
import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

from pysat.card import CardEnc, EncType
from pysat.formula import CNF, IDPool

from prime_powers import get_prime_powers


@functools.lru_cache(maxsize=64)
def _round_robin_pairs(ell: int) -> tuple[tuple[int, int], ...]:
    """Deterministic ordering of all 2-subsets of [0..ell-1]."""
    if ell < 2:
        return tuple()

    dummy = -1
    vertices = list(range(ell))
    if ell % 2 == 1:
        vertices.append(dummy)

    n = len(vertices)
    rounds = n - 1
    pairs: List[Tuple[int, int]] = []
    arr = vertices[:]

    for _ in range(rounds):
        half = n // 2
        for i in range(half):
            a = arr[i]
            b = arr[n - 1 - i]
            if a == dummy or b == dummy:
                continue
            if a < b:
                pairs.append((a, b))
            else:
                pairs.append((b, a))

        arr = [arr[0], arr[-1], *arr[1:-1]]

    expected = ell * (ell - 1) // 2
    assert len(pairs) == expected
    return tuple(pairs)


@functools.lru_cache(maxsize=64)
def _next_prime_power(x: int) -> int:
    prime_powers = get_prime_powers()
    lo = 0
    hi = len(prime_powers) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if prime_powers[mid] < x:
            lo = mid + 1
        else:
            hi = mid - 1
    return prime_powers[lo]


@functools.lru_cache(maxsize=64)
def _pair_cover_free_family(m: int) -> tuple[int, int, List[List[int]], Dict[int, List[int]]]:
    """
    Legacy k=2 family: distinct pairs over [ell].
    """
    if m <= 0:
        return 2, 2, [], {0: [], 1: []}

    ell = 2
    while ell * (ell - 1) // 2 < m:
        ell += 1

    chosen = _round_robin_pairs(ell)[:m]
    h_sets: List[List[int]] = []
    h_inv: Dict[int, List[int]] = {p: [] for p in range(ell)}
    for j, (a, b) in enumerate(chosen):
        hs = [a, b]
        h_sets.append(hs)
        h_inv[a].append(j)
        h_inv[b].append(j)

    return 2, ell, h_sets, h_inv


@functools.lru_cache(maxsize=64)
def _sperner_cover_free_family(m: int) -> tuple[int, int, List[List[int]], Dict[int, List[int]]]:
    """
    (k-1)-cover-free family specialized for k=2 using a Sperner family.
    subsets of size floor(ell/2), with the smallest ell such that C(ell, r) >= m.
    """
    if m <= 0:
        return 2, 2, [], {0: [], 1: []}

    ell = 2
    while True:
        r = ell // 2
        if math.comb(ell, r) >= m:
            break
        ell += 1

    r = ell // 2
    h_sets: List[List[int]] = []
    h_inv: Dict[int, List[int]] = {p: [] for p in range(ell)}

    for j, subset in enumerate(itertools.combinations(range(ell), r)):
        if j >= m:
            break
        hs = list(subset)
        h_sets.append(hs)
        for p in hs:
            h_inv[p].append(j)

    assert len(h_sets) == m, f"expected m={m} subsets, got {len(h_sets)}"
    return 2, ell, h_sets, h_inv


def _poly_cover_free_family(m: int, k: int) -> tuple[int, int, List[List[int]], Dict[int, List[int]]]:
    """
    Deterministic (k-1)-cover-free family H_j via polynomial graphs over F_q.

    - Universe size: ell = q^2 (indexed by p in [0..ell-1])
    - |H_j| = q for each j
    - Number of sets available: q^k
    - Cover-free guarantee for degree-(k-1) polynomials when q > (k-1)^2.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if m <= 0:
        return 2, 4, [], {}

    q_lb = max((k - 1) * (k - 1) + 1, int(math.ceil(m ** (1.0 / k))))
    q = _next_prime_power(q_lb)

    ell = q * q
    h_sets: List[List[int]] = []
    h_inv: Dict[int, List[int]] = {p: [] for p in range(ell)}

    for j in range(m):
        coeffs = []
        v = j
        for _ in range(k):
            coeffs.append(v % q)
            v //= q

        hs = []
        for x in range(q):
            y = 0
            xp = 1
            for c in coeffs:
                y = (y + c * xp) % q
                xp = (xp * x) % q

            p = x * q + y
            hs.append(p)
            h_inv[p].append(j)

        h_sets.append(hs)

    return q, ell, h_sets, h_inv


def _build_cover_free_family(
    m: int, k: int, *, k2_family: str
) -> tuple[int, int, List[List[int]], Dict[int, List[int]]]:
    if k == 2:
        if k2_family == "sperner":
            return _sperner_cover_free_family(m)
        if k2_family == "pair":
            return _pair_cover_free_family(m)
        raise ValueError(f"unknown k2_family={k2_family!r}; expected 'sperner' or 'pair'")
    return _poly_cover_free_family(m, k)


@functools.lru_cache(maxsize=2048)
def _count_atmost_clauses(num_lits: int, bound: int, encoding: EncType) -> int:
    if num_lits <= 0:
        return 0
    if bound >= num_lits:
        return 0
    if bound == 0:
        return num_lits

    # Fast exact counts for PySAT's seqcounter, used heavily while tuning m.
    if encoding == EncType.seqcounter:
        if bound == 1:
            if num_lits <= 1:
                return 0
            if num_lits == 2:
                return 1
            return 3 * num_lits - 4
        if bound == 2:
            if num_lits <= 2:
                return 0
            if num_lits == 3:
                return 1
            return 5 * num_lits - 12

    vpool = IDPool(start_from=num_lits + 1)
    cnf = CardEnc.atmost(
        lits=list(range(1, num_lits + 1)),
        bound=bound,
        vpool=vpool,
        encoding=encoding,
    )
    return len(cnf.clauses)


@functools.lru_cache(maxsize=256)
def _choose_m(
    n: int,
    k: int,
    *,
    amk_encoding: EncType,
    amo_encoding: EncType,
    k2_family: str,
) -> tuple[int, int, List[List[int]], Dict[int, List[int]]]:
    """
    Choose m adaptively by minimizing a proxy for clause count.
    This tunes constants for practical sizes while keeping the same DGC structure.
    """
    if k == 2:
        if k2_family == "sperner":
            # Sperner: ell = Theta(log m), practical optima around m ~= sqrt(n).
            base_m = max(k + 1, int(math.ceil(math.sqrt(n))))
            factors = [0.35, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0]
        elif k2_family == "pair":
            # Pair family: ell ~= sqrt(m), practical optima around m ~= n^(2/3).
            base_m = max(k + 1, int(math.ceil(n ** (2.0 / 3.0))))
            factors = [0.25, 0.35, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0]
        else:
            raise ValueError(f"unknown k2_family={k2_family!r}; expected 'sperner' or 'pair'")
    else:
        log_base = max(2, k)
        logk_n = math.log(max(2, n), log_base)
        base_m = max(k + 1, int(math.ceil(math.sqrt(n * k * max(1.0, logk_n)))))
        factors = [0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    m_cap = min(n, max(k + 1, int(base_m * 8)))
    candidates = {
        max(k + 1, min(m_cap, int(round(base_m * f))))
        for f in factors
    }
    candidates.update({k + 1, min(m_cap, base_m)})
    if k == 2:
        candidates.update(
            {
                max(k + 1, min(m_cap, int(round(math.sqrt(n))))),
                max(k + 1, min(m_cap, int(round(1.5 * math.sqrt(n))))),
                max(k + 1, min(m_cap, int(round(2.0 * math.sqrt(n))))),
            }
        )

    best = None

    def eval_m(m: int):
        _, ell, h_sets, h_inv = _build_cover_free_family(m, k, k2_family=k2_family)
        rows = (n + m - 1) // m
        num_l = rows * ell

        c3 = _count_atmost_clauses(num_l, k, amk_encoding)
        c9 = 0
        for p in range(ell):
            s = len(h_inv.get(p, []))
            if s > 1:
                c9 += _count_atmost_clauses(s, 1, amo_encoding)

        total = n + n + num_l + c3 + c9
        return (total, m, ell, h_sets, h_inv)

    for m in sorted(candidates):
        item = eval_m(m)
        if best is None or item[0] < best[0]:
            best = item

    assert best is not None
    _, best_m, _, _, _ = best

    # Local refinement around the current best m catches constant-level effects.
    if k == 2:
        radius = max(40, best_m // 3)
        step = max(1, radius // 40)
    else:
        radius = max(20, best_m // 4)
        step = max(1, radius // 20)

    lo = max(k + 1, best_m - radius)
    hi = min(m_cap, best_m + radius)
    for m in range(lo, hi + 1, step):
        item = eval_m(m)
        if item[0] < best[0]:
            best = item

    assert best is not None
    _, m, ell, h_sets, h_inv = best
    return m, ell, h_sets, h_inv


def amk_dgc(
    lits: Sequence[int],
    bound: int,
    *,
    vpool: Optional[IDPool] = None,
    amk_encoding: EncType = EncType.seqcounter,
    amo_encoding: EncType = EncType.seqcounter,
    min_n_for_dgc: Optional[int] = None,
    k2_family: str = "sperner",
) -> tuple[CNF, IDPool]:
    """
    Disjunctive Grid Compression encoding (paper Section 5.3).

    Constraints implemented:
      (3) AtMostK over all L_{i,p}
      (4) M_{i,j} -> c_j
      (8) M_{i,j} -> OR_{p in H_j} L_{i,p}
      (9) ov_p -> AtMostOne({c_j | j in H^{-1}(p)})
      (10) L_{i,p} -> not ov_p

    H_j is instantiated as:
      - k=2: selectable `k2_family`:
          - "sperner": uniform subsets of [ell] of size ell/2
          - "pair": legacy family of distinct pairs
      - k>2: deterministic polynomial (k-1)-cover-free family over F_q
    """
    if bound < 0:
        raise ValueError("k must be >= 0")
    n = len(lits)
    cnf = CNF()

    if n == 0:
        return cnf, (vpool or IDPool())
    if bound >= n:
        return cnf, (vpool or IDPool())
    if bound == 0:
        for x in lits:
            cnf.append([-x])
        return cnf, (vpool or IDPool())

    # The grid-compression regime targets k >= 2 and large n.
    if bound <= 1:
        max_inp = max(abs(l) for l in lits)
        if vpool is None:
            vpool = IDPool(start_from=max_inp + 1)
        direct = CardEnc.atmost(lits=lits, bound=bound, vpool=vpool, encoding=amk_encoding)
        cnf.extend(direct.clauses)
        return cnf, vpool

    if k2_family not in {"sperner", "pair"}:
        raise ValueError(f"unknown k2_family={k2_family!r}; expected 'sperner' or 'pair'")

    threshold = min_n_for_dgc if min_n_for_dgc is not None else (bound + 1) ** (bound + 2)
    if n <= threshold:
        max_inp = max(abs(l) for l in lits)
        if vpool is None:
            vpool = IDPool(start_from=max_inp + 1)
        direct = CardEnc.atmost(lits=lits, bound=bound, vpool=vpool, encoding=amk_encoding)
        cnf.extend(direct.clauses)
        return cnf, vpool

    max_inp = max(abs(l) for l in lits)
    if vpool is None:
        vpool = IDPool(start_from=max_inp + 1)

    k = bound
    m, ell, h_sets, h_inv = _choose_m(
        n,
        k,
        amk_encoding=amk_encoding,
        amo_encoding=amo_encoding,
        k2_family=k2_family,
    )
    rows = (n + m - 1) // m
    l_matrix_size = rows * ell

    # DGC should only be used when the L-layer is actually compressed.
    # Otherwise fallback to a direct practical baseline.
    if l_matrix_size >= n:
        direct = CardEnc.atmost(
            lits=lits,
            bound=bound,
            vpool=vpool,
            encoding=EncType.seqcounter,
        )
        cnf.extend(direct.clauses)
        return cnf, vpool

    scope = object()
    l_var = lambda i, p: vpool.id(("dgc_L", scope, i, p))
    c_var = [vpool.id(("dgc_c", scope, j)) for j in range(m)]
    ov_var = [vpool.id(("dgc_ov", scope, p)) for p in range(ell)]

    # Place input literals in M-grid by row-major order.
    lit_pos: List[Tuple[int, int, int]] = []  # (lit, row_idx, col_idx)
    for idx, lit in enumerate(lits):
        i = idx // m
        j = idx % m
        lit_pos.append((lit, i, j))

    # (4) M_{i,j} -> c_j and (8) M_{i,j} -> OR_{p in H_j} L_{i,p}
    for lit, i, j in lit_pos:
        cnf.append([-lit, c_var[j]])
        hs = h_sets[j]
        cnf.append([-lit] + [l_var(i, p) for p in hs])

    # (3) AtMostK over all L_{i,p}
    all_l = [l_var(i, p) for i in range(rows) for p in range(ell)]
    amk_l = CardEnc.atmost(lits=all_l, bound=k, vpool=vpool, encoding=amk_encoding)
    cnf.extend(amk_l.clauses)

    # (9) ov_p OR AtMostOne({c_j | j in H^{-1}(p)})
    #     Equivalently, if ov_p is false then the AMO must hold.
    for p in range(ell):
        cols = h_inv.get(p, [])
        if len(cols) <= 1:
            continue
        c_lits = [c_var[j] for j in cols]
        amo = CardEnc.atmost(lits=c_lits, bound=1, vpool=vpool, encoding=amo_encoding)
        for cl in amo.clauses:
            cnf.append([ov_var[p]] + cl)

    # (10) L_{i,p} -> not ov_p
    for i in range(rows):
        for p in range(ell):
            cnf.append([-l_var(i, p), -ov_var[p]])

    return cnf, vpool
