from __future__ import annotations

import functools
import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from pysat.card import CardEnc, EncType
from pysat.formula import CNF, IDPool

from prime_powers import get_prime_powers


_DGC_M_CACHE_VERSION = 1
_DGC_M_CACHE_PATH = Path(__file__).resolve().parent / ".cache" / "dgc_m_choice_cache.json"


def _dgc_m_cache_key(
    n: int,
    k: int,
    *,
    amk_encoding: EncType,
    amo_encoding: EncType,
    k2_family: str,
) -> str:
    # Include all parameters that affect the m-search objective.
    return f"v{_DGC_M_CACHE_VERSION}:{n}:{k}:{int(amk_encoding)}:{int(amo_encoding)}:{k2_family}"


@functools.lru_cache(maxsize=1)
def _load_dgc_m_choice_cache() -> Dict[str, int]:
    try:
        raw = json.loads(_DGC_M_CACHE_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}

    if not isinstance(raw, dict):
        return {}
    if raw.get("version") != _DGC_M_CACHE_VERSION:
        return {}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return {}

    out: Dict[str, int] = {}
    for key, value in entries.items():
        if isinstance(key, str) and isinstance(value, int) and value > 0:
            out[key] = value
    return out


def _save_dgc_m_choice_cache(entries: Dict[str, int]) -> None:
    try:
        _DGC_M_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _DGC_M_CACHE_VERSION,
            "entries": entries,
        }
        tmp = _DGC_M_CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        tmp.replace(_DGC_M_CACHE_PATH)
    except OSError:
        # Cache persistence is a best-effort optimization only.
        return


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
    k=2 family: distinct pairs over [ell].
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
    All subsets of size floor(ell/2) form an antichain, and we pick the first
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
    cache_key = _dgc_m_cache_key(
        n,
        k,
        amk_encoding=amk_encoding,
        amo_encoding=amo_encoding,
        k2_family=k2_family,
    )
    cache = _load_dgc_m_choice_cache()
    cached_m = cache.get(cache_key)
    if cached_m is not None:
        _, ell, h_sets, h_inv = _build_cover_free_family(cached_m, k, k2_family=k2_family)
        return cached_m, ell, h_sets, h_inv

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
        print(f"logk_n = {logk_n}")
        base_m = max(k + 1, int(math.ceil(math.sqrt(n * k * max(1.0, logk_n)))))
        print(f"base_m = {base_m}")
        factors = [0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    m_cap = min(n, max(k + 1, int(base_m * 8)))
    candidates = {
        max(k + 1, min(m_cap, int(round(base_m * f))))
        for f in factors
    }
    print(f"candidates = {candidates}")
    # candidates.update({k + 1, min(m_cap, base_m)})
    if k == 2:
        candidates.update(
            {
                max(k + 1, min(m_cap, int(round(math.sqrt(n))))),
                max(k + 1, min(m_cap, int(round(1.5 * math.sqrt(n))))),
                max(k + 1, min(m_cap, int(round(2.0 * math.sqrt(n))))),
            }
        )
    print(f"candidates = {candidates}")
    best = None

    def eval_m(m: int):
        print(f"evaluating m = {m}")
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
    cache[cache_key] = m
    _save_dgc_m_choice_cache(cache)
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
          - "pair":  family of distinct pairs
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
        append_clause = cnf.clauses.append
        for x in lits:
            append_clause([-x])
        cnf.nv = max(cnf.nv, max(abs(l) for l in lits))
        return cnf, (vpool or IDPool())

    # The grid-compression regime targets k >= 2 and large n.
    if bound <= 1:
        max_inp = max(abs(l) for l in lits)
        if vpool is None:
            vpool = IDPool(start_from=max_inp + 1)
        direct = CardEnc.atmost(lits=lits, bound=bound, vpool=vpool, encoding=amk_encoding)
        cnf.clauses.extend(direct.clauses)
        cnf.nv = max(cnf.nv, vpool.top, max_inp)
        return cnf, vpool

    if k2_family not in {"sperner", "pair"}:
        raise ValueError(f"unknown k2_family={k2_family!r}; expected 'sperner' or 'pair'")

    threshold = min_n_for_dgc if min_n_for_dgc is not None else (bound+1) ** (bound)
    if n <= threshold:
        max_inp = max(abs(l) for l in lits)
        if vpool is None:
            vpool = IDPool(start_from=max_inp + 1)
        direct = CardEnc.atmost(lits=lits, bound=bound, vpool=vpool, encoding=amk_encoding)
        cnf.clauses.extend(direct.clauses)
        cnf.nv = max(cnf.nv, vpool.top, max_inp)
        return cnf, vpool

    max_inp = max(abs(l) for l in lits)
    if vpool is None:
        vpool = IDPool(start_from=max_inp + 1)

    k = bound
    print("choosing m...")
    m, ell, h_sets, h_inv = _choose_m(
        n,
        k,
        amk_encoding=amk_encoding,
        amo_encoding=amo_encoding,
        k2_family=k2_family,
    )
    print(f"chosen m = {m}")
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
        cnf.clauses.extend(direct.clauses)
        cnf.nv = max(cnf.nv, vpool.top, max_inp)
        return cnf, vpool

    # Allocate all DGC variables once; direct indexing is much faster than repeated IDPool lookups.
    l_vars: List[List[int]] = [[vpool.id() for _ in range(ell)] for _ in range(rows)]
    c_var = [vpool.id() for _ in range(m)]
    ov_var = [vpool.id() for _ in range(ell)]
    append_clause = cnf.clauses.append

    # Place input literals in M-grid by row-major order.
    lit_pos: List[Tuple[int, int, int]] = []  # (lit, row_idx, col_idx)
    for idx, lit in enumerate(lits):
        i = idx // m
        j = idx % m
        lit_pos.append((lit, i, j))

    # (4) M_{i,j} -> c_j and (8) M_{i,j} -> OR_{p in H_j} L_{i,p}
    for lit, i, j in lit_pos:
        append_clause([-lit, c_var[j]])
        hs = h_sets[j]
        append_clause([-lit] + [l_vars[i][p] for p in hs])

    # (3) AtMostK over all L_{i,p}
    all_l = [l_vars[i][p] for i in range(rows) for p in range(ell)]
    amk_l = CardEnc.atmost(lits=all_l, bound=k, vpool=vpool, encoding=amk_encoding)
    cnf.clauses.extend(amk_l.clauses)

    # (9) ov_p OR AtMostOne({c_j | j in H^{-1}(p)})
    #     Equivalently, if ov_p is false then the AMO must hold.
    for p in range(ell):
        cols = h_inv.get(p, [])
        if len(cols) <= 1:
            continue
        c_lits = [c_var[j] for j in cols]
        amo = CardEnc.atmost(lits=c_lits, bound=1, vpool=vpool, encoding=amo_encoding)
        for cl in amo.clauses:
            append_clause([ov_var[p]] + cl)

    # (10) L_{i,p} -> not ov_p
    for i in range(rows):
        for p in range(ell):
            append_clause([-l_vars[i][p], -ov_var[p]])

    cnf.nv = max(cnf.nv, vpool.top, max_inp)
    return cnf, vpool
