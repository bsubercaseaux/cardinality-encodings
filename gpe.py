from __future__ import annotations

import math
import itertools
from typing import Dict, Iterable, List, Sequence, Tuple, Optional

from pysat.formula import CNF, IDPool
from pysat.card import CardEnc, EncType


def _ceil_root(n: int, r: int) -> int:
    """Small helper: smallest p with p^r >= n."""
    if n <= 1:
        return 1
    p = int(round(n ** (1.0 / r)))
    p = max(1, p)
    while p ** r < n:
        p += 1
    while (p - 1) ** r >= n and p > 1:
        p -= 1
    return p


def _all_tuples(p: int, dim: int) -> Iterable[Tuple[int, ...]]:
    return itertools.product(range(1, p + 1), repeat=dim)


def _project_away(t: Tuple[int, ...], d: int) -> Tuple[int, ...]:
    """
    Drop the d-th coordinate (1-indexed) from tuple t.
    If t has length m, result has length m-1.
    """
    assert 1 <= d <= len(t)
    return t[: d - 1] + t[d:]


def amk_gpe(lits: Sequence[int], bound: int, vpool: Optional[IDPool] = None, base_encoding: EncType = EncType.seqcounter) -> Tuple[CNF, IDPool]:
    if bound < 0:
        raise ValueError("k must be >= 0")
    n = len(lits)

    cnf = CNF()

    # Trivial cases
    if n == 0:
        return cnf, (vpool or IDPool())
    if bound >= n:
        # AtMostk is tautological; return empty CNF.
        return cnf, (vpool or IDPool())
    if bound == 0:
        # AtMost0: all x must be false => unit clauses (¬x)
        for x in lits:
            cnf.append([-x])
        return cnf, (vpool or IDPool())

    if n <= (bound+1)**bound:
        cnf.extend(CardEnc.atmost(lits=lits, bound=bound, vpool=vpool, encoding=base_encoding).clauses)
        return cnf, vpool

    max_inp = max(abs(l) for l in lits)
    if vpool is None:
        vpool = IDPool(start_from=max_inp + 1)

    # Choose p and assign x's to points in [p]^(k+1)
    p = _ceil_root(n, bound + 1)
    # print(f"p choice = {p}")
    all_tuples = list(_all_tuples(p, bound+1))
    all_tuples.sort(key=sum)
    points = all_tuples[:n]
    # Map each input literal to its grid point
    x_points = dict(zip(lits, points))

    # Allocate A_{d, u} for d in [1..k+1], u in [p]^k
    A_vars: Dict[Tuple[str, int, Tuple[int, ...]], int] = {}
    for d in range(1, bound + 2):
        for u in _all_tuples(p, bound):
            A_vars[("A", d, u)] = vpool.id(("A", d, u, vpool.top + 1))

    for d in range(1, bound+2):
        for x, t in x_points.items():
            proj = _project_away(t, d)  # length k
            a = A_vars[("A", d, proj)]
            cnf.append([-x, a])
            # print(f"Adding clause: -x_{t} v A_{d, proj}")


    # (3) ∧_{d=1..k+1} AtMostk({A_d,u | u in [p]^k})
    for d in range(1, bound+2):
        ad_list = []
        for u in _all_tuples(p, bound):
            ad_list.append(A_vars[("A", d, u)])
            # print(f"A_{d, u}") 
            

        amk, vpool = amk_gpe(lits=ad_list, bound=bound, vpool=vpool, base_encoding=base_encoding)
        cnf.extend(amk.clauses)

    return cnf, vpool


def amoz_gpe(
    lits: Sequence[int],
    z: int,
    vpool: Optional[IDPool] = None,
    base_encoding: EncType = EncType.seqcounter,
) -> Tuple[CNF, IDPool]:
    n = len(lits)
    cnf = CNF()

    if n == 0:
        return cnf, (vpool or IDPool(start_from=max(1, abs(z)) + 1))
    if n == 1:
        cnf.append([-lits[0], z])
        return cnf, (vpool or IDPool(start_from=max(abs(lits[0]), abs(z)) + 1))

    max_inp = max(max(abs(l) for l in lits), abs(z))
    if vpool is None:
        vpool = IDPool(start_from=max_inp + 1)

    # Small base case: direct AMO + direct implications.
    if n <= 2:
        amo = CardEnc.atmost(lits=lits, bound=1, vpool=vpool, encoding=base_encoding)
        cnf.extend(amo.clauses)
        for x in lits:
            cnf.append([-x, z])
        return cnf, vpool

    p = _ceil_root(n, 2)
    all_pts = list(_all_tuples(p, 2))
    all_pts.sort(key=sum)
    points = all_pts[:n]
    x_points = dict(zip(lits, points))

    A_vars: Dict[Tuple[str, int, Tuple[int, ...]], int] = {}
    for d in range(1, 3):
        for u in _all_tuples(p, 1):
            A_vars[("A", d, u)] = vpool.id(("A", d, u, vpool.top + 1))

    for d in range(1, 3):
        for x, t in x_points.items():
            proj = _project_away(t, d)
            a = A_vars[("A", d, proj)]
            cnf.append([-x, a])

    # x -> A_(1,*) and A_(1,*) -> z gives x -> z with only O(p) clauses.
    for u in _all_tuples(p, 1):
        a = A_vars[("A", 1, u)]
        cnf.append([-a, z])

    for d in range(1, 3):
        ad_list = [A_vars[("A", d, u)] for u in _all_tuples(p, 1)]
        amo, vpool = amk_gpe(lits=ad_list, bound=1, vpool=vpool, base_encoding=base_encoding)
        cnf.extend(amo.clauses)

    return cnf, vpool
