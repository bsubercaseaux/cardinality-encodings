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
    """Tuples in [p]^dim but using 1..p (nicer for keys)."""
    return itertools.product(range(1, p + 1), repeat=dim)


def _project_drop_coord(t: Tuple[int, ...], d: int) -> Tuple[int, ...]:
    """
    Drop the d-th coordinate (1-indexed) from tuple t.
    If t has length m, result has length m-1.
    """
    assert 1 <= d <= len(t)
    return t[: d - 1] + t[d:]


def amk_dgpe(
    lits: Sequence[int],
    bound: int,
    vpool: Optional[IDPool] = None,
    amo_encoding: EncType = EncType.seqcounter,
    amk_encoding: EncType = EncType.seqcounter,
) -> Tuple[CNF, IDPool]:
    if bound < 0:
        raise ValueError("k must be >= 0")
    n = len(lits)

    cnf = CNF()

    # Trivial cases
    if n == 0:
        return cnf, (vpool or IDPool())
    if bound >= n:
        return cnf, (vpool or IDPool())
    if bound == 0:
        append_clause = cnf.clauses.append
        for x in lits:
            append_clause([-abs(x)])
        cnf.nv = max(cnf.nv, max(abs(l) for l in lits))
        return cnf, (vpool or IDPool())

    max_inp = max(abs(l) for l in lits)
    if vpool is None:
        vpool = IDPool(start_from=max_inp + 1)
    append_clause = cnf.clauses.append

    # Choose p and assign x's to points in [p]^(k+1)
    p = _ceil_root(n, bound + 1)

    # print(f"p choice = {p}")
    all_tuples = list(_all_tuples(p, bound+1))
    all_tuples.sort(key=sum)
    points = all_tuples[:n]
    # Map each input literal to its grid point
    x_point = dict(zip(lits, points))


    # Allocate A_{d, u} 
    A_vars: Dict[Tuple[str, int, Tuple[int, ...]], int] = {}
    for d in range(1, bound + 2):
        for u in _all_tuples(p, bound):
            A_vars[("A", d, u)] = vpool.id()

    # Allocate w_d for d in [2..k+1]
    w_vars: Dict[Tuple[str, int], int] = {}
    for d in range(2, bound + 2):
        w_vars[("w", d)] = vpool.id()

    # ∧_{i∈I} (x_i ∨ A1, i/1)  meaning  x_i -> A1,proj
    for x, t in x_point.items():
        proj = _project_drop_coord(t, 1)  # length k
        a = A_vars[("A", 1, proj)]
        append_clause([-x, a])

    #  ∧_{i∈I} (x_i ∨ OR_{d=2..k+1} A_d, i/d)  meaning x_i -> (∨ A_d,proj_d)
    for x, t in x_point.items():
        lits = [-x]
        for d in range(2, bound + 2):
            proj = _project_drop_coord(t, d)  # drop d-th coord, length k
            lits.append(A_vars[("A", d, proj)])
        append_clause(lits)

    #  ∧_{d=2..k+1} AtMostk({A_d,u | u in [p]^k})
    # Ben suggested we could start from 1 as well.
    for d in range(2, bound + 2):
        ad_list = [A_vars[("A", d, u)] for u in _all_tuples(p, bound)]
        amk = CardEnc.atmost(lits=ad_list, bound=bound, vpool=vpool, encoding=amk_encoding)
        cnf.clauses.extend(amk.clauses)

    # ∧_{d=2..k+1} ∧_{i in [p]^(k-1)} (w_d ∨ AtMostOne({A1, i' | i'/(d-1)=i}))
    # 
    A1_by_drop: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
    for u in _all_tuples(p, bound):
        for drop in range(1, bound + 1):
            key = (drop, _project_drop_coord(u, drop))
            A1_by_drop.setdefault(key, []).append(A_vars[("A", 1, u)])

    for d in range(2, bound + 2):
        wd = w_vars[("w", d)]
        drop = d - 1  # drop coordinate (d-1) from A1 indices
        for i in _all_tuples(p, bound - 1):
            bucket = A1_by_drop.get((drop, i), [])
            if len(bucket) <= 1:
                # AMO is trivial
                continue
            amo = CardEnc.atmost(lits=bucket, bound=1, vpool=vpool, encoding=amo_encoding)
            # Guard every clause by OR-ing w_d
            for cl in amo.clauses:
                append_clause([-wd] + cl)

    #  AtMostOne({w_d | d in [2..k+1]})
    w_list = [w_vars[("w", d)] for d in range(2, bound + 2)]
    if len(w_list) > 1:
        amo_w = CardEnc.atmost(lits=w_list, bound=1, vpool=vpool, encoding=amo_encoding)
        cnf.clauses.extend(amo_w.clauses)

    # ∧_{d=2..k+1} ∧_{u in [p]^k} (A_d,u ∨ w_d)  meaning  A_d,u -> w_d  i.e. (¬A_d,u ∨ w_d)
    for d in range(2, bound + 2):
        wd = w_vars[("w", d)]
        for u in _all_tuples(p, bound):
            adu = A_vars[("A", d, u)]
            append_clause([-adu, wd])

    cnf.nv = max(cnf.nv, vpool.top, max_inp)
    return cnf, vpool
