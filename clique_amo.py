from __future__ import annotations

import itertools
from typing import Callable, Optional, Sequence

from pysat.card import CardEnc, EncType
from pysat.formula import CNF, IDPool

AmkEncoderFunc = Callable[..., tuple[CNF, IDPool]]


def _seqcounter_amk(lits: Sequence[int], bound: int, vpool: IDPool) -> tuple[CNF, IDPool]:
    cnf = CardEnc.atmost(lits=lits, bound=bound, vpool=vpool, encoding=EncType.seqcounter)
    return cnf, vpool


def amo_clique(
    lits: Sequence[int],
    vpool: Optional[IDPool] = None,
    enc_func: Optional[AmkEncoderFunc] = None,
) -> tuple[CNF, IDPool]:
   
    n = len(lits)
    cnf = CNF()
    if n <= 1:
        return cnf, (vpool or IDPool())

    if vpool is None:
        vpool = IDPool(start_from=max(abs(l) for l in lits) + 1)

    p = 1
    while p * (p - 1) // 2 < n:
        p += 1

    if enc_func is None:
        enc_func = _seqcounter_amk

    scope = object()
    y = [vpool.id(("clique_y", scope, i + 1)) for i in range(p)]

    for lit, (u, v) in zip(lits, itertools.combinations(range(p), 2)):
        cnf.append([-lit, y[u]])
        cnf.append([-lit, y[v]])

    am2, vpool = enc_func(lits=y, bound=2, vpool=vpool)
    cnf.extend(am2.clauses)
    return cnf, vpool
