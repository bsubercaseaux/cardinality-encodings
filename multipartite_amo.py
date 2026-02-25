from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

from pysat.formula import CNF, IDPool

from gpe import amk_gpe, amoz_gpe

AmkEncoderFunc = Callable[..., tuple[CNF, IDPool]]
AmoZEncoderFunc = Callable[..., tuple[CNF, IDPool]]


def _ceil_cuberoot(x: int) -> int:
    if x <= 1:
        return 1
    p = int(round(x ** (1.0 / 3.0)))
    p = max(1, p)
    while p**3 < x:
        p += 1
    while (p - 1) ** 3 >= x and p > 1:
        p -= 1
    return p


def amo_multipartite(
    lits: Sequence[int],
    vpool: Optional[IDPool] = None,
    *,
    part_amoz_encoder: Optional[AmoZEncoderFunc] = None,
    part_amo_encoder: Optional[AmkEncoderFunc] = None,
    am2_encoder: Optional[AmkEncoderFunc] = None,
    num_parts: Optional[int] = None,
    part_size: Optional[int] = None,
) -> tuple[CNF, IDPool]:
    """
    Multipartite AMO encoding from the paper's graph view:
      - map inputs to edges of a complete p-partite graph (q vertices per part)
      - x_e -> y_u and x_e -> y_v for each edge e={u,v}
      - for each part k: AtMostOne_z(y in part k, z_k)
      - AtMostTwo(z_1, ..., z_p)

    Defaults:
      - part AtMostOne_z uses GPE-based AtMostOne_z
      - global AtMostTwo uses GPE with bound=2
      - p, q chosen so C(p,2) * q^2 >= n with p ~= cbrt(6n) + 1
    """
    n = len(lits)
    cnf = CNF()
    if n <= 1:
        return cnf, (vpool or IDPool())

    if vpool is None:
        vpool = IDPool(start_from=max(abs(l) for l in lits) + 1)

    if part_amoz_encoder is None and part_amo_encoder is None:
        part_amoz_encoder = amoz_gpe
    if am2_encoder is None:
        am2_encoder = amk_gpe

    if num_parts is None and part_size is None:
        p = _ceil_cuberoot(6 * n) + 1
        q = max(1, math.ceil(math.sqrt((2.0 * n) / (p * (p - 1)))))
    elif num_parts is not None and part_size is not None:
        p = max(2, num_parts)
        q = max(1, part_size)
    else:
        raise ValueError("Provide both num_parts and part_size, or neither.")

    while (p * (p - 1) // 2) * (q * q) < n:
        q += 1

    scope = object()
    y = {}
    for part in range(p):
        for idx in range(q):
            y[(part, idx)] = vpool.id(("mp_y", scope, part + 1, idx + 1))
    z = [vpool.id(("mp_z", scope, part + 1)) for part in range(p)]

    edge_iter = (
        ((a, ia), (b, ib))
        for a in range(p)
        for b in range(a + 1, p)
        for ia in range(q)
        for ib in range(q)
    )

    for lit, (u, v) in zip(lits, edge_iter):
        cnf.append([-lit, y[u]])
        cnf.append([-lit, y[v]])

    for part in range(p):
        part_lits = [y[(part, idx)] for idx in range(q)]
        z_part = z[part]
        if part_amoz_encoder is not None:
            part_cnf, vpool = part_amoz_encoder(lits=part_lits, z=z_part, vpool=vpool)
            cnf.extend(part_cnf.clauses)
        else:
            amo_part, vpool = part_amo_encoder(lits=part_lits, bound=1, vpool=vpool)
            cnf.extend(amo_part.clauses)
            for yy in part_lits:
                cnf.append([-yy, z_part])

    am2, vpool = am2_encoder(lits=z, bound=2, vpool=vpool)
    cnf.extend(am2.clauses)

    return cnf, vpool
