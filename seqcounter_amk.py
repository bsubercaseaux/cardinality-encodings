from __future__ import annotations

from typing import Optional, Sequence, Tuple

from pysat.formula import CNF, IDPool


def amk_seqcounter(
    lits: Sequence[int],
    bound: int,
    vpool: Optional[IDPool] = None,
) -> Tuple[CNF, IDPool]:
    """
    Sequential-counter encoding for AtMostK (Sinz-style).

    Complexity:
      - Auxiliary variables: (n - 1) * k
      - Clauses: O(n * k)
      - Construction time: O(n * k)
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
    if n == 1:
        return cnf, (vpool or IDPool(start_from=max(abs(lits[0]), 1) + 1))

    max_inp = max(abs(l) for l in lits)
    if vpool is None:
        vpool = IDPool(start_from=max_inp + 1)

    k = bound
    append_clause = cnf.clauses.append

    # s[i][j]: among x_1..x_i, at least j are true. i in [1..n-1], j in [1..k].
    s = [[0] * (k + 1) for _ in range(n)]
    for i in range(1, n):
        for j in range(1, k + 1):
            s[i][j] = vpool.id()

    # Base row (i = 1): x1 -> s11, and s1j is impossible for j >= 2.
    append_clause([-lits[0], s[1][1]])
    for j in range(2, k + 1):
        append_clause([-s[1][j]])

    # Transition rows for i = 2..n-1.
    for i in range(2, n):
        xi = lits[i - 1]

        # x_i -> s[i][1], and s[i-1][1] -> s[i][1]
        append_clause([-xi, s[i][1]])
        append_clause([-s[i - 1][1], s[i][1]])

        for j in range(2, k + 1):
            # x_i and s[i-1][j-1] imply s[i][j]
            append_clause([-xi, -s[i - 1][j - 1], s[i][j]])
            # Monotonicity in i for each counter position j
            append_clause([-s[i - 1][j], s[i][j]])

    # Overflow prevention: x_i -> not s[i-1][k] for i = 2..n.
    for i in range(2, n + 1):
        xi = lits[i - 1]
        append_clause([-xi, -s[i - 1][k]])

    cnf.nv = max(cnf.nv, vpool.top, max_inp)
    return cnf, vpool
