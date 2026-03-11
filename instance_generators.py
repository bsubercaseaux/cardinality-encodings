from __future__ import annotations

import itertools
import random
from typing import Callable

from pysat.card import CardEnc, EncType
from pysat.formula import CNF, IDPool

EncoderFunc = Callable[..., tuple[CNF, IDPool]]
AMOEncoderFunc = Callable[..., tuple[CNF, IDPool]]


def build_big_amk_benchmark(
    groups: int,
    group_size: int,
    k: int,
    encoder_func: EncoderFunc,
    *,
    seed: int = 0,
    incompat_per_group: int = 0,
    force_unsat: bool = False,
) -> tuple[CNF, IDPool]:
    """
    Benchmark family:
      - Variables x_{g,c} for group g in [1..groups], choice c in [1..group_size]
      - Exactly-one per group (pairwise AM1 + ALO)
      - Big AMk on the distinguished choice c=1 across all groups
      - Optional sparse incompatibility implications
      - Optional UNSAT mode: force k+1 distinguished literals to true
    """
    rng = random.Random(seed)

    cnf = CNF()
    append_clause = cnf.clauses.append
    vpool = IDPool()
    x = lambda g, c: vpool.id(f"x_{g}_{c}")

    for g in range(1, groups + 1):
        lits = [x(g, c) for c in range(1, group_size + 1)]
        append_clause(lits)

        for a in range(1, group_size + 1):
            for b in range(a + 1, group_size + 1):
                append_clause([-x(g, a), -x(g, b)])

    distinguished = [x(g, 1) for g in range(1, groups + 1)]
    card, vpool = encoder_func(lits=distinguished, bound=k, vpool=vpool)
    cnf.clauses.extend(card.clauses)

    if incompat_per_group > 0:
        for g in range(1, groups + 1):
            for _ in range(incompat_per_group):
                h = rng.randint(1, groups)
                if h == g:
                    continue
                a = rng.randint(2, group_size)
                append_clause([-x(g, a), -x(h, 1)])

    if force_unsat:
        for g in rng.sample(range(1, groups + 1), k + 1):
            append_clause([x(g, 1)])

    cnf.nv = max(cnf.nv, vpool.top)
    return cnf, vpool


def build_single_large_amk_instance(
    n: int,
    k: int,
    encoder_func: EncoderFunc,
    *,
    forced_true: int | None = None,
    seed: int = 0,
) -> tuple[CNF, IDPool]:
    """
    Build an instance with a single large AtMostK constraint:
      AtMostK(x_1, ..., x_n)

    Optional unit clauses force a subset of variables to true:
      - forced_true <= k  -> SAT
      - forced_true > k   -> UNSAT
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    if forced_true is not None and (forced_true < 0 or forced_true > n):
        raise ValueError("forced_true must be between 0 and n")

    cnf = CNF()
    vpool = IDPool()
    x = [vpool.id(f"x_{i}") for i in range(1, n + 1)]

    card, vpool = encoder_func(lits=x, bound=k, vpool=vpool)
    cnf = card
    append_clause = cnf.clauses.append

    if forced_true:
        rng = random.Random(seed)
        region_size = 10 
        covered_pos = set()
        regions = 0 
        # while regions < forced_true:
        #     region_start = rng.randint(0, n-region_size)
        #     region = range(region_start, region_start + region_size)
        #     if len(set(region) & covered_pos) != 0:
        #         continue
        #     for el in region:
        #         covered_pos.add(el)
        #     regions += 1
        #     append_clause([x[el] for el in region])
        while regions < forced_true:
            # region_start = rng.randint(0, n-region_size)
            # region = range(region_start, region_start + region_size)
            region = rng.sample(range(n), region_size)
            if len(set(region) & covered_pos) != 0:
                continue
            for el in region:
                covered_pos.add(el)
            regions += 1
            append_clause([x[el] for el in region])

    cnf.nv = max(cnf.nv, vpool.top)
    return cnf, vpool


def build_amo_chain_instance(
    groups: int,
    group_size: int,
    amo_encoder: AMOEncoderFunc,
    *,
    seed: int = 0,
    cyclic: bool = False,
) -> tuple[CNF, IDPool]:
    """
    Build a scalable AMO runtime benchmark with exactly-one groups plus sparse links.

    Variables:
      x_{g,c} for g in [1..groups], c in [1..group_size]

    Constraints:
      - ExactlyOne per group: ALO + AMO(group)
      - Sparse coupling between consecutive groups:
            x_{g,c} -> x_{g+1,perm_g(c)}
        (and optionally wrap last group to first if cyclic=True)

    This stays much easier than pigeonhole while still exercising AMO encoders.
    """
    if groups <= 0 or group_size <= 0:
        raise ValueError("groups and group_size must be positive")

    rng = random.Random(seed)
    cnf = CNF()
    append_clause = cnf.clauses.append
    vpool = IDPool()
    x = lambda g, c: vpool.id(f"x_{g}_{c}")

    for g in range(1, groups + 1):
        lits = [x(g, c) for c in range(1, group_size + 1)]
        append_clause(lits)  # at least one
        amo_cnf, vpool = amo_encoder(lits=lits, vpool=vpool)
        cnf.clauses.extend(amo_cnf.clauses)

    link_targets = list(range(1, groups))
    if cyclic and groups > 1:
        link_targets.append(groups)

    for g in link_targets:
        next_g = 1 if g == groups else g + 1
        perm = list(range(1, group_size + 1))
        rng.shuffle(perm)
        for c in range(1, group_size + 1):
            append_clause([-x(g, c), x(next_g, perm[c - 1])])

    cnf.nv = max(cnf.nv, vpool.top)
    return cnf, vpool

def build_dag_instance(n: int, k: int, encoder_func: EncoderFunc) -> tuple[CNF, IDPool]:
    cnf = CNF()
    vpool = IDPool()

    x = lambda layer, id: vpool.id(f"x_{layer, id}")
    
    layers = [[x(1, 1)]]
    for l in range(2,k+2):
        layer = []
        for i in range(1, n+1):
            layer.append(x(l, i))
        layers.append(layer)
    layers.append([x(k+2, 1)]) 

    for i, layer in enumerate(layers):
        if i != len(layers) - 1:
            for l in layer:
                cnf.append([-l] + layers[i+1])
    cnf.append(layers[0])

    all_vars = []
    for layer in layers[1:]:
        all_vars.extend(layer)
    
    amk_load, vpool = encoder_func(lits=all_vars, bound=k, vpool=vpool)
    cnf.clauses.extend(amk_load.clauses)
    return cnf, vpool


def build_job_assignment_amk_instance(
    jobs: int,
    machines: int,
    k: int,
    encoder_func: EncoderFunc,
    *,
    require_exactly_one_machine_per_job: bool = True,
) -> tuple[CNF, IDPool]:
    """
    Build AMk benchmark:
      - T jobs, N machines
      - each job is assigned to one machine (ALO, and optionally AMO)
      - if machine m gets a job, then machine-active var a_m is true
      - at most k active machines
      - each machine gets at most k jobs
    """
    if jobs < 0 or machines <= 0 or k < 0:
        raise ValueError("jobs >= 0, machines > 0, and k >= 0 are required")

    print(f"Running")
    cnf = CNF()
    append_clause = cnf.clauses.append
    vpool = IDPool()
    x = lambda t, m: vpool.id(f"x_{t}_{m}")
    active = lambda m: vpool.id(f"a_{m}")

    machine_vars = [active(m) for m in range(1, machines + 1)]
    # at most k machines active
    amk_active, vpool = encoder_func(lits=machine_vars, bound=k, vpool=vpool)
    cnf.clauses.extend(amk_active.clauses)

    for t in range(1, jobs + 1):
        job_lits = [x(t, m) for m in range(1, machines + 1)]
        append_clause(job_lits)  # each job assigned to at least one machine

        if require_exactly_one_machine_per_job:
            # Keep per-job uniqueness compact and separate from benchmarked AMk constraints.
            amo = CardEnc.atmost(
                lits=job_lits,
                bound=1,
                vpool=vpool,
                encoding=EncType.seqcounter,
            )
            cnf.clauses.extend(amo.clauses)

        for m, lit in enumerate(job_lits, start=1):
            append_clause([-lit, active(m)])  # assignment implies machine active

    # each machine gets at most k jobs
    for m in range(1, machines + 1):
        load_lits = [x(t, m) for t in range(1, jobs + 1)]
        amk_load, vpool = encoder_func(lits=load_lits, bound=k, vpool=vpool)
        cnf.clauses.extend(amk_load.clauses)

    cnf.nv = max(cnf.nv, vpool.top)
    return cnf, vpool


def build_nqueens_instance(
    n: int, k: int, encoder_func: EncoderFunc, *, ball_radius: int = 5
) -> tuple[CNF, IDPool]:
    cnf = CNF()
    append_clause = cnf.clauses.append
    vpool = IDPool()
    x = lambda i, j: vpool.id(f"x_{i}_{j}")

    for i in range(n):
        append_clause([x(i, j) for j in range(n)])

    for i in range(n):
        card, vpool = encoder_func(lits=[x(i, j) for j in range(n)], bound=k, vpool=vpool)
        cnf.clauses.extend(card.clauses)

    for j in range(n):
        card, vpool = encoder_func(lits=[x(i, j) for i in range(n)], bound=k, vpool=vpool)
        cnf.clauses.extend(card.clauses)

    def ball(i: int, j: int, r: int):
        for di, dj in itertools.product(range(-r, r + 1), range(-r, r + 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < n and 0 <= nj < n:
                yield ni, nj

    for i in range(n):
        for j in range(n):
            append_clause([x(a, b) for (a, b) in ball(i, j, ball_radius)])

    cnf.nv = max(cnf.nv, vpool.top)
    return cnf, vpool


def build_pigeonhole_instance(
    pigeons: int, holes: int, k: int, encoder_func: EncoderFunc
) -> tuple[CNF, IDPool]:
    cnf = CNF()
    append_clause = cnf.clauses.append
    vpool = IDPool()
    x = lambda i, j: vpool.id(f"x_{i}_{j}")

    for i in range(1, pigeons + 1):
        append_clause([x(i, j) for j in range(1, holes + 1)])

    for j in range(1, holes + 1):
        card, vpool = encoder_func(lits=[x(i, j) for i in range(1, pigeons + 1)], bound=k, vpool=vpool)
        cnf.clauses.extend(card.clauses)

    for t in range(1, 4):
        append_clause([x(t, t)])

    m = lambda j, i: vpool.id(f"min_{j}_{i}")
    used = lambda j: vpool.id(f"used_{j}")

    for j in range(1, holes + 1):
        for i in range(1, pigeons + 1):
            append_clause([-x(i, j), used(j)])

        append_clause([-used(j)] + [m(j, i) for i in range(1, pigeons + 1)])

        for i in range(1, pigeons + 1):
            append_clause([-m(j, i), x(i, j)])
            for t in range(1, i):
                append_clause([-m(j, i), -x(t, j)])

    prefmin = lambda j, t: vpool.id(f"prefmin_{j}_{t}")

    for j in range(1, holes + 1):
        for t in range(1, pigeons + 1):
            p_j_t = prefmin(j, t)
            m_j_t = m(j, t)

            if t == 1:
                append_clause([-m_j_t, p_j_t])
                append_clause([-p_j_t, m_j_t])
            else:
                p_j_prev = prefmin(j, t - 1)
                append_clause([-p_j_prev, p_j_t])
                append_clause([-m_j_t, p_j_t])
                append_clause([-p_j_t, p_j_prev, m_j_t])

    for j in range(1, holes):
        for t in range(1, pigeons + 1):
            append_clause([-prefmin(j, t), prefmin(j + 1, t)])

    cnf.nv = max(cnf.nv, vpool.top)
    return cnf, vpool
