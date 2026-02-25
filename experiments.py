#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from pysat.card import CardEnc, EncType
from pysat.formula import CNF, IDPool
from pysat.solvers import Solver

import time

from clique_amo import amo_clique
from dpe import amk_dgpe
from gpe import amk_gpe, amoz_gpe
from instance_generators import (
    build_amo_chain_instance,
    build_nqueens_instance,
    build_pigeonhole_instance,
    build_single_large_amk_instance,
)
from multipartite_amo import amo_multipartite

EncoderFunc = Callable[..., tuple[CNF, IDPool]]
AMOEncoderFunc = Callable[..., tuple[CNF, IDPool]]


@dataclass
class CountResult:
    clauses: int
    max_var: int
    aux_vars: int


def pysat_atmostk_counts(n: int, k: int, enc: EncType) -> CountResult:
    """Counts for PySAT CardEnc.atmost(x1..xn, k)."""
    if n <= 0:
        return CountResult(clauses=0, max_var=0, aux_vars=0)
    if k >= n:
        return CountResult(clauses=0, max_var=n, aux_vars=0)
    if k == 0:
        return CountResult(clauses=n, max_var=n, aux_vars=0)

    x = list(range(1, n + 1))
    vpool = IDPool(start_from=n + 1)
    cnf = CardEnc.atmost(lits=x, bound=k, vpool=vpool, encoding=enc)
    max_var = vpool.top
    return CountResult(
        clauses=len(cnf.clauses),
        max_var=max_var,
        aux_vars=max(0, max_var - n),
    )


def gen_atmostk_counts(n: int, k: int, encoder_func: EncoderFunc) -> CountResult:
    """Counts for generic encoder_func(lits, bound, vpool)."""
    if n <= 0:
        return CountResult(clauses=0, max_var=0, aux_vars=0)
    if k >= n:
        return CountResult(clauses=0, max_var=n, aux_vars=0)
    if k == 0:
        return CountResult(clauses=n, max_var=n, aux_vars=0)

    x = list(range(1, n + 1))
    vpool = IDPool(start_from=n + 1)
    cnf, vpool = encoder_func(lits=x, bound=k, vpool=vpool)
    max_var = vpool.top
    return CountResult(
        clauses=len(cnf.clauses),
        max_var=max_var,
        aux_vars=max(0, max_var - n),
    )


def pysat_amo_counts(n: int, enc: EncType) -> CountResult:
    return pysat_atmostk_counts(n=n, k=1, enc=enc)


def gen_amo_counts(n: int, encoder_func: AMOEncoderFunc) -> CountResult:
    if n <= 0:
        return CountResult(clauses=0, max_var=0, aux_vars=0)
    if n == 1:
        return CountResult(clauses=0, max_var=1, aux_vars=0)

    x = list(range(1, n + 1))
    vpool = IDPool(start_from=n + 1)
    cnf, vpool = encoder_func(lits=x, vpool=vpool)
    max_var = vpool.top
    return CountResult(
        clauses=len(cnf.clauses),
        max_var=max_var,
        aux_vars=max(0, max_var - n),
    )


def solve_cnf(cnf: CNF, *, dump_path: str = "last.cnf") -> tuple[int, bool]:
    with Solver(name="cadical195", bootstrap_with=cnf) as solver:
        start = time.perf_counter_ns()
        cnf.to_file(dump_path)
        sat = solver.solve()
        end = time.perf_counter_ns()

    return (end - start) // 1_000_000, sat


def runtime_nqueens(n: int, k: int, encoder_func: EncoderFunc) -> tuple[int, bool]:
    enc_time_start = time.perf_counter_ns()
    cnf, _ = build_nqueens_instance(n, k, encoder_func)
    enc_time_ms = (time.perf_counter_ns() - enc_time_start) // 1_000_000

    solve_time_ms, sat = solve_cnf(cnf)
    print(f"n = {n}, enc time = {enc_time_ms} ms, solve time = {solve_time_ms} ms")
    return solve_time_ms, sat


def runtime_pigeonhole(pigeons: int, holes: int, k: int, encoder_func: EncoderFunc) -> tuple[int, bool]:
    cnf, _ = build_pigeonhole_instance(pigeons, holes, k, encoder_func)
    solve_time_ms, sat = solve_cnf(cnf)
    assert sat == (pigeons <= holes * k), (
        f"Error for pigeons={pigeons}, holes={holes}, k={k}, enc={encoder_func.__name__}"
    )
    return solve_time_ms, sat


def runtime_single_large_amk(
    n: int,
    k: int,
    encoder_func: EncoderFunc,
    *,
    forced_true: int | None = None,
    seed: int = 0,
) -> tuple[int, bool]:
    cnf, _ = build_single_large_amk_instance(
        n=n,
        k=k,
        encoder_func=encoder_func,
        forced_true=forced_true,
        seed=seed,
    )
    solve_time_ms, sat = solve_cnf(cnf)
    if forced_true is not None:
        expected = forced_true <= k
        assert sat == expected, (
            f"Error for n={n}, k={k}, forced_true={forced_true}, enc={encoder_func.__name__}"
        )
    return solve_time_ms, sat


def runtime_amo_chain(
    groups: int,
    group_size: int,
    amo_encoder: AMOEncoderFunc,
    *,
    seed: int = 0,
    cyclic: bool = False,
) -> tuple[int, bool]:
    cnf, _ = build_amo_chain_instance(
        groups=groups,
        group_size=group_size,
        amo_encoder=amo_encoder,
        seed=seed,
        cyclic=cyclic,
    )
    return solve_cnf(cnf)


def _plot_metric(df: pd.DataFrame, y_col: str, y_label: str, title: str) -> None:
    import matplotlib.pyplot as plt

    plt.figure()
    for enc_name, sub in df.groupby("encoding"):
        sub = sub.sort_values("n")
        plt.plot(sub["n"], sub[y_col], label=enc_name, marker="*")

    plt.xlabel("n (number of input variables)")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def experiment_counts(ns, pysat_encs, gen_encs, k: int) -> None:
    rows = []
    for n in ns:
        print(f"Processing n = {n}...", end="\r")

        for name, enc in pysat_encs.items():
            res = pysat_atmostk_counts(n, k, enc)
            rows.append(
                {
                    "n": n,
                    "encoding": f"PySAT {name}",
                    "clauses": res.clauses,
                    "aux_vars": res.aux_vars,
                }
            )

        for name, enc_func in gen_encs.items():
            res = gen_atmostk_counts(n, k, enc_func)
            rows.append(
                {
                    "n": n,
                    "encoding": f"Gen {name}",
                    "clauses": res.clauses,
                    "aux_vars": res.aux_vars,
                }
            )

    df = pd.DataFrame(rows)
    _plot_metric(df, "clauses", "# clauses", f"AtMost{k} clause growth")
    _plot_metric(df, "aux_vars", "# auxiliary vars", f"AtMost{k} aux-var growth")


def experiment_amo_counts(ns, pysat_encs, gen_encs) -> None:
    rows = []
    for n in ns:
        print(f"Processing AMO n = {n}...", end="\r")

        for name, enc in pysat_encs.items():
            res = pysat_amo_counts(n, enc)
            rows.append(
                {
                    "n": n,
                    "encoding": f"PySAT {name}",
                    "clauses": res.clauses,
                    "aux_vars": res.aux_vars,
                }
            )

        for name, enc_func in gen_encs.items():
            res = gen_amo_counts(n, enc_func)
            rows.append(
                {
                    "n": n,
                    "encoding": f"Gen {name}",
                    "clauses": res.clauses,
                    "aux_vars": res.aux_vars,
                }
            )

    df = pd.DataFrame(rows)
    _plot_metric(df, "clauses", "# clauses", "AMO clause growth")
    _plot_metric(df, "aux_vars", "# auxiliary vars", "AMO aux-var growth")


def enc_type_to_enc_func(enc_type: EncType) -> EncoderFunc:
    def encoder(lits, bound, vpool):
        cnf = CardEnc.atmost(lits=lits, bound=bound, vpool=vpool, encoding=enc_type)
        return cnf, vpool

    return encoder


def make_practical_product_encoder(
    product_encoder: EncoderFunc,
    *,
    direct_encoding: EncType = EncType.seqcounter,
    min_n_for_product: int | None = None,
) -> EncoderFunc:
    """
    Hybrid strategy:
      - Use direct PySAT AtMostK for small/medium n (better constants in practice).
      - Switch to product-style encoder only for larger n.
    """

    def encoder(lits, bound, vpool):
        n = len(lits)
        threshold = (
            min_n_for_product
            if min_n_for_product is not None
            else (bound + 1) ** (bound + 1)
        )
        if n <= threshold:
            cnf = CardEnc.atmost(
                lits=lits,
                bound=bound,
                vpool=vpool,
                encoding=direct_encoding,
            )
            return cnf, vpool
        return product_encoder(lits=lits, bound=bound, vpool=vpool)

    encoder.__name__ = f"practical_{product_encoder.__name__}"
    return encoder


def make_clique_amo_encoder(amk_encoder: EncoderFunc) -> AMOEncoderFunc:
    def encoder(lits, vpool):
        return amo_clique(lits=lits, vpool=vpool, enc_func=amk_encoder)

    encoder.__name__ = f"clique_amo_{amk_encoder.__name__}"
    return encoder


def make_multipartite_amo_encoder(
    part_amo_encoder: EncoderFunc,
    am2_encoder: EncoderFunc,
) -> AMOEncoderFunc:
    def encoder(lits, vpool):
        return amo_multipartite(
            lits=lits,
            vpool=vpool,
            part_amo_encoder=part_amo_encoder,
            am2_encoder=am2_encoder,
        )

    encoder.__name__ = f"multipartite_amo_{part_amo_encoder.__name__}_{am2_encoder.__name__}"
    return encoder


def make_multipartite_amoz_encoder(
    part_amoz_encoder,
    am2_encoder: EncoderFunc,
) -> AMOEncoderFunc:
    def encoder(lits, vpool):
        return amo_multipartite(
            lits=lits,
            vpool=vpool,
            part_amoz_encoder=part_amoz_encoder,
            am2_encoder=am2_encoder,
        )

    encoder.__name__ = f"multipartite_amoz_{part_amoz_encoder.__name__}_{am2_encoder.__name__}"
    return encoder


def experiment_times(ns, encs, k: int, trials: int = 2) -> None:
    rows = []
    for n in ns:
        print(f"Processing n = {n}...", end="\r")
        reference_sol = None

        for name, enc in encs.items():
            total_time = 0
            sat = None
            for _ in range(trials):
                elapsed_ms, sat = runtime_nqueens(n, k, enc)
                total_time += elapsed_ms

            avg_time = total_time / trials
            if reference_sol is None:
                reference_sol = sat
            elif sat != reference_sol:
                print(f"Error: encoding {name} gives a different solution for n={n}, k={k}")

            rows.append({"n": n, "encoding": name, "time": avg_time})

    df = pd.DataFrame(rows)
    _plot_metric(df, "time", "time (ms)", f"AtMost{k} time growth")


def experiment_times_single_large_amk(
    ns,
    encs,
    k: int,
    *,
    trials: int = 3,
    forced_true: int | None = None,
    seed: int = 0,
) -> None:
    rows = []
    for n in ns:
        print(f"Processing single-AMK n = {n}...", end="\r")
        reference_sol = None

        for name, enc in encs.items():
            total_time = 0
            sat = None
            for t in range(trials):
                elapsed_ms, sat = runtime_single_large_amk(
                    n=n,
                    k=k,
                    encoder_func=enc,
                    forced_true=forced_true,
                    seed=seed + t,
                )
                total_time += elapsed_ms

            avg_time = total_time / trials
            if reference_sol is None:
                reference_sol = sat
            elif sat != reference_sol:
                print(f"Error: encoding {name} gives a different solution for n={n}, k={k}")

            rows.append({"n": n, "encoding": name, "time": avg_time})

    title = (
        f"Single AMK runtime (forced_true={forced_true})"
        if forced_true is not None
        else "Single AMK runtime"
    )
    df = pd.DataFrame(rows)
    _plot_metric(df, "time", "time (ms)", title)


def experiment_times_amo_chain(
    group_counts,
    group_size: int,
    amo_encs,
    *,
    trials: int = 3,
    seed: int = 0,
    cyclic: bool = False,
) -> None:
    rows = []
    for groups in group_counts:
        n = groups * group_size
        print(f"Processing AMO-chain n = {n}...", end="\r")
        reference_sol = None

        for name, enc in amo_encs.items():
            total_time = 0
            sat = None
            for t in range(trials):
                elapsed_ms, sat = runtime_amo_chain(
                    groups=groups,
                    group_size=group_size,
                    amo_encoder=enc,
                    seed=seed + t,
                    cyclic=cyclic,
                )
                total_time += elapsed_ms

            avg_time = total_time / trials
            if reference_sol is None:
                reference_sol = sat
            elif sat != reference_sol:
                print(
                    f"Error: encoding {name} gives a different solution for groups={groups}, group_size={group_size}"
                )

            rows.append({"n": n, "groups": groups, "encoding": name, "time": avg_time})

    title = f"AMO chain runtime (group_size={group_size}, cyclic={cyclic})"
    df = pd.DataFrame(rows)
    _plot_metric(df, "time", "time (ms)", title)


def main() -> None:
    k = 2

    pysat_encs = {
        "seqcounter": EncType.seqcounter,
        "cardnetwrk": EncType.cardnetwrk,
        # "sortnetwork": EncType.sortnetwrk
        # "mtotalizer": EncType.mtotalizer
    }

    practical_cutoff = (k+1) ** k
    gen_encs = {
        "gpe": make_practical_product_encoder(
            amk_gpe, direct_encoding=EncType.seqcounter, min_n_for_product=practical_cutoff
        ),
        "dgpe": make_practical_product_encoder(
            amk_dgpe, direct_encoding=EncType.seqcounter, min_n_for_product=practical_cutoff
        ),
    }

    total_encs = {name: enc_type_to_enc_func(enc) for name, enc in pysat_encs.items()}
    total_encs.update(gen_encs)

    amo_pysat_encs = {
        "pairwise": EncType.pairwise,
        "seqcounter": EncType.seqcounter,
        "cardnetwrk": EncType.cardnetwrk,
    }
    amo_gen_encs = {
        "clique(seqcounter-am2)": make_clique_amo_encoder(
            enc_type_to_enc_func(EncType.seqcounter)
        ),
        # "clique(cardnetwrk-am2)": make_clique_amo_encoder(
        #     enc_type_to_enc_func(EncType.cardnetwrk)
        # ),
        "clique(dgpe)": make_clique_amo_encoder(
            amk_dgpe
        ),
        "clique(gpe)": make_clique_amo_encoder(
            amk_gpe
        ),
        "multipartite(amoz_gpe,gpe-am2)": make_multipartite_amoz_encoder(
            amoz_gpe, amk_gpe
        ),
        "multipartite(amoz_gpe,dgpe-am2)": make_multipartite_amoz_encoder(
            amoz_gpe, amk_dgpe
        ),
         "multipartite(amoz_gpe,seq-am2)": make_multipartite_amoz_encoder(
            amoz_gpe, enc_type_to_enc_func(EncType.seqcounter),
        ),
        "multipartite(gpe+imp,gpe-am2)": make_multipartite_amo_encoder(
            amk_gpe, amk_gpe
        ),
        "multipartite(seq+imp,seq-am2)": make_multipartite_amo_encoder(
            enc_type_to_enc_func(EncType.seqcounter),
            enc_type_to_enc_func(EncType.seqcounter),
        ),

        "multipartite(seq+imp,dgpe-am2)": make_multipartite_amo_encoder(
            enc_type_to_enc_func(EncType.seqcounter),
            amk_dgpe
        ),
        "multipartite(seq+imp,gpe-am2)": make_multipartite_amo_encoder(
            enc_type_to_enc_func(EncType.seqcounter),
            amk_gpe
        ),
        "gpe": lambda lits, vpool: amk_gpe(lits=lits, bound=1, vpool=vpool),
        "seqcounter": lambda lits, vpool: enc_type_to_enc_func(EncType.seqcounter)(lits=lits, bound=1, vpool=vpool)
    }

 
    amo_runtime_group_counts = list(range(1_000, 10_001, 1_000))
    amo_runtime_group_size = 10
    amo_runtime_encs = {
        "gpe": amo_gen_encs["gpe"],
        "clique(dgpe)": amo_gen_encs["clique(dgpe)"],
        "multipartite(amoz_gpe,dgpe-am2)": amo_gen_encs["multipartite(amoz_gpe,dgpe-am2)"],
        "multipartite(seq+imp,dgpe-am2)": amo_gen_encs["multipartite(seq+imp,dgpe-am2)"],
        "seq": amo_gen_encs["seqcounter"]
    }
    single_amk_ns = list(range(10_000, 50_001, 5_000))

    ns_queens = list(range(20, 200, 10))
    # experiment_times(ns_queens, total_encs, k)
    experiment_times_single_large_amk(single_amk_ns, total_encs, k, trials=3, forced_true=k+1)      # SAT
    # experiment_times_single_large_amk(single_amk_ns, total_encs, k, trials=3, forced_true=k + 1)  # UNSAT
    # experiment_counts(ns, pysat_encs, gen_encs, k)
    # experiment_amo_counts(ns, amo_pysat_encs, amo_gen_encs)
    # experiment_times_amo_chain(
    #     amo_runtime_group_counts,
    #     amo_runtime_group_size,
    #     amo_runtime_encs,
    #     trials=2,
    #     seed=0,
    #     cyclic=True,
    # )


if __name__ == "__main__":
    main()
