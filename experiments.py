#!/usr/bin/env python3
from __future__ import annotations

import pandas as pd
import argparse
from pathlib import Path

from pysat.card import EncType


from dgc import amk_dgc
from dpe import amk_dgpe
from seqcounter_amk import amk_seqcounter
from instance_generators import (
    build_job_assignment_amk_instance,
    build_nqueens_instance,
    build_single_large_amk_instance,
)
from utils import (
    EncoderFunc,
    atmostk_counts,
    benchmark_runtime_points,
    hybrid_encoder,
    normalize_encoders,
    plot_metric,
    plot_runtime_metrics,
)

BASE_DIR = Path(__file__).resolve().parent


def dgc_with_k2_family(k2_family: str) -> EncoderFunc:
    def encoder(lits, bound, vpool):
        return amk_dgc(lits=lits, bound=bound, vpool=vpool, k2_family=k2_family)

    encoder.__name__ = f"amk_dgc_{k2_family}"
    return encoder


def experiment_counts(ns, encs, k: int) -> None:
    rows = []
    for n in ns:
        print(f"Processing n = {n}...", end="\r")

        for name, enc_func in encs.items():
            res = atmostk_counts(n, k, enc_func)
            rows.append(
                {
                    "n": n,
                    "encoding": name,
                    "clauses": res.clauses,
                    "aux_vars": res.aux_vars,
                }
            )

    df = pd.DataFrame(rows)
    plot_metric(df, "clauses", "# clauses", f"AtMost{k} clause growth", base_dir=BASE_DIR)
    plot_metric(df, "aux_vars", "# auxiliary vars", f"AtMost{k} aux-var growth", base_dir=BASE_DIR)



def experiment_times_queens(ns, encs, k: int, trials: int = 2) -> None:
    df = benchmark_runtime_points(
        ns,
        encs,
        trials=trials,
        progress_label="n",
        trial_builder=lambda n, enc, _t: (build_nqueens_instance(n, k, enc)[0], None),
    )
    plot_runtime_metrics(df, f"AtMost{k} time growth", base_dir=BASE_DIR)


def experiment_times_single_large_amk(
    ns,
    encs,
    k: int,
    *,
    trials: int = 3,
    forced_true: int | None = None,
    seed: int = 0,
) -> None:
    title = (
        f"Single AMK runtime (forced_true={forced_true})"
        if forced_true is not None
        else "Single AMK runtime"
    )
    expected_sat = forced_true <= k if forced_true is not None else None
    df = benchmark_runtime_points(
        ns,
        encs,
        trials=trials,
        progress_label="single-AMK n",
        trial_builder=lambda n, enc, t: (
            build_single_large_amk_instance(
                n=n,
                k=k,
                encoder_func=enc,
                forced_true=forced_true,
                seed=seed + t,
            )[0],
            expected_sat,
        ),
    )
    plot_runtime_metrics(df, title, base_dir=BASE_DIR)


def experiment_times_job_assignment_amk(
    machines_list,
    jobs:int, 
    k: int,
    encs,
    *,
    trials: int = 3,
    require_exactly_one_machine_per_job: bool = False,
) -> None:
    mode = "exactly-one" if require_exactly_one_machine_per_job else "at-least-one"
    title = f"Job assignment AMk runtime (N sweep, k={k}, {mode})"
    df = benchmark_runtime_points(
        machines_list,
        encs,
        trials=trials,
        progress_label="# machines",
        trial_builder=lambda machines, enc, _t: (
            build_job_assignment_amk_instance(
                jobs=jobs,
                machines=machines,
                k=k,
                encoder_func=enc,
                require_exactly_one_machine_per_job=require_exactly_one_machine_per_job,
            )[0],
            jobs <= min(machines, k) * k,
        ),
    )
    plot_runtime_metrics(df, title, base_dir=BASE_DIR)

def main() -> None:

    argparser = argparse.ArgumentParser(description="Experiments for Cardinality Encodings")
    argparser.add_argument("-k", "--k", type=int, default=3, help="k for AtMostK")
    argparser.add_argument(
        "--dgc-k2-family",
        choices=["sperner", "pair", "both"],
        default="both",
        help="k=2 family used by DGC (ignored for k>2).",
    )

    argparser.add_argument("--job-assignment", action="store_true", help="Run job assignment experiment")
    argparser.add_argument("--single-amk", action="store_true", help="Run single AMk experiment")
    argparser.add_argument("--counts", action="store_true", help="Run counts experiment")
    args = argparser.parse_args()
    k = args.k

    RUN_JOB_ASSIGMENT = args.job_assignment
    RUN_SINGLE_AMK = args.single_amk
    RUN_COUNTS = args.counts

    if not (RUN_JOB_ASSIGMENT or RUN_SINGLE_AMK or RUN_COUNTS):
        argparser.error("No experiment specified. Use --job-assignment, --single-amk, or --counts.")

    practical_cutoff = (k+1) ** k
    if k == 2 and args.dgc_k2_family == "both":
        dgc_families = ["sperner", "pair"]
    else:
        dgc_families = [args.dgc_k2_family if k == 2 else "sperner"]

    enc_defs: dict[str, EncType | EncoderFunc] = {
        # "seqcounter": EncType.seqcounter,
        "seqcounter_native": amk_seqcounter,
        # "gpe": hybrid_encoder(
        #     amk_gpe, direct_encoding=EncType.seqcounter, min_n_for_large=practical_cutoff
        # ),
        "dgpe": hybrid_encoder(
            amk_dgpe, direct_encoding=EncType.seqcounter, min_n_for_large=practical_cutoff
        ),
    }
    for family in dgc_families:
        suffix = "" if (k != 2 or len(dgc_families) == 1 and family == "sperner") else f"_{family}"
        enc_defs[f"dgc{suffix}"] = hybrid_encoder(
            dgc_with_k2_family(family),
            direct_encoding=EncType.seqcounter,
            min_n_for_large=practical_cutoff,
        )
        enc_defs[f"dgc_dgpe{suffix}"] = hybrid_encoder(
            dgc_with_k2_family(family),
            direct_encoding=amk_dgpe,
            min_n_for_large=practical_cutoff,
        )

    total_encs = normalize_encoders(enc_defs)


    if RUN_SINGLE_AMK:
        if k == 2:
            single_amk_ns = list(range(5_000, 500_001, 20_000))
        elif k >= 3:
            single_amk_ns = list(range(1_000, 20_001, 500))
        experiment_times_single_large_amk(single_amk_ns, total_encs, k, trials=3, forced_true=k + 1)  # UNSAT
     # experiment_times_single_large_amk(single_amk_ns, total_encs, k, trials=3, forced_true=k)      # SAT

    if RUN_COUNTS:
        omit_encodings = ["totalizer", "mtotalizer"]
        count_encs = {name: enc for name, enc in total_encs.items() if name not in omit_encodings}
        count_ns = list(range(500, 500_001, 20_000))
        experiment_counts(count_ns, count_encs, k)
   
    if RUN_JOB_ASSIGMENT:
        job_assignment_jobs = 3
        job_assignment_machines = list(range(200, 50001, 2000))
        preferred_job_encs = ["seqcounter_native", "gpe", "dgpe"]
        preferred_job_encs.extend(name for name in total_encs if name.startswith("dgc"))
        job_assignment_runtime_encs = {
            name: total_encs[name] for name in preferred_job_encs if name in total_encs
        }
        experiment_times_job_assignment_amk(
            machines_list=job_assignment_machines,
            jobs = job_assignment_jobs,
            k=k,
            encs=job_assignment_runtime_encs,
            trials=3,
            require_exactly_one_machine_per_job=False,
        )


if __name__ == "__main__":
    main()
