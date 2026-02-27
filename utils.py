from __future__ import annotations

from dataclasses import dataclass
import os
import re
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from pysat.card import CardEnc, EncType
from pysat.formula import CNF, IDPool
from pysat.solvers import Solver

EncoderFunc = Callable[..., tuple[CNF, IDPool]]


@dataclass
class CountResult:
    clauses: int
    max_var: int
    aux_vars: int


def ensure_plot_env(base_dir: Path) -> None:
    if "XDG_CACHE_HOME" not in os.environ:
        xdg_cache = base_dir / ".cache"
        xdg_cache.mkdir(parents=True, exist_ok=True)
        os.environ["XDG_CACHE_HOME"] = str(xdg_cache)

    if "MPLCONFIGDIR" not in os.environ:
        mpl_cache = base_dir / ".mplconfig"
        mpl_cache.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_cache)


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "plot"


def _format_coord(value) -> str:
    if isinstance(value, int) or (isinstance(value, float) and float(value).is_integer()):
        return str(int(value))
    return f"{float(value):.10g}"


def write_pgfplots(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    title: str,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{_slugify(title)}_{_slugify(y_col)}.tex"

    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        f"  title={{{_latex_escape(title)}}},",
        f"  xlabel={{{_latex_escape(x_label)}}},",
        f"  ylabel={{{_latex_escape(y_label)}}},",
        r"  grid=major,",
        r"  legend pos=north west,",
        r"]",
    ]

    for enc_name, sub in df.groupby("encoding"):
        sub = sub.sort_values(x_col)
        coords = " ".join(
            f"({_format_coord(x)}, {_format_coord(y)})"
            for x, y in zip(sub[x_col], sub[y_col])
        )
        lines.append(r"\addplot+[mark=*, line width=0.9pt] coordinates {" + coords + r"};")
        lines.append(r"\addlegendentry{" + _latex_escape(str(enc_name)) + r"}")

    lines.extend([r"\end{axis}", r"\end{tikzpicture}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def solve_cnf(cnf: CNF, *, dump_path: str | None = None) -> tuple[int, bool]:
    with Solver(name="cadical195", bootstrap_with=cnf) as solver:
        if dump_path:
            cnf.to_file(dump_path)
        start = time.perf_counter_ns()
        sat = solver.solve()
        end = time.perf_counter_ns()

    return (end - start) // 1_000_000, sat


def run_timed_trials(
    trials: int,
    build_trial: Callable[[int], tuple[CNF, bool | None]],
) -> tuple[float, float, float, bool]:
    total_enc_ms = 0.0
    total_solve_ms = 0.0
    sat_ref: bool | None = None

    for t in range(trials):
        enc_time_start = time.perf_counter_ns()
        cnf, expected_sat = build_trial(t)
        enc_ms = (time.perf_counter_ns() - enc_time_start) / 1_000_000

        solve_ms, sat = solve_cnf(cnf)
        total_enc_ms += enc_ms
        total_solve_ms += solve_ms

        if expected_sat is not None and sat != expected_sat:
            raise AssertionError("Unexpected SAT result for benchmark trial")

        if sat_ref is None:
            sat_ref = sat
        elif sat != sat_ref:
            raise AssertionError("SAT result changed across benchmark trials")

    assert sat_ref is not None
    avg_enc_ms = total_enc_ms / trials
    avg_solve_ms = total_solve_ms / trials
    return avg_enc_ms, avg_solve_ms, avg_enc_ms + avg_solve_ms, sat_ref


def benchmark_runtime_points(
    points,
    encs,
    *,
    trials: int,
    progress_label: str,
    trial_builder: Callable[[int, Callable[..., tuple[CNF, IDPool]], int], tuple[CNF, bool | None]],
    x_value: Callable[[int], int] = lambda x: x,
) -> pd.DataFrame:
    rows = []
    for point in points:
        print(f"Processing {progress_label} = {point}...", end="\r")
        reference_sol = None

        for name, enc in encs.items():
            avg_enc_ms, avg_solve_ms, avg_end_to_end_ms, sat = run_timed_trials(
                trials,
                lambda t, point=point, enc=enc: trial_builder(point, enc, t),
            )

            if reference_sol is None:
                reference_sol = sat
            elif sat != reference_sol:
                print(f"Error: encoding {name} gives a different solution for {progress_label}={point}")

            rows.append(
                {
                    "n": x_value(point),
                    "encoding": name,
                    "time": avg_solve_ms,
                    "enc_time": avg_enc_ms,
                    "end_to_end": avg_end_to_end_ms,
                }
            )

    return pd.DataFrame(rows)


def atmostk_counts(n: int, k: int, encoder_func: EncoderFunc) -> CountResult:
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


def plot_metric(
    df: pd.DataFrame,
    y_col: str,
    y_label: str,
    title: str,
    *,
    base_dir: Path,
    x_col: str = "n",
    x_label: str = "$n$",
) -> None:
    ensure_plot_env(base_dir)
    import matplotlib.pyplot as plt

    plt.figure()
    for enc_name, sub in df.groupby("encoding"):
        sub = sub.sort_values(x_col)
        plt.plot(sub[x_col], sub[y_col], label=enc_name, marker="*")

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    plt.close()

    out_path = write_pgfplots(
        df,
        x_col=x_col,
        y_col=y_col,
        x_label=x_label,
        y_label=y_label,
        title=title,
        out_dir=base_dir / "pgfplots",
    )
    print(f"Wrote PGFPlots to {out_path}")


def plot_runtime_metrics(df: pd.DataFrame, title: str, *, base_dir: Path) -> None:
    plot_metric(df, "time", "solve time (ms)", title, base_dir=base_dir)
    plot_metric(
        df,
        "enc_time",
        "encoding time (ms)",
        f"{title} [encoding]",
        base_dir=base_dir,
    )
    plot_metric(
        df,
        "end_to_end",
        "end-to-end time (ms)",
        f"{title} [end-to-end]",
        base_dir=base_dir,
    )


def enc_type_to_enc_func(enc_type: EncType) -> EncoderFunc:
    def encoder(lits, bound, vpool):
        cnf = CardEnc.atmost(lits=lits, bound=bound, vpool=vpool, encoding=enc_type)
        return cnf, vpool

    return encoder


def normalize_encoders(enc_defs: dict[str, EncType | EncoderFunc]) -> dict[str, EncoderFunc]:
    out: dict[str, EncoderFunc] = {}
    for name, enc in enc_defs.items():
        out[name] = enc if callable(enc) else enc_type_to_enc_func(enc)
    return out


def hybrid_encoder(
    large_encoder: EncoderFunc,
    *,
    direct_encoding: EncType = EncType.seqcounter,
    min_n_for_large: int | None = None,
) -> EncoderFunc:
    def encoder(lits, bound, vpool):
        n = len(lits)
        threshold = (
            min_n_for_large
            if min_n_for_large is not None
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
        return large_encoder(lits=lits, bound=bound, vpool=vpool)

    encoder.__name__ = f"hybrid_{large_encoder.__name__}"
    return encoder
