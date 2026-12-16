"""Стенд верификации и измерения производительности для ЛР7."""

import argparse
import csv
import json
from pathlib import Path

from mpi4py import MPI
import numpy as np

from src.data_gen import (
    generate_tridiagonal_system,
    tridiagonal_matvec,
    tridiagonal_to_dense,
)
from src.thomas_parallel import (
    distribute_tridiagonal,
    gather_solution,
    parallel_thomas_basic_kernel,
    parallel_thomas_optimized_kernel,
)
from src.thomas_sequential import (
    thomas_sequential_basic,
    thomas_sequential_optimized,
)


def append_rows(csv_path, fieldnames, rows):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def measure_mpi(comm, fn, warmup=1, repeats=5):
    for _ in range(warmup):
        comm.Barrier()
        fn()
        comm.Barrier()

    times = []
    last_res = None
    for _ in range(repeats):
        comm.Barrier()
        t0 = MPI.Wtime()
        last_res = fn()
        comm.Barrier()
        dt = MPI.Wtime() - t0
        max_dt = comm.reduce(dt, op=MPI.MAX, root=0)
        if comm.Get_rank() == 0:
            times.append(float(max_dt))
    return times, last_res


def run_verify(cfg, results_dir, comm):
    """Этап 1.2 и 3.1: проверка точности на N=100, 1000, 10000 (в т.ч. против numpy.linalg.solve)."""
    rank = comm.Get_rank()
    size = comm.Get_size()
    seed = int(cfg["seed"])
    rows = []

    for n in cfg["verify_sizes"]:
        if rank == 0:
            a, b, c, d, x_true = generate_tridiagonal_system(n, seed=seed + n)
        else:
            a = b = c = d = x_true = None

        if size == 1:
            x_seq_b = thomas_sequential_basic(a, b, c, d)
            x_seq_o = thomas_sequential_optimized(a, b, c, d)
            res_b = float(np.max(np.abs(tridiagonal_matvec(a, b, c, x_seq_b) - d)))
            res_o = float(np.max(np.abs(tridiagonal_matvec(a, b, c, x_seq_o) - d)))
            err_true_b = float(np.max(np.abs(x_seq_b - x_true)))
            err_true_o = float(np.max(np.abs(x_seq_o - x_true)))

            if n <= 1000:
                A_dense = tridiagonal_to_dense(a, b, c)
                x_np = np.linalg.solve(A_dense, d)
                err_np_b = float(np.max(np.abs(x_seq_b - x_np)))
                err_np_o = float(np.max(np.abs(x_seq_o - x_np)))
            else:
                err_np_b = float("nan")
                err_np_o = float("nan")

            for name, err_t, err_np, res_inf in [
                ("seq_basic", err_true_b, err_np_b, res_b),
                ("seq_opt", err_true_o, err_np_o, res_o),
            ]:
                rows.append(
                    {
                        "N": n,
                        "processes": 1,
                        "variant": name,
                        "max_err_true": f"{err_t:.3e}",
                        "max_err_numpy": f"{err_np:.3e}" if np.isfinite(err_np) else "N/A",
                        "max_err_seq": "0.000e+00",
                        "residual_inf": f"{res_inf:.3e}",
                    }
                )
            print(
                f"[VERIFY] N={n:6d} p=1 | seq_basic err_true={err_true_b:.2e} "
                f"(vs numpy={err_np_b:.2e}) | seq_opt err_true={err_true_o:.2e}",
                flush=True,
            )
        else:
            n_val, counts, displs, la, lb, lc, ld = distribute_tridiagonal(a, b, c, d, comm)
            lx_b = parallel_thomas_basic_kernel(la, lb, lc, ld, comm)
            x_par_b = gather_solution(lx_b, n_val, counts, displs, comm)

            lx_o = parallel_thomas_optimized_kernel(la, lb, lc, ld, comm)
            x_par_o = gather_solution(lx_o, n_val, counts, displs, comm)

            if rank == 0:
                x_seq = thomas_sequential_optimized(a, b, c, d)
                x_np = np.linalg.solve(tridiagonal_to_dense(a, b, c), d) if n <= 1000 else None

                for name, x_sol in [("par_basic", x_par_b), ("par_opt", x_par_o)]:
                    err_t = float(np.max(np.abs(x_sol - x_true)))
                    err_s = float(np.max(np.abs(x_sol - x_seq)))
                    err_np = float(np.max(np.abs(x_sol - x_np))) if x_np is not None else float("nan")
                    res_inf = float(np.max(np.abs(tridiagonal_matvec(a, b, c, x_sol) - d)))
                    rows.append(
                        {
                            "N": n,
                            "processes": size,
                            "variant": name,
                            "max_err_true": f"{err_t:.3e}",
                            "max_err_numpy": f"{err_np:.3e}" if np.isfinite(err_np) else "N/A",
                            "max_err_seq": f"{err_s:.3e}",
                            "residual_inf": f"{res_inf:.3e}",
                        }
                    )
                print(
                    f"[VERIFY] N={n:6d} p={size} | par_basic vs seq={np.max(np.abs(x_par_b - x_seq)):.2e} | "
                    f"par_opt vs seq={np.max(np.abs(x_par_o - x_seq)):.2e}",
                    flush=True,
                )

    if rank == 0:
        append_rows(
            results_dir / "lab7_verification.csv",
            ["N", "processes", "variant", "max_err_true", "max_err_numpy", "max_err_seq", "residual_inf"],
            rows,
        )


def run_benchmark(cfg, results_dir, comm):
    """Этапы 1.2, 3.2, 3.3: замеры производительности для N от 10 000 до 1 000 000."""
    rank = comm.Get_rank()
    size = comm.Get_size()
    warmup = int(cfg["warmup"])
    repeats = int(cfg["repeats"])
    seed = int(cfg["seed"])

    agg_rows = []
    raw_rows = []

    for n in cfg["benchmark_sizes"]:
        if rank == 0:
            a, b, c, d, x_true = generate_tridiagonal_system(n, seed=seed + n)
        else:
            a = b = c = d = x_true = None

        if size == 1:
            for var_name, fn in [
                ("seq_basic", lambda: thomas_sequential_basic(a, b, c, d)),
                ("seq_opt", lambda: thomas_sequential_optimized(a, b, c, d)),
            ]:
                times, x_sol = measure_mpi(comm, fn, warmup=warmup, repeats=repeats)
                err_t = float(np.max(np.abs(x_sol - x_true)))
                for idx, tv in enumerate(times, start=1):
                    raw_rows.append(
                        {
                            "N": n, "processes": 1, "variant": var_name,
                            "scope": "solver", "run": idx, "time_sec": f"{tv:.8f}",
                        }
                    )
                agg_rows.append(
                    {
                        "N": n, "processes": 1, "variant": var_name,
                        "median_solver_sec": f"{np.median(times):.8f}",
                        "mean_solver_sec": f"{np.mean(times):.8f}",
                        "std_solver_sec": f"{np.std(times):.8f}",
                        "median_total_sec": f"{np.median(times):.8f}",
                        "max_err_true": f"{err_t:.3e}",
                    }
                )
                print(
                    f"[BENCH] N={n:7d} p=1 {var_name:10s}: median={np.median(times)*1000:8.3f} ms, err={err_t:.2e}",
                    flush=True,
                )
        else:
            # Предварительно распределяем данные для чистого замера ядра решателя
            n_val, counts, displs, la, lb, lc, ld = distribute_tridiagonal(a, b, c, d, comm)

            for var_name, kernel_fn in [
                ("par_basic", lambda: parallel_thomas_basic_kernel(la, lb, lc, ld, comm)),
                ("par_opt", lambda: parallel_thomas_optimized_kernel(la, lb, lc, ld, comm)),
            ]:
                times_kernel, last_lx = measure_mpi(comm, kernel_fn, warmup=warmup, repeats=repeats)

                # Отдельно замеряем полное время (Scatterv + решение + Gatherv) для прозрачности
                def full_pipeline(kfn=kernel_fn):
                    nv, cnts, dspl, l_a, l_b, l_c, l_d = distribute_tridiagonal(a, b, c, d, comm)
                    if var_name == "par_basic":
                        l_x = parallel_thomas_basic_kernel(l_a, l_b, l_c, l_d, comm)
                    else:
                        l_x = parallel_thomas_optimized_kernel(l_a, l_b, l_c, l_d, comm)
                    return gather_solution(l_x, nv, cnts, dspl, comm)

                times_total, x_full = measure_mpi(comm, full_pipeline, warmup=1, repeats=3)

                if rank == 0:
                    err_t = float(np.max(np.abs(x_full - x_true)))
                    for idx, tv in enumerate(times_kernel, start=1):
                        raw_rows.append(
                            {
                                "N": n, "processes": size, "variant": var_name,
                                "scope": "solver", "run": idx, "time_sec": f"{tv:.8f}",
                            }
                        )
                    agg_rows.append(
                        {
                            "N": n, "processes": size, "variant": var_name,
                            "median_solver_sec": f"{np.median(times_kernel):.8f}",
                            "mean_solver_sec": f"{np.mean(times_kernel):.8f}",
                            "std_solver_sec": f"{np.std(times_kernel):.8f}",
                            "median_total_sec": f"{np.median(times_total):.8f}",
                            "max_err_true": f"{err_t:.3e}",
                        }
                    )
                    print(
                        f"[BENCH] N={n:7d} p={size} {var_name:10s}: "
                        f"solver={np.median(times_kernel)*1000:8.3f} ms, "
                        f"total={np.median(times_total)*1000:8.3f} ms, err={err_t:.2e}",
                        flush=True,
                    )

    if rank == 0:
        append_rows(
            results_dir / "lab7_raw.csv",
            ["N", "processes", "variant", "scope", "run", "time_sec"],
            raw_rows,
        )
        append_rows(
            results_dir / "lab7_performance.csv",
            [
                "N", "processes", "variant",
                "median_solver_sec", "mean_solver_sec", "std_solver_sec",
                "median_total_sec", "max_err_true",
            ],
            agg_rows,
        )


def main():
    parser = argparse.ArgumentParser(description="Стенд ЛР7: параллельный метод прогонки.")
    parser.add_argument("--config", default="configs/lab7.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--mode", choices=["verify", "benchmark"], required=True)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    results_dir = Path(args.results_dir)

    if args.mode == "verify":
        run_verify(cfg, results_dir, comm)
    else:
        run_benchmark(cfg, results_dir, comm)


if __name__ == "__main__":
    main()
