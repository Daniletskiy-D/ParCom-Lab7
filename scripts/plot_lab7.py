"""Построение графиков для отчёта по ЛР7 (параллельный метод прогонки)."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    }
)


def read_csv(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = read_csv(Path("results/lab7_performance.csv"))
    if not rows:
        print("Нет данных в results/lab7_performance.csv")
        return

    images_dir = Path("images")
    images_dir.mkdir(parents=True, exist_ok=True)

    sizes_N = sorted({int(r["N"]) for r in rows})
    procs_par = sorted({int(r["processes"]) for r in rows if int(r["processes"]) > 1})

    # Словарь базового времени последовательной оптимизированной прогонки
    seq_opt_map = {
        int(r["N"]): float(r["median_solver_sec"])
        for r in rows
        if r["variant"] == "seq_opt"
    }
    seq_basic_map = {
        int(r["N"]): float(r["median_solver_sec"])
        for r in rows
        if r["variant"] == "seq_basic"
    }

    # === График 1: Время выполнения в зависимости от размера системы N ===
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    t_sb = [seq_basic_map[n] * 1000.0 for n in sizes_N]
    t_so = [seq_opt_map[n] * 1000.0 for n in sizes_N]
    axes[0].plot(sizes_N, t_sb, "o--", color="#636363", linewidth=1.8, label="Последовательная (базовая)")
    axes[0].plot(sizes_N, t_so, "s-", color="#000000", linewidth=2.0, label="Последовательная (оптим.)")

    colors = {2: "#1b9e77", 4: "#d95f02", 8: "#7570b3"}
    markers = {2: "^-", 4: "D-", 8: "*-"}
    for p in procs_par:
        p_rows = {
            int(r["N"]): float(r["median_solver_sec"]) * 1000.0
            for r in rows
            if r["variant"] == "par_opt" and int(r["processes"]) == p
        }
        ys = [p_rows[n] for n in sizes_N if n in p_rows]
        xs = [n for n in sizes_N if n in p_rows]
        axes[0].plot(xs, ys, markers.get(p, "o-"), color=colors.get(p, "#333333"), linewidth=1.8, label=f"Параллельная оптим. (p={p})")

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Размер системы N (число уравнений)")
    axes[0].set_ylabel("Время решения, мс (лог. шкала)")
    axes[0].set_title("Время выполнения в зависимости от размера N", fontweight="bold")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.4)
    axes[0].legend(loc="best")

    # Правый график: сравнение базовой и оптимизированной версий при N = max(sizes_N)
    n_max = max(sizes_N)
    labels_bar = ["seq (p=1)"] + [f"par (p={p})" for p in procs_par]
    basic_vals = [seq_basic_map[n_max] * 1000.0]
    opt_vals = [seq_opt_map[n_max] * 1000.0]
    for p in procs_par:
        rb = next(r for r in rows if int(r["N"]) == n_max and int(r["processes"]) == p and r["variant"] == "par_basic")
        ro = next(r for r in rows if int(r["N"]) == n_max and int(r["processes"]) == p and r["variant"] == "par_opt")
        basic_vals.append(float(rb["median_solver_sec"]) * 1000.0)
        opt_vals.append(float(ro["median_solver_sec"]) * 1000.0)

    x_bar = np.arange(len(labels_bar))
    w = 0.35
    axes[1].bar(x_bar - w / 2, basic_vals, w, color="#fc8d62", label="Базовая реализация")
    axes[1].bar(x_bar + w / 2, opt_vals, w, color="#66c2a5", label="Оптимизированная реализация")
    axes[1].set_xticks(x_bar)
    axes[1].set_xticklabels(labels_bar)
    axes[1].set_ylabel("Время решения, мс")
    axes[1].set_title(f"Эффект оптимизации (N = {n_max:,})".replace(",", " "), fontweight="bold")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(images_dir / "execution_time.png")
    plt.close(fig)

    # === График 2: Ускорение S(p) и эффективность E(p) с теоретической оценкой ===
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    all_p = [1] + procs_par
    p_arr = np.array(all_p, dtype=float)

    n_colors = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#1b9e77"]
    for idx, n in enumerate(sizes_N):
        t_seq = seq_opt_map[n]
        s_vals = [1.0]
        e_vals = [100.0]
        for p in procs_par:
            ro = next(r for r in rows if int(r["N"]) == n and int(r["processes"]) == p and r["variant"] == "par_opt")
            s = t_seq / float(ro["median_solver_sec"])
            s_vals.append(s)
            e_vals.append((s / p) * 100.0)
        lbl = f"N = {n:,}".replace(",", " ")
        axes[0].plot(all_p, s_vals, "o-", color=n_colors[idx % len(n_colors)], linewidth=1.8, label=lbl)
        axes[1].plot(all_p, e_vals, "o-", color=n_colors[idx % len(n_colors)], linewidth=1.8, label=lbl)

    # Теоретическая граница для метода разбиения (около 8p/17 ≈ 0.47p при p >= 2)
    p_th = np.array(procs_par, dtype=float)
    s_th = (8.0 / 17.0) * p_th
    e_th = (s_th / p_th) * 100.0
    axes[0].plot(p_th, s_th, "k--", linewidth=2.0, label="Теория прогонки (~8p/17)")
    axes[0].plot(p_arr, p_arr, "k:", alpha=0.45, label="Идеал S=p")
    axes[1].axhline((8.0 / 17.0) * 100.0, color="k", linestyle="--", linewidth=1.8, label="Теор. предел (~47,1%)")

    for ax, ylabel, title in [
        (axes[0], "Ускорение S(p) = T_seq / T_par(p)", "Ускорение параллельной прогонки (par_opt vs seq_opt)"),
        (axes[1], "Эффективность E(p) = S(p) / p, %", "Параллельная эффективность E(p)"),
    ]:
        ax.set_xticks(all_p)
        ax.set_xticklabels([str(p) for p in all_p])
        ax.set_xlabel("Число процессов MPI (p)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(images_dir / "speedup_efficiency.png")
    plt.close(fig)

    print("Графики сохранены в images/execution_time.png и images/speedup_efficiency.png")


if __name__ == "__main__":
    main()
