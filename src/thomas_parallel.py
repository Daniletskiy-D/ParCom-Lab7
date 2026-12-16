"""Часть 2 ЛР7: параллельный метод прогонки (метод разбиения / алгоритм Ванга) на MPI."""

from mpi4py import MPI
import numpy as np

from src.data_gen import split_counts
from src.thomas_sequential import thomas_sequential_optimized


def distribute_tridiagonal(a, b, c, d, comm):
    """Этап 2.1: распределение диагоналей a, b, c и правой части d между процессами через Scatterv."""
    rank = comm.Get_rank()
    size = comm.Get_size()

    n_buf = np.array([len(d) if rank == 0 else 0], dtype=np.int32)
    comm.Bcast(n_buf, root=0)
    n = int(n_buf[0])

    if n < 2 * size:
        if rank == 0:
            raise ValueError(
                f"Для параллельной прогонки требуется N >= 2*p (получено N={n}, p={size})."
            )
        comm.Abort(1)

    counts, displs = split_counts(n, size)
    local_m = int(counts[rank])

    local_a = np.empty(local_m, dtype=np.float64)
    local_b = np.empty(local_m, dtype=np.float64)
    local_c = np.empty(local_m, dtype=np.float64)
    local_d = np.empty(local_m, dtype=np.float64)

    for global_arr, local_arr in [
        (a, local_a),
        (b, local_b),
        (c, local_c),
        (d, local_d),
    ]:
        comm.Scatterv(
            [global_arr, counts, displs, MPI.DOUBLE] if rank == 0 else None,
            local_arr,
            root=0,
        )

    return n, counts, displs, local_a, local_b, local_c, local_d


def gather_solution(local_x, n, counts, displs, comm):
    """Собирает распределённые блоки решения на процессе 0."""
    rank = comm.Get_rank()
    x_full = np.empty(n, dtype=np.float64) if rank == 0 else None
    comm.Gatherv(
        local_x,
        [x_full, counts, displs, MPI.DOUBLE] if rank == 0 else None,
        root=0,
    )
    return x_full


def parallel_thomas_basic_kernel(local_a, local_b, local_c, local_d, comm):
    """
    Базовая параллельная реализация метода прогонки (работа напрямую с массивами NumPy):
      1. Локальный прямой ход: обнуление нижней диагонали внутри блока (заполнение столбца e).
      2. Локальный обратный ход: обнуление верхней диагонали для строк 0..m-3 (связка с x_{m-1}).
      3. Обмен граничной верхней строкой между соседями через Sendrecv (без дедлоков)
         и формирование редуцированной трёхдиагональной системы размера p.
      4. Сбор редуцированной системы на процессе 0, решение и рассылка граничных x.
      5. Финальное восстановление внутренних неизвестных блока.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()
    m = len(local_d)

    la = local_a.copy()
    lb = local_b.copy()
    lc = local_c.copy()
    ld = local_d.copy()

    # Столбец e связывает строки блока с последним неизвестным предыдущего блока (y_{rank-1})
    le = np.zeros(m, dtype=np.float64)
    if rank > 0:
        le[0] = la[0]
    f_last = float(lc[m - 1]) if rank < size - 1 else 0.0

    # Этап 2.2 (часть 1): параллельный прямой ход (обнуление внутренней нижней диагонали)
    for i in range(1, m):
        w = la[i] / lb[i - 1]
        lb[i] -= w * lc[i - 1]
        ld[i] -= w * ld[i - 1]
        le[i] -= w * le[i - 1]

    # Этап 2.2 (часть 2): параллельный обратный ход (обнуление верхней диагонали для i = m-3..0)
    for i in range(m - 3, -1, -1):
        w = lc[i] / lb[i + 1]
        ld[i] -= w * ld[i + 1]
        le[i] -= w * le[i + 1]
        lc[i] = -w * lc[i + 1]

    # Этап 2.3: обмен верхними граничными строками через Sendrecv
    send_top = np.array([le[0], lb[0], lc[0], ld[0]], dtype=np.float64)
    recv_next_top = np.zeros(4, dtype=np.float64)

    dest = rank - 1 if rank > 0 else MPI.PROC_NULL
    source = rank + 1 if rank < size - 1 else MPI.PROC_NULL
    comm.Sendrecv(
        sendbuf=send_top,
        dest=dest,
        sendtag=10,
        recvbuf=recv_next_top,
        source=source,
        recvtag=10,
    )

    # Исключаем x_0 соседнего блока (rank + 1) из последнего уравнения текущего блока
    if rank < size - 1:
        ne0, nb0, nc0, nd0 = recv_next_top
        w = f_last / nb0
        red_local = np.array(
            [
                le[m - 1],
                lb[m - 1] - w * ne0,
                -w * nc0,
                ld[m - 1] - w * nd0,
            ],
            dtype=np.float64,
        )
    else:
        red_local = np.array([le[m - 1], lb[m - 1], 0.0, ld[m - 1]], dtype=np.float64)

    # Сбор редуцированной трёхдиагональной системы размера p на процессе 0
    red_all = np.empty((size, 4), dtype=np.float64) if rank == 0 else None
    comm.Gather(red_local, red_all, root=0)

    # Этап 2.4: решение редуцированной системы на rank 0 и рассылка граничных пар (y_{r-1}, y_r)
    if rank == 0:
        y = thomas_sequential_optimized(
            red_all[:, 0], red_all[:, 1], red_all[:, 2], red_all[:, 3]
        )
        y_pairs = np.empty((size, 2), dtype=np.float64)
        for r in range(size):
            y_pairs[r, 0] = y[r - 1] if r > 0 else 0.0
            y_pairs[r, 1] = y[r]
    else:
        y_pairs = None

    local_y = np.empty(2, dtype=np.float64)
    comm.Scatter(y_pairs, local_y, root=0)
    y_prev, y_curr = float(local_y[0]), float(local_y[1])

    # Финальное восстановление решения внутри блока
    local_x = np.empty(m, dtype=np.float64)
    for i in range(m - 1):
        local_x[i] = (ld[i] - le[i] * y_prev - lc[i] * y_curr) / lb[i]
    local_x[m - 1] = y_curr

    return local_x


def parallel_thomas_optimized_kernel(local_a, local_b, local_c, local_d, comm):
    """
    Оптимизированная параллельная прогонка:
      - нативные списки Python в последовательных проходах внутри блока;
      - пропуск вычислений столбца e на rank == 0 (где e тождественно равно 0);
      - векторизованное финальное восстановление внутренних неизвестных через NumPy.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()
    m = len(local_d)

    la = local_a.tolist()
    lb = local_b.tolist()
    lc = local_c.tolist()
    ld = local_d.tolist()
    f_last = lc[m - 1] if rank < size - 1 else 0.0

    if rank == 0:
        # На процессе 0 левый граничный столбец e == 0, экономим 25% операций внутри блока
        for i in range(1, m):
            w = la[i] / lb[i - 1]
            lb[i] -= w * lc[i - 1]
            ld[i] -= w * ld[i - 1]

        for i in range(m - 3, -1, -1):
            w = lc[i] / lb[i + 1]
            ld[i] -= w * ld[i + 1]
            lc[i] = -w * lc[i + 1]

        le0 = 0.0
        le_last = 0.0
        le = None
    else:
        le = [0.0] * m
        le[0] = la[0]

        for i in range(1, m):
            w = la[i] / lb[i - 1]
            lb[i] -= w * lc[i - 1]
            ld[i] -= w * ld[i - 1]
            le[i] = -w * le[i - 1]

        for i in range(m - 3, -1, -1):
            w = lc[i] / lb[i + 1]
            ld[i] -= w * ld[i + 1]
            le[i] -= w * le[i + 1]
            lc[i] = -w * lc[i + 1]

        le0 = le[0]
        le_last = le[m - 1]

    # Обмен граничными строками через Sendrecv
    send_top = np.array([le0, lb[0], lc[0], ld[0]], dtype=np.float64)
    recv_next_top = np.zeros(4, dtype=np.float64)

    dest = rank - 1 if rank > 0 else MPI.PROC_NULL
    source = rank + 1 if rank < size - 1 else MPI.PROC_NULL
    comm.Sendrecv(
        sendbuf=send_top,
        dest=dest,
        sendtag=20,
        recvbuf=recv_next_top,
        source=source,
        recvtag=20,
    )

    if rank < size - 1:
        ne0, nb0, nc0, nd0 = recv_next_top
        w = f_last / nb0
        red_local = np.array(
            [
                le_last,
                lb[m - 1] - w * ne0,
                -w * nc0,
                ld[m - 1] - w * nd0,
            ],
            dtype=np.float64,
        )
    else:
        red_local = np.array([le_last, lb[m - 1], 0.0, ld[m - 1]], dtype=np.float64)

    red_all = np.empty((size, 4), dtype=np.float64) if rank == 0 else None
    comm.Gather(red_local, red_all, root=0)

    if rank == 0:
        y = thomas_sequential_optimized(
            red_all[:, 0], red_all[:, 1], red_all[:, 2], red_all[:, 3]
        )
        y_pairs = np.empty((size, 2), dtype=np.float64)
        for r in range(size):
            y_pairs[r, 0] = y[r - 1] if r > 0 else 0.0
            y_pairs[r, 1] = y[r]
    else:
        y_pairs = None

    local_y = np.empty(2, dtype=np.float64)
    comm.Scatter(y_pairs, local_y, root=0)
    y_prev, y_curr = float(local_y[0]), float(local_y[1])

    # Векторизованное восстановление всех внутренних неизвестных за один проход
    local_x = np.empty(m, dtype=np.float64)
    lb_arr = np.asarray(lb[:-1], dtype=np.float64)
    lc_arr = np.asarray(lc[:-1], dtype=np.float64)
    ld_arr = np.asarray(ld[:-1], dtype=np.float64)
    if rank == 0:
        local_x[:-1] = (ld_arr - lc_arr * y_curr) / lb_arr
    else:
        le_arr = np.asarray(le[:-1], dtype=np.float64)
        local_x[:-1] = (ld_arr - le_arr * y_prev - lc_arr * y_curr) / lb_arr
    local_x[m - 1] = y_curr

    return local_x
