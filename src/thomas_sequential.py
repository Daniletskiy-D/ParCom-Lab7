"""Часть 1 ЛР7: последовательный метод прогонки (базовая и оптимизированная версии)."""

import numpy as np


def thomas_sequential_basic(a, b, c, d):
    """
    Этап 1.1: классический последовательный метод прогонки (алгоритм Томаса)
    через прогоночные коэффициенты alpha и beta.
    Вычислительная сложность: ~8N операций с плавающей точкой (включая 2N делений).
    """
    n = len(d)
    if n == 1:
        return np.array([d[0] / b[0]], dtype=np.float64)

    alpha = np.empty(n, dtype=np.float64)
    beta = np.empty(n, dtype=np.float64)
    x = np.empty(n, dtype=np.float64)

    # Прямой ход прогонки
    alpha[0] = -c[0] / b[0]
    beta[0] = d[0] / b[0]

    for i in range(1, n):
        denom = b[i] + a[i] * alpha[i - 1]
        alpha[i] = -c[i] / denom if i < n - 1 else 0.0
        beta[i] = (d[i] - a[i] * beta[i - 1]) / denom

    # Обратный ход прогонки
    x[n - 1] = beta[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = alpha[i] * x[i + 1] + beta[i]

    return x


def thomas_sequential_optimized(a, b, c, d):
    """
    Этап 1.2: оптимизированный последовательный метод прогонки:
      - одно деление на шаг вместо двух (замена на умножение на inv = 1.0 / denom);
      - работа с нативными float в списках Python без накладных расходов на индексацию скаляров NumPy.
    """
    n = len(d)
    if n == 1:
        return np.array([float(d[0]) / float(b[0])], dtype=np.float64)

    a_l = a.tolist()
    b_l = b.tolist()
    c_l = c.tolist()
    d_l = d.tolist()

    c_mod = [0.0] * n
    d_mod = [0.0] * n

    inv = 1.0 / b_l[0]
    c_mod[0] = c_l[0] * inv
    d_mod[0] = d_l[0] * inv

    c_prev = c_mod[0]
    d_prev = d_mod[0]
    for i in range(1, n):
        ai = a_l[i]
        inv = 1.0 / (b_l[i] - ai * c_prev)
        c_prev = c_l[i] * inv
        d_prev = (d_l[i] - ai * d_prev) * inv
        c_mod[i] = c_prev
        d_mod[i] = d_prev

    x = [0.0] * n
    xi = d_prev
    x[n - 1] = xi
    for i in range(n - 2, -1, -1):
        xi = d_mod[i] - c_mod[i] * xi
        x[i] = xi

    return np.array(x, dtype=np.float64)
