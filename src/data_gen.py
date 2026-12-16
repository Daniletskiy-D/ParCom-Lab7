"""Генерация тестовых трёхдиагональных СЛАУ со строгим диагональным преобладанием."""

import numpy as np


def generate_tridiagonal_system(n, seed=42):
    """
    Генерирует трёхдиагональную систему A x = d размера n:
      a — нижняя диагональ (a[0] = 0),
      b — главная диагональ (|b[i]| > |a[i]| + |c[i]|),
      c — верхняя диагональ (c[n-1] = 0),
      d — вектор правой части,
      x_true — эталонное решение.
    """
    n = int(n)
    rng = np.random.default_rng(int(seed))

    a = rng.uniform(-1.0, 1.0, size=n).astype(np.float64)
    c = rng.uniform(-1.0, 1.0, size=n).astype(np.float64)
    a[0] = 0.0
    c[n - 1] = 0.0

    # Гарантируем строгое диагональное преобладание для устойчивости метода прогонки
    b = (np.abs(a) + np.abs(c) + rng.uniform(1.0, 3.0, size=n)).astype(np.float64)

    x_true = rng.uniform(-5.0, 5.0, size=n).astype(np.float64)
    d = tridiagonal_matvec(a, b, c, x_true)
    return a, b, c, d, x_true


def tridiagonal_matvec(a, b, c, x):
    """Вычисляет произведение трёхдиагональной матрицы на вектор за O(N) операций."""
    y = b * x
    if len(x) > 1:
        y[1:] += a[1:] * x[:-1]
        y[:-1] += c[:-1] * x[1:]
    return y


def tridiagonal_to_dense(a, b, c):
    """Собирает плотную матрицу N x N (используется для верификации через numpy.linalg.solve при малых N)."""
    return np.diag(b) + np.diag(a[1:], k=-1) + np.diag(c[:-1], k=1)


def split_counts(total, size):
    """Равномерно распределяет total уравнений между size процессами."""
    total = int(total)
    size = int(size)
    counts = np.array(
        [total // size + (1 if i < total % size else 0) for i in range(size)],
        dtype=np.int32,
    )
    displs = np.zeros(size, dtype=np.int32)
    if size > 1:
        displs[1:] = np.cumsum(counts[:-1])
    return counts, displs
