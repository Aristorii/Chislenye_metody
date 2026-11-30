## Исходный код программы

```python
import numpy as np

# ============================================================
# Вспомогательные функции
# ============================================================

def gauss(A, b, pivot=True, eps=1e-12, show=True):
    """Метод Гаусса с выводом шагов (если show=True)"""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    M = np.hstack([A, b.reshape(-1, 1)])

    if show:
        print("Расширенная матрица:")
        print(np.round(M, 10))
        print()

    swaps = 0
    for k in range(n):
        if pivot:
            p = k + int(np.argmax(np.abs(M[k:, k])))
            if p != k:
                M[[k, p]] = M[[p, k]]
                swaps += 1
                if show:
                    print(f"Меняем строки {k+1} и {p+1}")
                    print(np.round(M, 10))
                    print()

        if abs(M[k, k]) < eps:
            raise ValueError(f"Нулевой ведущий элемент в столбце {k+1}")

        for i in range(k + 1, n):
            f = M[i, k] / M[k, k]
            M[i, k:] -= f * M[k, k:]
            if show:
                print(f"R{i+1} = R{i+1} - ({f:.6f})*R{k+1}")
                print(np.round(M, 10))
                print()

    if show:
        print("Треугольная матрица:")
        print(np.round(M, 10))
        print()

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, -1] - np.sum(M[i, i+1:n] * x[i+1:n])) / M[i, i]
        if show:
            print(f"x{i+1} = {x[i]:.6f}")

    if show:
        print(f"Перестановок: {swaps}")
    return x


def info(A, b, name=""):
    """Анализ матрицы: det, rank, cond, тип решения"""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    Ab = np.hstack([A, b.reshape(-1, 1)])

    detA = np.linalg.det(A)
    rA = np.linalg.matrix_rank(A)
    rAb = np.linalg.matrix_rank(Ab)
    condA = np.linalg.cond(A) if abs(detA) > 1e-15 else np.inf

    n = A.shape[1]
    if rA < rAb:
        tip = "нет решений"
    elif rA == rAb == n:
        tip = "единственное решение"
    else:
        tip = "бесконечно много решений"

    print(f"\n--- {name} ---")
    print(f"det(A) = {detA:.6e}")
    print(f"rank(A) = {rA}, rank([A|b]) = {rAb}")
    print(f"cond(A) = {condA:.6e}")
    print(f"Тип: {tip}")
    return detA, rA, rAb, condA, tip


# ============================================================
# Задача 1
# ============================================================
print("#" * 60)
print("# Задача 1. Система 4x4")
print("#" * 60)

A1 = np.array([[1, 2, 3, 4],
               [2, 3, 4, 1],
               [3, 4, 1, 2],
               [4, 1, 2, 3]], dtype=float)
b1 = np.array([30, 25, 24, 27], dtype=float)

info(A1, b1, "Задача 1")

print("\n--- Гаусс без выбора ведущего ---")
x1a = gauss(A1, b1, pivot=False)

print("\n--- Гаусс с выбором ведущего ---")
x1b = gauss(A1, b1, pivot=True)

x1n = np.linalg.solve(A1, b1)

print("\nСравнение:")
print(f"{'метод':<22}{'x1':>8}{'x2':>8}{'x3':>8}{'x4':>8}")
print("-" * 54)
print(f"{'без pivot':<22}" + "".join(f"{v:8.4f}" for v in x1a))
print(f"{'с pivot':<22}" + "".join(f"{v:8.4f}" for v in x1b))
print(f"{'numpy':<22}" + "".join(f"{v:8.4f}" for v in x1n))

print("\nПроверка A@x - b:")
print("без pivot:", A1 @ x1a - b1)
print("с pivot:  ", A1 @ x1b - b1)
print("numpy:    ", A1 @ x1n - b1)


# ============================================================
# Задача 2
# ============================================================
print("\n" + "#" * 60)
print("# Задача 2. Вырожденные матрицы")
print("#" * 60)

A_A = np.array([[1, 2], [2, 4]], dtype=float)
b_A = np.array([3, 6], dtype=float)

A_B = np.array([[1, 2], [2, 4]], dtype=float)
b_B = np.array([3, 7], dtype=float)

A_V = np.array([[1, 1], [1, 1.000001]], dtype=float)
b_V = np.array([2, 2.000001], dtype=float)

info(A_A, b_A, "А: вырожденная")
info(A_B, b_B, "Б: несовместная")
info(A_V, b_V, "В: почти вырожденная")

print("\nКронекер-Капелли:")
print("  А: rankA = rankAb = 1 < n=2  ->  бесконечно много")
print("  Б: rankA=1 < rankAb=2        ->  нет решений")
print("  В: rankA = rankAb = n = 2    ->  единственное")

print("\n--- Гаусс без pivot на каждом случае ---")
for name, A, b in [("А", A_A, b_A), ("Б", A_B, b_B), ("В", A_V, b_V)]:
    print(f"\nСлучай {name}:")
    try:
        x = gauss(A, b, pivot=False, show=False)
        print("  x =", x)
    except ValueError as e:
        print("  ошибка:", e)

print("\nСлучай В: ручное решение")
print("  x1 + x2 = 2")
print("  x1 + 1.000001*x2 = 2.000001")
print("  вычитаем: 0.000001*x2 = 0.000001 -> x2=1, x1=1")
xV = gauss(A_V, b_V, pivot=False, show=False)
print("  gauss:", xV)
print("  ошибка:", abs(xV[0]-1) + abs(xV[1]-1))

print("\nСлучай В, b = (2, 2.000000):")
b_V2 = np.array([2.0, 2.0])
info(A_V, b_V2, "В с изменённым b")
try:
    print("  gauss:", gauss(A_V, b_V2, pivot=False, show=False))
except ValueError as e:
    print("  ошибка:", e)

print("\nВывод:")
print("  det(A)=0       -> матрица вырождена, решения либо нет, либо много")
print("  det(A)≈0       -> решение есть, но очень чувствительно к b")
print("  cond(A)≈4e6    -> теряется ~6-7 значащих цифр")
```
