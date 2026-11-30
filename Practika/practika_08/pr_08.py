import numpy as np
import matplotlib.pyplot as plt
import math

# ==========================================
# Вспомогательные функции
# ==========================================

def jacobi(A, b, x0, tol=1e-10, max_iter=1000):
    D = np.diag(np.diag(A))
    LU = A - D
    D_inv = np.linalg.inv(D)
    x = x0.copy()
    history = []
    for k in range(max_iter):
        x_new = D_inv @ (b - LU @ x)
        res = np.linalg.norm(b - A @ x_new)
        history.append(res)
        if res < tol:
            return x_new, k + 1, history
        x = x_new
    return x, max_iter, history

def gauss_seidel(A, b, x0, tol=1e-10, max_iter=1000):
    n = len(b)
    x = x0.copy()
    history = []
    for k in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            s = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - s) / A[i, i]
        res = np.linalg.norm(b - A @ x)
        history.append(res)
        if res < tol:
            return x, k + 1, history
    return x, max_iter, history

def rho_BJ(A):
    D = np.diag(np.diag(A))
    B_J = np.eye(A.shape[0]) - np.linalg.inv(D) @ A
    eig = np.linalg.eigvals(B_J)
    return max(abs(eig))

def diag_dom(A):
    n = A.shape[0]
    for i in range(n):
        if abs(A[i, i]) <= sum(abs(A[i, j]) for j in range(n) if j != i):
            return False
    return True

# ==========================================
# Задача 1
# ==========================================
print("="*50)
print("Задача 1. Сравнение скорости сходимости")
print("="*50)

A1 = np.array([[10, -1, 2], [-1, 11, -1], [2, -1, 10]], dtype=float)
A2 = np.array([[5, -1, -2], [-1, 6, -1], [2, -1, 5]], dtype=float)
A3 = np.array([[3, -1, 2], [-1, 4, -1], [2, -1, 3]], dtype=float)
b1 = np.array([6, 25, -11], dtype=float)
x0 = np.zeros_like(b1)
eps = 1e-10

mats = [("A1", A1), ("A2", A2), ("A3", A3)]

print("\n1. Проверка диагонального преобладания:")
for name, A in mats:
    print(f"{name}: {'есть' if diag_dom(A) else 'нет'}")

print("\n2. Метод Якоби:")
res = {}
for name, A in mats:
    x, it, h = jacobi(A, b1, x0, tol=eps, max_iter=2000)
    res[name] = (x, it, h)
    print(f"{name}: {it} итераций, x = {np.round(x, 4)}")

print("\n3. Спектральный радиус rho(B_J):")
rhos = {}
for name, A in mats:
    r = rho_BJ(A)
    rhos[name] = r
    print(f"{name}: rho = {r:.6f}")

print("\n4. Теоретическая оценка k:")
for name, A in mats:
    r = rhos[name]
    if r < 1:
        k = math.log(eps) / math.log(r)
        print(f"{name}: k ≈ {k:.2f} (факт: {res[name][1]})")
    else:
        print(f"{name}: rho >= 1, метод расходится")

# График
plt.figure(figsize=(9, 5))
for name, A in mats:
    plt.semilogy(res[name][2], label=f"{name} (rho={rhos[name]:.2f})")
plt.title("Задача 1: сходимость Якоби")
plt.xlabel("Итерация")
plt.ylabel("Невязка")
plt.legend()
plt.grid(True)
plt.savefig("task1_convergence.png")
plt.show()

