import math
import matplotlib.pyplot as plt

# ==========================================
# ВСПОМОГАТЕЛЬНАЯ ФУНКЦИЯ (нужна для всех заданий)
# ==========================================
def bisection(f, a, b, eps, max_iter=1000, verbose=False):
    if f(a) * f(b) >= 0:
        return None, 0
    iter_count = 0
    if verbose:
        print(f"{'k':<4} | {'a':<10} | {'b':<10} | {'c':<10} | {'f(c)':<12} | {'b-a':<10}")
        print("-" * 65)
    while (b - a) > eps and iter_count < max_iter:
        c = (a + b) / 2.0
        fc = f(c)
        iter_count += 1
        if verbose:
            print(f"{iter_count:<4} | {a:<10.6f} | {b:<10.6f} | {c:<10.6f} | {fc:<12.6f} | {b-a:<10.6f}")
        if fc == 0:
            return c, iter_count
        if f(a) * fc < 0:
            b = c
        else:
            a = c
    return (a + b) / 2.0, iter_count

# ==========================================
# ЗАДАНИЕ 1
# ==========================================
print("="*60)
print("ЗАДАНИЕ 1")
print("="*60)

def f1(x):
    return x**3 - 2*x - 5

print("f(2) =", f1(2), "| f(3) =", f1(3))
root1, iters1 = bisection(f1, 2, 3, 1e-6, verbose=True)
print(f"\nКорень: {root1:.6f}")
print(f"|f(root)| = {abs(f1(root1)):.2e}")


# ==========================================
# ЗАДАНИЕ 2
# ==========================================
print("\n" + "="*60)
print("ЗАДАНИЕ 2")
print("="*60)

def f2(x):
    return x**3 - 4*x

print("x    | f(x)")
print("-" * 15)
x = -3.0
while x <= 3.0 + 1e-9:
    print(f"{x:>4.1f} | {f2(x):>6.2f}")
    x += 0.5

intervals = [(-3, -1), (-1, 1), (1, 3)]
eps2 = 1e-8

print("\nинтервал | корень (числ.) | корень (аналит.) | |Δ| | итераций")
print("-" * 75)

for a, b in intervals:
    r, iters = bisection(f2, a, b, eps2)
    anal = 0
    if a == -3: anal = -2
    elif a == 1: anal = 2
    print(f"[{a:>2}, {b:>2}]   | {r:<15.8f} | {anal:<16} | {abs(r-anal):<8.1e} | {iters}")

print("\nБисекция на интервале [-3, 3] целиком:")
root_broad, iters_broad = bisection(f2, -3, 3, eps2)
print(f"Корень: {root_broad:.8f} (итераций: {iters_broad})")


# ==========================================
# ЗАДАНИЕ 3
# ==========================================
print("\n" + "="*60)
print("ЗАДАНИЕ 3")
print("="*60)

def f3(x):
    return math.exp(x) - 3*x

print("f(0) =", f3(0), "| f(1) =", f3(1))

epss = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
iters_list = []
log_epss = []

print(f"\n{'eps':<8} | {'итераций':<10} | {'длина интервала':<18} | {'|f(корень)|'}")
print("-" * 65)

for eps in epss:
    root, iters = bisection(f3, 0, 1, eps)
    iters_list.append(iters)
    log_epss.append(-math.log10(eps))
    print(f"{eps:<8.0e} | {iters:<10} | {2*eps:<18.2e} | {abs(f3(root)):.2e}")

plt.figure(figsize=(8, 5))
plt.plot(log_epss, iters_list, marker='o', linestyle='-', color='b')
plt.title('Зависимость числа итераций от точности')
plt.xlabel('-log10(eps)')
plt.ylabel('Число итераций')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()
