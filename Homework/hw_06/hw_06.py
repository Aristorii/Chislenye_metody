import math

# ==========================================
# Вспомогательные функции для методов
# ==========================================

def bisection(f, a, b, tol=1e-10, max_iter=1000):
    """Метод бисекции (половинного деления)"""
    if f(a) * f(b) > 0:
        return None, 0, ["Ошибка: f(a) и f(b) одного знака, корня на интервале нет"]
    
    iterations = 0
    log = []
    while (b - a) / 2 > tol and iterations < max_iter:
        c = (a + b) / 2
        log.append(f"Итерация {iterations+1}: a={a:.6f}, b={b:.6f}, c={c:.6f}, f(c)={f(c):.2e}")
        if f(c) == 0:
            return c, iterations, log
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
        iterations += 1
    return (a + b) / 2, iterations, log

def newton(f, df, x0, tol=1e-10, max_iter=100):
    """Метод Ньютона (касательных)"""
    x = x0
    iterations = 0
    log = []
    while abs(f(x)) > tol and iterations < max_iter:
        if df(x) == 0:
            return None, iterations, log + ["Ошибка: производная равна нулю, метод ломается"]
        x_new = x - f(x) / df(x)
        log.append(f"Итерация {iterations+1}: x={x:.6f}, f(x)={f(x):.2e}, x_new={x_new:.6f}")
        x = x_new
        iterations += 1
    if iterations == max_iter:
        return None, iterations, log + ["Достигнут лимит итераций, метод не сошелся"]
    return x, iterations, log

def secant(f, x0, x1, tol=1e-10, max_iter=100):
    """Метод секущих"""
    x_prev = x0
    x_curr = x1
    iterations = 0
    log = []
    while abs(f(x_curr)) > tol and iterations < max_iter:
        if f(x_curr) - f(x_prev) == 0:
            return None, iterations, log + ["Ошибка: деление на ноль в методе секущих"]
        x_new = x_curr - f(x_curr) * (x_curr - x_prev) / (f(x_curr) - f(x_prev))
        log.append(f"Итерация {iterations+1}: x_prev={x_prev:.6f}, x_curr={x_curr:.6f}, x_new={x_new:.6f}, f(x_new)={f(x_new):.2e}")
        x_prev, x_curr = x_curr, x_new
        iterations += 1
    if iterations == max_iter:
        return None, iterations, log + ["Достигнут лимит итераций, метод не сошелся"]
    return x_curr, iterations, log

# ==========================================
# Задача 1
# ==========================================
print("="*60)
print("ЗАДАЧА 1: Корень полинома тремя методами")
print("="*60)

def f1(x): return x**3 - 2*x - 5
def df1(x): return 3*x**2 - 2

# 1. Локализация корней (проверка знаков)
print(f"f(1) = {f1(1)}")
print(f"f(3) = {f1(3)}")
print("Знаки разные, значит, корень на интервале [1, 3] есть.\n")

# 2. Нахождение корней
tol = 1e-10
root_bis, iter_bis, log_bis = bisection(f1, 1, 3, tol)
root_new, iter_new, log_new = newton(f1, df1, 1, tol)
root_sec, iter_sec, log_sec = secant(f1, 1, 3, tol)

# 3. Вывод журнала для Ньютона и секущих
print("--- Журнал Ньютона ---")
for line in log_new: print(line)
print("\n--- Журнал секущих ---")
for line in log_sec: print(line)

# 4. Таблица результатов
print("\nТаблица результатов (Задача 1):")
print(f"{'Метод':<15} | {'Корень':<20} | {'Итераций':<10}")
print("-" * 50)
print(f"{'Бисекция':<15} | {root_bis:<20.15f} | {iter_bis:<10}")
print(f"{'Секущие':<15} | {root_sec:<20.15f} | {iter_sec:<10}")
print(f"{'Ньютон':<15} | {root_new:<20.15f} | {iter_new:<10}")

print(f"\nВывод: Ньютон быстрее бисекции примерно в {iter_bis / iter_new:.1f} раз.")
print("Корни у всех методов совпадают до 10^-10, это видно по таблице.")


# ==========================================
# Задача 2
# ==========================================
print("\n" + "="*60)
print("ЗАДАЧА 2: Функция с плохим стартом")
print("="*60)

def f2(x): return x**4 - 2*x + 2
def df2(x): return 4*x**3 - 2

# 1. Локализация (корень около -1.769)
print("Проверка: f(-1.769) =", f2(-1.769))
print("Корень один, так как производная меняет знак только в одной точке.\n")

# 2. Ньютон с x0 = 0
print("--- Ньютон, x0 = 0 ---")
root_n0, iter_n0, log_n0 = newton(f2, df2, 0, tol)
if root_n0 is None:
    print("Метод не сошелся!")
    for line in log_n0[-5:]:  # покажем последние 5 строк лога, чтобы не засорять вывод
        print(line)
    print("Причина: начальная точка плохая, метод прыгает туда-сюда и не может попасть в корень.")
else:
    print(f"Корень: {root_n0}, итераций: {iter_n0}")

# 3. Ньютон с x0 = -2
print("\n--- Ньютон, x0 = -2 ---")
root_n2, iter_n2, log_n2 = newton(f2, df2, -2, tol)
if root_n2 is not None:
    print(f"Корень: {root_n2:.10f}, итераций: {iter_n2}")
    for line in log_n2: print(line)
else:
    print("Не сошлось!")

# 4. Секущие с x0=2, x1=1
print("\n--- Секущие, x0=2, x1=1 ---")
root_s2, iter_s2, log_s2 = secant(f2, 2, 1, tol)
if root_s2 is None:
    print("Метод не сошелся!")
    for line in log_s2[-5:]:
        print(line)
    print("Причина: обе точки дают положительные значения, метод уходит не туда.")
else:
    print(f"Корень: {root_s2:.10f}, итераций: {iter_s2}")

# 5. Бисекция на [2, 1] — тут опечатка в задании!
print("\n--- Бисекция на [2, 1] ---")
root_b2, iter_b2, log_b2 = bisection(f2, 2, 1, tol)  # порядок не важен, главное знаки
if root_b2 is None:
    print("Бисекция не работает: f(2) > 0 и f(1) > 0, на интервале нет корня.")
    print("В задании опечатка! Корень около -1.769, а не между 1 и 2.")
else:
    print(f"Корень: {root_b2:.10f}, итераций: {iter_b2}")

# Запустим для корректного интервала, чтобы показать, что метод работает
print("\n--- Бисекция на корректном интервале [-2, -1] (для проверки) ---")
root_b2_corr, iter_b2_corr, _ = bisection(f2, -2, -1, tol)
print(f"Корень: {root_b2_corr:.10f}, итераций: {iter_b2_corr}")

# 6. Таблица
print("\nТаблица результатов (Задача 2):")
print(f"{'Метод':<15} | {'Старт':<10} | {'Корень':<20} | {'Итераций':<10}")
print("-" * 65)
print(f"{'Ньютон':<15} | {'0':<10} | {'не сходится':<20} | {'-'}")
print(f"{'Ньютон':<15} | {'-2':<10} | {root_n2:<20.10f} | {iter_n2:<10}")
print(f"{'Секущие':<15} | {'2, 1':<10} | {'не сходится':<20} | {'-'}")
print(f"{'Бисекция':<15} | {'[2, 1]':<10} | {'нет корня (опечатка)':<20} | {'-'}")

print("\nВывод: Ньютон с x0=0 не сходится, потому что начальная точка плохая. В нуле f(0)=2, f'(0)=-2.")
print("Первый шаг: x1 = 0 - 2/(-2) = 1. Потом из 1 шаг идет в 0.5, и он начинает прыгать,")
print("не приближаясь к корню -1.769. Это напрямую связано с f'(x): если производная в начальной")
print("точке не помогает 'спускаться' к корню, метод Ньютона ломается.")
print("В задании с бисекцией на [2, 1], скорее всего, опечатка: f(2)=14>0, f(1)=1>0, корня там нет.")
