import numpy as np
np.set_printoptions(precision=4, suppress=True)

# --- 1. [A | b] ---
A = np.array([[2, 4, -2],
              [1, 3,  1],
              [3, 5, -3]])
b = np.array([2, 7, 1])

print("=== ЗАДАЧА 1 ===")
print("Расширенная матрица [A | b]:")
for i in range(len(b)):
    print(f"{A[i]} | {b[i]}")

# --- 2. Вычисляем определитель ---
det_A = np.linalg.det(A)
print(f"\nОпределитель det(A) = {det_A:.2f}")
print("Матрица невырождена (det != 0)." if det_A != 0 else "Матрица вырождена")

def print_step(M, b_vec, step_name):
    print(f"\n--- {step_name} ---")
    for i in range(len(b_vec)):
        print(f"{M[i]} | {b_vec[i]}")

# --- 3. Метод Гаусса БЕЗ выбора ведущего элемента ---
def gauss_no_pivoting(A, b):
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)
    
    print_step(A, b, "Начало (Без pivoting)")
    
    for i in range(n):
        for j in range(i+1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            b[j] -= factor * b[i]
        print_step(A, b, f"Шаг {i+1} (Прямой ход)")
        
    # Обратный ход
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i+1:], x[i+1:])) / A[i, i]
    
    return x

print("\n 3. РЕШЕНИЕ БЕЗ PIVOTING:")
x_no_pivot = gauss_no_pivoting(A, b)
print(f"Решение: {x_no_pivot}")

# --- 4. Метод Гаусса с частичным выбором ведущего элемента ---
def gauss_with_pivoting(A, b):
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)
    swaps_count = 0
    
    print_step(A, b, "Начало (С pivoting)")
    
    for i in range(n):
        max_row = np.argmax(np.abs(A[i:, i])) + i
        if max_row != i:
            A[[i, max_row]] = A[[max_row, i]]
            b[[i, max_row]] = b[[max_row, i]]
            swaps_count += 1
            print(f"  [Перестановка строк {i+1} и {max_row+1}]")
        for j in range(i+1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            b[j] -= factor * b[i]
            
        print_step(A, b, f"Шаг {i+1} (Прямой ход)")
        
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i+1:], x[i+1:])) / A[i, i]
        
    return x, swaps_count

print("\n> 4. РЕШЕНИЕ С PIVOTING:")
x_pivot, swaps = gauss_with_pivoting(A, b)
print(f"Решение: {x_pivot}")
print(f"Количество перестановок строк: {swaps}")

# --- 5. Сравнение ---
x_np = np.linalg.solve(A, b)
print(f"\n 5. РЕШЕНИЕ NumPy (linalg.solve):")
print(f"Решение: {x_np}")

# Используем np.allclose для сравнения с учетом погрешности float
match_no_pivot = np.allclose(x_no_pivot, x_np)
match_pivot = np.allclose(x_pivot, x_np)
print(f"Совпадает без pivoting? {match_no_pivot}")
print(f"Совпадает с pivoting?   {match_pivot}")

# --- 6. Проверка сходимости ---
print("\n 6. ПРОВЕРКА СХОДИМОСТИ (A * x - b):")
# Должны получить близко к нулю
residual_pivot = np.dot(A, x_pivot) - b
print(f"Невязка для решения с pivoting: {residual_pivot}")

# --- Данные ---
A_A = np.array([[10, 2, 1], [1, 8, 2], [2, 1, 12]])
b_A = np.array([13, 11, 15])

A_B = np.array([[1, 2, 10], [2, 8, 1], [12, 1, 2]])
b_B = np.array([13, 11, 15])

print("=== ЗАДАЧА 2 ===")

# 1. Проверка преобладания
print(f"Система А - преобладание: {check_diag_dominance(A_A)}")
print(f"Система В - преобладание: {check_diag_dominance(A_B)}")

# 2. det и cond
print(f"\nСистема А: det = {np.linalg.det(A_A):.2f}, cond = {np.linalg.cond(A_A):.2f}")
print(f"Система В: det = {np.linalg.det(A_B):.2f}, cond = {np.linalg.cond(A_B):.2f}")

# 3. Решение системы А (без pivoting и с ним - для сравнения)
x_A_no = gauss_solve(A_A, b_A, use_pivoting=False)[0]
x_A_piv = gauss_solve(A_A, b_A, use_pivoting=True)[0]
x_A_np = np.linalg.solve(A_A, b_A)
err_A_no = get_error(A_A, b_A, x_A_no)
err_A_piv = get_error(A_A, b_A, x_A_piv)

print("\n Система А")
print(f"Решение без pivoting: {x_A_no}")
print(f"Ошибка без pivoting: {err_A_no:.2e}")
print(f"Ошибка с pivoting:   {err_A_piv:.2e}")

# 4. Решение системы В БЕЗ pivoting
print("\n Система В БЕЗ pivoting (смотрим на шаги):")
try:
    x_B_no, _ = gauss_solve(A_B, b_B, use_pivoting=False, verbose=True)
    err_B_no = get_error(A_B, b_B, x_B_no)
    print(f"Решение: {x_B_no}")
    print(f"Ошибка без pivoting: {err_B_no:.2e}")
except ValueError as e:
    print(f"Ошибка: {e}")
    x_B_no = None
    err_B_no = np.nan

# 5. Решение системы В С pivoting
print("\n Система В С pivoting:")
x_B_piv, swaps_B = gauss_solve(A_B, b_B, use_pivoting=True)
x_B_np = np.linalg.solve(A_B, b_B)
err_B_piv = get_error(A_B, b_B, x_B_piv)

print(f"Решение: {x_B_piv}")
print(f"Решение NumPy: {x_B_np}")
print(f"Ошибка с pivoting: {err_B_piv:.2e}")
print(f"Кол-во перестановок: {swaps_B}")

# --- Таблица ---
df = pd.DataFrame({
    "Система": ["A", "B"],
    "Диагональное преобладание": [check_diag_dominance(A_A), check_diag_dominance(A_B)],
    "det A": [round(np.linalg.det(A_A), 3), round(np.linalg.det(A_B), 3)],
    "cond(A)": [round(np.linalg.cond(A_A), 3), round(np.linalg.cond(A_B), 3)],
    "Ошибка без pivoting": [f"{err_A_no:.2e}", f"{err_B_no:.2e}"],
    "Ошибка с pivoting": [f"{err_A_piv:.2e}", f"{err_B_piv:.2e}"]
})
print("\n--- Итоговая таблица ---")
print(df)
