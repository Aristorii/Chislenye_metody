import numpy as np

# ==========================================
# ЗАДАЧА 1. Система 4x4
# ==========================================
print("--- ЗАДАЧА 1 ---")

A = np.array([
    [1, 2, 3, 4],
    [2, 3, 4, 1],
    [3, 4, 1, 2],
    [4, 1, 2, 3]
], dtype=float)
b = np.array([30, 25, 24, 27], dtype=float)

# 1. Проверяем матрицу
print("Определитель:", round(np.linalg.det(A), 2))
print("Ранг:", np.linalg.matrix_rank(A))

# 2. Решаем методом Гаусса БЕЗ перестановок (вручную)
M = np.hstack([A, b.reshape(-1, 1)]) # склеиваем матрицу и правую часть
n = len(b)

for k in range(n):          # идем по столбцам
    for i in range(k+1, n): # идем по строкам под диагональю
        factor = M[i, k] / M[k, k]  # считаем множитель
        M[i, k:] = M[i, k:] - factor * M[k, k:] # вычитаем строку

# Считаем ответ снизу вверх
x = np.zeros(n)
for i in range(n-1, -1, -1):
    x[i] = (M[i, -1] - np.sum(M[i, i+1:n] * x[i+1:n])) / M[i, i]

print("Решение (без pivoting):", np.round(x, 3))

# 3. Проверка через numpy
print("Решение (numpy):       ", np.round(np.linalg.solve(A, b), 3))


# ==========================================
# ЗАДАЧА 2. Три случая
# ==========================================
print("\n--- ЗАДАЧА 2 ---")

# Случай А (вырожденная)
A_A = np.array([[1, 2], [2, 4]], dtype=float)
b_A = np.array([3, 6], dtype=float)

# Случай Б (несовместная)
A_B = np.array([[1, 2], [2, 4]], dtype=float)
b_B = np.array([3, 7], dtype=float)

# Случай В (почти вырожденная)
A_V = np.array([[1, 1], [1, 1.000001]], dtype=float)
b_V = np.array([2, 2.000001], dtype=float)

# Просто печатаем информацию для каждого случая
for name, A, b in [("А (вырожденная)", A_A, b_A), 
                   ("Б (несовместная)", A_B, b_B), 
                   ("В (почти вырожденная)", A_V, b_V)]:
    
    print(f"\nСлучай {name}:")
    det = np.linalg.det(A)
    
    # Если определитель 0, cond() выдаст ошибку, поэтому проверяем
    if abs(det) > 1e-15:
        cond = np.linalg.cond(A)
    else:
        cond = float('inf') # бесконечность
        
    print(f"  det = {det:.1e}, rank = {np.linalg.matrix_rank(A)}, cond = {cond:.1e}")
    
    # Пробуем решить методом Гаусса (упрощенная версия из задачи 1)
    try:
        M = np.hstack([A, b.reshape(-1, 1)])
        n = len(b)
        for k in range(n):
            if abs(M[k, k]) < 1e-12:
                raise ValueError("деление на ноль")
            for i in range(k+1, n):
                factor = M[i, k] / M[k, k]
                M[i, k:] = M[i, k:] - factor * M[k, k:]
        
        x = np.zeros(n)
        for i in range(n-1, -1, -1):
            x[i] = (M[i, -1] - np.sum(M[i, i+1:n] * x[i+1:n])) / M[i, i]
            
        print("  Метод Гаусса дал ответ:", np.round(x, 3))
        
    except ValueError as e:
        print(f"  Метод Гаусса упал с ошибкой: {e}")
