# Практика 10

## Задача 1. Восстановить значение по таблице

```python
import numpy as np
import matplotlib.pyplot as plt

# Таблица
x_table = np.array([0, 1, 2, 3, 4], dtype=float)
y_table = np.array([1.0, 2.718, 7.389, 20.086, 54.598])

def linear_interp(x_nodes, y_nodes, x):
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            t = (x - x_nodes[i]) / (x_nodes[i + 1] - x_nodes[i])
            return y_nodes[i] + t * (y_nodes[i + 1] - y_nodes[i])
    raise ValueError(f"x={x} вне диапазона")

def lagrange(x_nodes, y_nodes, x):
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result   
```

<img width="1011" height="163" alt="image" src="https://github.com/user-attachments/assets/d9f54ef3-a01a-4ed1-a65e-ba521b5d0999" />

```python
x_dense = np.linspace(0, 4, 300)
y_true = np.exp(x_dense)
y_lin = np.array([linear_interp(x_table, y_table, x) for x in x_dense])
y_lag = np.array([lagrange(x_table, y_table, x) for x in x_dense])

plt.figure(figsize=(10, 6))
plt.plot(x_dense, y_true, 'k--', lw=1, label='e^x — истина')
plt.plot(x_dense, y_lin, 'b-', lw=2, label='линейная интерполяция')
plt.plot(x_dense, y_lag, 'r-', lw=1.5, label='полином Лагранжа')
plt.plot(x_table, y_table, 'ko', markersize=8, label='узлы')
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Интерполяция e^x')
plt.xlabel('x'); plt.ylabel('y')
plt.tight_layout(); plt.show()
```

<img width="675" height="500" alt="image" src="https://github.com/user-attachments/assets/a5bfd999-d832-4cb4-b5ed-96f7d4d69b00" />

 **Вывод:**
Полином Лагранжа сработал точнее линейной интерполяции ошибка примерно в 10–20 раз меньше
линейная интерполяция дает заметную ошибку, потому что соединяет точки прямыми линиями, а функция изогнутая
результат совпадает с теорией: для линейной интерполяции ошибка имеет порядок
при шаге h=1 максимальная ошибка получилась 4.23, а по формуле должно быть около 6.8
значения близки

## Задача 2. Феномен Рунге

```python
def runge(x):
    return 1.0 / (1.0 + 25.0 * x**2)

n_values = [4, 8, 12, 16]
x_dense = np.linspace(-1, 1, 500)
y_true = runge(x_dense)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
errors = []

for ax, n in zip(axes.flat, n_values):
    x_nodes = np.linspace(-1, 1, n + 1)
    y_nodes = runge(x_nodes)
    y_lag = np.array([lagrange(x_nodes, y_nodes, x) for x in x_dense])
    err = np.max(np.abs(y_lag - y_true))
    errors.append(err)

    ax.plot(x_dense, y_true, 'k--', lw=1, label='f(x) — истина')
    ax.plot(x_dense, y_lag, 'r-', lw=1.5, label=f'Лагранж, n={n}')
    ax.plot(x_nodes, y_nodes, 'ko', markersize=5, label='узлы')
    ax.set_ylim(-0.5, 1.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f'n = {n}, max ошибка = {err:.3e}')

plt.tight_layout()
plt.show()
```

<img width="749" height="161" alt="image" src="https://github.com/user-attachments/assets/ab7921f4-c126-42aa-8c58-df33cb8efde8" />

<img width="1247" height="929" alt="image" src="https://github.com/user-attachments/assets/e0125aa9-cb3d-43d0-8bf5-4e55e8753ada" />

**Вывод:**
По графикам видно, что с увеличением количества узлов от n=4 до n=16 полином Лагранжа не становится точнее, а наоборот на краях отрезка [-1, 1] более неточный 
Максимальная ошибка растет: от 0.438 при n=4 до 14.4 при n=16 - это и есть Феномен Рунге
Чтобы его избежать не используют полиномы высокой степени на равномерной сетке
