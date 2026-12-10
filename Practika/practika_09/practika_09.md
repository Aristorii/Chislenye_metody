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

