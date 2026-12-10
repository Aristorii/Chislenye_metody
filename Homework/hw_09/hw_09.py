import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange

# Включаем интерактивный режим, чтобы окна с графиками не зависали
plt.ion()

# ==========================================
# ОБЩИЕ ФУНКЦИИ ИНТЕРПОЛЯЦИИ (для всех задач)
# ==========================================
def linear_interp(x_nodes, y_nodes, x_val):
    """Линейная интерполяция"""
    if isinstance(x_val, (list, np.ndarray)):
        return np.array([linear_interp(x_nodes, y_nodes, x) for x in x_val])
    
    idx = np.searchsorted(x_nodes, x_val) - 1
    idx = np.clip(idx, 0, len(x_nodes) - 2)
    x0, x1 = x_nodes[idx], x_nodes[idx+1]
    y0, y1 = y_nodes[idx], y_nodes[idx+1]
    return y0 + (y1 - y0) * (x_val - x0) / (x1 - x0)

def lagrange_interp(x_nodes, y_nodes, x_val):
    """Полином Лагранжа"""
    poly = lagrange(x_nodes, y_nodes)
    return poly(x_val)


# ==========================================
# ЗАДАЧА 1. Восстановить промежуточные значения функции
# ==========================================
print("\n" + "="*80)
print("ЗАДАЧА 1. Восстановить промежуточные значения функции")
print("="*80)

x_nodes1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
y_nodes1 = np.array([1.000, 1.649, 2.718, 4.482, 7.389, 12.182, 20.086])
x_target1 = np.array([0.25, 0.75, 1.25, 1.75, 2.25, 2.75])
y_exact1 = np.exp(x_target1)

y_lin1 = linear_interp(x_nodes1, y_nodes1, x_target1)
y_lag1 = lagrange_interp(x_nodes1, y_nodes1, x_target1)
err_lin1 = np.abs(y_exact1 - y_lin1)
err_lag1 = np.abs(y_exact1 - y_lag1)

print(f"{'x':<6} | {'e^x (эталон)':<12} | {'Линейная':<10} | {'Ошибка лин.':<12} | {'Лагранж':<10} | {'Ошибка Лагр.':<12}")
print("-" * 78)
for i in range(len(x_target1)):
    print(f"{x_target1[i]:<6.2f} | {y_exact1[i]:<12.6f} | {y_lin1[i]:<10.6f} | {err_lin1[i]:<12.6f} | {y_lag1[i]:<10.6f} | {err_lag1[i]:<12.6f}")

# График 1
x_plot1 = np.linspace(0, 3, 200)
fig1, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(x_plot1, np.exp(x_plot1), 'k-', linewidth=2, label='Истинная $e^x$')
ax1.plot(x_nodes1, y_nodes1, 'ro', markersize=8, label='Узлы таблицы')
ax1.plot(x_plot1, linear_interp(x_nodes1, y_nodes1, x_plot1), 'b--', linewidth=2, label='Линейная')
ax1.plot(x_plot1, lagrange_interp(x_nodes1, y_nodes1, x_plot1), 'g-.', linewidth=2, label='Лагранж')
ax1.set_title('Задача 1: Интерполяция $e^x$')
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.legend()
ax1.grid(True, linestyle=':', alpha=0.7)
fig1.tight_layout()
fig1.savefig('task1_plot.png', dpi=120)
print(">>> График 1 сохранен в task1_plot.png")


# ==========================================
# ЗАДАЧА 2. Сравнить методы на функции с изломом
# ==========================================
print("\n" + "="*80)
print("ЗАДАЧА 2. Сравнить методы на функции с изломом")
print("="*80)

x_nodes2 = np.linspace(-2, 2, 9)
y_nodes2 = np.abs(x_nodes2)
x_target2 = np.array([-1.75, -0.75, -0.25, 0.25, 0.75, 1.75])
y_exact2 = np.abs(x_target2)

y_lin2 = linear_interp(x_nodes2, y_nodes2, x_target2)
y_lag2 = lagrange_interp(x_nodes2, y_nodes2, x_target2)
err_lin2 = np.abs(y_exact2 - y_lin2)
err_lag2 = np.abs(y_exact2 - y_lag2)

print(f"{'x':<6} | {'|x| (эталон)':<12} | {'Линейная':<10} | {'Ошибка лин.':<12} | {'Лагранж':<10} | {'Ошибка Лагр.':<12}")
print("-" * 78)
for i in range(len(x_target2)):
    print(f"{x_target2[i]:<6.2f} | {y_exact2[i]:<12.2f} | {y_lin2[i]:<10.6f} | {err_lin2[i]:<12.6f} | {y_lag2[i]:<10.6f} | {err_lag2[i]:<12.6f}")

# График 2
x_plot2 = np.linspace(-2, 2, 300)
fig2, ax2 = plt.subplots(figsize=(8, 5))
ax2.plot(x_plot2, np.abs(x_plot2), 'k-', linewidth=2, label='Истинная $|x|$')
ax2.plot(x_nodes2, y_nodes2, 'ro', markersize=8, label='Узлы таблицы')
ax2.plot(x_plot2, linear_interp(x_nodes2, y_nodes2, x_plot2), 'b--', linewidth=2, label='Линейная')
ax2.plot(x_plot2, lagrange_interp(x_nodes2, y_nodes2, x_plot2), 'g-.', linewidth=2, label='Лагранж')
ax2.set_title('Задача 2: Интерполяция $|x|$')
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_ylim(-1, 3) # Ограничиваем Y, чтобы Лагранж не убежал в бесконечность
ax2.legend()
ax2.grid(True, linestyle=':', alpha=0.7)
fig2.tight_layout()
fig2.savefig('task2_plot.png', dpi=120)
print(">>> График 2 сохранен в task2_plot.png")


# ==========================================
# ЗАДАЧА 3. Интерполяция реальных данных с пропуском
# ==========================================
print("\n" + "="*80)
print("ЗАДАЧА 3. Интерполяция реальных данных с пропуском")
print("="*80)

hours = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22])
temps = np.array([15.2, 14.1, 13.5, 14.8, 17.2, 20.5, 23.1, 24.0, 23.2, 20.1, 17.5, 15.8])

# Удаляем x=12
mask = hours != 12
hours_rem = hours[mask]
temps_rem = temps[mask]

# Восстановление x=12
x_target3 = 12
true_val = 23.1
y_lin3 = linear_interp(hours_rem, temps_rem, x_target3)
y_lag3 = lagrange_interp(hours_rem, temps_rem, x_target3)

# Округление до 1 знака (по подсказке)
y_lin3_r = round(y_lin3, 1)
y_lag3_r = round(y_lag3, 1)

err_lin3_abs = abs(true_val - y_lin3_r)
err_lin3_rel = err_lin3_abs / true_val * 100
err_lag3_abs = abs(true_val - y_lag3_r)
err_lag3_rel = err_lag3_abs / true_val * 100

print(f"{'Метод':<15} | {'Значение при x=12':<20} | {'Ошибка (абс.)':<15} | {'Ошибка (отн., %)':<15}")
print("-" * 80)
print(f"{'Линейная':<15} | {y_lin3_r:<20.1f} | {err_lin3_abs:<15.1f} | {err_lin3_rel:<15.2f}%")
print(f"{'Лагранж':<15} | {y_lag3_r:<20.1f} | {err_lag3_abs:<15.1f} | {err_lag3_rel:<15.2f}%")

# Восстановление других точек
x_other = np.array([3, 7, 13, 19])
y_lin_other = linear_interp(hours_rem, temps_rem, x_other)
y_lag_other = lagrange_interp(hours_rem, temps_rem, x_other)

print("\nВосстановленные значения в других точках:")
print(f"{'x (час)':<10} | {'Линейная':<15} | {'Лагранж':<15}")
print("-" * 50)
for i in range(len(x_other)):
    print(f"{x_other[i]:<10} | {y_lin_other[i]:<15.2f} | {y_lag_other[i]:<15.2f}")

# График 3
x_plot3 = np.linspace(0, 22, 400)
fig3, ax3 = plt.subplots(figsize=(10, 5))
ax3.plot(hours_rem, temps_rem, 'ro', markersize=8, label='Узлы (без 12)')
ax3.plot(12, y_lin3_r, 'bs', markersize=10, label='Линейная (восстановлено)')
ax3.plot(12, y_lag3_r, 'g^', markersize=10, label='Лагранж (восстановлено)')
ax3.plot(12, 23.1, 'k*', markersize=15, label='Истинная точка (12, 23.1)')
ax3.plot(x_plot3, linear_interp(hours_rem, temps_rem, x_plot3), 'b--', linewidth=1.5, label='Линейная интерполяция')
ax3.plot(x_plot3, lagrange_interp(hours_rem, temps_rem, x_plot3), 'g-.', linewidth=1.5, label='Полином Лагранжа')
ax3.set_title('Задача 3: Интерполяция температуры за сутки')
ax3.set_xlabel('Время, час')
ax3.set_ylabel('Температура, °C')
ax3.set_ylim(10, 28)
ax3.set_xlim(-1, 23)
ax3.legend(fontsize=9)
ax3.grid(True, linestyle=':', alpha=0.7)
fig3.tight_layout()
fig3.savefig('task3_plot.png', dpi=120)
print("\n>>> График 3 сохранен в task3_plot.png")

# Показываем все графики
print("\nОткрываем окна с графиками на 10 секунд...")
plt.show(block=False)
plt.pause(10)
print("Программа завершена.")
