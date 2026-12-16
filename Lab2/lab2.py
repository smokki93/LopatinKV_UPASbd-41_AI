import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 1. Генерация данных  и сохранение в CSV
n_points = 25
x1_lin = np.linspace(-1.2, 1.2, n_points)
x2_lin = np.linspace(-2.0, 2.0, n_points)

X1, X2 = np.meshgrid(x1_lin, x2_lin)
x1_flat = X1.flatten()
x2_flat = X2.flatten()
y_flat = np.tan(x1_flat) / (3 + np.exp(-2 * x2_flat))

df = pd.DataFrame({
    'x1': x1_flat,
    'x2': x2_flat,
    'y': y_flat
})

df.to_csv('labdata.csv', index=False)

# 2. Открытие файла и построение графиков y(x1) и y(x2) с точками
df_loaded = pd.read_csv('labdata.csv')

x2_const = x2_lin[12]
x1_const = x1_lin[18]  

df_x2_const = df_loaded[np.isclose(df_loaded['x2'], x2_const)]
df_x1_const = df_loaded[np.isclose(df_loaded['x1'], x1_const)]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(df_x2_const['x1'], df_x2_const['y'], marker='o', linestyle='-', color='blue', markersize=4)
axes[0].set_title(f'Зависимость y(x1) при x2 = {x2_const:.2f}')
axes[0].set_xlabel('x1')
axes[0].set_ylabel('y')
axes[0].grid(True)

axes[1].plot(df_x1_const['x2'], df_x1_const['y'], marker='o', linestyle='-', color='red', markersize=4)
axes[1].set_title(f'Зависимость y(x2) при x1 = {x1_const:.2f}')
axes[1].set_xlabel('x2')
axes[1].set_ylabel('y')
axes[1].grid(True)

plt.tight_layout()
plt.show()

# 3. Среднее, минимум и максимум по каждому столбцу
for col in ['x1', 'x2', 'y']:
    print(f'Столбец {col}:')
    print(f'  Среднее:      {df_loaded[col].mean():.6f}')
    print(f'  Минимальное:  {df_loaded[col].min():.6f}')
    print(f'  Максимальное: {df_loaded[col].max():.6f}\n')

# 4. Фильтрация и сохранение в новый CSV
mean_x1 = df_loaded['x1'].mean()
mean_x2 = df_loaded['x2'].mean()

df_filtered = df_loaded[(df_loaded['x1'] < mean_x1) | (df_loaded['x2'] < mean_x2)]
df_filtered.to_csv('labfiltered.csv', index=False)
print(f'Сохранено строк: {len(df_filtered)} из {len(df_loaded)}')

# 5. 3D график функции y(x1, x2) в отдельном окне
fig_3d = plt.figure(figsize=(8, 6))
ax = fig_3d.add_subplot(111, projection='3d')

Y_grid = np.tan(X1) / (3 + np.exp(-2 * X2))
surf = ax.plot_surface(X1, X2, Y_grid, cmap='viridis', edgecolor='none')

ax.set_title('3D график функции y = tan(x1) / (3 + exp(-2*x2))')
ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
fig_3d.colorbar(surf, shrink=0.5, aspect=10)

plt.show()