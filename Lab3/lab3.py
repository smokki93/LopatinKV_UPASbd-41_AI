from pathlib import Path
import warnings
import numpy as np
import matplotlib.pyplot as plt

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_gas_drift_dataset(data_dir: Path, n_features: int = 128):
    dat_files = sorted(data_dir.glob("batch*.dat"))
    if not dat_files:
        raise FileNotFoundError(
            f"Не найдены файлы batch*.dat в папке: {data_dir.resolve()}"
        )

    X_list, y_list = [], []
    for path in dat_files:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                meta, features_str = line.split(" ", 1)
                parts = meta.split(";")
                target = float(parts[1]) if len(parts) > 1 else float(parts[0])

                row = np.zeros(n_features, dtype=np.float64)
                for token in features_str.split():
                    idx_str, val_str = token.split(":")
                    feat_idx = int(idx_str) - 1
                    if 0 <= feat_idx < n_features:
                        row[feat_idx] = float(val_str)

                X_list.append(row)
                y_list.append(target)

    return np.vstack(X_list), np.array(y_list, dtype=np.float64)


def manual_train_test_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    test_count = int(len(X) * test_size)

    test_idx = indices[:test_count]
    train_idx = indices[test_count:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def main():
    data_dir = Path("dataset")
    X, y = load_gas_drift_dataset(data_dir)
    print(f"Загружено строк: {X.shape[0]}, признаков: {X.shape[1]}")

    # 1. Ручное разбиение выборки
    X_train, X_test, y_train, y_test = manual_train_test_split(X, y, test_size=0.2, seed=42)
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # 2. Линейная регрессия
    lin_model = make_pipeline(StandardScaler(), LinearRegression())
    lin_model.fit(X_train, y_train)

    # 3. Точность на тестовой выборке
    y_train_pred = lin_model.predict(X_train)
    y_test_pred = lin_model.predict(X_test)
    print("\n--- Линейная регрессия ---")
    print(f"R2 (train): {r2_score(y_train, y_train_pred):.4f}")
    print(f"R2 (test):  {r2_score(y_test, y_test_pred):.4f}")
    print(f"RMSE (test): {np.sqrt(mean_squared_error(y_test, y_test_pred)):.4f}")

    # 4. Полиномиальная регрессия (первые 8 признаков для экономии памяти)
    X_train_sub = X_train[:, :8]
    X_test_sub = X_test[:, :8]
    degrees = [1, 2, 3, 4]
    poly_train_scores, poly_test_scores = [], []

    for deg in degrees:
        poly_model = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=deg, include_bias=False),
            Ridge(alpha=1.0, solver="svd"),
        )
        poly_model.fit(X_train_sub, y_train)
        poly_train_scores.append(r2_score(y_train, poly_model.predict(X_train_sub)))
        poly_test_scores.append(r2_score(y_test, poly_model.predict(X_test_sub)))

    plt.figure(figsize=(8, 5))
    plt.plot(degrees, poly_train_scores, marker="o", label="Train R2")
    plt.plot(degrees, poly_test_scores, marker="s", label="Test R2")
    plt.title("Зависимость R2 от степени полинома (первые 8 признаков)")
    plt.xlabel("Степень полинома")
    plt.ylabel("R2")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 5. Регуляризация (Ridge с устойчивым SVD-решателем)
    alphas = np.logspace(-2, 5, 15)
    ridge_train_scores, ridge_test_scores = [], []

    for alpha in alphas:
        ridge_model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=alpha, solver="svd"),
        )
        ridge_model.fit(X_train, y_train)
        ridge_train_scores.append(r2_score(y_train, ridge_model.predict(X_train)))
        ridge_test_scores.append(r2_score(y_test, ridge_model.predict(X_test)))

    best_idx = int(np.argmax(ridge_test_scores))
    best_alpha = alphas[best_idx]
    best_r2 = ridge_test_scores[best_idx]
    print(f"\nЛучший alpha (Ridge) по тесту: {best_alpha:.4f}, R2: {best_r2:.4f}")

    plt.figure(figsize=(8, 5))
    plt.semilogx(alphas, ridge_train_scores, marker="o", label="Train R2")
    plt.semilogx(alphas, ridge_test_scores, marker="s", label="Test R2")
    plt.scatter([best_alpha], [best_r2], color="green", zorder=5, label=f"Best alpha={best_alpha:.2f}")
    plt.annotate(
        f"alpha={best_alpha:.2f}\nR2={best_r2:.4f}",
        xy=(best_alpha, best_r2),
        xytext=(best_alpha * 3, min(best_r2 + 0.02, 0.98)),
        arrowprops=dict(arrowstyle="->", color="green"),
    )
    plt.title("Зависимость R2 от коэффициента регуляризации (Ridge)")
    plt.xlabel("alpha (log scale)")
    plt.ylabel("R2")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()