from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_page_blocks(data_path: Path):
    if not data_path.exists():
        raise FileNotFoundError(f"Не найден файл датасета: {data_path.resolve()}")

    df = pd.read_csv(data_path, sep=r"\s+", header=None)
    X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = df.iloc[:, -1].to_numpy(dtype=int)
    return X, y


def split_train_val_test(X: np.ndarray, y: np.ndarray, seed: int = 42):
    """1. Ручное разбиение на train (70%), val (15%), test (15%)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))

    n_train = int(0.70 * len(X))
    n_val = int(0.15 * len(X))

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    return (
        X[train_idx], X[val_idx], X[test_idx],
        y[train_idx], y[val_idx], y[test_idx],
    )


def main():
    data_path = Path("dataset/page-blocks.data")
    X, y = load_page_blocks(data_path)
    print(f"Загружено строк: {X.shape[0]}, признаков: {X.shape[1]}, классов: {len(np.unique(y))}")

    # 1. Разделение на train / val / test
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = split_train_val_test(X, y, seed=42)
    print(f"Train: {len(X_train_raw)}, Val: {len(X_val_raw)}, Test: {len(X_test_raw)}")

    # 2. Масштабирование признаков (fit только на train)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    # 3. Базовые модели: Perceptron и MLPClassifier
    perceptron = Perceptron(max_iter=300, eta0=0.01, random_state=42)
    perceptron.fit(X_train, y_train)

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        max_iter=300,
        early_stopping=True,
        random_state=42,
    )
    mlp.fit(X_train, y_train)

    # 4. Точность на тестовой выборке
    perp_test_acc = accuracy_score(y_test, perceptron.predict(X_test))
    mlp_test_acc = accuracy_score(y_test, mlp.predict(X_test))

    print("\n--- Базовые результаты на тесте ---")
    print(f"Perceptron accuracy:    {perp_test_acc:.4f}")
    print(f"MLPClassifier accuracy: {mlp_test_acc:.4f}")

    # 5a. Эксперимент: коэффициент обучения (learning_rate_init)
    print("\n--- Эксперимент 1: learning_rate_init ---")
    lrs = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    lr_val_acc = []
    for lr in lrs:
        model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            solver="adam",
            alpha=1e-4,
            learning_rate_init=lr,
            max_iter=150,
            early_stopping=True,
            random_state=42,
        )
        model.fit(X_train, y_train)
        acc = accuracy_score(y_val, model.predict(X_val))
        lr_val_acc.append(acc)
        print(f"[lr={lr}] val acc: {acc:.4f}")

    best_lr = lrs[int(np.argmax(lr_val_acc))]

    # 5b. Эксперимент: параметр регуляризации (alpha)
    print("\n--- Эксперимент 2: alpha ---")
    alphas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    alpha_val_acc = []
    for alpha in alphas:
        model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            solver="adam",
            alpha=alpha,
            learning_rate_init=best_lr,
            max_iter=150,
            early_stopping=True,
            random_state=42,
        )
        model.fit(X_train, y_train)
        acc = accuracy_score(y_val, model.predict(X_val))
        alpha_val_acc.append(acc)
        print(f"[alpha={alpha}] val acc: {acc:.4f}")

    best_alpha = alphas[int(np.argmax(alpha_val_acc))]

    # 5c. Эксперимент: функция оптимизации (solver)
    print("\n--- Эксперимент 3: solver ---")
    solvers = ["adam", "sgd"]
    solver_val_acc = []
    for solver in solvers:
        model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            solver=solver,
            alpha=best_alpha,
            learning_rate_init=best_lr,
            max_iter=200,
            early_stopping=True,
            random_state=42,
        )
        model.fit(X_train, y_train)
        acc = accuracy_score(y_val, model.predict(X_val))
        solver_val_acc.append(acc)
        print(f"[solver={solver}] val acc: {acc:.4f}")

    best_solver = solvers[int(np.argmax(solver_val_acc))]

    print("\n--- Лучшие параметры (по валидации) ---")
    print(f"learning_rate_init: {best_lr} (val acc: {max(lr_val_acc):.4f})")
    print(f"alpha:              {best_alpha} (val acc: {max(alpha_val_acc):.4f})")
    print(f"solver:             {best_solver} (val acc: {max(solver_val_acc):.4f})")

    # Финальная проверка лучшего MLP на тесте
    best_mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        solver=best_solver,
        alpha=best_alpha,
        learning_rate_init=best_lr,
        max_iter=250,
        early_stopping=True,
        random_state=42,
    )
    best_mlp.fit(X_train, y_train)
    best_test_pred = best_mlp.predict(X_test)
    print(f"\nИтоговый MLP test accuracy: {accuracy_score(y_test, best_test_pred):.4f}")
    print(classification_report(y_test, best_test_pred, zero_division=0))

    # Графики экспериментов
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].semilogx(lrs, lr_val_acc, marker="o")
    axes[0].set_title("Влияние learning_rate_init")
    axes[0].set_xlabel("learning_rate_init")
    axes[0].set_ylabel("Val Accuracy")
    axes[0].grid(True)

    axes[1].semilogx(alphas, alpha_val_acc, marker="s")
    axes[1].set_title("Влияние регуляризации (alpha)")
    axes[1].set_xlabel("alpha")
    axes[1].set_ylabel("Val Accuracy")
    axes[1].grid(True)

    axes[2].bar(solvers, solver_val_acc)
    axes[2].set_title("Влияние solver")
    axes[2].set_xlabel("solver")
    axes[2].set_ylabel("Val Accuracy")
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(True, axis="y")

    plt.tight_layout()
    plt.savefig("lab4_experiments.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()