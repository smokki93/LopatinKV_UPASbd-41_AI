from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, mean_absolute_error, r2_score)

# Подавляем только предупреждения о сходимости: результаты метрик при этом не меняются.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
TRAIN, TEST, SEED = Path("trainingData.csv"), Path("validationData.csv"), 42


# Загрузка RSS-признаков и формирование целевого класса «здание + этаж».


def load_data(path):
    """Загружает UJIIndoorLoc и возвращает таблицу, Wi-Fi-признаки и метки классов."""
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path.resolve()}")
    df = pd.read_csv(path)
    wap = [c for c in df.columns if c.startswith("WAP")]
    if len(wap) != 520 or not {"BUILDINGID", "FLOOR"}.issubset(df.columns):
        raise ValueError(f"Некорректная структура файла {path.name}")
    X = df[wap].to_numpy(dtype=np.float32)
    y = ("B" + df.BUILDINGID.astype(int).astype(str) +
         "_F" + df.FLOOR.astype(int).astype(str)).to_numpy()
    return df, X, y



# Единая функция создания MLP позволяет сравнивать модели с разными параметрами.
def make_mlp(layers=(128, 64), solver="adam", alpha=1e-4, lr=1e-3, iterations=200):
    return MLPClassifier(hidden_layer_sizes=layers, activation="relu", solver=solver,
        alpha=alpha, learning_rate_init=lr, max_iter=iterations,
        early_stopping=True, validation_fraction=.1, n_iter_no_change=15,
        random_state=SEED)



# Последовательно проверяем гиперпараметры на внутренней проверочной выборке.
def tune(X_train, y_train, X_val, y_val):
    # Для каждого эксперимента меняется один параметр, остальные берутся из лучших
    # значений предыдущих этапов подбора.
    experiments = [
        ("learning_rate_init", [1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
         lambda v: make_mlp(lr=v, iterations=150)),
        ("alpha", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
         lambda v: make_mlp(alpha=v, lr=best_lr, iterations=150)),
        ("architecture", [(64,), (128,), (128, 64), (256, 128)],
         lambda v: make_mlp(layers=v, alpha=best_alpha, lr=best_lr, iterations=150)),
        ("solver", ["adam", "sgd"],
         lambda v: make_mlp(layers=best_arch, solver=v, alpha=best_alpha,
                            lr=best_lr, iterations=200))]
    best_lr, best_alpha, best_arch = 1e-3, 1e-4, (128, 64)
    selected = {}
    for name, values, factory in experiments:
        print(f"\nЭксперимент: {name}")
        scores = []
        for value in values:
            model = factory(value).fit(X_train, y_train)
            score = accuracy_score(y_val, model.predict(X_val))
            scores.append(score)
            print(f"  {value}: accuracy={score:.4f}")
        best = values[int(np.argmax(scores))]
        selected[name] = (values, scores, best)
        if name == "learning_rate_init": best_lr = best
        elif name == "alpha": best_alpha = best
        elif name == "architecture": best_arch = best
    return selected


def main():
    """Обучение моделей, оценка качества и построение итоговых графиков."""
    print("Загрузка UJIIndoorLoc...")
    train, X, y = load_data(TRAIN)
    test, X_test, y_test = load_data(TEST)

    # Сравниваем метаданные наборов: официальный тест собран в другой период,
    # поэтому его результаты могут отличаться от внутренней проверки.
    print("\nАудит выборок:")
    print(f"  Пользователей train: {train.USERID.nunique()}")
    print(f"  USERID / SPACEID в validation: {test.USERID.nunique()} / {test.SPACEID.nunique()}")
    print(f"  Общих PHONEID: {len(set(train.PHONEID) & set(test.PHONEID))}")
    for name, df in [("train", train), ("validation", test)]:
        print(f"  Период {name}: {df.TIMESTAMP.min()} — {df.TIMESTAMP.max()}")

    # Кодируем текстовые метки в целые числа для алгоритмов scikit-learn.
    # Проверяем, что в официальной выборке нет неизвестных комбинаций здания и этажа.
    enc = LabelEncoder()
    y = enc.fit_transform(y)
    unknown = set(y_test) - set(enc.classes_)
    if unknown:
        raise ValueError(f"Неизвестные классы: {sorted(unknown)}")
    y_test = enc.transform(y_test)
    print(f"\nОбучающая выборка: {len(X)} объектов, {X.shape[1]} RSS-признаков")
    print(f"Проверочная выборка: {len(X_test)} объектов; классов: {len(enc.classes_)}")
    print("Классы:", list(enc.classes_))
    print("Пропуски RSS представлены значением -100.")

    # Выделяем 15% обучающих записей для подбора параметров.
    # Масштабировщик обучается только на train-части, чтобы избежать утечки данных.
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X)); n_val = int(.15 * len(X))
    tr, va = idx[n_val:], idx[:n_val]
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X[tr]); Xva = scaler.transform(X[va])
    print(f"Внутреннее разбиение -> train: {len(tr)}, val: {len(va)}; внешний test: {len(X_test)}")

    # Обучаем исходные модели и подбираем параметры MLP на внутренней выборке.
    print("\nОбучение базовых моделей...")
    perceptron = Perceptron(max_iter=300, eta0=.01, random_state=SEED).fit(Xtr, y[tr])
    base = make_mlp().fit(Xtr, y[tr])
    experiments = tune(Xtr, y[tr], Xva, y[va])
    best_lr = experiments["learning_rate_init"][2]
    best_alpha = experiments["alpha"][2]
    best_arch = experiments["architecture"][2]
    best_solver = experiments["solver"][2]

    # После подбора параметров переобучаем итоговые модели на всей trainingData.
    # Официальная validationData используется только для заключительной оценки.
    full_scaler = StandardScaler()
    Xfull = full_scaler.fit_transform(X); Xexternal = full_scaler.transform(X_test)
    perceptron = Perceptron(max_iter=300, eta0=.01, random_state=SEED).fit(Xfull, y)
    base = make_mlp().fit(Xfull, y)
    best = make_mlp(best_arch, best_solver, best_alpha, best_lr, 250).fit(Xfull, y)
    predictions = {"Perceptron": perceptron.predict(Xexternal),
                   "MLP (base)": base.predict(Xexternal),
                   "MLP (best)": best.predict(Xexternal)}

    print("\n--- Результаты на официальной validationData.csv ---")
    for name, pred in predictions.items():
        print(f"{name}: Accuracy={accuracy_score(y_test, pred):.4f}, "
              f"Macro-F1={f1_score(y_test, pred, average='macro', zero_division=0):.4f}")
    print(f"\nЛучшие параметры: lr={best_lr}, alpha={best_alpha}, "
          f"architecture={best_arch}, solver={best_solver}")
    print("\nОтчёт по классам для лучшей MLP:")
    print(classification_report(y_test, predictions["MLP (best)"],
        labels=np.arange(len(enc.classes_)), target_names=enc.classes_, zero_division=0))

    # Регрессия координат: MLP получает RSS-сигналы и предсказывает LONGITUDE/LATITUDE.
    # Координаты отдельно стандартизируются для устойчивого обучения регрессора.
    print("\n--- Предсказание координат ---")
    coords = train[["LONGITUDE", "LATITUDE"]].to_numpy(float)
    coords_test = test[["LONGITUDE", "LATITUDE"]].to_numpy(float)
    coord_scaler = StandardScaler(); coords_scaled = coord_scaler.fit_transform(coords)
    reg = MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
        alpha=1e-3, learning_rate_init=1e-3, max_iter=180, early_stopping=True,
        validation_fraction=.1, n_iter_no_change=15, random_state=SEED).fit(Xfull, coords_scaled)
    pred_coords = coord_scaler.inverse_transform(reg.predict(Xexternal))
    # Евклидово расстояние между истинной и предсказанной точкой в системе
    # координат датасета (метры); по нему рассчитываем ошибки локализации.
    errors = np.sqrt(((coords_test - pred_coords) ** 2).sum(axis=1))
    print(f"MAE LONGITUDE: {mean_absolute_error(coords_test[:, 0], pred_coords[:, 0]):.3f}")
    print(f"MAE LATITUDE: {mean_absolute_error(coords_test[:, 1], pred_coords[:, 1]):.3f}")
    print(f"Средняя ошибка координат: {errors.mean():.3f} м")
    print(f"Медианная ошибка координат: {np.median(errors):.3f} м")
    print(f"90-й процентиль ошибки: {np.percentile(errors, 90):.3f} м")
    print(f"R2 по координатам: {r2_score(coords_test, pred_coords):.4f}")

    # График 1: сравнение фактических и предсказанных координат.
    plt.figure(figsize=(7, 5))
    plt.scatter(coords_test[:, 0], coords_test[:, 1], label="Фактические", alpha=.65, s=18)
    plt.scatter(pred_coords[:, 0], pred_coords[:, 1], label="Предсказанные", alpha=.55, s=18, marker="x")
    plt.xlabel("LONGITUDE"); plt.ylabel("LATITUDE")
    plt.title("Предсказание координат пользователя (MLPRegressor)")
    plt.legend(); plt.grid(True, linestyle=":", alpha=.5); plt.tight_layout()
    plt.savefig("graph3_coordinate_prediction.png", dpi=200, bbox_inches="tight"); plt.show()

    # График 2: качество классификаторов и матрица ошибок лучшей MLP.
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].bar(predictions.keys(), [accuracy_score(y_test, p) for p in predictions.values()])
    ax[0].set_ylim(0, 1); ax[0].set_ylabel("Accuracy")
    ax[0].set_title("Сравнение моделей на официальной выборке"); ax[0].grid(axis="y", linestyle=":")
    ConfusionMatrixDisplay(confusion_matrix(y_test, predictions["MLP (best)"],
        labels=np.arange(len(enc.classes_))), display_labels=enc.classes_).plot(
        ax=ax[1], cmap="Greys", colorbar=False, xticks_rotation=45)
    ax[1].set_title("Матрица ошибок: лучшая MLP")
    plt.tight_layout(); plt.savefig("graph1_models_comparison.png", dpi=200, bbox_inches="tight"); plt.show()

    # График 3: влияние скорости обучения, регуляризации, архитектуры и solver.
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for a, key, title, xlabel in [
        (ax[0, 0], "learning_rate_init", "Влияние learning_rate_init", "learning_rate_init"),
        (ax[0, 1], "alpha", "Влияние L2-регуляризации alpha", "alpha")]:
        vals, scores, _ = experiments[key]; a.semilogx(vals, scores, marker="o")
        a.set_title(title); a.set_xlabel(xlabel); a.set_ylabel("Validation Accuracy"); a.grid(linestyle=":")
    for a, key, title in [(ax[1, 0], "architecture", "Архитектура скрытых слоёв"),
                          (ax[1, 1], "solver", "Сравнение оптимизаторов")]:
        vals, scores, _ = experiments[key]; a.bar([str(v) for v in vals], scores)
        a.set_title(title); a.set_ylabel("Validation Accuracy"); a.grid(axis="y", linestyle=":")
    plt.tight_layout(); plt.savefig("graph2_hyperparameters.png", dpi=200, bbox_inches="tight"); plt.show()


if __name__ == "__main__":
    main()
