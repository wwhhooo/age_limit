"""
train.py — обучение модели прогнозирования возрастного ограничения
по текстовому описанию фильма (Overview).

Задача: многоклассовая классификация текста (3 группы: family / teen / adult).
Признаки: TF-IDF по описанию.
Модели: LogisticRegression, RandomForest, GradientBoosting.
        Лучшая выбирается по macro-F1 на 5-fold кросс-валидации.

Запуск:
    python train.py --data imdb_top_1000.csv

Результаты:
    model.joblib            — обученная модель (пайплайн TF-IDF + классификатор)
    metrics.txt / .json     — метрики (accuracy, macro-F1, ROC-AUC, отчёт по классам)
    confusion_matrix.png    — матрица ошибок
    roc_curve.png           — ROC-кривые (one-vs-rest по каждому классу)
    precision_recall.png    — Precision-Recall кривые
    feature_importance.png  — важность признаков лучшей модели
    risk_factors.png        — направление влияния слов на категорию 18+
"""

import argparse
import json
import re

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve, average_precision_score,
)

# --------------------------------------------------------------------------
# Нормализация сертификата -> 3 возрастные группы
# --------------------------------------------------------------------------
CERT_TO_BAND = {
    "U": "family", "G": "family", "PG": "family", "GP": "family",
    "TV-PG": "family", "TV-G": "family", "TV-Y": "family", "TV-Y7": "family",
    "Approved": "family", "Passed": "family",
    "UA": "teen", "U/A": "teen", "PG-13": "teen", "TV-14": "teen", "16": "teen",
    "A": "adult", "R": "adult", "NC-17": "adult", "TV-MA": "adult", "X": "adult",
}
BAND_LABEL = {
    "family": "0+ / Семейный (для всех)",
    "teen": "12+ / Подростковый",
    "adult": "18+ / Взрослый",
}
BANDS = ["family", "teen", "adult"]


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-zа-яё0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_column(df, candidates):
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    raise KeyError(f"Не нашёл колонок {candidates}. Есть: {list(df.columns)}")


def load_data(path, text_col, label_col):
    df = pd.read_csv(path)
    text_col = text_col or find_column(df, ["Overview", "Description", "Synopsis", "plot"])
    label_col = label_col or find_column(df, ["Certificate", "Rating", "Age_Rating", "rated"])
    print(f"Колонка с текстом : {text_col}")
    print(f"Колонка с меткой  : {label_col}")

    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "cert"]
    df["band"] = df["cert"].astype(str).str.strip().map(CERT_TO_BAND)
    dropped = df["band"].isna().sum()
    df = df.dropna(subset=["band"])
    print(f"Отброшено строк с неизвестным сертификатом: {dropped}")
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0]
    print("\nРаспределение классов:")
    print(df["band"].map(BAND_LABEL).value_counts())
    return df


def build_pipelines():
    """TF-IDF + три классификатора (у всех есть predict_proba для ROC-AUC)."""
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=8000, sublinear_tf=True,
        stop_words="english",   # убираем артикли, союзы, предлоги, местоимения,
                                # вспомогательные глаголы (and, the, in, to, is...)
    )
    return {
        "LogReg": Pipeline([
            ("tfidf", tfidf),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "RandomForest": Pipeline([
            ("tfidf", tfidf),
            ("clf", RandomForestClassifier(
                n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42)),
        ]),
        "GradientBoosting": Pipeline([
            ("tfidf", tfidf),
            ("clf", GradientBoostingClassifier(
                n_estimators=150, max_depth=3, random_state=42)),
        ]),
    }


# --------------------------------------------------------------------------
# Графики
# --------------------------------------------------------------------------
def plot_confusion(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred, labels=BANDS)
    disp = ConfusionMatrixDisplay(cm, display_labels=[BAND_LABEL[b] for b in BANDS])
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=20, colorbar=False)
    ax.set_title(f"Матрица ошибок — {model_name}")
    plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=130); plt.close()


def plot_roc(y_test_bin, y_score, classes):
    plt.figure(figsize=(7, 6))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        plt.plot(fpr, tpr, label=f"{BAND_LABEL[c]} (AUC={auc(fpr, tpr):.2f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC-кривые (one-vs-rest)"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig("roc_curve.png", dpi=130); plt.close()


def plot_pr(y_test_bin, y_score, classes):
    plt.figure(figsize=(7, 6))
    for i, c in enumerate(classes):
        prec, rec, _ = precision_recall_curve(y_test_bin[:, i], y_score[:, i])
        ap = average_precision_score(y_test_bin[:, i], y_score[:, i])
        plt.plot(rec, prec, label=f"{BAND_LABEL[c]} (AP={ap:.2f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall кривые"); plt.legend(loc="lower left")
    plt.tight_layout(); plt.savefig("precision_recall.png", dpi=130); plt.close()


def plot_feature_importance(best_pipe, model_name, top_n=20):
    vec = best_pipe.named_steps["tfidf"]
    clf = best_pipe.named_steps["clf"]
    names = vec.get_feature_names_out()
    if hasattr(clf, "feature_importances_"):       # деревья
        imp = clf.feature_importances_
    else:                                          # линейная модель
        imp = np.abs(clf.coef_).mean(axis=0)
    idx = np.argsort(imp)[-top_n:]
    plt.figure(figsize=(8, 7))
    plt.barh([names[j] for j in idx], imp[idx], color="#2563eb")
    plt.title(f"Важность признаков — {model_name}")
    plt.xlabel("важность")
    plt.tight_layout(); plt.savefig("feature_importance.png", dpi=130); plt.close()


def plot_risk_factors(logreg_pipe, top_n=12):
    """Направление влияния слов на категорию 18+ (знак коэффициента LogReg)."""
    vec = logreg_pipe.named_steps["tfidf"]
    clf = logreg_pipe.named_steps["clf"]
    names = vec.get_feature_names_out()
    adult_idx = list(clf.classes_).index("adult")
    coef = clf.coef_[adult_idx]
    top_pos = np.argsort(coef)[-top_n:]        # повышают вероятность 18+
    top_neg = np.argsort(coef)[:top_n]         # понижают
    sel = np.concatenate([top_neg, top_pos])
    vals = coef[sel]
    colors = ["#2563eb" if v < 0 else "#dc2626" for v in vals]
    plt.figure(figsize=(8, 9))
    plt.barh([names[j] for j in sel], vals, color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Факторы риска: влияние слов на категорию 18+\n"
              "красный — повышает, синий — понижает")
    plt.xlabel("коэффициент (направление влияния)")
    plt.tight_layout(); plt.savefig("risk_factors.png", dpi=130); plt.close()


def evaluate(pipe, X, y, classes):
    """Считает accuracy, macro-F1 и ROC-AUC (macro, one-vs-rest)."""
    y_pred = pipe.predict(X)
    y_score = pipe.predict_proba(X)
    acc = accuracy_score(y, y_pred)
    mf1 = f1_score(y, y_pred, average="macro")
    try:
        roc = roc_auc_score(y, y_score, multi_class="ovr", average="macro", labels=classes)
    except ValueError:
        roc = float("nan")
    return acc, mf1, roc, y_pred, y_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--out", default="model.joblib")
    args = ap.parse_args()

    df = load_data(args.data, args.text_col, args.label_col)
    X = df["text"].values
    y = df["band"].values

    # -------------------------------------------------------------
    # Трёхстороннее разбиение:
    #   1) отложим 10% "свежих" данных — модель их вообще не увидит;
    #   2) остальное делим train/test (test_size=0.25, random_state=42).
    # -------------------------------------------------------------
    X_rest, X_fresh, y_rest, y_fresh = train_test_split(
        X, y, test_size=0.10, random_state=42, stratify=y)
    X_train, X_test, y_train, y_test = train_test_split(
        X_rest, y_rest, test_size=0.25, random_state=42, stratify=y_rest)
    print(f"\nРазмеры выборок: train={len(X_train)}, test={len(X_test)}, "
          f"свежие(holdout)={len(X_fresh)}")

    # -------------------------------------------------------------
    # Выбор лучшей модели по macro-F1 (5-fold CV на train)
    # -------------------------------------------------------------
    pipelines = build_pipelines()
    best_name, best_pipe, best_f1 = None, None, -1.0
    comparison = {}
    print("\n=== Сравнение моделей (5-fold CV, macro-F1 на train) ===")
    for name, pipe in pipelines.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_macro")
        comparison[name] = float(scores.mean())
        print(f"{name:17s}: macro-F1 = {scores.mean():.3f} (+/- {scores.std():.3f})")
        if scores.mean() > best_f1:
            best_name, best_pipe, best_f1 = name, pipe, scores.mean()
    print(f"\nЛучшая модель: {best_name}")

    # Baseline
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    base_acc = accuracy_score(y_test, dummy.predict(X_test))

    # Обучаем лучшую модель и оцениваем на test
    best_pipe.fit(X_train, y_train)
    classes = list(best_pipe.classes_)
    acc, mf1, roc, y_pred, y_score = evaluate(best_pipe, X_test, y_test, classes)

    # Проверка на свежих (отложенных) данных
    f_acc, f_mf1, f_roc, _, _ = evaluate(best_pipe, X_fresh, y_fresh, classes)

    report = classification_report(
        y_test, y_pred, labels=BANDS,
        target_names=[BAND_LABEL[b] for b in BANDS], zero_division=0)

    # -------------------------------------------------------------
    # Отчёт
    # -------------------------------------------------------------
    L = []
    L.append("ОТЧЁТ ПО МЕТРИКАМ — прогнозирование возрастного ограничения\n")
    L.append(f"Лучшая модель: {best_name}\n")
    L.append("Сравнение моделей (CV macro-F1):")
    for n, f in comparison.items():
        L.append(f"  {n:17s}: {f:.3f}")
    L.append("")
    L.append(f"Baseline (most_frequent) accuracy: {base_acc:.3f}")
    L.append("")
    L.append("=== ТЕСТОВАЯ ВЫБОРКА ===")
    L.append(f"Accuracy   : {acc:.3f}")
    L.append(f"Macro F1   : {mf1:.3f}")
    L.append(f"ROC-AUC    : {roc:.3f}  (macro, one-vs-rest)")
    L.append("")
    L.append("=== СВЕЖИЕ (ОТЛОЖЕННЫЕ) ДАННЫЕ ===")
    L.append(f"Accuracy   : {f_acc:.3f}")
    L.append(f"Macro F1   : {f_mf1:.3f}")
    L.append(f"ROC-AUC    : {f_roc:.3f}")
    L.append("")
    L.append("Подробный отчёт по классам (тест):")
    L.append(report)
    report_text = "\n".join(L)
    print("\n" + report_text)

    with open("metrics.txt", "w", encoding="utf-8") as f:
        f.write(report_text)
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_model": best_name, "cv_macro_f1": comparison,
            "baseline_accuracy": base_acc,
            "test": {"accuracy": acc, "macro_f1": mf1, "roc_auc": roc},
            "fresh": {"accuracy": f_acc, "macro_f1": f_mf1, "roc_auc": f_roc},
        }, f, ensure_ascii=False, indent=2)

    # -------------------------------------------------------------
    # Графики
    # -------------------------------------------------------------
    y_test_bin = label_binarize(y_test, classes=classes)
    plot_confusion(y_test, y_pred, best_name)
    plot_roc(y_test_bin, y_score, classes)
    plot_pr(y_test_bin, y_score, classes)
    plot_feature_importance(best_pipe, best_name)

    # Для направления влияния нужен линейный классификатор — используем LogReg.
    logreg_pipe = pipelines["LogReg"]
    if best_name != "LogReg":
        logreg_pipe.fit(X_train, y_train)
    plot_risk_factors(logreg_pipe)

    print("\nГрафики сохранены: confusion_matrix.png, roc_curve.png, "
          "precision_recall.png, feature_importance.png, risk_factors.png")

    joblib.dump(
        {"pipeline": best_pipe, "bands": BANDS, "band_label": BAND_LABEL,
         "model_name": best_name},
        args.out)
    print(f"Модель сохранена -> {args.out}")


if __name__ == "__main__":
    main()
