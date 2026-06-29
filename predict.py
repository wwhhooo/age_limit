"""
predict.py — общий модуль предсказания. Используется и веб-интерфейсом,
и для быстрой проверки из консоли:

    python predict.py "A retired hitman seeks revenge after a brutal murder."
"""

import re
import sys
import joblib

MODEL_PATH = "model.joblib"
_cache = {}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-zа-яё0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_model(path: str = MODEL_PATH):
    if path not in _cache:
        _cache[path] = joblib.load(path)
    return _cache[path]


def predict(text: str, path: str = MODEL_PATH):
    """
    Возвращает словарь:
        label       — человекочитаемая возрастная категория
        band        — короткий код (family/teen/adult)
        proba       — {категория: вероятность} (если модель умеет proba)
    """
    bundle = load_model(path)
    pipe = bundle["pipeline"]
    bands = bundle["bands"]
    band_label = bundle["band_label"]

    cleaned = clean_text(text)
    pred_band = pipe.predict([cleaned])[0]

    proba = None
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba([cleaned])[0]
        classes = pipe.classes_
        proba = {band_label[c]: float(p) for c, p in zip(classes, probs)}
        proba = dict(sorted(proba.items(), key=lambda kv: kv[1], reverse=True))

    return {
        "label": band_label[pred_band],
        "band": pred_band,
        "proba": proba,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Использование: python predict.py "movie description in English"')
        sys.exit(1)
    result = predict(" ".join(sys.argv[1:]))
    print("Предсказание:", result["label"])
    if result["proba"]:
        print("Вероятности:")
        for k, v in result["proba"].items():
            print(f"  {k}: {v:.2%}")
