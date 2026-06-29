"""
app.py — веб-интерфейс на Streamlit.

Запуск:
    streamlit run app.py

Откроется страница в браузере: вставляешь описание фильма (на английском,
т.к. датасет англоязычный) -> получаешь предсказанную возрастную категорию
и вероятности по классам.
"""

import streamlit as st
import pandas as pd

from predict import predict, load_model

st.set_page_config(page_title="Возрастной рейтинг фильма", page_icon="🎬")

st.title("🎬 Прогноз возрастного ограничения фильма")
st.caption("Модель определяет возрастную категорию по тексту описания (англ.).")

# Проверяем, что модель на месте
try:
    bundle = load_model()
    st.success(f"Модель загружена: {bundle['model_name']}")
except FileNotFoundError:
    st.error("Файл model.joblib не найден. Сначала запусти: python train.py --data imdb_top_1000.csv")
    st.stop()

examples = {
    "— выбрать пример —": "",
    "Семейный": "A young lion prince flees his kingdom after the death of his father, "
                "but learns the true meaning of responsibility and bravery with his friends.",
    "Подростковый": "A teenage superhero must balance high school life and saving the city "
                    "from a powerful villain in an epic final battle.",
    "Взрослый": "A ruthless criminal seeks bloody revenge after a brutal murder, "
                "leaving a trail of violence and death across the city.",
}

choice = st.selectbox("Готовые примеры:", list(examples.keys()))
default_text = examples[choice]

text = st.text_area(
    "Описание фильма (на английском):",
    value=default_text,
    height=160,
    placeholder="Paste the movie plot/overview here...",
)

if st.button("Определить возрастной рейтинг", type="primary"):
    if not text.strip():
        st.warning("Введите описание фильма.")
    else:
        result = predict(text)
        st.subheader(f"Результат: {result['label']}")

        if result["proba"]:
            proba_df = pd.DataFrame(
                {"Категория": list(result["proba"].keys()),
                 "Вероятность": list(result["proba"].values())}
            ).set_index("Категория")
            st.bar_chart(proba_df)
            st.dataframe(
                proba_df.style.format({"Вероятность": "{:.1%}"}),
                use_container_width=True,
            )
        else:
            st.info("Выбранная модель не выдаёт вероятности, показан только класс.")

st.divider()
st.caption("Проект по дисциплине «Интеллектуальные системы». "
           "Классификация текста: TF-IDF + линейный классификатор.")
