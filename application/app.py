from pathlib import Path

import streamlit as st

from search_artifacts import load_index, load_catalog
from search_engine import SearchEngine


st.set_page_config(
    page_title="Поиск товаров",
    page_icon="🔎",
    layout="wide",
)


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


@st.cache_resource(show_spinner="Загружаем поисковый индекс")
def cached_index():
    return load_index(ARTIFACTS)


@st.cache_data(show_spinner=False)
def cached_catalog():
    return load_catalog(ARTIFACTS)


st.title("🔎 Поиск по каталогу товаров")
st.caption("Учебный MVP поиска на основе TF-IDF")

try:
    vectorizer, matrix = cached_index()
    catalog = cached_catalog()
    if len(catalog) != matrix.shape[0]:
        raise ValueError("Число товаров не совпадает с размером индекса")
    engine = SearchEngine(catalog, vectorizer, matrix)
except (FileNotFoundError, ValueError):
    st.error("Поисковые артефакты отсутствуют или не согласованы")
    st.info("Подготовьте артефакты командой ниже и перезапустите приложение")
    st.code("python application/search_artifacts.py")
    st.stop()

with st.sidebar:
    st.header("Параметры")
    top_k = st.slider("Сколько товаров показать", 3, 20, 10)
    st.metric("Товаров в индексе", f"{len(engine.catalog):,}".replace(",", " "))
    st.caption("Модель учитывает название, категорию и описание")

query = st.text_input(
    "Поисковый запрос",
    placeholder="Например, белая блузка или джинсы на молнии",
)

if not query.strip():
    st.info("Введите запрос, чтобы увидеть результаты")
    st.stop()

results = engine.search(query, top_k)
if results.empty:
    st.warning("Ничего не найдено. Попробуйте другое название или категорию.")
    st.stop()
st.subheader(f"Найдено: {len(results)}")

for position, row in enumerate(results.itertuples(index=False), 1):
    title = row.imt_name or "Товар без названия"
    with st.container(border=True):
        left, right = st.columns([5, 1])
        with left:
            st.markdown(f"### {position}. {title.capitalize()}")
            details = " · ".join(
                value for value in [row.subj_name, row.subj_root_name, row.brand_name] if value
            )
            if details:
                st.caption(details)
            description = row.description or "Описание не указано"
            st.write(description[:500] + ("…" if len(description) > 500 else ""))
        with right:
            st.metric("Схожесть", f"{row.score:.3f}")
            st.caption(f"ID {row.imt_id}")
