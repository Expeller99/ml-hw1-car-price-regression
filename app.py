"""Streamlit-приложение: оценка стоимости подержанного автомобиля.

Запуск:  streamlit run app.py

Три части, как требует задание:
  1. EDA — основные графики по обучающим данным;
  2. прогноз — по загруженному csv или по признакам, введённым вручную (модель из model.pickle);
  3. веса обученной модели.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from preprocessing import RAW_COLUMNS, prepare_features

BASE = Path(__file__).parent
CURRENCY = "₹"
PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2"]  # контрастные цвета для категорий

FEATURE_LABELS = {
    "year": "Год выпуска",
    "km_driven": "Пробег, км",
    "mileage": "Экономичность, км/л",
    "engine": "Объём двигателя, см³",
    "max_power": "Мощность, л.с.",
    "torque": "Крутящий момент, Н·м",
    "max_torque_rpm": "Обороты макс. момента, об/мин",
    "seats": "Число мест",
    "fuel": "Топливо",
    "seller_type": "Тип продавца",
    "transmission": "Коробка передач",
    "owner": "Владелец",
    "brand": "Марка",
    "model": "Модель",
    "variant": "Модификация",
    "selling_price": "Цена, ₹",
    "log_max_power": "ln(мощности)",
    "auto_x_power": "Автомат × ln(мощности)",
    "age_x_power": "Возраст × ln(мощности)",
}

GROUP_TITLES = {
    "num": "Числовые признаки",
    "fuel": "Топливо",
    "seller_type": "Тип продавца",
    "transmission": "Коробка передач",
    "owner": "Владелец",
    "seats": "Число мест",
    "brand": "Марка",
    "model": "Модель",
    "variant": "Модификация",
}

st.set_page_config(page_title="Оценка стоимости автомобиля", page_icon="🚗", layout="wide")


# --------------------------------------------------------------------------- загрузка
@st.cache_resource
def load_artifact():
    with open(BASE / "model.pickle", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train(medians, reference_year):
    """Обучающие данные в том же виде, в котором их видела модель (без дубликатов)."""
    raw = pd.read_csv(BASE / "data" / "cars_train.csv")
    feature_cols = [c for c in raw.columns if c != "selling_price"]
    raw = raw.drop_duplicates(subset=feature_cols, keep="first").reset_index(drop=True)
    df = prepare_features(raw, medians, reference_year)
    df["seats"] = df["seats"].astype(int)
    return df


@st.cache_data
def load_example_csv():
    return (BASE / "data" / "cars_test.csv").read_bytes()


def money(value):
    return f"{CURRENCY} {value:,.0f}".replace(",", " ")


def feature_group(feature, artifact):
    """К какой группе относится столбец матрицы признаков (для вкладки с весами)."""
    if feature in artifact["num_features"]:
        return "num"
    for prefix in artifact["cat_features"] + artifact["name_features"]:
        if feature.startswith(prefix + "_"):
            return prefix
    return "num"


def pretty_feature(feature, group):
    if group == "num":
        return FEATURE_LABELS.get(feature, feature)
    return feature[len(group) + 1:]


def clean_input(df):
    """Проверяет и приводит в порядок таблицу с сырыми признаками. Возвращает (таблица, сообщения)."""
    notes = []
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("В файле не хватает колонок: " + ", ".join(missing))

    for col in ["year", "km_driven"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad = df["year"].isna() | df["km_driven"].isna()
    if bad.any():
        notes.append(f"Пропущено строк без года выпуска или пробега: {int(bad.sum())}.")
        df = df[~bad]
    for col in ["name", "fuel", "seller_type", "transmission", "owner"]:
        df[col] = df[col].fillna("unknown").astype(str).str.strip()
    return df.reset_index(drop=True), notes


def predict(raw_df, artifact):
    features = prepare_features(raw_df, artifact["medians"], artifact["reference_year"])
    return artifact["model"].predict(features), features


def explain(features, artifact):
    """Вклад каждой группы признаков в ln(цены) для одного объекта."""
    pipe = artifact["model"].regressor_
    prep, ridge = pipe.named_steps["prep"], pipe.named_steps["ridge"]
    values = prep.transform(features)[0]
    names = prep.get_feature_names_out()
    contrib = pd.DataFrame({"feature": names, "contribution": values * ridge.coef_})
    contrib["group"] = [feature_group(f, artifact) for f in names]
    name_groups = set(artifact["name_features"])
    contrib["label"] = [
        "Название (марка, модель, модификация)" if g in name_groups
        else FEATURE_LABELS.get(f, f) if g == "num"
        else GROUP_TITLES[g]
        for f, g in zip(contrib["feature"], contrib["group"])
    ]
    out = contrib.groupby("label", as_index=False)["contribution"].sum()
    out["effect_pct"] = (np.exp(out["contribution"]) - 1) * 100
    return out[out["contribution"].abs() > 1e-9].sort_values("contribution"), float(ridge.intercept_)


# --------------------------------------------------------------------------- данные
try:
    art = load_artifact()
except FileNotFoundError:
    st.error("Не найден файл model.pickle. Сначала выполните ноутбук — он создаёт этот файл.")
    st.stop()

train = load_train(art["medians"], art["reference_year"])

st.title("🚗 Оценка стоимости подержанного автомобиля")
st.caption(
    "Линейная модель (Ridge) на данных о продажах автомобилей в Индии. "
    f"Качество на отложенной выборке: R² = {art['metrics']['R2 test']:.3f}; "
    f"в коридор ±10 % от реальной цены попадает {art['metrics']['business test']:.0%} прогнозов."
)

tab_eda, tab_predict, tab_weights, tab_about = st.tabs(
    ["📊 Данные (EDA)", "🔮 Прогноз цены", "⚖️ Веса модели", "ℹ️ О модели"]
)

# --------------------------------------------------------------------------- EDA
with tab_eda:
    st.subheader("Обучающая выборка")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Объявлений (без дубликатов)", f"{len(train):,}".replace(",", " "))
    c2.metric("Медианная цена", money(train["selling_price"].median()))
    c3.metric("Марок / моделей", f"{train['brand'].nunique()} / {train['model'].nunique()}")
    c4.metric("Годы выпуска", f"{train['year'].min()}–{train['year'].max()}")

    st.markdown("#### 1. Как распределена цена")
    log_price = st.toggle("Логарифмическая шкала цены", value=True, key="eda_log_price")
    left, right = st.columns(2)
    with left:
        x = np.log10(train["selling_price"]) if log_price else train["selling_price"]
        fig = px.histogram(x=x, nbins=60, labels={"x": "log10(цена)" if log_price else "Цена, ₹"})
        fig.update_layout(yaxis_title="Число объявлений", showlegend=False, height=380)
        st.plotly_chart(fig)
    with right:
        by_year = train.groupby("year")["selling_price"].agg(["median", "count"]).reset_index()
        by_year = by_year[by_year["count"] >= 5]
        fig = px.line(by_year, x="year", y="median", markers=True, log_y=log_price,
                      labels={"year": "Год выпуска", "median": "Медианная цена, ₹"})
        fig.update_layout(height=380)
        st.plotly_chart(fig)
    st.caption(
        "В обычной шкале цена сильно скошена вправо: немного очень дорогих машин. В логарифмической шкале "
        "распределение становится похожим на нормальное, а зависимость от года — на прямую. "
        "Поэтому модель предсказывает логарифм цены."
    )

    st.markdown("#### 2. Цена и числовые признаки")
    col_x, col_color, col_log = st.columns([2, 2, 1])
    numeric_options = ["max_power", "year", "km_driven", "engine", "torque", "mileage", "max_torque_rpm"]
    x_feature = col_x.selectbox("Признак по оси X", numeric_options, format_func=FEATURE_LABELS.get)
    color_feature = col_color.selectbox(
        "Цвет точек", ["transmission", "fuel", "seller_type", "owner"], format_func=FEATURE_LABELS.get
    )
    scatter_log = col_log.toggle("Лог-шкала цены", value=True, key="eda_log_scatter")
    scatter_data = train[train["km_driven"] <= train["km_driven"].quantile(0.995)]
    fig = px.scatter(
        scatter_data, x=x_feature, y="selling_price", color=color_feature, opacity=0.5, log_y=scatter_log,
        color_discrete_sequence=PALETTE,
        hover_data=["name", "year", "km_driven"],
        labels={**FEATURE_LABELS, "name": "Название"},
    )
    fig.update_traces(marker={"size": 5})
    fig.update_layout(height=480)
    st.plotly_chart(fig)
    st.caption(
        "Самая сильная связь с ценой — у мощности двигателя. Год выпуска и пробег действуют нелинейно. "
        "Автомат и дизель при прочих равных дороже. (0.5 % объявлений с аномальным пробегом скрыты.)"
    )

    st.markdown("#### 3. Цена по категориям")
    cat_feature = st.selectbox(
        "Категориальный признак", ["brand", "fuel", "seller_type", "transmission", "owner", "seats"],
        format_func=FEATURE_LABELS.get,
    )
    box_data = train.copy()
    box_data[cat_feature] = box_data[cat_feature].astype(str)
    counts = box_data[cat_feature].value_counts()
    keep = counts[counts >= 10].index
    box_data = box_data[box_data[cat_feature].isin(keep)]
    order = box_data.groupby(cat_feature)["selling_price"].median().sort_values().index.tolist()
    fig = px.box(box_data, x=cat_feature, y="selling_price", log_y=True, points=False,
                 category_orders={cat_feature: order}, labels=FEATURE_LABELS)
    fig.update_layout(height=450)
    st.plotly_chart(fig)
    st.caption("Категории отсортированы по медианной цене; показаны категории не менее чем с 10 объявлениями.")

    st.markdown("#### 4. Связи между числовыми признаками")
    method = st.radio("Коэффициент корреляции", ["pearson", "spearman"], horizontal=True,
                      format_func={"pearson": "Пирсон (линейная связь)", "spearman": "Спирмен (монотонная связь)"}.get)
    corr_cols = ["selling_price", "year", "km_driven", "mileage", "engine", "max_power", "torque",
                 "max_torque_rpm", "seats"]
    corr = train[corr_cols].corr(method=method).round(2)
    corr.index = [FEATURE_LABELS[c] for c in corr.index]
    corr.columns = corr.index
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=520)
    st.plotly_chart(fig)
    st.caption(
        "Объём, мощность и момент сильно связаны между собой (три описания одного двигателя). "
        "У года и пробега корреляция Спирмена с ценой заметно выше, чем Пирсона, — связь монотонная, но не линейная."
    )

    with st.expander("Показать данные"):
        st.dataframe(train[["name", "year", "selling_price", "km_driven", "fuel", "seller_type", "transmission",
                            "owner", "mileage", "engine", "max_power", "torque", "max_torque_rpm", "seats"]].head(200))

# --------------------------------------------------------------------------- прогноз
with tab_predict:
    mode = st.radio("Как задать автомобиль?", ["Ввести признаки вручную", "Загрузить CSV-файл"], horizontal=True)

    if mode == "Ввести признаки вручную":
        st.markdown(
            "Выберите автомобиль из списка — характеристики подставятся типичные для него, их можно изменить. "
            "Можно ввести и своё название: тогда оценка будет сделана по характеристикам и марке."
        )
        names = art["choices"]["name"]
        default_name = train["name"].mode().iloc[0]  # самый частый автомобиль в данных
        name = st.selectbox("Название автомобиля", names, index=names.index(default_name),
                            accept_new_options=True, help="Начните печатать, чтобы найти модель")
        name = str(name).strip() or default_name

        same = train[train["name"] == name]
        known = len(same) > 0
        ref = same if known else train

        def typical(col, lo, hi, as_int=False):
            value = float(np.clip(ref[col].median(), lo, hi))
            return int(round(value)) if as_int else round(value, 1)

        def typical_cat(col, options):
            value = ref[col].mode().iloc[0]
            return options.index(value) if value in options else 0

        ch = art["choices"]
        with st.form("manual"):
            a, b, c = st.columns(3)
            year = a.number_input("Год выпуска", 1983, art["reference_year"], typical("year", 1983, 2021, True), key=f"year_{name}")
            km_driven = b.number_input("Пробег, км", 0, 3_000_000, typical("km_driven", 0, 3_000_000, True), step=1000, key=f"km_{name}")
            owner = c.selectbox("Владелец", ch["owner"], index=typical_cat("owner", ch["owner"]), key=f"owner_{name}")

            a, b, c = st.columns(3)
            fuel = a.selectbox("Топливо", ch["fuel"], index=typical_cat("fuel", ch["fuel"]), key=f"fuel_{name}")
            transmission = b.selectbox("Коробка передач", ch["transmission"],
                                       index=typical_cat("transmission", ch["transmission"]), key=f"tr_{name}")
            seller_type = c.selectbox("Тип продавца", ch["seller_type"],
                                      index=typical_cat("seller_type", ch["seller_type"]), key=f"seller_{name}")

            a, b, c = st.columns(3)
            engine = a.number_input("Объём двигателя, см³", 600, 6500, typical("engine", 600, 6500, True), step=50, key=f"engine_{name}")
            max_power = b.number_input("Мощность, л.с. (bhp)", 30.0, 500.0, typical("max_power", 30, 500), step=1.0, key=f"power_{name}")
            mileage = c.number_input("Экономичность, км/л", 4.0, 45.0, typical("mileage", 4, 45), step=0.1, key=f"mileage_{name}")

            a, b, c = st.columns(3)
            torque = a.number_input("Крутящий момент, Н·м", 40.0, 800.0, typical("torque", 40, 800), step=1.0, key=f"torque_{name}")
            rpm = b.number_input("Обороты макс. момента, об/мин", 500, 8000, typical("max_torque_rpm", 500, 8000, True), step=100, key=f"rpm_{name}")
            seats_options = ch["seats"]
            seats_default = int(ref["seats"].mode().iloc[0])
            seats = c.selectbox("Число мест", seats_options,
                                index=seats_options.index(seats_default) if seats_default in seats_options else 0,
                                key=f"seats_{name}")
            submitted = st.form_submit_button("Оценить стоимость", type="primary")

        if not known:
            st.info("Такого названия нет в обучающих данных. Модель оценит машину по характеристикам "
                    "и по тем частям названия (марка, модель), которые ей знакомы.")

        if submitted:
            raw_row = pd.DataFrame([{
                "name": name, "year": year, "km_driven": km_driven, "fuel": fuel, "seller_type": seller_type,
                "transmission": transmission, "owner": owner, "mileage": mileage, "engine": engine,
                "max_power": max_power, "torque": f"{torque}Nm@ {rpm}rpm", "seats": seats,
            }])
            prediction, features = predict(raw_row, art)
            price = float(prediction[0])
            q_low, q_high = art["oof_log_residual_quantiles"]["q10"], art["oof_log_residual_quantiles"]["q90"]

            m1, m2, m3 = st.columns(3)
            m1.metric("Оценка стоимости", money(price))
            m2.metric("Вероятный диапазон (80 %)", f"{money(price * np.exp(q_low))} – {money(price * np.exp(q_high))}")
            if known:
                m3.metric(f"Медиана цены таких машин в данных ({len(same)} шт.)", money(same["selling_price"].median()))
            st.caption("Диапазон построен по ошибкам модели на кросс-валидации: в него попадало 80 % реальных цен.")

            with st.expander("Почему такая цена? Вклад признаков", expanded=True):
                contributions, intercept = explain(features, art)
                st.markdown(
                    f"Модель начинает с базовой цены **{money(np.exp(intercept))}** (машина со средними числовыми "
                    "характеристиками и базовыми категориями) и умножает её на поправки за каждый признак. "
                    "График показывает, на сколько процентов каждая поправка меняет цену."
                )
                contributions["direction"] = np.where(contributions["contribution"] >= 0, "повышает цену", "снижает цену")
                fig = px.bar(contributions, x="effect_pct", y="label", orientation="h", color="direction",
                             color_discrete_map={"повышает цену": "#2a9d8f", "снижает цену": "#e76f51"},
                             labels={"effect_pct": "Изменение цены, %", "label": "", "direction": ""})
                fig.update_layout(height=max(300, 32 * len(contributions) + 80))
                st.plotly_chart(fig)

    else:
        st.markdown(
            "Файл должен содержать колонки в том же виде, что и исходные данные: "
            f"`{', '.join(RAW_COLUMNS)}`. Единицы измерения в значениях допустимы (`23.4 kmpl`, `190Nm@ 2000rpm`). "
            "Если в файле есть колонка `selling_price`, приложение дополнительно посчитает качество прогноза."
        )
        st.download_button("Скачать пример файла (тестовая выборка)", load_example_csv(),
                           file_name="cars_example.csv", mime="text/csv")
        uploaded = st.file_uploader("CSV-файл с автомобилями", type="csv")

        if uploaded is not None:
            try:
                data, notes = clean_input(pd.read_csv(uploaded))
                if data.empty:
                    raise ValueError("В файле не осталось строк, пригодных для прогноза.")
                prediction, _ = predict(data, art)
            except Exception as error:  # показываем понятное сообщение вместо трассировки
                st.error(f"Не получилось обработать файл: {error}")
            else:
                for note in notes:
                    st.warning(note)
                result = data.copy()
                result.insert(0, "predicted_price", np.round(prediction, -2))
                st.success(f"Готово: оценено автомобилей — {len(result)}.")

                if "selling_price" in result.columns:
                    actual = pd.to_numeric(result["selling_price"], errors="coerce")
                    ok = actual.notna() & (actual > 0)
                    if ok.sum() >= 2:
                        y, p = actual[ok].to_numpy(), prediction[ok.to_numpy()]
                        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
                        within = np.mean(np.abs(p - y) / y <= 0.1)
                        m1, m2, m3 = st.columns(3)
                        m1.metric("R²", f"{r2:.3f}")
                        m2.metric("Прогнозов в пределах ±10 %", f"{within:.0%}")
                        m3.metric("Медианная ошибка", f"{np.median(np.abs(p - y) / y):.1%}")
                        fig = px.scatter(x=y, y=p, log_x=True, log_y=True, opacity=0.5,
                                         labels={"x": "Реальная цена, ₹", "y": "Прогноз, ₹"})
                        limits = [float(min(y.min(), p.min())), float(max(y.max(), p.max()))]
                        fig.add_shape(type="line", x0=limits[0], y0=limits[0], x1=limits[1], y1=limits[1],
                                      line={"dash": "dash", "color": "gray"})
                        fig.update_layout(height=450, title="Прогноз против реальной цены (точки на линии — точный прогноз)")
                        st.plotly_chart(fig)

                st.dataframe(result)
                st.download_button("Скачать результат (CSV)", result.to_csv(index=False).encode("utf-8"),
                                   file_name="cars_with_predictions.csv", mime="text/csv", type="primary")

# --------------------------------------------------------------------------- веса
with tab_weights:
    coefs = art["coefficients"].copy()
    coefs["group"] = [feature_group(f, art) for f in coefs["feature"]]
    coefs["label"] = [pretty_feature(f, g) for f, g in zip(coefs["feature"], coefs["group"])]
    coefs["effect_pct"] = (np.exp(coefs["coef"]) - 1) * 100
    coefs["abs"] = coefs["coef"].abs()

    st.subheader("Веса (коэффициенты) обученной модели")
    st.markdown(
        f"Модель: **Ridge-регрессия**, `alpha = {art['alpha']:g}`, {len(coefs)} весов. "
        "Она предсказывает **логарифм цены**, поэтому вес $\\beta$ читается как множитель: цена умножается на $e^{\\beta}$. "
        "На графиках вес пересчитан в проценты: $(e^{\\beta} - 1) \\cdot 100\\,\\%$.\n\n"
        "* Числовые признаки стандартизованы — вес показывает эффект роста признака на одно стандартное отклонение.\n"
        "* У категорий вес показывает отличие от базовой категории (для марки, модели и модификации — от «средней» машины)."
    )

    group = st.selectbox("Группа признаков", list(GROUP_TITLES), format_func=GROUP_TITLES.get)
    part = coefs[coefs["group"] == group].sort_values("abs", ascending=False)
    if len(part) > 15:
        top_n = st.slider("Сколько весов показать (самые большие по модулю)", 5, min(60, len(part)), 25)
        part = part.head(top_n)
    part = part.sort_values("coef")
    part["direction"] = np.where(part["coef"] >= 0, "повышает цену", "снижает цену")
    fig = px.bar(part, x="effect_pct", y="label", orientation="h", color="direction",
                 color_discrete_map={"повышает цену": "#2a9d8f", "снижает цену": "#e76f51"},
                 hover_data={"coef": ":.4f", "effect_pct": ":.1f", "direction": False},
                 labels={"effect_pct": "Изменение цены, %", "label": "", "coef": "вес β", "direction": ""})
    fig.update_layout(height=max(320, 24 * len(part) + 100), yaxis={"categoryorder": "array", "categoryarray": part["label"].tolist()})
    st.plotly_chart(fig)

    if group == "num":
        st.caption(
            "«Возраст × ln(мощности)» и «Автомат × ln(мощности)» — взаимодействия: они позволяют мощности "
            "цениться по-разному у старых и новых машин, у автомата и механики. Объём, мощность и момент сильно "
            "скоррелированы, поэтому их веса по отдельности нужно читать осторожно."
        )

    st.markdown("#### Суммарная важность групп")
    importance = coefs.groupby("group")["abs"].agg(["sum", "count", "max"]).reset_index()
    importance["Группа"] = importance["group"].map(GROUP_TITLES)
    fig = px.bar(importance.sort_values("max"), x="max", y="Группа", orientation="h",
                 hover_data={"count": True, "sum": ":.2f"},
                 labels={"max": "Наибольший по модулю вес в группе", "count": "весов в группе", "sum": "сумма |β|"})
    fig.update_layout(height=380)
    st.plotly_chart(fig)

    with st.expander("Все веса таблицей и параметры стандартизации"):
        table = coefs[["feature", "group", "coef", "effect_pct"]].rename(
            columns={"feature": "Признак", "group": "Группа", "coef": "Вес β", "effect_pct": "Изменение цены, %"})
        table["Группа"] = table["Группа"].map(GROUP_TITLES)
        st.dataframe(table.sort_values("Вес β", ascending=False), hide_index=True)
        st.markdown(f"Свободный член: `{art['intercept']:.4f}` → базовая цена {money(np.exp(art['intercept']))}.")
        scaling = pd.DataFrame({"Среднее": art["scaler_mean"], "Стандартное отклонение": art["scaler_scale"]})
        scaling.index = [FEATURE_LABELS.get(i, i) for i in scaling.index]
        st.dataframe(scaling)

# --------------------------------------------------------------------------- о модели
with tab_about:
    m = art["metrics"]
    st.subheader("О модели")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R² на тесте", f"{m['R2 test']:.3f}")
    c2.metric("R² на кросс-валидации", f"{m['R2 CV']:.3f}")
    c3.metric("RMSE на тесте", money(m["MSE test"] ** 0.5))
    c4.metric("Прогнозов в ±10 %", f"{m['business test']:.0%}")
    st.markdown(
        f"""
**Данные.** Объявления о продаже подержанных автомобилей (Индия), цены в рупиях. После удаления дубликатов —
{len(train):,} объявлений в обучающей выборке и 1 000 в тестовой.

**Модель.** `{art['model_name']}`: Ridge-регрессия на логарифме цены. Числовые признаки стандартизованы,
категориальные закодированы one-hot. Из названия извлечены марка, модель и модификация.

**Как получается прогноз.**
1. Из строк вида `23.4 kmpl` извлекаются числа, крутящий момент переводится в Н·м.
2. Пропуски заполняются медианами обучающей выборки.
3. Строятся дополнительные признаки, пайплайн из `model.pickle` считает ln(цены), результат потенцируется.

**Ограничения.**
* Модель знает только рынок и цены из обучающих данных (машины до 2020 года выпуска, цены в рупиях).
* Для редких и дорогих автомобилей ошибка больше: их мало в данных.
* Для названия, которого не было в обучении, прогноз опирается только на характеристики и марку.
* Версия scikit-learn при обучении: `{art['sklearn_version']}`.
"""
    )
