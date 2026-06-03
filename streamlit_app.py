from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

TASK_DIR = Path(__file__).resolve().parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from build_population_eda import (
    DEFAULT_ADMIN_GEOJSON,
    DEFAULT_EXCEL,
    add_indicators,
    build_metric_options,
    fit_zipf,
    gini,
    metric_label,
    neighbor_lookup,
    read_excel_source,
    read_optional_geojson,
    prepare_panel_from_excel,
    top_bottom_changes,
    zipf_by_year,
)


st.set_page_config(
    page_title="Изменение населения: карты и пространственная зависимость",
    layout="wide",
)


TARGET_OPTIONS = {
    "pop": "Население",
    "rost_pct": "Рост населения, %",
    "uskorenie_pct": "Ускорение, п.п.",
}


@st.cache_data(show_spinner="Читаю Excel и считаю показатели...")
def load_data(excel_path: str, geojson_path: str) -> dict[str, Any]:
    panel_raw, kmmatrix = read_excel_source(Path(excel_path))
    panel = add_indicators(prepare_panel_from_excel(panel_raw))
    admin_geojson = read_optional_geojson(Path(geojson_path))
    metrics = build_metric_options(panel)
    neighbors = neighbor_lookup(panel, kmmatrix)
    zipf = zipf_by_year(panel)
    top_bottom = top_bottom_changes(panel)
    return {
        "panel": panel,
        "kmmatrix": kmmatrix,
        "admin_geojson": admin_geojson,
        "metrics": metrics,
        "neighbors": neighbors,
        "zipf": zipf,
        "top_bottom": top_bottom,
    }


def fmt_ru(value: Any, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "н/д"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}".replace(",", " ")
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.{digits}f}".replace(",", " ").replace(".", ",")
    return str(value)


def mercator_point(lon: float, lat: float) -> tuple[float, float]:
    lat = max(-85.0, min(85.0, float(lat)))
    rad = math.pi / 180
    return float(lon) * rad, math.log(math.tan(math.pi / 4 + lat * rad / 2))


def iter_exterior_rings(geojson: dict[str, Any] | None) -> list[list[list[float]]]:
    if not geojson:
        return []
    rings: list[list[list[float]]] = []
    for feature in geojson.get("features", []):
        geometry = feature.get("geometry") or {}
        coords = geometry.get("coordinates") or []
        if geometry.get("type") == "Polygon":
            if coords:
                rings.append(coords[0])
        elif geometry.get("type") == "MultiPolygon":
            for polygon in coords:
                if polygon:
                    rings.append(polygon[0])
    return rings


def projected_bounds(panel: pd.DataFrame, geojson: dict[str, Any] | None) -> tuple[float, float, float, float]:
    points = [mercator_point(row["долгота"], row["широта"]) for _, row in panel.iterrows()]
    for ring in iter_exterior_rings(geojson):
        points.extend(mercator_point(point[0], point[1]) for point in ring)
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), max(xs), min(ys), max(ys)


def project_panel(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    xy = [mercator_point(lon, lat) for lon, lat in zip(out["долгота"], out["широта"])]
    out["map_x"] = [item[0] for item in xy]
    out["map_y"] = [item[1] for item in xy]
    return out


def add_boundary_traces(fig: go.Figure, geojson: dict[str, Any] | None) -> None:
    for ring in iter_exterior_rings(geojson):
        xy = [mercator_point(point[0], point[1]) for point in ring]
        fig.add_trace(
            go.Scatter(
                x=[item[0] for item in xy],
                y=[item[1] for item in xy],
                mode="lines",
                fill="toself",
                fillcolor="rgba(235, 239, 230, 0.85)",
                line=dict(color="#aeb8a2", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )


def figure_layout(fig: go.Figure, title: str, bounds: tuple[float, float, float, float]) -> go.Figure:
    min_x, max_x, min_y, max_y = bounds
    pad_x = (max_x - min_x) * 0.06
    pad_y = (max_y - min_y) * 0.06
    fig.update_layout(
        title=title,
        height=720,
        margin=dict(l=8, r=8, t=48, b=8),
        plot_bgcolor="#fbfbf8",
        paper_bgcolor="#ffffff",
        dragmode="pan",
        hovermode="closest",
    )
    fig.update_xaxes(
        visible=False,
        range=[min_x - pad_x, max_x + pad_x],
        scaleanchor="y",
        scaleratio=1,
        constrain="domain",
    )
    fig.update_yaxes(visible=False, range=[min_y - pad_y, max_y + pad_y], constrain="domain")
    return fig


def size_series(pop: pd.Series) -> pd.Series:
    values = pd.to_numeric(pop, errors="coerce").fillna(0).clip(lower=0)
    max_value = values.max()
    if max_value <= 0:
        return pd.Series(np.full(len(values), 10), index=pop.index)
    return 8 + np.sqrt(values / max_value) * 38


def map_figure(
    panel: pd.DataFrame,
    geojson: dict[str, Any] | None,
    year: int,
    metric: str,
    metric_name: str,
) -> go.Figure:
    data = project_panel(panel[panel["year"].eq(year)].copy())
    data = data.sort_values("pop", ascending=False)
    bounds = projected_bounds(panel, geojson)
    fig = go.Figure()
    add_boundary_traces(fig, geojson)
    fig.add_trace(
        go.Scatter(
            x=data["map_x"],
            y=data["map_y"],
            mode="markers",
            marker=dict(
                size=size_series(data["pop"]),
                color=pd.to_numeric(data[metric], errors="coerce"),
                colorscale="RdBu",
                reversescale=True,
                showscale=True,
                colorbar=dict(title=metric_name),
                line=dict(color="#30343b", width=0.8),
                opacity=0.78,
            ),
            customdata=np.stack(
                [
                    data["city_name_canonical"],
                    data["pop"],
                    pd.to_numeric(data[metric], errors="coerce"),
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                f"Год: {year}<br>"
                f"{metric_name}: " + "%{customdata[2]:,.3f}<br>"
                "Население: %{customdata[1]:,.0f}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    return figure_layout(fig, f"{metric_name}, {year}", bounds)


def simple_regression(points: pd.DataFrame, y_col: str, x_col: str) -> dict[str, float] | None:
    valid = pd.DataFrame(
        {
            "x": pd.to_numeric(points[x_col], errors="coerce"),
            "y": pd.to_numeric(points[y_col], errors="coerce"),
        }
    ).dropna()
    if len(valid) < 4:
        return None
    x = valid["x"].to_numpy(dtype=float)
    y = valid["y"].to_numpy(dtype=float)
    if np.isclose(np.var(x), 0) or np.isclose(np.var(y), 0):
        return None
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": float(len(valid)),
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(max(0, min(1, 1 - ss_res / ss_tot))),
    }


def local_r2_table(panel: pd.DataFrame, neighbors: dict[str, list[dict[str, Any]]], year: int, y_col: str, x_col: str, k: int) -> pd.DataFrame:
    data = panel[panel["year"].eq(year)].copy()
    by_city = {str(int(city_id)): idx for idx, city_id in data["city_id"].items()}
    rows = []
    for city_id, row_idx in by_city.items():
        row = data.loc[row_idx]
        neighbor_ids = [str(item["city_id"]) for item in neighbors.get(city_id, [])[:k]]
        selected_ids = [int(city_id)]
        selected_ids.extend(int(item) for item in neighbor_ids if item in by_city)
        local = data[data["city_id"].isin(selected_ids)]
        fit = simple_regression(local, y_col, x_col)
        rows.append(
            {
                "city_id": int(row["city_id"]),
                "city_name_canonical": row["city_name_canonical"],
                "year": int(year),
                "pop": float(row["pop"]),
                "широта": float(row["широта"]),
                "долгота": float(row["долгота"]),
                "local_r2": fit["r2"] if fit else np.nan,
                "local_slope": fit["slope"] if fit else np.nan,
                "local_n": int(fit["n"]) if fit else 0,
            }
        )
    return pd.DataFrame(rows)


def local_r2_figure(
    panel: pd.DataFrame,
    geojson: dict[str, Any] | None,
    local: pd.DataFrame,
    year: int,
    y_name: str,
    x_name: str,
) -> go.Figure:
    data = project_panel(local.copy()).sort_values("pop", ascending=False)
    bounds = projected_bounds(panel, geojson)
    fig = go.Figure()
    add_boundary_traces(fig, geojson)
    fig.add_trace(
        go.Scatter(
            x=data["map_x"],
            y=data["map_y"],
            mode="markers",
            marker=dict(
                size=size_series(data["pop"]),
                color=data["local_r2"],
                colorscale="YlGn",
                cmin=0,
                cmax=1,
                showscale=True,
                colorbar=dict(title="Локальный R²"),
                line=dict(color="#30343b", width=0.8),
                opacity=0.82,
            ),
            customdata=np.stack(
                [
                    data["city_name_canonical"],
                    data["local_r2"],
                    data["local_slope"],
                    data["local_n"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                f"Год: {year}<br>"
                "Локальный R²: %{customdata[1]:.3f}<br>"
                "Наклон: %{customdata[2]:.3f}<br>"
                "Наблюдений: %{customdata[3]}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    return figure_layout(fig, f"Локальный R²: {y_name} от {x_name}, {year}", bounds)


def histogram_figure(panel: pd.DataFrame, year: int, metric: str, metric_name: str) -> go.Figure:
    values = pd.to_numeric(panel.loc[panel["year"].eq(year), metric], errors="coerce").dropna()
    fig = go.Figure(go.Histogram(x=values, nbinsx=24, marker=dict(color="#557ebd")))
    fig.update_layout(
        title=f"Распределение: {metric_name}, {year}",
        height=430,
        margin=dict(l=12, r=12, t=48, b=36),
        xaxis_title=metric_name,
        yaxis_title="Число населенных пунктов",
    )
    return fig


def zipf_figure(panel: pd.DataFrame, year: int) -> go.Figure:
    data = panel[panel["year"].eq(year)].sort_values("pop", ascending=False).copy()
    data["rank"] = np.arange(1, len(data) + 1)
    data["log_rank"] = np.log(data["rank"])
    data["log_pop"] = np.log(data["pop"])
    fit = fit_zipf(data["pop"])
    x_line = np.linspace(data["log_rank"].min(), data["log_rank"].max(), 100)
    y_line = fit["intercept"] - fit["q"] * x_line
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["log_rank"],
            y=data["log_pop"],
            mode="markers",
            marker=dict(size=8, color="#2457a6"),
            text=data["city_name_canonical"],
            hovertemplate="<b>%{text}</b><br>log(ранг): %{x:.3f}<br>log(население): %{y:.3f}<extra></extra>",
            name="Населенные пункты",
        )
    )
    fig.add_trace(go.Scatter(x=x_line, y=y_line, mode="lines", line=dict(color="#b22", width=2), name="Аппроксимация"))
    fig.update_layout(
        title=f"Закон Ципфа / ранг-размер, {year}: q={fmt_ru(fit['q'])}, R²={fmt_ru(fit['r2'])}",
        height=480,
        margin=dict(l=12, r=12, t=56, b=40),
        xaxis_title="log(ранг)",
        yaxis_title="log(население)",
    )
    return fig


def main() -> None:
    st.title("Изменение населения, карты и пространственная зависимость")
    st.caption("Источник данных: Excel в этой же папке задания. Карты используют контур Нижегородской области из `admin_boundaries.geojson`.")

    data = load_data(str(DEFAULT_EXCEL), str(DEFAULT_ADMIN_GEOJSON))
    panel: pd.DataFrame = data["panel"]
    geojson = data["admin_geojson"]
    metrics = data["metrics"]
    metric_labels = {item["key"]: item["label"] for item in metrics}
    years = sorted(panel["year"].dropna().astype(int).unique().tolist())

    with st.sidebar:
        st.header("Управление")
        year = st.selectbox("Год", years, index=len(years) - 1)
        metric = st.selectbox(
            "Показатель для карты и распределения",
            [item["key"] for item in metrics],
            index=[item["key"] for item in metrics].index("pop_pct_change_pct"),
            format_func=lambda key: metric_labels.get(key, key),
        )
        st.divider()
        st.subheader("Локальный R²")
        local_year = st.selectbox("Год для локального R²", years, index=len(years) - 1)
        target = st.selectbox("Зависимая переменная Y", list(TARGET_OPTIONS), format_func=lambda key: TARGET_OPTIONS[key])
        factor = st.selectbox(
            "Показатель X",
            [item["key"] for item in metrics],
            index=[item["key"] for item in metrics].index("pop"),
            format_func=lambda key: metric_labels.get(key, key),
        )
        neighbor_count = st.slider("Число ближайших соседей", min_value=4, max_value=25, value=10)

    latest_zipf = data["zipf"].sort_values("year").iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Годы", f"{years[0]}-{years[-1]}")
    c2.metric("Населенных пунктов", fmt_ru(panel["city_id"].nunique(), 0))
    c3.metric(f"q Ципфа, {int(latest_zipf['year'])}", fmt_ru(latest_zipf["zipf_q_all"], 2))
    c4.metric("Административный фон", "загружен" if geojson else "нет")

    tab_map, tab_spatial, tab_dist, tab_zipf, tab_data = st.tabs(
        ["Карта", "Пространственная зависимость", "Распределения", "Ципф", "Данные"]
    )

    with tab_map:
        st.plotly_chart(
            map_figure(panel, geojson, year, metric, metric_labels.get(metric, metric)),
            width="stretch",
            config={"scrollZoom": True, "displaylogo": False},
        )

    with tab_spatial:
        local = local_r2_table(panel, data["neighbors"], local_year, target, factor, neighbor_count)
        global_fit = simple_regression(panel[panel["year"].eq(local_year)], target, factor)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Глобальный R²", fmt_ru(global_fit["r2"], 3) if global_fit else "н/д")
        m2.metric("Средний локальный R²", fmt_ru(local["local_r2"].mean(), 3))
        m3.metric("Максимальный локальный R²", fmt_ru(local["local_r2"].max(), 3))
        m4.metric("Расчитано точек", fmt_ru(local["local_r2"].notna().sum(), 0))
        st.plotly_chart(
            local_r2_figure(panel, geojson, local, local_year, TARGET_OPTIONS[target], metric_labels.get(factor, factor)),
            width="stretch",
            config={"scrollZoom": True, "displaylogo": False},
        )
        st.dataframe(
            local.sort_values("local_r2", ascending=False)[
                ["city_name_canonical", "local_r2", "local_slope", "local_n"]
            ].rename(
                columns={
                    "city_name_canonical": "Населенный пункт",
                    "local_r2": "Локальный R²",
                    "local_slope": "Наклон",
                    "local_n": "n",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with tab_dist:
        st.plotly_chart(
            histogram_figure(panel, year, metric, metric_labels.get(metric, metric)),
            width="stretch",
            config={"displaylogo": False},
        )
        values = pd.to_numeric(panel.loc[panel["year"].eq(year), metric], errors="coerce").dropna()
        stats = values.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).to_frame("Значение")
        st.dataframe(stats, width="stretch")

    with tab_zipf:
        st.plotly_chart(zipf_figure(panel, year), width="stretch", config={"displaylogo": False})
        zipf_table = data["zipf"].copy()
        zipf_table["Доля крупнейшего"] = zipf_table["top1_share"] * 100
        st.dataframe(
            zipf_table[
                ["year", "top1_city", "zipf_q_all", "zipf_r2_all", "Доля крупнейшего", "gini_pop", "zipf_like_all"]
            ].rename(
                columns={
                    "year": "Год",
                    "top1_city": "Крупнейший населенный пункт",
                    "zipf_q_all": "q",
                    "zipf_r2_all": "R²",
                    "gini_pop": "Индекс Джини",
                    "zipf_like_all": "Критерий Ципфа",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with tab_data:
        st.subheader("Исходные и расчетные данные")
        st.dataframe(panel, width="stretch", hide_index=True)
        st.subheader("Список доступных показателей")
        st.dataframe(pd.DataFrame(metrics), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
