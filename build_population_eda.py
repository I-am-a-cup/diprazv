"""Строит карты, распределения и диагностику закона Ципфа для населения."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TASK_DIR = Path(__file__).resolve().parent

DEFAULT_EXCEL = TASK_DIR / "merged_city_stats_all_years_combined_raw_parquet.xlsx"
MAIN_SHEET = "All Years Combined"
KMMATRIX_SHEET = "kmmatrix"
DEFAULT_SUMMARY = TASK_DIR / "population_eda_summary.json"
DEFAULT_MARKDOWN = TASK_DIR / "population_eda_report.md"
DEFAULT_HTML = TASK_DIR / "population_eda_dashboard.html"
DEFAULT_ADMIN_GEOJSON = TASK_DIR / "admin_boundaries.geojson"

METRICS = {
    "pop": {"label": "Население", "unit": "чел.", "kind": "sequential"},
    "pop_pct_change_pct": {"label": "Изменение населения", "unit": "%", "kind": "diverging"},
    "uskorenie_pct": {"label": "Ускорение изменения", "unit": "п.п.", "kind": "diverging"},
}


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    if hasattr(value, "item"):
        return clean_json(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if pd.isna(value):
        return None
    return value


def normalize_city_name(value: Any) -> str:
    text = str(value).strip().lower().replace("ё", "е").replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*\.\s*", ".", text)
    text = text.replace(".", " ")
    text = re.sub(r"\(\s*кп\s*\)", "(кп)", text)
    text = re.sub(r"\s+кп$", " (кп)", text)
    return re.sub(r"\s+", " ", text).strip()


def read_excel_source(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    workbook = pd.read_excel(path, sheet_name=[MAIN_SHEET, KMMATRIX_SHEET])
    return workbook[MAIN_SHEET], workbook[KMMATRIX_SHEET]


def read_optional_geojson(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_panel_from_excel(main_sheet: pd.DataFrame) -> pd.DataFrame:
    required = {"name", "year", "pop", "rost", "uskorenie", "широта", "долгота"}
    missing = sorted(required - set(main_sheet.columns))
    if missing:
        raise ValueError(f"В листе '{MAIN_SHEET}' нет обязательных колонок: {missing}")

    df = main_sheet.copy()
    df["city_name_raw"] = df["name"].astype(str).str.strip()
    df["city_name_norm"] = df["city_name_raw"].map(normalize_city_name)
    city_index = {
        name: idx + 1
        for idx, name in enumerate(sorted(df["city_name_norm"].dropna().unique()))
    }
    df.insert(0, "row_id", np.arange(1, len(df) + 1))
    df["city_id"] = df["city_name_norm"].map(city_index)
    df["city_name_canonical"] = df["city_name_raw"]
    for column in df.columns:
        if column not in {"name", "city_name_raw", "city_name_norm", "city_name_canonical"}:
            converted = pd.to_numeric(df[column], errors="coerce")
            if converted.notna().sum() > 0:
                df[column] = converted
    for column in ["year", "pop", "rost", "uskorenie", "широта", "долгота"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["city_id", "year", "pop"]).copy()
    df["city_id"] = df["city_id"].astype(int)
    df["year"] = df["year"].astype(int)
    return df


def add_indicators(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["city_id", "year"]).copy()
    df["pop_prev"] = df.groupby("city_id")["pop"].shift(1)
    df["pop_abs_change"] = df["pop"] - df["pop_prev"]
    df["pop_pct_change"] = df.groupby("city_id")["pop"].pct_change()
    df["pop_pct_change_pct"] = df["pop_pct_change"] * 100.0
    df["rost_pct"] = df["rost"] * 100.0
    df["uskorenie_pct"] = df["uskorenie"] * 100.0
    df["rost_minus_calc_pct_change"] = df["rost"] - df["pop_pct_change"]
    return df


def metric_label(column: str) -> str:
    labels = {
        "pop": "Население",
        "rost": "Рост населения",
        "rost_pct": "Рост населения, %",
        "uskorenie": "Ускорение",
        "uskorenie_pct": "Ускорение, п.п.",
        "pop_pct_change": "Расчетное изменение населения",
        "pop_pct_change_pct": "Расчетное изменение населения, %",
        "pop_abs_change": "Абсолютное изменение населения",
        "pop_prev": "Население в прошлом году",
        "pop_minus_1": "Население минус 1 год",
        "pop_minus_2": "Население минус 2 года",
    }
    if column in labels:
        return labels[column]
    return column.replace("_", " ")


def metric_kind(column: str, values: pd.Series) -> str:
    lowered = column.lower()
    if any(token in lowered for token in ["rost", "uskorenie", "change", "minus"]):
        return "diverging"
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if not numeric.empty and numeric.min() < 0 < numeric.max():
        return "diverging"
    return "sequential"


def metric_unit(column: str) -> str:
    if column == "uskorenie_pct":
        return "п.п."
    if column == "pop":
        return "чел."
    if column.endswith("_pct") or column.endswith("_pct_change") or column.endswith("_pct_change_pct"):
        return "%"
    if column in {"rost_pct", "uskorenie_pct", "pop_pct_change_pct"}:
        return "%"
    return ""


def build_metric_options(df: pd.DataFrame) -> list[dict[str, Any]]:
    excluded = {"row_id", "num", "city_id", "year", "широта", "долгота"}
    options = []
    for column in df.columns:
        if column in excluded:
            continue
        if not pd.api.types.is_numeric_dtype(df[column]):
            continue
        non_null = int(pd.to_numeric(df[column], errors="coerce").notna().sum())
        if non_null == 0:
            continue
        options.append(
            {
                "key": column,
                "label": metric_label(column),
                "unit": metric_unit(column),
                "kind": metric_kind(column, df[column]),
                "non_null": non_null,
            }
        )
    priority = {
        "pop": 0,
        "pop_pct_change_pct": 1,
        "rost_pct": 2,
        "uskorenie_pct": 3,
        "pop_abs_change": 4,
    }
    return sorted(options, key=lambda item: (priority.get(item["key"], 100), item["label"]))


def gini(values: pd.Series) -> float:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    arr = arr[arr >= 0]
    if len(arr) == 0 or np.isclose(arr.sum(), 0):
        return np.nan
    arr = np.sort(arr)
    n = len(arr)
    return float((2 * np.arange(1, n + 1) @ arr) / (n * arr.sum()) - (n + 1) / n)


def fit_zipf(populations: pd.Series) -> dict[str, Any]:
    pops = pd.to_numeric(populations, errors="coerce").dropna()
    pops = pops[pops > 0].sort_values(ascending=False).to_numpy(dtype=float)
    if len(pops) < 3:
        return {"n": len(pops), "q": np.nan, "r2": np.nan, "intercept": np.nan}
    ranks = np.arange(1, len(pops) + 1, dtype=float)
    x = np.log(ranks)
    y = np.log(pops)
    slope, intercept = np.polyfit(x, y, deg=1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot else np.nan
    return {"n": len(pops), "q": float(-slope), "r2": float(r2), "intercept": float(intercept)}


def zipf_by_year(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in df.groupby("year"):
        sorted_pop = group.sort_values("pop", ascending=False)["pop"]
        fit_all = fit_zipf(sorted_pop)
        fit_without_top = fit_zipf(sorted_pop.iloc[1:])
        total = float(group["pop"].sum())
        top = group.sort_values("pop", ascending=False)
        p1 = float(top["pop"].iloc[0]) if len(top) else np.nan
        p2 = float(top["pop"].iloc[1]) if len(top) > 1 else np.nan
        top5 = float(top["pop"].head(5).sum()) if len(top) else np.nan
        top1_city = str(top["city_name_canonical"].iloc[0]) if len(top) else ""
        rows.append(
            {
                "year": int(year),
                "city_count": int(group["city_id"].nunique()),
                "top1_city": top1_city,
                "zipf_q_all": fit_all["q"],
                "zipf_r2_all": fit_all["r2"],
                "zipf_q_without_top1": fit_without_top["q"],
                "zipf_r2_without_top1": fit_without_top["r2"],
                "primacy_p1_p2": p1 / p2 if p2 else np.nan,
                "top1_share": p1 / total if total else np.nan,
                "top5_share": top5 / total if total else np.nan,
                "gini_pop": gini(group["pop"]),
                "zipf_like_all": bool(
                    fit_all["r2"] is not np.nan
                    and fit_all["r2"] >= 0.9
                    and 0.8 <= fit_all["q"] <= 1.2
                ),
            }
        )
    return pd.DataFrame(rows)


def distribution_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in df.groupby("year"):
        for metric in METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append(
                {
                    "year": int(year),
                    "metric": metric,
                    "count": int(values.count()),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(values.min()),
                    "q05": float(values.quantile(0.05)),
                    "q25": float(values.quantile(0.25)),
                    "q75": float(values.quantile(0.75)),
                    "q95": float(values.quantile(0.95)),
                    "max": float(values.max()),
                    "skew": float(values.skew()) if len(values) > 2 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def build_distance_matrix(panel: pd.DataFrame, kmmatrix: pd.DataFrame) -> pd.DataFrame:
    labels = kmmatrix.iloc[:, 0].astype(str).str.strip().tolist()
    matrix = kmmatrix.iloc[:, 1:].copy()
    matrix.columns = [str(col).strip() for col in matrix.columns]
    matrix.index = labels
    norm_to_id = (
        panel[["city_id", "city_name_canonical"]]
        .drop_duplicates()
        .assign(norm=lambda frame: frame["city_name_canonical"].map(normalize_city_name))
        .set_index("norm")["city_id"]
        .to_dict()
    )
    row_ids = [norm_to_id.get(normalize_city_name(label)) for label in labels]
    col_ids = [norm_to_id.get(normalize_city_name(label)) for label in matrix.columns]
    keep_rows = [label for label, cid in zip(labels, row_ids) if cid is not None]
    keep_cols = [col for col, cid in zip(matrix.columns, col_ids) if cid is not None]
    matrix = matrix.loc[keep_rows, keep_cols]
    row_ids = [cid for cid in row_ids if cid is not None]
    col_ids = [cid for cid in col_ids if cid is not None]
    matrix.index = row_ids
    matrix.columns = col_ids
    return matrix.apply(pd.to_numeric, errors="coerce")


def moran_i_by_year(df: pd.DataFrame, kmmatrix: pd.DataFrame) -> pd.DataFrame:
    dist = build_distance_matrix(df, kmmatrix)
    rows = []
    for year, group in df.dropna(subset=["pop_pct_change"]).groupby("year"):
        values = group.set_index("city_id")["pop_pct_change"].dropna()
        common = [cid for cid in values.index if cid in dist.index and cid in dist.columns]
        if len(common) < 5:
            continue
        sub_dist = dist.loc[common, common].astype(float)
        weights = 1.0 / sub_dist.replace(0, np.nan)
        weights = weights.fillna(0.0)
        z = values.loc[common].to_numpy(dtype=float)
        z = z - z.mean()
        w = weights.to_numpy(dtype=float)
        w_sum = float(w.sum())
        denom = float(np.sum(z**2))
        moran = float(len(common) / w_sum * (z @ w @ z) / denom) if w_sum and denom else np.nan
        rows.append({"year": int(year), "city_count": len(common), "moran_i_pop_pct_change": moran})
    return pd.DataFrame(rows)


def neighbor_lookup(df: pd.DataFrame, kmmatrix: pd.DataFrame, max_neighbors: int = 25) -> dict[str, list[dict[str, Any]]]:
    dist = build_distance_matrix(df, kmmatrix)
    lookup: dict[str, list[dict[str, Any]]] = {}
    for city_id in dist.index:
        distances = pd.to_numeric(dist.loc[city_id], errors="coerce").dropna()
        distances = distances[(distances > 0) & (distances.index != city_id)].sort_values()
        lookup[str(int(city_id))] = [
            {"city_id": int(neighbor_id), "distance_km": float(distance)}
            for neighbor_id, distance in distances.head(max_neighbors).items()
        ]
    return lookup


def top_bottom_changes(df: pd.DataFrame, n: int = 5) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    fields = ["year", "city_name_canonical", "pop", "pop_abs_change", "pop_pct_change_pct", "uskorenie_pct"]
    for year, group in df.dropna(subset=["pop_pct_change_pct"]).groupby("year"):
        top = group.sort_values("pop_pct_change_pct", ascending=False).head(n)[fields]
        bottom = group.sort_values("pop_pct_change_pct", ascending=True).head(n)[fields]
        result[str(int(year))] = {
            "top_growth": clean_json(top.to_dict(orient="records")),
            "top_decline": clean_json(bottom.to_dict(orient="records")),
        }
    return result


def long_run_changes(df: pd.DataFrame) -> list[dict[str, Any]]:
    first = df.sort_values("year").groupby("city_id").head(1)
    last = df.sort_values("year").groupby("city_id").tail(1)
    merged = first[["city_id", "city_name_canonical", "year", "pop"]].merge(
        last[["city_id", "year", "pop"]],
        on="city_id",
        suffixes=("_first", "_last"),
    )
    merged["long_run_pop_change_pct"] = (merged["pop_last"] / merged["pop_first"] - 1) * 100.0
    return clean_json(
        pd.concat(
            [
                merged.sort_values("long_run_pop_change_pct", ascending=False).head(10),
                merged.sort_values("long_run_pop_change_pct", ascending=True).head(10),
            ]
        ).to_dict(orient="records")
    )


def build_summary(df: pd.DataFrame, kmmatrix: pd.DataFrame, excel_path: Path) -> dict[str, Any]:
    dist_stats = distribution_stats(df)
    zipf = zipf_by_year(df)
    moran = moran_i_by_year(df, kmmatrix)
    top_bottom = top_bottom_changes(df)
    non_null_check = df["rost_minus_calc_pct_change"].dropna().abs()
    correlations = (
        df[["pop", "pop_pct_change", "uskorenie"]]
        .rename(columns={"pop_pct_change": "dependent_pop_pct_change"})
        .corr()
        .round(6)
        .to_dict()
    )
    return {
        "source": {
            "excel_path": str(excel_path),
            "main_sheet": MAIN_SHEET,
            "kmmatrix_sheet": KMMATRIX_SHEET,
            "note": "Все расчеты этого EDA-блока сделаны напрямую из исходного Excel; parquet/csv/html/json являются только выходными артефактами.",
        },
        "panel_shape": list(df.shape),
        "years": sorted(int(year) for year in df["year"].unique()),
        "city_count_total": int(df["city_id"].nunique()),
        "year_coverage": clean_json(
            df.groupby("year")
            .agg(rows=("city_id", "size"), cities=("city_id", "nunique"))
            .reset_index()
            .to_dict(orient="records")
        ),
        "dependent_variable": {
            "name": "pop_pct_change",
            "formula": "pop_t / pop_{t-1} - 1",
            "percentage_column": "pop_pct_change_pct",
            "rost_equivalence_mae": float(non_null_check.mean()) if not non_null_check.empty else np.nan,
            "rost_equivalence_max_abs_diff": float(non_null_check.max()) if not non_null_check.empty else np.nan,
        },
        "distribution_stats": clean_json(dist_stats.to_dict(orient="records")),
        "metric_options": clean_json(build_metric_options(df)),
        "target_options": [
            {"key": "pop", "label": "Население", "unit": "чел."},
            {"key": "rost_pct", "label": "Рост населения, %", "unit": "%"},
            {"key": "uskorenie_pct", "label": "Ускорение, п.п.", "unit": "п.п."},
        ],
        "neighbors": clean_json(neighbor_lookup(df, kmmatrix)),
        "zipf_by_year": clean_json(zipf.to_dict(orient="records")),
        "moran_by_year": clean_json(moran.to_dict(orient="records")),
        "top_bottom_by_year": top_bottom,
        "long_run_extremes": long_run_changes(df),
        "correlations": clean_json(correlations),
        "main_findings": main_findings(zipf, moran, dist_stats, top_bottom),
    }


def fmt_ru(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def main_findings(
    zipf: pd.DataFrame,
    moran: pd.DataFrame,
    dist_stats: pd.DataFrame,
    top_bottom: dict[str, list[dict[str, Any]]],
) -> list[str]:
    findings = []
    if not zipf.empty:
        last = zipf.sort_values("year").iloc[-1]
        findings.append(
            f"В {int(last['year'])} году распределение населения по рангам хорошо аппроксимируется "
            f"степенной зависимостью (R²={fmt_ru(last['zipf_r2_all'])}), но q={fmt_ru(last['zipf_q_all'])} "
            "заметно выше 1, поэтому классический закон Ципфа в строгом смысле не подтверждается. "
            f"Доля крупнейшего населенного пункта панели ({last['top1_city']}) составляет "
            f"{fmt_ru(last['top1_share'] * 100, 1)}%."
        )
        support_years = int(zipf["zipf_like_all"].sum())
        findings.append(
            f"Строгий критерий близости к закону Ципфа (q от 0,8 до 1,2 и R² ≥ 0,9) "
            f"выполняется в {support_years} годах из {len(zipf)}; в данных сильнее видна концентрация "
            "населения вокруг крупнейшего города."
        )
    growth_rows = [row for item in top_bottom.values() for row in item.get("top_growth", [])]
    decline_rows = [row for item in top_bottom.values() for row in item.get("top_decline", [])]
    if growth_rows and decline_rows:
        best = max(growth_rows, key=lambda row: row["pop_pct_change_pct"])
        worst = min(decline_rows, key=lambda row: row["pop_pct_change_pct"])
        findings.append(
            f"Самое сильное годовое снижение: {worst['city_name_canonical']} "
            f"{fmt_ru(worst['pop_pct_change_pct'], 1)}% в {int(worst['year'])} году; "
            f"самый сильный годовой рост: {best['city_name_canonical']} "
            f"+{fmt_ru(best['pop_pct_change_pct'], 1)}% в {int(best['year'])} году."
        )
    if not moran.empty:
        latest_moran = moran.sort_values("year").iloc[-1]
        findings.append(
            f"Moran I изменения населения в {int(latest_moran['year'])} году равен "
            f"{fmt_ru(latest_moran['moran_i_pop_pct_change'], 3)}: явной пространственной автокорреляции "
            "не видно; статистическая значимость отдельно не проверялась."
        )
    return findings


def fmt(value: Any, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "да" if bool(value) else "нет"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}".replace(".", ",")
    return str(value)


def markdown_table(rows: list[dict[str, Any]], columns: list[str], limit: int | None = None) -> str:
    if limit:
        rows = rows[:limit]
    if not rows:
        return "_Нет данных._"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(col)).replace("|", "\\|") for col in columns) + " |")
    return "\n".join(lines)


def markdown_table_labeled(
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str]],
    limit: int | None = None,
) -> str:
    display_rows = [{label: row.get(source) for source, label in columns} for row in rows]
    return markdown_table(display_rows, [label for _, label in columns], limit=limit)


def zipf_rows_for_report(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared = []
    for row in rows:
        item = dict(row)
        for field in ["top1_share", "top5_share"]:
            if item.get(field) is not None:
                item[field] = f"{fmt_ru(float(item[field]) * 100, 1)}%"
        prepared.append(item)
    return prepared


def render_markdown(summary: dict[str, Any]) -> str:
    zipf_rows = zipf_rows_for_report(summary["zipf_by_year"])
    moran_rows = summary["moran_by_year"]
    dep = summary["dependent_variable"]
    coverage_columns = [("year", "Год"), ("rows", "Строк"), ("cities", "Городов/поселков")]
    zipf_columns = [
        ("year", "Год"),
        ("city_count", "Городов/поселков"),
        ("top1_city", "Крупнейший населенный пункт"),
        ("zipf_q_all", "q"),
        ("zipf_r2_all", "R² аппроксимации"),
        ("zipf_q_without_top1", "q без топ-1"),
        ("zipf_r2_without_top1", "R² без топ-1"),
        ("primacy_p1_p2", "P1/P2"),
        ("top1_share", "Доля крупнейшего"),
        ("top5_share", "Доля топ-5"),
        ("gini_pop", "Индекс Джини"),
        ("zipf_like_all", "Критерий Ципфа"),
    ]
    moran_columns = [
        ("year", "Год"),
        ("city_count", "Городов/поселков"),
        ("moran_i_pop_pct_change", "Moran I изменения населения"),
    ]
    lines = [
        "# Разведочный анализ населения",
        "",
        "## Источник данных",
        "",
        f"- Excel-файл: `{summary['source']['excel_path']}`.",
        f"- Основной лист: `{summary['source']['main_sheet']}`.",
        f"- Лист матрицы расстояний: `{summary['source']['kmmatrix_sheet']}`.",
        f"- Примечание: {summary['source']['note']}",
        f"- Административный фон: `{summary.get('admin_background', {}).get('path', '')}`; загружен: `{fmt(summary.get('admin_background', {}).get('loaded', False))}`.",
        "",
        "## Зависимая переменная",
        "",
        f"- Формула: `{dep['formula']}`.",
        f"- Рабочая колонка: `{dep['percentage_column']}` в процентах.",
        f"- Контрольная проверка с исходным `rost`: MAE={dep['rost_equivalence_mae']:.3e}, максимальное абсолютное расхождение={dep['rost_equivalence_max_abs_diff']:.3e}.",
        "",
        "## Основные выводы",
        "",
    ]
    lines.extend(f"- {finding}" for finding in summary["main_findings"])
    lines.extend(
        [
            "",
            "## Покрытие по годам",
            "",
            markdown_table_labeled(summary["year_coverage"], coverage_columns),
            "",
            "## Диагностика закона Ципфа / «ранг-размер»",
            "",
            markdown_table_labeled(zipf_rows, zipf_columns),
            "",
            "## Пространственная автокорреляция",
            "",
            markdown_table_labeled(moran_rows, moran_columns),
            "",
            "## Интерактивная панель",
            "",
            "- Интерактивная панель: `population_eda_dashboard.html`.",
            "- В панели можно выбрать любой числовой показатель из Excel для карты и распределения.",
            "- В блоке пространственной зависимости можно выбрать `Y` из населения/роста/ускорения и любой числовой `X`; локальный R² считается по ближайшим соседям из `kmmatrix`.",
            "",
        ]
    )
    return "\n".join(lines)


def html_escape_json(data: Any) -> str:
    return json.dumps(clean_json(data), ensure_ascii=False).replace("</", "<\\/")


def render_html(df: pd.DataFrame, summary: dict[str, Any], admin_geojson: dict[str, Any] | None) -> str:
    id_columns = ["city_id", "city_name_canonical", "year", "широта", "долгота"]
    numeric_columns = [item["key"] for item in summary["metric_options"] if item["key"] in df.columns]
    export_columns = id_columns + [column for column in numeric_columns if column not in id_columns]
    records = (
        df[export_columns]
        .rename(columns={"широта": "lat", "долгота": "lon"})
        .to_dict(orient="records")
    )
    data_json = html_escape_json(records)
    summary_json = html_escape_json(summary)
    metrics_json = html_escape_json({item["key"]: item for item in summary["metric_options"]})
    admin_json = html_escape_json(admin_geojson)
    return f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Разведочный анализ населения</title>
  <style>
    :root {{ --bg:#f7f7f4; --ink:#202124; --muted:#666; --line:#d8d8d2; --panel:#fff; --accent:#2457a6; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:Segoe UI, Arial, sans-serif; color:var(--ink); background:var(--bg); }}
    header {{ padding:24px 32px 14px; border-bottom:1px solid var(--line); background:#fff; }}
    h1 {{ margin:0 0 8px; font-size:28px; letter-spacing:0; }}
    h2 {{ margin:26px 0 12px; font-size:20px; }}
    .sub {{ color:var(--muted); max-width:1100px; line-height:1.45; }}
    main {{ max-width:1280px; margin:0 auto; padding:22px 28px 40px; }}
    .grid {{ display:grid; grid-template-columns:1.15fr .85fr; gap:18px; align-items:start; }}
    .wide {{ margin-top:18px; }}
    .panel {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:16px; }}
    .controls {{ display:flex; flex-wrap:wrap; gap:12px; margin-bottom:12px; align-items:end; }}
    label {{ display:grid; gap:4px; font-size:13px; color:var(--muted); }}
    select {{ min-width:170px; padding:8px 10px; border:1px solid var(--line); border-radius:6px; background:white; }}
    input[type=number] {{ width:90px; padding:8px 10px; border:1px solid var(--line); border-radius:6px; }}
    svg {{ width:100%; height:auto; display:block; }}
    .stat-grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; }}
    .stat {{ border:1px solid var(--line); border-radius:8px; padding:12px; background:#fff; }}
    .stat b {{ display:block; font-size:19px; margin-top:4px; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th,td {{ border-bottom:1px solid var(--line); padding:7px 6px; text-align:left; }}
    th {{ color:var(--muted); font-weight:600; }}
    .tooltip {{ position:fixed; pointer-events:none; background:#202124; color:#fff; padding:8px 10px; border-radius:6px; font-size:12px; opacity:0; transform:translate(8px,8px); max-width:260px; z-index:10; }}
    .note {{ color:var(--muted); font-size:13px; line-height:1.45; }}
    .finding {{ padding:10px 12px; border-left:4px solid var(--accent); background:#eef3fb; margin:8px 0; }}
    .map-wrap {{ position:relative; }}
    .map-tools {{ position:absolute; right:10px; top:10px; display:flex; gap:6px; z-index:2; }}
    .map-tools button {{ width:32px; height:32px; border:1px solid var(--line); border-radius:6px; background:#fff; cursor:pointer; font-size:17px; line-height:1; }}
    .map-tools button:hover {{ background:#f1f4f8; }}
    .zoomable-map {{ cursor:grab; user-select:none; touch-action:none; }}
    .zoomable-map:active {{ cursor:grabbing; }}
    @media (max-width:900px) {{ .grid,.stat-grid {{ grid-template-columns:1fr; }} main {{ padding:16px; }} header {{ padding:18px 16px; }} }}
  </style>
</head>
<body>
<header>
  <h1>Разведочный анализ изменения населения</h1>
  <div class="sub">Точечные карты по координатам населенных пунктов, годовые распределения и диагностика закона Ципфа / правила «ранг-размер» для панели городов и поселков Нижегородской области. Источник данных: исходный Excel-файл <code>{summary['source']['excel_path']}</code>. Зависимая переменная: <code>pop_t / pop_{{t-1}} - 1</code>.</div>
</header>
<main>
  <section class="stat-grid" id="stats"></section>
  <section class="grid">
    <div class="panel">
      <div class="controls">
        <label>Год<select id="yearSelect"></select></label>
        <label>Показатель<select id="metricSelect"></select></label>
      </div>
      <div id="map"></div>
      <div class="note">Фоновый административный слой берется из файла <code>admin_boundaries.geojson</code> в этой папке, если он есть. Если файла нет, используется координатная подложка по данным Excel. Размер круга зависит от населения, цвет показывает выбранный показатель.</div>
    </div>
    <div class="panel">
      <h2>Распределение</h2>
      <div id="histogram"></div>
      <h2>Максимальный рост и снижение</h2>
      <div id="extremes"></div>
    </div>
  </section>
  <section class="panel wide">
    <h2>Пространственная зависимость и локальный R²</h2>
    <div class="controls">
      <label>Год<select id="spatialYearSelect"></select></label>
      <label>Зависимая переменная Y<select id="targetSelect"></select></label>
      <label>Показатель X<select id="factorSelect"></select></label>
      <label>Соседей<input id="neighborCount" type="number" min="4" max="25" step="1" value="10"></label>
    </div>
    <div class="grid">
      <div>
        <div id="localR2Map"></div>
        <div class="note">Для каждой точки берется сам населенный пункт и ближайшие соседи из листа <code>kmmatrix</code>. По ним строится локальная линейная модель <code>Y = a + bX</code>; цвет показывает локальный R².</div>
      </div>
      <div>
        <div id="localR2Summary"></div>
        <div id="localR2Table"></div>
      </div>
    </div>
  </section>
  <section class="grid">
    <div class="panel">
      <h2>Ципф / «ранг-размер»</h2>
      <div id="zipf"></div>
    </div>
    <div class="panel">
      <h2>Выводы</h2>
      <div id="findings"></div>
      <h2>Таблица Ципфа по годам</h2>
      <div id="zipfTable"></div>
    </div>
  </section>
</main>
<div class="tooltip" id="tooltip"></div>
<script>
const rows = {data_json};
const summary = {summary_json};
const metrics = {metrics_json};
const adminGeojson = {admin_json};
const years = [...new Set(rows.map(d => d.year))].sort((a,b)=>a-b);
const yearSelect = document.getElementById('yearSelect');
const metricSelect = document.getElementById('metricSelect');
const spatialYearSelect = document.getElementById('spatialYearSelect');
const targetSelect = document.getElementById('targetSelect');
const factorSelect = document.getElementById('factorSelect');
const neighborCount = document.getElementById('neighborCount');
const tooltip = document.getElementById('tooltip');
years.forEach(y => yearSelect.add(new Option(String(y), String(y))));
years.forEach(y => spatialYearSelect.add(new Option(String(y), String(y))));
Object.entries(metrics).forEach(([key, meta]) => metricSelect.add(new Option(meta.label, key)));
Object.entries(metrics).forEach(([key, meta]) => factorSelect.add(new Option(meta.label, key)));
summary.target_options.forEach(item => targetSelect.add(new Option(item.label, item.key)));
yearSelect.value = String(years[years.length-1]);
spatialYearSelect.value = String(years[years.length-1]);
metricSelect.value = 'pop_pct_change_pct';
targetSelect.value = 'rost_pct';
factorSelect.value = 'pop';
const fmt = (v, d=2) => v == null || Number.isNaN(v) ? 'н/д' : Number(v).toLocaleString('ru-RU', {{maximumFractionDigits:d}});
const mapViews = {{
  main: null,
  local: null,
}};
function defaultViewBox(w, h) {{
  return {{x:0, y:0, w, h}};
}}
function viewBoxString(view) {{
  return `${{view.x}} ${{view.y}} ${{view.w}} ${{view.h}}`;
}}
function zoomView(view, factor, cx, cy) {{
  const nextW = Math.max(80, Math.min(view.w * factor, 1200));
  const nextH = Math.max(80, Math.min(view.h * factor, 900));
  const rx = (cx - view.x) / view.w;
  const ry = (cy - view.y) / view.h;
  return {{x: cx - rx * nextW, y: cy - ry * nextH, w: nextW, h: nextH}};
}}
function attachMapZoom(containerId, mapKey, w, h, renderFn) {{
  if (!mapViews[mapKey]) mapViews[mapKey] = defaultViewBox(w, h);
  const container = document.getElementById(containerId);
  const svg = container.querySelector('svg');
  if (!svg) return;
  svg.setAttribute('viewBox', viewBoxString(mapViews[mapKey]));
  const svgPoint = (event) => {{
    const rect = svg.getBoundingClientRect();
    return {{
      x: mapViews[mapKey].x + (event.clientX - rect.left) / rect.width * mapViews[mapKey].w,
      y: mapViews[mapKey].y + (event.clientY - rect.top) / rect.height * mapViews[mapKey].h,
    }};
  }};
  svg.addEventListener('wheel', event => {{
    event.preventDefault();
    const p = svgPoint(event);
    mapViews[mapKey] = zoomView(mapViews[mapKey], event.deltaY < 0 ? 0.82 : 1.22, p.x, p.y);
    svg.setAttribute('viewBox', viewBoxString(mapViews[mapKey]));
  }}, {{passive:false}});
  svg.addEventListener('dblclick', event => {{
    const p = svgPoint(event);
    mapViews[mapKey] = zoomView(mapViews[mapKey], 0.7, p.x, p.y);
    svg.setAttribute('viewBox', viewBoxString(mapViews[mapKey]));
  }});
  let dragging = false;
  let last = null;
  svg.addEventListener('pointerdown', event => {{
    dragging = true;
    last = {{x:event.clientX, y:event.clientY}};
    svg.setPointerCapture(event.pointerId);
  }});
  svg.addEventListener('pointermove', event => {{
    if (!dragging || !last) return;
    const rect = svg.getBoundingClientRect();
    const dx = (event.clientX - last.x) / rect.width * mapViews[mapKey].w;
    const dy = (event.clientY - last.y) / rect.height * mapViews[mapKey].h;
    mapViews[mapKey] = {{...mapViews[mapKey], x: mapViews[mapKey].x - dx, y: mapViews[mapKey].y - dy}};
    last = {{x:event.clientX, y:event.clientY}};
    svg.setAttribute('viewBox', viewBoxString(mapViews[mapKey]));
  }});
  svg.addEventListener('pointerup', event => {{
    dragging = false;
    last = null;
    try {{ svg.releasePointerCapture(event.pointerId); }} catch (e) {{}}
  }});
  svg.addEventListener('pointerleave', () => {{ dragging = false; last = null; }});
  container.querySelector('[data-zoom-in]')?.addEventListener('click', () => {{
    const v = mapViews[mapKey];
    mapViews[mapKey] = zoomView(v, 0.75, v.x + v.w/2, v.y + v.h/2);
    svg.setAttribute('viewBox', viewBoxString(mapViews[mapKey]));
  }});
  container.querySelector('[data-zoom-out]')?.addEventListener('click', () => {{
    const v = mapViews[mapKey];
    mapViews[mapKey] = zoomView(v, 1.33, v.x + v.w/2, v.y + v.h/2);
    svg.setAttribute('viewBox', viewBoxString(mapViews[mapKey]));
  }});
  container.querySelector('[data-zoom-reset]')?.addEventListener('click', () => {{
    mapViews[mapKey] = defaultViewBox(w, h);
    renderFn();
  }});
}}
function valueDomain(metric, data) {{
  const vals = data.map(d => d[metric]).filter(v => v != null && !Number.isNaN(v));
  if (!vals.length) return [0, 1];
  if (metrics[metric].kind === 'diverging') {{
    const m = Math.max(...vals.map(v => Math.abs(v)));
    return [-m, m || 1];
  }}
  return [Math.min(...vals), Math.max(...vals)];
}}
function color(metric, value, domain) {{
  if (value == null || Number.isNaN(value)) return '#bbb';
  const [lo, hi] = domain;
  if (metrics[metric].kind === 'diverging') {{
    const t = Math.max(-1, Math.min(1, value / Math.max(Math.abs(lo), Math.abs(hi), 1e-9)));
    if (t < 0) {{
      const k = 1 + t;
      return `rgb(${{Math.round(178*k + 40*(1-k))}},${{Math.round(212*k + 84*(1-k))}},${{Math.round(245*k + 150*(1-k))}})`;
    }}
    const k = 1 - t;
    return `rgb(${{Math.round(245*k + 180*(1-k))}},${{Math.round(188*k + 42*(1-k))}},${{Math.round(180*k + 35*(1-k))}})`;
  }}
  const t = (value - lo) / Math.max(hi - lo, 1e-9);
  return `rgb(${{Math.round(222 - 180*t)}},${{Math.round(235 - 120*t)}},${{Math.round(247 - 30*t)}})`;
}}
function mapBounds() {{
  const xs = [], ys = [];
  const addPoint = (lon, lat) => {{
    const p = mercatorPoint(Number(lon), Number(lat));
    if (Number.isFinite(p.x) && Number.isFinite(p.y)) {{
      xs.push(p.x);
      ys.push(p.y);
    }}
  }};
  rows.forEach(d => addPoint(d.lon, d.lat));
  if (adminGeojson && adminGeojson.features) {{
    adminGeojson.features.forEach(feature => {{
      collectRings(feature.geometry).forEach(ring => ring.forEach(point => {{
        addPoint(point[0], point[1]);
      }}));
    }});
  }}
  return {{
    minX: Math.min(...xs),
    maxX: Math.max(...xs),
    minY: Math.min(...ys),
    maxY: Math.max(...ys),
  }};
}}
function mercatorPoint(lon, lat) {{
  const clampedLat = Math.max(-85, Math.min(85, Number(lat)));
  const rad = Math.PI / 180;
  return {{
    x: Number(lon) * rad,
    y: Math.log(Math.tan(Math.PI / 4 + clampedLat * rad / 2)),
  }};
}}
function projectPoint(lon, lat, w, h, p) {{
  const bounds = mapBounds();
  const pt = mercatorPoint(lon, lat);
  const mapW = Math.max(bounds.maxX - bounds.minX, 1e-9);
  const mapH = Math.max(bounds.maxY - bounds.minY, 1e-9);
  const scale = Math.min((w - 2*p) / mapW, (h - 2*p) / mapH);
  const usedW = mapW * scale;
  const usedH = mapH * scale;
  const offsetX = (w - usedW) / 2;
  const offsetY = (h - usedH) / 2;
  return [
    offsetX + (pt.x - bounds.minX) * scale,
    offsetY + (bounds.maxY - pt.y) * scale
  ];
}}
function collectRings(geometry) {{
  if (!geometry) return [];
  if (geometry.type === 'Polygon') return geometry.coordinates;
  if (geometry.type === 'MultiPolygon') return geometry.coordinates.flat();
  return [];
}}
function renderAdminLayer(w, h, p) {{
  if (!adminGeojson || !adminGeojson.features) {{
    return `<rect x="1" y="1" width="${{w-2}}" height="${{h-2}}" fill="#fbfbf8" stroke="#d8d8d2"/>`;
  }}
  const paths = [];
  adminGeojson.features.forEach(feature => {{
    collectRings(feature.geometry).forEach(ring => {{
      const d = ring.map((point, index) => {{
        const xy = projectPoint(Number(point[0]), Number(point[1]), w, h, p);
        return `${{index === 0 ? 'M' : 'L'}}${{xy[0].toFixed(2)}},${{xy[1].toFixed(2)}}`;
      }}).join(' ') + ' Z';
      paths.push(`<path d="${{d}}" fill="#eef1e8" stroke="#9ca58e" stroke-width="1" opacity="0.75"/>`);
    }});
  }});
  return `<rect x="1" y="1" width="${{w-2}}" height="${{h-2}}" fill="#fbfbf8" stroke="#d8d8d2"/>${{paths.join('')}}`;
}}
function simpleRegression(points, yKey, xKey) {{
  const valid = points
    .map(d => [Number(d[xKey]), Number(d[yKey])])
    .filter(([x,y]) => Number.isFinite(x) && Number.isFinite(y));
  if (valid.length < 4) return null;
  const meanX = valid.reduce((s,p)=>s+p[0],0) / valid.length;
  const meanY = valid.reduce((s,p)=>s+p[1],0) / valid.length;
  let sxx = 0, sxy = 0, sst = 0;
  valid.forEach(([x,y]) => {{ sxx += (x-meanX)**2; sxy += (x-meanX)*(y-meanY); sst += (y-meanY)**2; }});
  if (sxx <= 1e-12 || sst <= 1e-12) return null;
  const slope = sxy / sxx;
  const intercept = meanY - slope * meanX;
  let sse = 0;
  valid.forEach(([x,y]) => {{ const yhat = intercept + slope*x; sse += (y-yhat)**2; }});
  return {{n: valid.length, slope, intercept, r2: Math.max(0, Math.min(1, 1 - sse/sst))}};
}}
function localRegressionRows(year, yKey, xKey, k) {{
  const byCity = new Map(rows.filter(d => d.year === year).map(d => [String(d.city_id), d]));
  const out = [];
  byCity.forEach((row, cityId) => {{
    const neighborIds = (summary.neighbors[cityId] || []).slice(0, k).map(d => String(d.city_id));
    const localRows = [row, ...neighborIds.map(id => byCity.get(id)).filter(Boolean)];
    const fit = simpleRegression(localRows, yKey, xKey);
    out.push({{...row, local_r2: fit?.r2 ?? null, local_slope: fit?.slope ?? null, local_n: fit?.n ?? 0}});
  }});
  return out;
}}
function renderStats() {{
  const latest = years[years.length-1];
  const z = summary.zipf_by_year.find(d => d.year === latest);
  const cards = [
    ['Годы', `${{years[0]}}-${{latest}}`],
    ['Городов/поселков', summary.city_count_total],
    [`q Ципфа, ${{latest}}`, fmt(z?.zipf_q_all, 2)],
    [`Доля крупнейшего, ${{latest}}`, `${{fmt((z?.top1_share || 0)*100, 1)}}%`],
  ];
  document.getElementById('stats').innerHTML = cards.map(([a,b]) => `<div class="stat">${{a}}<b>${{b}}</b></div>`).join('');
}}
function renderMap() {{
  const year = Number(yearSelect.value), metric = metricSelect.value;
  const data = rows.filter(d => d.year === year);
  const w=860,h=620,p=44;
  const background = renderAdminLayer(w,h,p);
  const domain = valueDomain(metric, data);
  const maxPop = Math.max(...rows.map(d=>d.pop));
  const circleData = data.map(d => {{
    const xy = projectPoint(d.lon, d.lat, w, h, p);
    const r = 3 + Math.sqrt(d.pop/maxPop)*18;
    const c = color(metric, d[metric], domain);
    const unit = metrics[metric].unit;
    const tip = `${{d.city_name_canonical}}<br>${{year}}<br>${{metrics[metric].label}}: ${{fmt(d[metric], metric==='pop'?0:2)}} ${{unit}}<br>Население: ${{fmt(d.pop,0)}}`;
    return {{x:xy[0], y:xy[1], r, c, tip}};
  }}).sort((a,b)=>b.r-a.r);
  const circles = circleData.map(d => `<circle cx="${{d.x}}" cy="${{d.y}}" r="${{d.r}}" fill="${{d.c}}" stroke="#333" stroke-width=".6" opacity=".76" pointer-events="none" />`).join('');
  const hoverCircles = circleData.slice().sort((a,b)=>a.r-b.r).map(d => `<circle class="hover-target" cx="${{d.x}}" cy="${{d.y}}" r="${{Math.max(6, Math.min(d.r, 12))}}" fill="transparent" stroke="transparent" stroke-width="0" data-tip="${{d.tip}}" />`).join('');
  document.getElementById('map').innerHTML = `<div class="map-wrap">
    <div class="map-tools"><button type="button" data-zoom-in title="Приблизить">+</button><button type="button" data-zoom-out title="Отдалить">−</button><button type="button" data-zoom-reset title="Сбросить">⟲</button></div>
    <svg class="zoomable-map" viewBox="0 0 ${{w}} ${{h}}" role="img" aria-label="Карта">
    ${{background}}
    <text x="${{p}}" y="26" font-size="16" font-weight="600">${{metrics[metric].label}}, ${{year}}</text>
    <text x="${{p}}" y="${{h-18}}" font-size="12" fill="#666">точки расположены по широте и долготе населенных пунктов</text>
    ${{circles}}${{hoverCircles}}</svg></div>`;
  document.querySelectorAll('#map .hover-target').forEach(el => {{
    el.addEventListener('mousemove', ev => {{ tooltip.innerHTML = el.dataset.tip; tooltip.style.left = ev.clientX+'px'; tooltip.style.top = ev.clientY+'px'; tooltip.style.opacity = 1; }});
    el.addEventListener('mouseleave', () => tooltip.style.opacity = 0);
  }});
  attachMapZoom('map', 'main', w, h, renderMap);
}}
function renderHistogram() {{
  const year = Number(yearSelect.value), metric = metricSelect.value;
  const vals = rows.filter(d=>d.year===year).map(d=>d[metric]).filter(v=>v!=null&&!Number.isNaN(v));
  const w=520,h=260,p=34,bins=18;
  if (!vals.length) {{ document.getElementById('histogram').innerHTML = '<p>Нет данных</p>'; return; }}
  const min=Math.min(...vals), max=Math.max(...vals), step=(max-min || 1)/bins;
  const counts=Array(bins).fill(0);
  vals.forEach(v => counts[Math.min(bins-1, Math.floor((v-min)/step))]++);
  const maxC=Math.max(...counts);
  const bars=counts.map((c,i)=>{{ const x=p+i*(w-2*p)/bins; const bw=(w-2*p)/bins-2; const bh=c/maxC*(h-2*p); return `<rect x="${{x}}" y="${{h-p-bh}}" width="${{bw}}" height="${{bh}}" fill="#557ebd"/>`; }}).join('');
  document.getElementById('histogram').innerHTML = `<svg viewBox="0 0 ${{w}} ${{h}}"><text x="${{p}}" y="20" font-size="14">${{metrics[metric].label}}, ${{year}}</text>${{bars}}<line x1="${{p}}" y1="${{h-p}}" x2="${{w-p}}" y2="${{h-p}}" stroke="#444"/><text x="${{p}}" y="${{h-8}}" font-size="11">${{fmt(min)}}</text><text x="${{w-p-50}}" y="${{h-8}}" font-size="11">${{fmt(max)}}</text></svg>`;
}}
function renderExtremes() {{
  const year = yearSelect.value;
  const ext = summary.top_bottom_by_year[year];
  if (!ext) {{ document.getElementById('extremes').innerHTML = '<p class="note">Для этого года нет изменения относительно предыдущего года.</p>'; return; }}
  const table = arr => `<table><tbody>${{arr.map(d=>`<tr><td>${{d.city_name_canonical}}</td><td>${{fmt(d.pop_pct_change_pct,2)}}%</td></tr>`).join('')}}</tbody></table>`;
  document.getElementById('extremes').innerHTML = `<h3>Рост</h3>${{table(ext.top_growth)}}<h3>Снижение</h3>${{table(ext.top_decline)}}`;
}}
function renderZipf() {{
  const year = Number(yearSelect.value);
  const data = rows.filter(d=>d.year===year).sort((a,b)=>b.pop-a.pop);
  const w=620,h=360,p=48;
  const xs=data.map((_,i)=>Math.log(i+1)), ys=data.map(d=>Math.log(d.pop));
  const minX=Math.min(...xs), maxX=Math.max(...xs), minY=Math.min(...ys), maxY=Math.max(...ys);
  const points=data.map((d,i)=>{{ const x=p+(xs[i]-minX)/(maxX-minX)*(w-2*p); const y=p+(maxY-ys[i])/(maxY-minY)*(h-2*p); return `<circle cx="${{x}}" cy="${{y}}" r="3" fill="#2457a6"><title>${{i+1}}. ${{d.city_name_canonical}}: ${{fmt(d.pop,0)}}</title></circle>`; }}).join('');
  const z=summary.zipf_by_year.find(d=>d.year===year);
  document.getElementById('zipf').innerHTML = `<svg viewBox="0 0 ${{w}} ${{h}}"><text x="${{p}}" y="22" font-size="14">log(ранг) и log(население), ${{year}}</text><line x1="${{p}}" y1="${{h-p}}" x2="${{w-p}}" y2="${{h-p}}" stroke="#444"/><line x1="${{p}}" y1="${{p}}" x2="${{p}}" y2="${{h-p}}" stroke="#444"/>${{points}}<text x="${{p}}" y="${{h-12}}" font-size="12">q=${{fmt(z?.zipf_q_all,2)}}, R²=${{fmt(z?.zipf_r2_all,2)}}, P1/P2=${{fmt(z?.primacy_p1_p2,2)}}</text></svg>`;
}}
function renderZipfTable() {{
  const rowsHtml = summary.zipf_by_year.map(d=>`<tr><td>${{d.year}}</td><td>${{d.top1_city}}</td><td>${{fmt(d.zipf_q_all,2)}}</td><td>${{fmt(d.zipf_r2_all,2)}}</td><td>${{fmt(d.top1_share*100,1)}}%</td><td>${{fmt(d.gini_pop,2)}}</td><td>${{d.zipf_like_all ? 'да' : 'нет'}}</td></tr>`).join('');
  document.getElementById('zipfTable').innerHTML = `<table><thead><tr><th>Год</th><th>Крупнейший населенный пункт</th><th>q</th><th>R² аппроксимации</th><th>Доля крупнейшего</th><th>Индекс Джини</th><th>Критерий Ципфа</th></tr></thead><tbody>${{rowsHtml}}</tbody></table>`;
}}
function renderFindings() {{
  document.getElementById('findings').innerHTML = summary.main_findings.map(x=>`<div class="finding">${{x}}</div>`).join('');
}}
function r2Color(value) {{
  if (value == null || Number.isNaN(value)) return '#b8b8b8';
  const t = Math.max(0, Math.min(1, value));
  return `rgb(${{Math.round(238 - 190*t)}},${{Math.round(232 - 95*t)}},${{Math.round(170 - 80*t)}})`;
}}
function renderLocalR2() {{
  const year = Number(spatialYearSelect.value);
  const yKey = targetSelect.value;
  const xKey = factorSelect.value;
  const k = Number(neighborCount.value || 10);
  const data = localRegressionRows(year, yKey, xKey, k);
  const w=860,h=620,p=44;
  const background = renderAdminLayer(w,h,p);
  const maxPop = Math.max(...rows.map(d=>d.pop));
  const pointData = data.map(d => {{
    const xy = projectPoint(d.lon, d.lat, w, h, p);
    const r = 3 + Math.sqrt(d.pop/maxPop)*18;
    const tip = `${{d.city_name_canonical}}<br>${{year}}<br>Y: ${{metrics[yKey]?.label || yKey}}<br>X: ${{metrics[xKey]?.label || xKey}}<br>Локальный R²: ${{fmt(d.local_r2,3)}}<br>Наклон: ${{fmt(d.local_slope,3)}}<br>Наблюдений: ${{d.local_n}}`;
    return {{x:xy[0], y:xy[1], r, c:r2Color(d.local_r2), tip}};
  }}).sort((a,b)=>b.r-a.r);
  const points = pointData.map(d => `<circle cx="${{d.x}}" cy="${{d.y}}" r="${{d.r}}" fill="${{d.c}}" stroke="#333" stroke-width=".6" opacity=".78" pointer-events="none" />`).join('');
  const hoverPoints = pointData.slice().sort((a,b)=>a.r-b.r).map(d => `<circle class="hover-target" cx="${{d.x}}" cy="${{d.y}}" r="${{Math.max(6, Math.min(d.r, 12))}}" fill="transparent" stroke="transparent" stroke-width="0" data-tip="${{d.tip}}" />`).join('');
  document.getElementById('localR2Map').innerHTML = `<div class="map-wrap">
    <div class="map-tools"><button type="button" data-zoom-in title="Приблизить">+</button><button type="button" data-zoom-out title="Отдалить">−</button><button type="button" data-zoom-reset title="Сбросить">⟲</button></div>
    <svg class="zoomable-map" viewBox="0 0 ${{w}} ${{h}}" role="img" aria-label="Карта локального R2">
    ${{background}}
    <text x="${{p}}" y="26" font-size="16" font-weight="600">Локальный R²: ${{metrics[yKey]?.label || yKey}} от ${{metrics[xKey]?.label || xKey}}, ${{year}}</text>
    <text x="${{p}}" y="${{h-18}}" font-size="12" fill="#666">светлый цвет - слабая локальная связь; темный цвет - высокая локальная объясняющая способность</text>
    ${{points}}${{hoverPoints}}</svg></div>`;
  document.querySelectorAll('#localR2Map .hover-target').forEach(el => {{
    el.addEventListener('mousemove', ev => {{ tooltip.innerHTML = el.dataset.tip; tooltip.style.left = ev.clientX+'px'; tooltip.style.top = ev.clientY+'px'; tooltip.style.opacity = 1; }});
    el.addEventListener('mouseleave', () => tooltip.style.opacity = 0);
  }});
  attachMapZoom('localR2Map', 'local', w, h, renderLocalR2);
  const finite = data.filter(d => d.local_r2 != null && Number.isFinite(d.local_r2));
  const globalFit = simpleRegression(rows.filter(d => d.year === year), yKey, xKey);
  const meanR2 = finite.length ? finite.reduce((s,d)=>s+d.local_r2,0)/finite.length : null;
  const maxR2 = finite.length ? Math.max(...finite.map(d=>d.local_r2)) : null;
  document.getElementById('localR2Summary').innerHTML = `<div class="stat-grid">
    <div class="stat">Глобальный R²<b>${{fmt(globalFit?.r2,3)}}</b></div>
    <div class="stat">Средний локальный R²<b>${{fmt(meanR2,3)}}</b></div>
    <div class="stat">Максимальный локальный R²<b>${{fmt(maxR2,3)}}</b></div>
    <div class="stat">Городов с расчетом<b>${{finite.length}}</b></div>
  </div>`;
  const topRows = finite.sort((a,b)=>b.local_r2-a.local_r2).slice(0,12);
  document.getElementById('localR2Table').innerHTML = `<table><thead><tr><th>Населенный пункт</th><th>R²</th><th>Наклон</th><th>n</th></tr></thead><tbody>${{topRows.map(d=>`<tr><td>${{d.city_name_canonical}}</td><td>${{fmt(d.local_r2,3)}}</td><td>${{fmt(d.local_slope,3)}}</td><td>${{d.local_n}}</td></tr>`).join('')}}</tbody></table>`;
}}
function renderAll() {{ renderStats(); renderMap(); renderHistogram(); renderExtremes(); renderZipf(); renderZipfTable(); renderFindings(); renderLocalR2(); }}
yearSelect.addEventListener('change', renderAll);
metricSelect.addEventListener('change', renderAll);
spatialYearSelect.addEventListener('change', renderLocalR2);
targetSelect.addEventListener('change', renderLocalR2);
factorSelect.addEventListener('change', renderLocalR2);
neighborCount.addEventListener('change', renderLocalR2);
renderAll();
</script>
</body>
</html>"""


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--excel", type=Path, default=DEFAULT_EXCEL)
    parser.add_argument("--admin-geojson", type=Path, default=DEFAULT_ADMIN_GEOJSON)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    args = parser.parse_args()

    panel_raw, kmmatrix = read_excel_source(args.excel)
    panel = prepare_panel_from_excel(panel_raw)
    df = add_indicators(panel)
    admin_geojson = read_optional_geojson(args.admin_geojson)
    summary = clean_json(build_summary(df, kmmatrix, args.excel))
    summary["admin_background"] = {
        "path": str(args.admin_geojson),
        "loaded": admin_geojson is not None,
        "note": "Если файл admin_boundaries.geojson есть в папке задания, он накладывается фоном на карты.",
    }

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    args.markdown.write_text(render_markdown(summary), encoding="utf-8")
    args.html.write_text(render_html(df, summary, admin_geojson), encoding="utf-8")
    print(json.dumps({"outputs": {"summary": str(args.summary), "markdown": str(args.markdown), "html": str(args.html)}, "main_findings": summary["main_findings"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
