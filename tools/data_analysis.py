"""CSV/data analysis helpers for the execution and research agents."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from utils.helpers import truncate_text


def load_dataframe_from_bytes(data: bytes, filename: str) -> pd.DataFrame:
    """Load a CSV into a pandas DataFrame."""
    if not filename.lower().endswith(".csv"):
        raise ValueError("Data analysis currently supports CSV files.")
    # Try common encodings
    last_err: Exception | None = None
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc)
        except Exception as exc:
            last_err = exc
    raise ValueError(f"Could not parse CSV: {last_err}")


def profile_dataframe(df: pd.DataFrame, max_cols: int = 30) -> dict[str, Any]:
    """Create a compact, JSON-safe profile of a dataframe."""
    df = df.copy()
    cols = list(df.columns[:max_cols])
    df = df[cols]
    profile: dict[str, Any] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": cols,
        "dtypes": {c: str(df[c].dtype) for c in cols},
        "missing_values": {c: int(df[c].isna().sum()) for c in cols},
        "numeric_summary": {},
        "categorical_summary": {},
        "sample_rows": df.head(5).fillna("").astype(str).to_dict(orient="records"),
    }

    num_df = df.select_dtypes(include="number")
    if not num_df.empty:
        desc = num_df.describe().fillna(0)
        profile["numeric_summary"] = {
            col: {k: float(v) for k, v in desc[col].to_dict().items()} for col in desc.columns[:max_cols]
        }

    cat_df = df.select_dtypes(exclude="number")
    for col in cat_df.columns[:10]:
        top = cat_df[col].astype(str).value_counts().head(5).to_dict()
        profile["categorical_summary"][col] = {str(k): int(v) for k, v in top.items()}

    return profile


def dataframe_profile_to_text(profile: dict[str, Any]) -> str:
    """Render a dataframe profile as readable text for prompts/UI."""
    lines: list[str] = []
    lines.append(f"Rows: {profile.get('rows', 0)}")
    lines.append(f"Columns: {profile.get('columns', 0)}")
    lines.append(f"Column names: {', '.join(profile.get('column_names', []))}")

    missing = profile.get("missing_values", {})
    if missing:
        missing_nonzero = {k: v for k, v in missing.items() if v}
        if missing_nonzero:
            lines.append("Missing values: " + ", ".join(f"{k}={v}" for k, v in missing_nonzero.items()))
        else:
            lines.append("Missing values: none")

    numeric = profile.get("numeric_summary", {})
    if numeric:
        lines.append("\nNumeric summary (key stats):")
        for col, stats in list(numeric.items())[:10]:
            mean = stats.get("mean")
            std = stats.get("std")
            min_v = stats.get("min")
            max_v = stats.get("max")
            lines.append(f"- {col}: mean={mean:.3g}, std={std:.3g}, min={min_v:.3g}, max={max_v:.3g}")

    categorical = profile.get("categorical_summary", {})
    if categorical:
        lines.append("\nCategorical top values:")
        for col, vals in list(categorical.items())[:8]:
            preview = ", ".join(f"{k} ({v})" for k, v in list(vals.items())[:5])
            lines.append(f"- {col}: {preview}")

    sample_rows = profile.get("sample_rows", [])
    if sample_rows:
        lines.append("\nSample rows:")
        for i, row in enumerate(sample_rows[:3], start=1):
            lines.append(f"{i}. {row}")

    return truncate_text("\n".join(lines), 6000)
