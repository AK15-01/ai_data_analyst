import pandas as pd
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from llm.deepseek_client import call_llm


def understand_data(df: pd.DataFrame, filename: str = "data.csv") -> dict:
    """
    Agent 1: Understand the dataset structure and content.
    Returns a structured understanding dict.
    """
    # Build a compact data profile
    profile = _build_profile(df)

    system_prompt = """You are a senior data scientist. Analyze the dataset profile and return a JSON object with:
{
  "domain": "what domain/industry this data likely belongs to",
  "description": "2-3 sentence description of what this dataset represents",
  "key_columns": ["list of the most important columns for analysis"],
  "numeric_columns": ["all numeric columns"],
  "categorical_columns": ["all categorical columns"],
  "datetime_columns": ["all datetime-like columns"],
  "potential_analyses": [
    "specific analysis 1 (be concrete, mention column names)",
    "specific analysis 2",
    "specific analysis 3",
    "specific analysis 4",
    "specific analysis 5"
  ],
  "data_quality_issues": ["list any obvious quality issues noticed"],
  "target_variable": "likely target variable for prediction if any, else null"
}
Return ONLY valid JSON, no markdown."""

    user_msg = f"""Dataset: {filename}
Shape: {df.shape[0]} rows × {df.shape[1]} columns

{profile}"""

    response = call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ], temperature=0.3)

    try:
        # Strip potential markdown fences
        clean = response.strip().strip("```json").strip("```").strip()
        understanding = json.loads(clean)
    except Exception:
        understanding = {
            "domain": "Unknown",
            "description": response[:300],
            "key_columns": list(df.columns[:5]),
            "numeric_columns": list(df.select_dtypes(include="number").columns),
            "categorical_columns": list(df.select_dtypes(include="object").columns),
            "datetime_columns": [],
            "potential_analyses": [
                "Distribution analysis of numeric columns",
                "Correlation heatmap",
                "Top categories by count",
                "Missing value analysis",
                "Outlier detection",
            ],
            "data_quality_issues": [],
            "target_variable": None,
        }

    return understanding


def _build_profile(df: pd.DataFrame) -> str:
    lines = []

    lines.append("=== COLUMNS & DTYPES ===")
    for col in df.columns:
        dtype = str(df[col].dtype)
        null_pct = df[col].isnull().mean() * 100
        lines.append(f"  {col} ({dtype}) - {null_pct:.1f}% null")

    lines.append("\n=== NUMERIC SUMMARY ===")
    num_df = df.select_dtypes(include="number")
    if not num_df.empty:
        desc = num_df.describe().round(2)
        lines.append(desc.to_string())

    lines.append("\n=== CATEGORICAL PREVIEW ===")
    cat_df = df.select_dtypes(include=["object", "category"])
    for col in cat_df.columns[:6]:
        top = df[col].value_counts().head(5)
        lines.append(f"  {col}: {top.to_dict()}")

    lines.append(f"\n=== FIRST 3 ROWS ===\n{df.head(3).to_string()}")

    return "\n".join(lines)
