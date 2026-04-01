import pandas as pd
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from llm.deepseek_client import call_llm


MATPLOTLIB_STYLE = """
# Dark theme setup (run this first)
import matplotlib.pyplot as plt
import matplotlib as mpl
plt.rcParams.update({
    'figure.facecolor': '#0d0d0d',
    'axes.facecolor': '#1a1a1a',
    'axes.edgecolor': '#333333',
    'axes.labelcolor': '#e0e0e0',
    'text.color': '#e0e0e0',
    'xtick.color': '#a0a0a0',
    'ytick.color': '#a0a0a0',
    'grid.color': '#2a2a2a',
    'grid.linewidth': 0.8,
    'font.family': 'monospace',
    'axes.titlesize': 13,
    'axes.titlecolor': '#ffffff',
    'axes.titleweight': 'bold',
})
ACCENT = '#00ff88'
ACCENT2 = '#ff6b35'
ACCENT3 = '#4ecdc4'
PALETTE = ['#00ff88', '#ff6b35', '#4ecdc4', '#ffe66d', '#a855f7', '#ec4899']
"""


def generate_analysis_code(
    df: pd.DataFrame,
    understanding: dict,
    analysis_topic: str,
    conversation_history: list = None,
) -> str:
    """
    Generate Python code to perform a specific analysis.
    """
    columns_info = {col: str(df[col].dtype) for col in df.columns}
    sample = df.head(3).to_dict(orient="records")

    history_context = ""
    if conversation_history:
        history_context = "\n\nPREVIOUS ANALYSES IN THIS SESSION:\n"
        for h in conversation_history[-4:]:
            history_context += f"- {h['topic']}: {h['summary']}\n"

    system_prompt = f"""You are an expert Python data analyst. Generate clean, executable Python code to analyze a pandas DataFrame called `df`.

RULES:
1. The variable `df` is already loaded. Never load files.
2. Use matplotlib for ALL charts (no seaborn, no plotly).
3. Apply this dark theme setup at the start of any code with charts:
{MATPLOTLIB_STYLE}
4. Always call plt.tight_layout() before showing figures.
5. Use print() to output key statistics and findings.
6. Handle missing values gracefully.
7. Create clear, labeled, beautiful charts.
8. Return ONLY Python code, no markdown, no explanation.

Available columns: {json.dumps(columns_info)}
Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns
Sample data: {json.dumps(sample, default=str)[:800]}
Dataset domain: {understanding.get('domain', 'unknown')}
{history_context}"""

    user_msg = f"Write Python code to: {analysis_topic}"

    code = call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ], temperature=0.2)

    # Strip markdown fences if present
    code = code.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    return code


def interpret_results(
    analysis_topic: str,
    code_output: str,
    error: str,
    understanding: dict,
    df_shape: tuple,
) -> dict:
    """
    Interpret analysis results and generate business insights.
    Returns: {findings, business_insights, follow_up_questions}
    """
    context = f"""Analysis topic: {analysis_topic}
Dataset domain: {understanding.get('domain', 'unknown')}
Dataset: {df_shape[0]} rows × {df_shape[1]} columns
Dataset description: {understanding.get('description', '')}

Code output:
{code_output[:2000] if code_output else '(no print output)'}
{"ERROR: " + error[:500] if error else ""}"""

    system_prompt = """You are a senior business analyst. Based on the analysis output, provide insights in JSON format:
{
  "findings": "2-3 key statistical findings from the data (be specific with numbers)",
  "business_insights": [
    "Actionable business insight 1 with specific recommendation",
    "Actionable business insight 2 with specific recommendation",
    "Actionable business insight 3 with specific recommendation"
  ],
  "risks_or_concerns": "Any data quality issues or analytical caveats",
  "follow_up_questions": [
    "Specific follow-up analysis question 1",
    "Specific follow-up analysis question 2",
    "Specific follow-up analysis question 3"
  ]
}
Return ONLY valid JSON."""

    response = call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": context},
    ], temperature=0.5)

    try:
        clean = response.strip().strip("```json").strip("```").strip()
        return json.loads(clean)
    except Exception:
        return {
            "findings": response[:400],
            "business_insights": ["Please review the charts and output above."],
            "risks_or_concerns": "",
            "follow_up_questions": [
                "What are the trends over time?",
                "Which segment performs best?",
                "What are the outliers?",
            ],
        }


def answer_followup(
    question: str,
    df: pd.DataFrame,
    understanding: dict,
    conversation_history: list,
) -> str:
    """
    Determine if a follow-up question needs new code or just explanation.
    Returns either Python code (starts with 'CODE:') or explanation (starts with 'TEXT:').
    """
    history_str = "\n".join([
        f"Q: {h['topic']}\nFindings: {h.get('findings', '')}"
        for h in conversation_history[-5:]
    ])

    system_prompt = """You are a data analyst assistant. Given a follow-up question about a dataset:
- If the question requires computation/visualization: respond with CODE: followed by Python code only
- If the question can be answered from previous findings: respond with TEXT: followed by your answer

Available context will be provided. Be concise and specific."""

    user_msg = f"""Dataset: {understanding.get('description', '')}
Columns: {list(df.columns)}
Previous analyses:
{history_str}

Follow-up question: {question}"""

    return call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ], temperature=0.4)
