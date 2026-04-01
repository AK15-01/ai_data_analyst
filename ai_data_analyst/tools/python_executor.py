import sys
import io
import traceback
import contextlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import base64
from pathlib import Path


def execute_python(code: str, df: pd.DataFrame, output_dir: str = "outputs") -> dict:
    """
    Execute Python code with the dataframe in scope.
    Returns dict with: output, error, figures (base64 list), dataframes
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    stdout_capture = io.StringIO()
    figures = []
    result_dfs = {}

    # Close any existing figures
    plt.close("all")

    local_env = {
        "df": df.copy(),
        "pd": pd,
        "np": np,
        "plt": plt,
        "print": print,
    }

    error = None
    try:
        with contextlib.redirect_stdout(stdout_capture):
            exec(code, local_env)  # noqa: S102

        # Capture any matplotlib figures
        for i, fig_num in enumerate(plt.get_fignums()):
            fig = plt.figure(fig_num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                        facecolor="#0d0d0d", edgecolor="none")
            buf.seek(0)
            img_b64 = base64.b64encode(buf.read()).decode()
            figures.append(img_b64)
            plt.close(fig)

        # Collect any new dataframes created
        for k, v in local_env.items():
            if isinstance(v, pd.DataFrame) and k != "df":
                result_dfs[k] = v

    except Exception:
        error = traceback.format_exc()

    return {
        "output": stdout_capture.getvalue(),
        "error": error,
        "figures": figures,
        "dataframes": result_dfs,
        "local_env": local_env,
    }
