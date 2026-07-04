import os
from typing import Any, Dict, List
import pandas as pd


def write_analysis_parquet(rows: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)


def selfcheck_parquet(path: str) -> Dict[str, Any]:
    df = pd.read_parquet(path)
    defined_counts: Dict[str, Dict[str, int]] = {}
    for _, row in df.iterrows():
        conds = row["conditions"]
        for cond_name, cond_data in conds.items():
            slot = defined_counts.setdefault(cond_name, {"defined": 0, "undefined": 0})
            if cond_data.get("defined"):
                slot["defined"] += 1
            else:
                slot["undefined"] += 1
    return {
        "n_rows": len(df),
        "columns": list(df.columns),
        "defined_counts": defined_counts,
    }
