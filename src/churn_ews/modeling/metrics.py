import json
from pathlib import Path
import numpy as np


def save_metrics(path: str | Path, payload: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # convert numpy types to json-safe
    def _convert(x):
        if isinstance(x, (np.floating, np.float32, np.float64)):
            return float(x)
        if isinstance(x, (np.integer, np.int32, np.int64)):
            return int(x)
        return x

    clean = {k: _convert(v) for k, v in payload.items()}
    path.write_text(json.dumps(clean, indent=2))
