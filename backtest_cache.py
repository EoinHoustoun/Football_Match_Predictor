"""Keep the two calibration backtests on disk, so a restart need not redo them.

They take about 50 of a 90-second cold start and feed live bet sizing, so a wrong
reuse would change real stakes. The key therefore covers everything the result
depends on: every value in both frames, the window, the source of models.py and
data.py, and the numerical library versions. Any doubt means recompute.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CODE_FILES = ("models.py", "data.py")
KEEP_DAYS = 14


def _versions() -> str:
    import scipy
    import sklearn
    import xgboost
    return "|".join([platform.python_version(), platform.machine(), np.__version__,
                     pd.__version__, scipy.__version__, sklearn.__version__,
                     xgboost.__version__])


# Read once, when the code is imported: an app still running old code after an edit
# must not file its results under the new code's key.
_CODE = b"".join((ROOT / f).read_bytes() for f in CODE_FILES)


def cache_key(df: pd.DataFrame, df_features: pd.DataFrame, test_weeks: int) -> str:
    h = hashlib.sha256(f"v1|{int(test_weeks)}|{_versions()}".encode())
    h.update(_CODE)
    for frame in (df, df_features):
        h.update(repr([(c, str(t)) for c, t in frame.dtypes.items()]).encode())
        h.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return h.hexdigest()


def load_or_run(compute, df: pd.DataFrame, df_features: pd.DataFrame, test_weeks: int,
                cache_dir: Path) -> pd.DataFrame:
    """`compute(df, df_features, test_weeks=...)`, or its saved result."""
    key = cache_key(df, df_features, test_weeks)
    path = Path(cache_dir) / f"backtest_{int(test_weeks)}w_{key[:32]}.pkl"
    try:
        # written only by this function on this machine, never downloaded
        saved = pickle.loads(path.read_bytes())
        if saved["key"] == key and isinstance(saved["result"], pd.DataFrame):
            return saved["result"]
    except Exception:
        pass                                    # missing or damaged: recompute
    result = compute(df, df_features, test_weeks=test_weeks)
    if len(result):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_bytes(pickle.dumps({"key": key, "result": result}))
            tmp.replace(path)                   # atomic: never half a file
            for old in path.parent.glob("backtest_*w_*"):
                if old.stat().st_mtime < time.time() - KEEP_DAYS * 86400:
                    old.unlink()
        except OSError:
            pass
    return result
