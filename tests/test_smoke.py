"""Smoke test: emulator -> windows -> every model trains one epoch -> compression.

    PYTHONPATH=src python tests/test_smoke.py
Uses the synthetic stand-in traces, so it runs offline.
"""
import os
import sys
import tempfile
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
warnings.filterwarnings("ignore")

from efc.compress import global_prune, quantize_int8  # noqa: E402
from efc.config import load_config  # noqa: E402
from efc.data import WindowedData, efc_problem  # noqa: E402
from efc.emulator import EFCEmulator  # noqa: E402
from efc.models import build_model, merge_hp  # noqa: E402
from efc.train import predict, train_model  # noqa: E402


def main():
    tmp = tempfile.mkdtemp()
    cfg = load_config(os.path.join(ROOT, "configs", "default.yaml"), "quick",
                      {"traces": {"allow_synthetic_standin": True},
                       "paths": {"results_dir": tmp + "/r", "data_dir": tmp + "/d", "cache_dir": tmp + "/c"},
                       "emulator": {"days": 6}}, root=ROOT)
    df = EFCEmulator(cfg, 0, days=6).generate()
    assert df.shape[1] == 22 and not df.isna().any().any()
    prob = efc_problem(df)
    wd = WindowedData(df, prob, cfg)
    s = wd.get("final")
    hp = merge_hp(cfg["models"]["defaults"], None)
    for name in cfg["models"]["deep"]:
        m = build_model(name, wd.L, s.input_cols, s.groups, s.target_in_idx, hp, prob, diff_mask=s.diff_mask)
        r = train_model(m, s, cfg["train"], epochs=1)
        P = s.to_physical(predict(r["model"], s.X["test"]), "test")
        assert P.shape == s.level["test"].shape and np.isfinite(P).all(), name
        global_prune(r["model"].cpu(), 0.4)
        q = quantize_int8(r["model"])
        assert np.isfinite(predict(q, s.X["test"][:8])).all(), name
        print("ok", name)
    print("smoke test passed")


if __name__ == "__main__":
    main()
