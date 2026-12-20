"""Two-stage hyper-parameter search (R1.11: search ranges; R3.7: equal budget for all models).

Stage 1: ``n_random`` random-search trials. Stage 2: ``n_bayes`` trials of the
Tree-structured Parzen Estimator (Bayesian optimisation), seeded with every stage-1
trial. Objective: mean validation loss over the configured rolling-origin folds
(never the test period). The same space and budget are used for every deep model.
"""
from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np


def search(name: str, wd, problem: dict, cfg: dict, out_path: str) -> Dict:
    import optuna
    from .models import build_model, merge_hp
    from .train import train_model

    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            return json.load(fh)
    h = cfg["hpo"]
    sp = h["space"]
    folds = [wd.get("fold", fold=k) for k in h["folds"]]
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        hp = {"hidden": trial.suggest_categorical("hidden", sp["hidden"]),
              "layers": trial.suggest_categorical("layers", sp["layers"]),
              "heads": trial.suggest_categorical("heads", sp["heads"]),
              "ff": trial.suggest_categorical("ff", sp["ff"]),
              "dropout": trial.suggest_float("dropout", *sp["dropout"]),
              "lr": trial.suggest_float("lr", *sp["lr"], log=True),
              "weight_decay": trial.suggest_float("weight_decay", *sp["weight_decay"], log=True)}
        full = merge_hp(cfg["models"]["defaults"], hp)
        losses = []
        for s in folds:
            m = build_model(name, wd.L, s.input_cols, s.groups, s.target_in_idx, full, problem,
                            diff_mask=s.diff_mask)
            r = train_model(m, s, cfg["train"], hp=hp, seed=0, epochs=h["epochs"])
            losses.append(r["best_val"])
        return float(np.mean(losses))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=h["n_random"])
    tpe = optuna.samplers.TPESampler(seed=0, n_startup_trials=0)
    study.sampler = tpe
    study.optimize(objective, n_trials=h["n_bayes"])
    res = {"model": name, "best_value": study.best_value, "best_params": study.best_params,
           "n_trials": len(study.trials),
           "trials": [{"number": t.number, "value": t.value, "params": t.params,
                       "stage": "random" if t.number < h["n_random"] else "tpe"} for t in study.trials]}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    return res
