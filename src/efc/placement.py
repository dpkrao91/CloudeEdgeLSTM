"""Trace-driven placement experiment (R1.9, R1.10, R1.12, R3.10, R4.5).

Design: open-loop, one-step decision evaluation on the fixed test period.
At each decision time t, a policy chooses for every edge node the fractions of the
tasks arriving in interval t+1 that run at (edge, fog, cloud). The emulator then
applies those fractions to the *actual* arrivals of t+1 (same exogenous workload,
background loads and noise for every policy) and reports deadline violations,
latency and task energy. Forecasting models see the logged history (generated
under the local-first policy), so they never see their own decisions; closed-loop
feedback is a stated limitation.

Policies
--------
edge_only            every task runs on its edge node
cloud_only           every task goes to the cloud
local_first          data-generating policy: local up to a utilisation threshold,
                     overflow to the parent fog, then to the cloud (reacts within
                     the interval, i.e. it observes the actual arrivals)
load_aware_fog       after Hassan et al. (PeerJ CS 2024): IoT tasks are sent to the
                     fog layer and each edge node is assigned to the currently
                     least-loaded fog node relative to its capacity; projected
                     fog utilisation above the threshold overflows to the cloud
local_first_load_aware  local-first at the edge, overflow balanced across all fog
                     nodes by current relative load (load-aware fog allocation
                     combined with local processing)
proactive[<info>]    forecast-informed local-first (see PolicyRunner.proactive):
                     predicted tier costs (latency_ms + w * energy_J) set how early
                     the edge offloads and whether overflow goes to fog or cloud;
                     predicted fog free CPU caps the fog share. <info> is the source of
                     the prediction: persistence (current values), any trained
                     forecaster, or oracle (the true next-interval values).
Only the information differs between proactive variants, so comparing them with
proactive[persistence] isolates the value of forecasting.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .emulator import EFCEmulator


def _get(row: Dict[str, float], key: str) -> float:
    return float(row[key])


class PolicyRunner:
    def __init__(self, emu: EFCEmulator, logged: pd.DataFrame, pcfg: dict):
        self.emu, self.log, self.p = emu, logged, pcfg
        self.thr_e = emu.e["policy"]["edge_threshold"]
        self.thr_f = emu.e["policy"]["fog_threshold"]

    # -- simple policies ------------------------------------------------
    def edge_only(self, t):
        return np.tile([1.0, 0, 0], (self.emu.n_edge, 1)), None

    def cloud_only(self, t):
        return np.tile([0, 0, 1.0], (self.emu.n_edge, 1)), None

    def local_first(self, t):
        return self.emu.local_first_fractions(t + 1), None

    def load_aware_fog(self, t):
        emu = self.emu
        demand = emu.cycles[t]                                   # observed at decision time
        load = emu.fog_bg[t] * emu.fog_cap                       # current fog load (G cycles)
        fmap = np.zeros(emu.n_edge, int)
        frac = np.zeros((emu.n_edge, 3))
        for i in np.argsort(-demand):
            j = int(np.argmin((load + demand[i]) / emu.fog_cap))
            fmap[i] = j
            room = max(self.thr_f * emu.fog_cap[j] - load[j], 0.0)
            to_fog = min(1.0, room / max(demand[i], 1e-9))
            frac[i] = [0.0, to_fog, 1 - to_fog]
            load[j] += to_fog * demand[i]
        return frac, fmap

    def local_first_load_aware(self, t):
        """Local-first at the edge; the overflow is balanced over ALL fog nodes
        (least relative load first) instead of only the parent fog node."""
        emu, k = self.emu, t + 1
        cyc = emu.cycles[k]
        avail_e = np.clip(self.thr_e - emu.edge_bg[k], 0, None) * emu.edge_cap
        fe = np.where(cyc > 0, np.minimum(1.0, avail_e / np.maximum(cyc, 1e-9)), 1.0)
        rem = (1 - fe) * cyc
        load = emu.fog_bg[t] * emu.fog_cap                       # fog load known at decision time
        fmap = emu.parent.copy()
        frac = np.stack([fe, np.zeros_like(fe), np.zeros_like(fe)], 1)
        for i in np.argsort(-rem):
            if rem[i] <= 0:
                continue
            j = int(np.argmin((load + rem[i]) / emu.fog_cap))
            fmap[i] = j
            room = max(self.thr_f * emu.fog_cap[j] - load[j], 0.0)
            to_fog = min(1.0, room / rem[i])
            frac[i, 1], frac[i, 2] = (1 - fe[i]) * to_fog, (1 - fe[i]) * (1 - to_fog)
            load[j] += to_fog * rem[i]
        return frac, fmap

    # -- forecast-informed --------------------------------------------
    def proactive(self, t, pred: Dict[str, float]):
        """Local-first with forecast-driven adaptation for interval t+1:
        (a) if the predicted edge probe latency exceeds the predicted fog cost, the edge
            threshold drops to ``proactive_low_threshold`` (offload earlier);
        (b) overflow goes to fog only if predicted fog cost <= predicted cloud cost, and
            only up to the PREDICTED fog free CPU minus a safety margin; the rest to cloud.
        Local overflow itself is decided in real time, exactly as in local-first."""
        emu, k = self.emu, t + 1
        w = self.p["energy_weight_ms_per_j"]
        cost_e = pred["edge_latency_ms"] + w * pred["edge_energy_j"]
        cost_f = pred["fog_latency_ms"] + w * pred["fog_energy_j"]
        cost_c = pred["cloud_latency_ms"] + w * pred["cloud_energy_j"]
        thr = self.thr_e if cost_e <= cost_f else self.p.get("proactive_low_threshold", 0.5)
        cyc = emu.cycles[k]
        avail_e = np.clip(thr - emu.edge_bg[k], 0, None) * emu.edge_cap
        fe = np.where(cyc > 0, np.minimum(1.0, avail_e / np.maximum(cyc, 1e-9)), 1.0)
        rem = (1 - fe) * cyc
        offered = np.bincount(emu.parent, weights=rem, minlength=emu.n_fog)
        if cost_f <= cost_c:
            free_f = max(pred["fog_free_cpu"] - self.p["capacity_margin"], 0.0)
            avail_f = free_f * emu.fog_cap
            r = np.where(offered > 0, 1 - np.minimum(1.0, avail_f / np.maximum(offered, 1e-9)), 0.0)
        else:
            r = np.ones(emu.n_fog)
        rj = r[emu.parent]
        return np.stack([fe, (1 - fe) * (1 - rj), (1 - fe) * rj], 1), None


def run_policy(runner: PolicyRunner, policy: str, t_list: np.ndarray, preds: Optional[np.ndarray] = None,
               target_cols: Optional[List[str]] = None, k_tasks: int = 200) -> Dict:
    emu = runner.emu
    tot_tasks = viol = lat_sum = energy = 0.0
    shares = np.zeros(3)
    lat_samples, lat_w = [], []
    for n, t in enumerate(t_list):
        if t + 1 >= emu.n:
            break
        if policy.startswith("proactive"):
            pred = dict(zip(target_cols, preds[n]))
            frac, fmap = runner.proactive(t, pred)
        else:
            frac, fmap = getattr(runner, policy)(t)
        r = emu.evaluate(t + 1, frac, k_tasks=k_tasks, fog_map=fmap)["tasks"]
        nt = r["tasks"]
        tot_tasks += nt
        viol += r["violation_rate"] * nt
        lat_sum += r["mean_latency_ms"] * nt
        energy += r["energy_j"]
        shares += np.asarray(r["share"]) * nt
        ls, lw = r["lat_samples_ms"]
        lat_samples.append(ls.ravel())
        lat_w.append(np.broadcast_to(lw, ls.shape).ravel())
    ls, lw = np.concatenate(lat_samples), np.concatenate(lat_w)
    o = np.argsort(ls)
    cw = np.cumsum(lw[o]) / max(lw.sum(), 1e-9)
    p95 = float(ls[o][np.searchsorted(cw, 0.95)])
    p50 = float(ls[o][np.searchsorted(cw, 0.50)])
    return {"policy": policy, "tasks": tot_tasks, "violation_rate": viol / max(tot_tasks, 1),
            "median_latency_ms": p50,
            "mean_latency_ms": lat_sum / max(tot_tasks, 1), "p95_latency_ms": p95,
            "energy_kj": energy / 1e3, "energy_j_per_task": energy / max(tot_tasks, 1),
            "share_edge": shares[0] / max(tot_tasks, 1), "share_fog": shares[1] / max(tot_tasks, 1),
            "share_cloud": shares[2] / max(tot_tasks, 1)}
