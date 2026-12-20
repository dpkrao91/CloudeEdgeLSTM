"""Trace-driven edge-fog-cloud emulator.

Builds the forecasting dataset and evaluates placement decisions with the
same equations. Every constant comes from ``configs/default.yaml``
(section ``emulator``).

Tier mapping
------------
* cloud background load  <- Google cluster trace 2019 (data-centre mean CPU / memory)
* fog background load    <- Azure public VM trace v2 2019 (total CPU / assigned memory)
* edge tier              <- emulated IoT task arrivals (non-homogeneous Poisson with
                            diurnal / weekly profile and Markov-modulated bursts)
The traces come from different providers and periods; they are aligned on their
relative time index. Their background loads are therefore *not* physically coupled;
cross-tier coupling in the emulator comes only from the offloading of edge tasks.

Per interval t the emulator reports, for every tier tau in {edge, fog, cloud}:
  free_cpu, free_mem, free_bw   fractions in [0, 1] (edge / fog: mean over nodes)
  power_w                       measured tier power, linear model
                                P = sum_nodes (P_idle + (P_max - P_idle) * u)
  latency_ms                    PROBE latency: latency of one *unit task* if it were
                                placed at tau in interval t (simulated counterfactual)
  energy_j                      PROBE energy: energy (J) of that unit task at tau
and three demand features: total arrival rate (tasks/s), mean cycles per task
(G cycles) and mean input size (KB).

Unit task: ``emulator.unit_task`` (0.1 G cycles, 200 KB in, 10 KB out, 100 ms deadline).

Probe latency (seconds), originating at edge node i:
  edge : Wq(u_e,i) + c/f_e + backlog_e,i
  fog  : rtt_ef + (in+out)/B_free(edge uplink i) + Wq(u_f,j) + c/f_f + backlog_f,j
  cloud: rtt_ef + rtt_fc + in/B_free(edge uplink i) + in/B_free(fog uplink j)
         + out/B_free(edge uplink i) + Wq(u_c) + c/f_c
with Wq the M/M/k (Erlang-C) waiting time at the tier's utilisation and
backlog = max(0, demand_util - 1) * interval / 2 (fluid approximation of work
carried into the next interval when demand exceeds capacity).

Probe energy (J):
  edge : (P_max - P_idle)/cores * c/f_e
  fog  : P_radio * t_tx + (P_max_j - P_idle_j)/cores_j * c/f_f
  cloud: P_radio * t_tx + PUE * (P_max - P_idle)/cores * c/f_c
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .traces import background_series, load_trace

TIERS = ("edge", "fog", "cloud")
TIER_METRICS = ("free_cpu", "free_mem", "free_bw", "latency_ms", "energy_j", "power_w")
DEMAND_COLS = ("demand_rate", "demand_cycles_g", "demand_kb")


def feature_columns():
    cols = [f"{t}_{m}" for t in TIERS for m in TIER_METRICS]
    return cols + list(DEMAND_COLS)


def erlang_c_wait(rho: np.ndarray, c: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Mean waiting time of M/M/c with utilisation rho (<1), c servers, rate mu per server."""
    rho = np.clip(rho, 1e-6, 0.98)
    c = np.asarray(c, dtype=float) * np.ones_like(rho)
    a = rho * c                                    # offered load in Erlangs
    # Erlang C via the stable Erlang-B recursion
    out = np.empty_like(rho)
    flat_a, flat_c, flat_r = a.ravel(), c.ravel(), rho.ravel()
    res = out.ravel()
    for k in range(flat_a.size):
        b = 1.0
        for m in range(1, int(flat_c[k]) + 1):
            b = flat_a[k] * b / (m + flat_a[k] * b)
        r = flat_r[k]
        res[k] = b / (1.0 - r + r * b)
    pw = out.reshape(rho.shape)
    return pw / (c * mu * (1.0 - rho))


@dataclass
class Scenario:
    arrival_mult: float = 1.0
    fog_cores: Optional[list] = None


class EFCEmulator:
    def __init__(self, cfg: dict, seed: int, interval_s: Optional[int] = None,
                 days: Optional[int] = None, scenario: Optional[Scenario] = None):
        self.cfg = cfg
        e = cfg["emulator"]
        self.e = e
        self.seed = seed
        self.dt = float(interval_s or e["interval_s"])
        self.days = days or e["days"]
        self.n = int(self.days * 86400 / self.dt)
        self.sc = scenario or Scenario()
        self.rng = np.random.default_rng(seed)
        self.sources = {}
        self._build_topology()
        self._build_backgrounds()
        self._build_exogenous()

    # ------------------------------------------------------------------
    def _build_topology(self):
        e = self.e
        self.n_edge = e["topology"]["n_edge"]
        self.n_fog = e["topology"]["n_fog"]
        self.parent = np.asarray(e["topology"]["edge_to_fog"])
        f = e["fog"]
        self.fog_cores = np.asarray(self.sc.fog_cores or f["cores"], dtype=float)
        scale = self.fog_cores / np.asarray(f["cores"], dtype=float)
        self.fog_pidle = np.asarray(f["p_idle_w"], dtype=float) * scale
        self.fog_pmax = np.asarray(f["p_max_w"], dtype=float) * scale
        self.edge_cap = e["edge"]["cores"] * e["edge"]["ghz"] * self.dt          # G cycles / interval
        self.fog_cap = self.fog_cores * f["ghz"] * self.dt
        c = e["cloud"]
        self.cloud_cap = c["servers"] * c["cores_per_server"] * c["ghz"] * self.dt

    def _resample(self, z300: np.ndarray) -> np.ndarray:
        """Bring a 300-s signal to the emulator grid (linear interpolation if finer)."""
        n300 = min(int(math.ceil(self.n * self.dt / 300.0)), len(z300))
        if len(z300) < n300:
            raise ValueError(f"trace has {len(z300)} rows, need {n300} for {self.days} days")
        z300 = z300[:n300]
        if self.dt == 300:
            return z300[: self.n]
        t_new = np.minimum(np.arange(self.n) * self.dt / 300.0, n300 - 1)
        return np.interp(t_new, np.arange(n300), z300)

    def _build_backgrounds(self):
        e = self.e
        fog_df = load_trace(self.cfg, e["fog"]["background_from"])
        cld_df = load_trace(self.cfg, e["cloud"]["background_from"])
        # use the longest span covered by BOTH traces (the Google 2019 file may hold < 30 days)
        avail300 = min(len(fog_df), len(cld_df))
        avail_days = avail300 * 300 / 86400.0
        if self.days > avail_days:
            print(f"[emulator] requested {self.days} days but traces cover {avail_days:.2f} days "
                  f"(fog {len(fog_df)} rows, cloud {len(cld_df)} rows at 300 s); using {avail_days:.2f} days")
            self.days = avail_days
            self.n = int(avail300 * 300 // self.dt)
        self.trace_rows = {"fog": len(fog_df), "cloud": len(cld_df)}
        n_train300 = int(avail300 * (1 - self.cfg["data"]["test_fraction"]))
        self.sources = {"fog": fog_df.attrs.get("source"), "cloud": cld_df.attrs.get("source")}
        fz = background_series(fog_df, e["fog"]["background_from"], n_train300)
        cz = background_series(cld_df, e["cloud"]["background_from"], n_train300)
        self.z_fog_cpu, self.z_fog_mem = self._resample(fz["cpu"]), self._resample(fz["mem"])
        self.z_cld_cpu, self.z_cld_mem = self._resample(cz["cpu"]), self._resample(cz["mem"])

    def _ar1(self, mean, phi, sd, size):
        x = np.empty(size)
        x[0] = mean
        eps = self.rng.standard_normal(size) * sd
        for t in range(1, size):
            x[t] = mean + phi * (x[t - 1] - mean) + eps[t]
        return np.clip(x, 0.0, 0.95)

    def _ar1_free(self, phi, sd, size):
        x = np.zeros(size)
        eps = self.rng.standard_normal(size) * sd
        for t in range(1, size):
            x[t] = phi * x[t - 1] + eps[t]
        return x

    def _build_exogenous(self):
        e, a, rng, n = self.e, self.e["arrivals"], self.rng, self.n
        t_s = np.arange(n) * self.dt
        scale = np.exp(rng.normal(0, a["node_scale_sd"], self.n_edge))
        phase = rng.normal(0, 0.3, self.n_edge)
        day = -np.cos(2 * np.pi * t_s[:, None] / 86400.0 + phase[None, :])   # trough at night
        week = np.sin(2 * np.pi * t_s[:, None] / (7 * 86400.0))
        rate = a["base_rate"] * scale[None, :] * (1 + a["daily_amp"] * day + a["weekly_amp"] * week)
        # Markov-modulated bursts (transition probs defined per 300 s)
        p_on = 1 - (1 - a["burst_p_on"]) ** (self.dt / 300)
        p_off = 1 - (1 - a["burst_p_off"]) ** (self.dt / 300)
        burst = np.ones((n, self.n_edge))
        state = np.zeros(self.n_edge, bool)
        mult = np.ones(self.n_edge)
        for t in range(n):
            start = (~state) & (rng.random(self.n_edge) < p_on)
            stop = state & (rng.random(self.n_edge) < p_off)
            mult = np.where(start, rng.uniform(*a["burst_mult"], self.n_edge), mult)
            state = (state | start) & ~stop
            burst[t] = np.where(state, mult, 1.0)
        rate = np.clip(rate * burst * self.sc.arrival_mult, 0.01, None)
        self.rate = rate
        self.count = rng.poisson(rate * self.dt).astype(float)                 # tasks per node
        # slowly drifting task mix (shared by all nodes): scales mean cycles and size
        mix = np.exp(self._ar1_free(a.get("mix_phi", 0.98), a.get("mix_sd", 0.04), n))
        cm, ccv = a["cycles_mean_g"] * mix[:, None], a["cycles_cv"]
        sm, scv = a["size_mean_kb"] * np.sqrt(mix)[:, None], a["size_cv"]
        # sum of N log-normal task demands ~ Normal(N m, sqrt(N) m cv)   (CLT)
        self.cycles = np.clip(self.count * cm + np.sqrt(self.count) * cm * ccv * rng.standard_normal(self.count.shape), 0, None)
        self.kbytes = np.clip(self.count * sm + np.sqrt(self.count) * sm * scv * rng.standard_normal(self.count.shape), 0, None)
        # backgrounds per node
        f, c = e["fog"], e["cloud"]
        node_off = rng.normal(0, 0.05, self.n_fog)
        ar = np.stack([self._ar1(0, 0.9, 0.015, n) for _ in range(self.n_fog)], 1)
        self.fog_bg = np.clip(f["background_util_min"] + f["background_util_span"] * self.z_fog_cpu[:, None]
                              + node_off[None, :] + ar, 0.0, 0.95)
        self.cloud_bg = np.clip(c["background_util_min"] + c["background_util_span"] * self.z_cld_cpu, 0, 0.95)
        self.edge_bg = np.clip(e["edge"]["background_util"] + 0.01 * rng.standard_normal((n, self.n_edge)), 0, 0.5)
        self.fog_bw_bg = np.stack([self._ar1(f["bw_background_mean"], f["bw_background_phi"],
                                             f["bw_background_sd"], n) for _ in range(self.n_fog)], 1)
        self.cloud_bw_bg = self._ar1(c["bw_background_mean"], c["bw_background_phi"], c["bw_background_sd"], n)
        nz = e["noise"]
        self.lat_noise = np.exp(rng.normal(0, nz["latency_lognormal_sd"], (n, 3)))
        self.en_noise = np.exp(rng.normal(0, nz["energy_lognormal_sd"], (n, 3)))
        self.util_noise = rng.normal(0, nz["util_sd"], (n, 9))

    # ------------------------------------------------------------------
    def local_first_fractions(self, t: int) -> np.ndarray:
        """Data-generating policy: keep work local up to a threshold, overflow upwards."""
        p = self.e["policy"]
        cyc = self.cycles[t]
        avail_e = np.clip(p["edge_threshold"] - self.edge_bg[t], 0, None) * self.edge_cap
        fe = np.where(cyc > 0, np.minimum(1.0, avail_e / np.maximum(cyc, 1e-9)), 1.0)
        rem = (1 - fe) * cyc
        offered = np.bincount(self.parent, weights=rem, minlength=self.n_fog)
        avail_f = np.clip(p["fog_threshold"] - self.fog_bg[t], 0, None) * self.fog_cap
        r = np.where(offered > 0, 1 - np.minimum(1.0, avail_f / np.maximum(offered, 1e-9)), 0.0)
        rj = r[self.parent]
        return np.stack([fe, (1 - fe) * (1 - rj), (1 - fe) * rj], 1)

    def _state(self, t: int, frac: np.ndarray, task_metrics: bool = False,
               k_tasks: int = 200) -> Dict[str, np.ndarray]:
        e, dt = self.e, self.dt
        E, F, C = e["edge"], e["fog"], e["cloud"]
        u = self.e["unit_task"]
        cyc, kb, cnt = self.cycles[t], self.kbytes[t], self.count[t]
        fe, ff, fc = frac[:, 0], frac[:, 1], frac[:, 2]
        # ---- compute utilisation (demand / capacity) -----------------
        ue_dem = self.edge_bg[t] + fe * cyc / self.edge_cap
        fog_cyc = np.bincount(self.parent, weights=ff * cyc, minlength=self.n_fog)
        uf_dem = self.fog_bg[t] + fog_cyc / self.fog_cap
        cloud_cyc = float((fc * cyc).sum())
        uc_dem = self.cloud_bg[t] + cloud_cyc / self.cloud_cap
        ue, uf, uc = np.minimum(ue_dem, 1.0), np.minimum(uf_dem, 1.0), min(uc_dem, 1.0)
        # ---- bandwidth ----------------------------------------------
        up_bits = (ff + fc) * kb * 8e3                                  # bits per node per interval
        edge_bw_used = up_bits / dt / (E["uplink_mbps"] * 1e6)
        cloud_bits_f = np.bincount(self.parent, weights=fc * kb * 8e3, minlength=self.n_fog)
        fog_bw_used = self.fog_bw_bg[t] + cloud_bits_f / dt / (F["uplink_mbps"] * 1e6)
        cloud_bw_used = self.cloud_bw_bg[t] + cloud_bits_f.sum() / dt / (C["ingress_gbps"] * 1e9)
        free_bw_e = np.clip(1 - edge_bw_used, 0.01, 1)
        free_bw_f = np.clip(1 - fog_bw_used, 0.01, 1)
        free_bw_c = float(np.clip(1 - cloud_bw_used, 0.01, 1))
        # ---- memory --------------------------------------------------
        mem_e = np.clip(E["mem_base"] + E["mem_per_util"] * (ue - self.edge_bg[t]), 0, 1)
        mem_f = np.clip(F["mem_base"] + F["mem_span"] * self.z_fog_mem[t] + 0.2 * (uf - self.fog_bg[t]), 0, 1)
        mem_c = float(np.clip(0.25 + 0.45 * self.z_cld_mem[t] + 0.1 * (uc - self.cloud_bg[t]), 0, 1))
        # ---- power ---------------------------------------------------
        p_e = float((E["p_idle_w"] + (E["p_max_w"] - E["p_idle_w"]) * ue).sum())
        p_f = float((self.fog_pidle + (self.fog_pmax - self.fog_pidle) * uf).sum())
        p_c = float(C["servers"] * (C["p_idle_w"] + (C["p_max_w"] - C["p_idle_w"]) * uc) * C["pue"])
        # ---- probe latency / energy -----------------------------------
        mean_c = max(float(cyc.sum() / max(cnt.sum(), 1)), 1e-3)          # G cycles per task
        lat, en = self._probe(u["cycles_g"], u["input_kb"], u["output_kb"], ue, ue_dem, uf, uf_dem, uc, uc_dem,
                              free_bw_e, free_bw_f, mean_c)
        lat_t = np.array([lat[0].mean(), lat[1].mean(), lat[2].mean()]) * 1e3 * self.lat_noise[t]
        en_t = np.array([en[0].mean(), en[1].mean(), en[2].mean()]) * self.en_noise[t]
        nz = self.util_noise[t]
        row = {
            "edge_free_cpu": 1 - ue.mean() + nz[0], "edge_free_mem": 1 - mem_e.mean() + nz[1],
            "edge_free_bw": free_bw_e.mean() + nz[2], "edge_latency_ms": lat_t[0],
            "edge_energy_j": en_t[0], "edge_power_w": p_e,
            "fog_free_cpu": 1 - uf.mean() + nz[3], "fog_free_mem": 1 - mem_f.mean() + nz[4],
            "fog_free_bw": free_bw_f.mean() + nz[5], "fog_latency_ms": lat_t[1],
            "fog_energy_j": en_t[1], "fog_power_w": p_f,
            "cloud_free_cpu": 1 - uc + nz[6], "cloud_free_mem": 1 - mem_c + nz[7],
            "cloud_free_bw": free_bw_c + nz[8], "cloud_latency_ms": lat_t[2],
            "cloud_energy_j": en_t[2], "cloud_power_w": p_c,
            "demand_rate": float(cnt.sum() / dt), "demand_cycles_g": mean_c,
            "demand_kb": float(kb.sum() / max(cnt.sum(), 1)),
        }
        for k in ("edge_free_cpu", "edge_free_mem", "edge_free_bw", "fog_free_cpu", "fog_free_mem",
                  "fog_free_bw", "cloud_free_cpu", "cloud_free_mem", "cloud_free_bw"):
            row[k] = float(np.clip(row[k], 0.0, 1.0))
        out = {"row": row}
        if task_metrics:
            out["tasks"] = self._task_metrics(t, frac, ue, ue_dem, uf, uf_dem, uc, uc_dem,
                                              free_bw_e, free_bw_f, mean_c, k_tasks)
        return out

    def _probe(self, c_g, in_kb, out_kb, ue, ue_dem, uf, uf_dem, uc, uc_dem, free_bw_e, free_bw_f, mean_c):
        """Latency (s) and energy (J) of a task with demand c_g / in_kb / out_kb at each tier,
        for every edge node (arrays over nodes; c_g etc. may be arrays broadcastable over nodes)."""
        e, dt = self.e, self.dt
        E, F, C = e["edge"], e["fog"], e["cloud"]
        j = self.parent
        be = np.maximum(free_bw_e, 0.02) * E["uplink_mbps"] * 1e6
        bf = np.maximum(free_bw_f[j], 0.02) * F["uplink_mbps"] * 1e6
        t_in_e = in_kb * 8e3 / be
        t_out_e = out_kb * 8e3 / be
        t_in_f = in_kb * 8e3 / bf
        mu_e = E["ghz"] / mean_c
        mu_f = F["ghz"] / mean_c
        mu_c = C["ghz"] / mean_c
        back_e = np.maximum(ue_dem - 1, 0) * dt / 2
        back_f = (np.maximum(uf_dem - 1, 0) * dt / 2)[j]
        back_c = max(uc_dem - 1, 0) * dt / 2
        wq_e = erlang_c_wait(np.asarray(ue), np.full(self.n_edge, E["cores"]), mu_e)
        wq_f_node = erlang_c_wait(np.asarray(uf), self.fog_cores, mu_f)
        wq_c = float(erlang_c_wait(np.array([uc]), np.array([C["cores_per_server"]]), mu_c)[0])
        s_e, s_f, s_c = c_g / E["ghz"], c_g / F["ghz"], c_g / C["ghz"]
        lat_e = wq_e + s_e + back_e
        lat_f = F["rtt_ms"] / 1e3 + getattr(self, "_extra_rtt", 0.0) + t_in_e + t_out_e + wq_f_node[j] + s_f + back_f
        lat_c = (F["rtt_ms"] + C["rtt_ms"]) / 1e3 + t_in_e + t_in_f + t_out_e + wq_c + s_c + back_c
        pdyn_e = (E["p_max_w"] - E["p_idle_w"]) / E["cores"]
        pdyn_f = ((self.fog_pmax - self.fog_pidle) / self.fog_cores)[j]
        pdyn_c = C["pue"] * (C["p_max_w"] - C["p_idle_w"]) / C["cores_per_server"]
        en_e = pdyn_e * s_e * np.ones(self.n_edge)
        en_f = E["radio_tx_w"] * (t_in_e) + pdyn_f * s_f
        en_c = E["radio_tx_w"] * (t_in_e) + pdyn_c * s_c
        return (lat_e, lat_f, lat_c), (en_e, en_f, en_c)

    def _task_metrics(self, t, frac, ue, ue_dem, uf, uf_dem, uc, uc_dem, free_bw_e, free_bw_f, mean_c, k):
        """Sample k tasks per edge node and tier; return deadline-violation rate, latency and energy."""
        a = self.e["arrivals"]
        rng = np.random.default_rng(self.seed * 100003 + t)
        def lognorm(mean, cv, size):
            s2 = math.log(1 + cv ** 2)
            return rng.lognormal(math.log(mean) - s2 / 2, math.sqrt(s2), size)
        kk = max(1, k // self.n_edge)
        c = lognorm(a["cycles_mean_g"], a["cycles_cv"], (kk, self.n_edge))
        b = lognorm(a["size_mean_kb"], a["size_cv"], (kk, self.n_edge))
        d = rng.uniform(*a["deadline_ms"], (kk, self.n_edge)) / 1e3
        lats, ens = [], []
        for i in range(kk):
            (le, lf, lc), (ee, ef, ec) = self._probe(c[i], b[i], self.e["unit_task"]["output_kb"], ue, ue_dem,
                                                     uf, uf_dem, uc, uc_dem, free_bw_e, free_bw_f, mean_c)
            lats.append(np.stack([le, lf, lc], 1))                     # (nodes, 3)
            ens.append(np.stack([ee, ef, ec], 1))
        lats, ens = np.stack(lats), np.stack(ens)                       # (kk, nodes, 3)
        w = frac[None, :, :] * self.count[t][None, :, None]             # tasks per node per tier
        viol = (lats > d[:, :, None]).astype(float)
        tot = w.sum() * kk
        return {
            "tasks": float(self.count[t].sum()),
            "violation_rate": float((viol * w).sum() / max(tot, 1e-9)),
            "mean_latency_ms": float((lats * w).sum() / max(tot, 1e-9) * 1e3),
            "lat_samples_ms": (lats * 1e3, w),
            "energy_j": float((ens * w).sum() / kk),                   # total task energy in interval
            "share": [float((frac[:, i] * self.count[t]).sum() / max(self.count[t].sum(), 1)) for i in range(3)],
        }

    # ------------------------------------------------------------------
    def generate(self) -> pd.DataFrame:
        rows = [self._state(t, self.local_first_fractions(t))["row"] for t in range(self.n)]
        df = pd.DataFrame(rows, columns=feature_columns())
        ts = pd.Timestamp(self.e["start_time"]) + pd.to_timedelta(np.arange(self.n) * self.dt, unit="s")
        df.insert(0, "timestamp", ts)
        return df

    def evaluate(self, t: int, frac: np.ndarray, k_tasks: int = 200, fog_map: Optional[np.ndarray] = None) -> Dict:
        """Apply placement fractions (n_edge x [edge, fog, cloud]) to the arrivals of interval t.
        ``fog_map`` optionally routes each edge node's fog share to another fog node."""
        home = self.parent
        if fog_map is not None:
            self.parent = np.asarray(fog_map)
            self._extra_rtt = np.where(self.parent != home, 2.0, 0.0) / 1e3
        try:
            return self._state(t, frac, task_metrics=True, k_tasks=k_tasks)
        finally:
            self.parent = home
            self._extra_rtt = 0.0


def build_dataset(cfg: dict, seed: int, interval_s: Optional[int] = None, days: Optional[int] = None,
                  tag: str = "efc") -> str:
    """Generate (or reuse) the emulated dataset CSV for one workload seed; return its path."""
    dt = interval_s or cfg["emulator"]["interval_s"]
    days = days or cfg["emulator"]["days"]
    name = f"{tag}_dt{dt}_d{days}_seed{seed}"
    path = os.path.join(cfg["paths"]["data_dir"], name + ".csv")
    if os.path.exists(path):
        return path
    emu = EFCEmulator(cfg, seed, interval_s=dt, days=days)
    df = emu.generate()
    df.to_csv(path, index=False, float_format="%.6g")
    meta = {"seed": seed, "interval_s": dt, "days_requested": days, "days_used": emu.days, "rows": len(df),
            "trace_rows_300s": emu.trace_rows,
            "trace_sources": emu.sources, "emulator_config": cfg["emulator"],
            "columns": list(df.columns)}
    with open(path.replace(".csv", ".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)
    return path
