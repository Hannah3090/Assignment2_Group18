"""
Question 3 - Stochastic dynamic pricing (SDP) under preference uncertainty.

File layout
0. CONFIG                    -> all hyper-parameters, seeds and switches in one place
1. Data and scenarios        -> theta_{i,w};  l_ref = Lmax * rho_t ** theta  (assignment rule, Table 10)
2. Helper LPs                -> member best response, individual contract (I), centralized model (C) per scenario
3. Member KKT block          -> stationarity, complementary slackness (big-M), CORRECT dual objective
4. Parameterised SDP model   -> risk (E / CVaR), cap (penalty / chance), BB and IR (none / expectation / scenario)
5. Evaluation at fixed price -> members' optimal response (optimistic or neutral tie-breaking), in- and out-of-sample
6. Experiments: validation, model comparison (incl. step 1), N study, eps sweeps (with / without BB+IR),
                               robustness to uncertainty width and penalty level -> one summary file for the report
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import gurobipy as gp
from gurobipy import GRB

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------------------
# project root (folder containing src/ and data/)
# --------------------------------------------------------------------------------------
_here = Path(__file__).resolve().parent
PROJECT_ROOT = next((p for p in [_here, *_here.parents] if (p / "src").is_dir() and (p / "data").is_dir()), _here)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_community  # noqa: E402

# ======================================================================================
# 0. CONFIG
# ======================================================================================
PRESETS = {
    "fast": {"time_limit": 120, "time_limit_main": 300, "start_time_limit": 30},
    "full": {"time_limit": 300, "time_limit_main": 900, "start_time_limit": 60},
}

CONFIG = {
    "preset": "fast",          # "fast" | "full" | None
    "day": "d1",
    # --- uncertainty (profile, lo/hi = 0.8/1.2, mean = 1, kappa = 2 -> uniform)
    "theta_lo": 0.8, "theta_hi": 1.2, "theta_mean": 1.0, "theta_kappa": 2.0,
    "seed_in": 101,            # in-sample (nested sets: first N scenarios of one draw of size N_max)
    "seed_in_cv": 202,         # second in-sample draw, for cross-validating the N-study
    "seed_oos": 999,           # out-of-sample set shared by all models (common random numbers)
    "N_in": 5,                 # base stochastic model
    "N_sweep": [1, 3, 5, 10],  # accuracy-vs-performance study
    "N_study_cv": False,       # True -> repeat the N-study on the second in-sample draw
    "N_oos": 100,
    # --- prices
    "x_bounds": "auto",        # "auto" or (lo, hi)
    # --- requirements / variants
    "bb_tol": 1e-3,            # tolerance (DKK) on budget balance in expectation
    "soft_penalty": 100.0,     # DKK per DKK of BB/IR violation; None = hard constraints
    "cvar_alpha": 0.80,
    "cvar_lambda": 0.5,
    "cc_eps": 0.20,
    "cc_penalty": 1000.0,      # DKK per unit of probability above eps (soft chance constraint; None = hard)
    "eps_sweep": [0.0, 0.2, 0.4],
    "eps_noreq_N": 3,          # in-sample N of the eps sweep WITHOUT BB/IR
    "lambda_sweep": [0.0, 0.5, 1.0],
    # --- price robustness (evaluation only, no MILP)
    "unc_levels": [(0.9, 1.1), (0.8, 1.2), (0.6, 1.4)],
    "alpha_whatif": [5.0, 10.0, 20.0, 50.0],
    # --- solver
    "time_limit": 120,
    "time_limit_main": 300,
    "start_time_limit": 30,
    "mip_gap": 1e-3,
    "mip_gap_validation": 1e-5,
    "mip_focus": 1,
    "norel_time": 30,
    "threads": 0,
    # --- development
    "member_subset": None,
    "out_dir": "results/q3",
    "fig_dir": "figures",
    # --- sections
    "run_validation": True, "run_main": True, "run_N_study": True, "run_eps_study": True,
    "run_eps_noreq_study": True, "run_lambda_study": False, "run_robustness_study": True,
}

H = list(range(24))


# ======================================================================================
# 1. DATA AND SCENARIOS
# ======================================================================================
def build_base(com, cfg):
    """Converts data-loader objects into dicts. rho_t = l_ref / Lmax (capacity factor of the day)."""
    c = com.contract
    day = {
        "p_da": [float(v) for v in com.energy_price],
        "tau_imp": float(com.import_tariff),
        "tau_exp": float(com.export_tariff),
    }
    contract = {
        "beta": float(c.tariff_discount_ratio),
        "alpha": float(c.penalty_DKK_per_kWh),
        "cap": [float(v) for v in c.capacity_limit_kW],
    }
    members = []
    for m in com.members:
        Lmax = float(getattr(m, "load_max_kWh", 3.0) or 3.0)
        ref = np.array([float(v) for v in m.reference_load])
        d = {
            "id": m.consumer_id,
            "Lmax": Lmax,
            "rho": np.clip(ref / Lmax, 0.0, 1.0),
            "Delta": float(getattr(m, "max_hourly_deviation_kWh", 1.0) or 1.0),
            "c_L": float(m.linear_disutility),
            "has_pv": bool(m.has_pv),
            "pv_max": [float(v) for v in m.pv_available] if m.has_pv else [0.0] * 24,
            "c_pv": float(m.pv_marginal_cost) if m.has_pv else 0.0,
            "has_battery": bool(m.has_battery),
            "cap_ind": [float(v) for v in c.individual_capacity_limit_kW[m.consumer_id]],
        }
        if m.has_battery:
            d.update({
                "p_ch_max": float(m.battery_max_charge_kW),
                "p_dis_max": float(m.battery_max_discharge_kW),
                "s_min": 0.0,
                "s_max": float(m.battery_capacity_kWh),
                "s_init": float(m.battery_initial_soc_kWh),
                "eta_ch": float(m.battery_charging_efficiency),
                "eta_dis": float(m.battery_discharging_efficiency),
            })
        members.append(d)
    if cfg["member_subset"]:
        members = [m for m in members if m["id"] in cfg["member_subset"]]
    return members, contract, day


def draw_theta(n_members, n_scen, seed, lo, hi, mean, kappa):
    """theta_{i,s} = lo + (hi-lo) * Beta(a,b) with one independent stream per member."""
    if not np.isfinite(kappa):
        return np.full((n_scen, n_members), float(mean))
    mstd = float(np.clip((mean - lo) / (hi - lo), 1e-9, 1 - 1e-9))
    a, b = kappa * mstd, kappa * (1 - mstd)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n_members)]
    return np.column_stack([lo + (hi - lo) * rng.beta(a, b, size=n_scen) for rng in streams])


def scenarios_from_theta(members_base, theta, prob=None):
    """Assignment rule: l_ref = Lmax * rho**theta, E_min = sum_t l_ref."""
    n = theta.shape[0]
    prob = np.full(n, 1.0 / n) if prob is None else np.asarray(prob, float)
    scen = []
    for w in range(n):
        mem_w = []
        for i, mb in enumerate(members_base):
            th = float(theta[w, i])
            lref = mb["Lmax"] * np.power(mb["rho"], th)
            d = dict(mb)
            d.update({
                "theta": th,
                "l_ref": list(lref),
                "min_daily_energy": float(lref.sum()),
                "l_min": list(np.maximum(0.0, lref - mb["Delta"])),
                "l_max": list(np.minimum(mb["Lmax"], lref + mb["Delta"])),
            })
            mem_w.append(d)
        scen.append({"id": w, "prob": float(prob[w]), "theta": theta[w].copy(), "members": mem_w})
    return scen


def check_scenarios(scen, lo, hi):
    """Scenario consistency checks."""
    ok = True
    for sc in scen:
        for d in sc["members"]:
            lref, lmin, lmax = map(np.array, (d["l_ref"], d["l_min"], d["l_max"]))
            ok &= lo - 1e-12 <= d["theta"] <= hi + 1e-12
            ok &= bool(np.all(lmin <= lref + 1e-9) and np.all(lref <= lmax + 1e-9))
            ok &= abs(d["min_daily_energy"] - lref.sum()) < 1e-9
            ok &= d["min_daily_energy"] <= lmax.sum() + 1e-9
    return ok


# ======================================================================================
# 2. HELPER LPs
# ======================================================================================
def _new_model(name, cfg=None, mip=False):
    m = gp.Model(name)
    m.setParam("OutputFlag", 0)
    if mip and cfg is not None:
        m.setParam("TimeLimit", cfg["time_limit"])
        m.setParam("MIPGap", cfg["mip_gap"])
        if cfg.get("mip_focus") is not None:
            m.setParam("MIPFocus", cfg["mip_focus"])
        if cfg.get("norel_time"):
            m.setParam("NoRelHeurTime", cfg["norel_time"])
        if cfg.get("threads"):
            m.setParam("Threads", cfg["threads"])
    return m


def add_member_primal(m, d, tag):
    """Operational constraints of one member."""
    v = {"l": {}, "dev": {}, "g": {}, "pch": {}, "pdis": {}, "s": {}}
    for t in H:
        v["l"][t] = m.addVar(lb=d["l_min"][t], ub=d["l_max"][t], name=f"l_{tag}_{t}")
        v["dev"][t] = m.addVar(lb=0.0, name=f"dev_{tag}_{t}")
        v["g"][t] = m.addVar(lb=0.0, ub=d["pv_max"][t], name=f"g_{tag}_{t}") if d["has_pv"] else 0.0
        if d["has_battery"]:
            v["pch"][t] = m.addVar(lb=0.0, ub=d["p_ch_max"], name=f"pch_{tag}_{t}")
            v["pdis"][t] = m.addVar(lb=0.0, ub=d["p_dis_max"], name=f"pdis_{tag}_{t}")
            v["s"][t] = m.addVar(lb=d["s_min"], ub=d["s_max"], name=f"s_{tag}_{t}")
        else:
            v["pch"][t] = v["pdis"][t] = v["s"][t] = 0.0
    m.addConstr(gp.quicksum(v["l"][t] for t in H) >= d["min_daily_energy"])
    for t in H:
        m.addConstr(v["l"][t] - d["l_ref"][t] <= v["dev"][t])
        m.addConstr(d["l_ref"][t] - v["l"][t] <= v["dev"][t])
        if d["has_battery"]:
            prev = d["s_init"] if t == 0 else v["s"][t - 1]
            m.addConstr(v["s"][t] == prev + d["eta_ch"] * v["pch"][t] - v["pdis"][t] / d["eta_dis"])
    if d["has_battery"]:
        m.addConstr(v["s"][23] == d["s_init"])
    v["q"] = {t: v["l"][t] + v["pch"][t] - v["pdis"][t] - v["g"][t] for t in H}
    v["op"] = gp.quicksum(
        d["c_L"] * v["dev"][t] + (d["c_pv"] * v["g"][t] if d["has_pv"] else 0.0) for t in H
    )
    return v


def _val(e):
    return e.getValue() if hasattr(e, "getValue") else (e.X if hasattr(e, "X") else float(e))


def best_response_value(d, x):
    """Optimal cost of the member at prices x (lower-level LP)."""
    m = _new_model("BR")
    v = add_member_primal(m, d, "i")
    m.setObjective(gp.quicksum(x[t] * v["q"][t] for t in H) + v["op"], GRB.MINIMIZE)
    m.optimize()
    return float(m.ObjVal)


def individual_cost(d, contract, day):
    """Total member cost under the individual contract I (IR benchmark, per scenario)."""
    m = _new_model("I")
    v = add_member_primal(m, d, "i")
    pi = m.addVars(H, lb=0.0)
    pe = m.addVars(H, lb=0.0)
    ex = m.addVars(H, lb=0.0)
    b = contract["beta"]
    for t in H:
        m.addConstr(pi[t] - pe[t] == v["q"][t])
        m.addConstr(ex[t] >= pi[t] - d["cap_ind"][t])
    m.setObjective(
        gp.quicksum(
            day["p_da"][t] * (pi[t] - pe[t])
            + (1 - b) * (day["tau_imp"] * pi[t] + day["tau_exp"] * pe[t])
            + contract["alpha"] * ex[t]
            for t in H
        )
        + v["op"],
        GRB.MINIMIZE,
    )
    m.optimize()
    return float(m.ObjVal)


def dso_cost_expr(day, contract, Pi, Pe, Ex):
    b = contract["beta"]
    return gp.quicksum(
        day["p_da"][t] * (Pi[t] - Pe[t])
        + (1 - b) * (day["tau_imp"] * Pi[t] + day["tau_exp"] * Pe[t])
        + contract["alpha"] * Ex[t]
        for t in H
    )


def centralized_cost(members, contract, day, minimize_exceedance=False, return_exc=False):
    """Model C on one scenario = perfect information + direct control."""
    m = _new_model("C")
    vs = [add_member_primal(m, d, f"{k}") for k, d in enumerate(members)]
    Pi = m.addVars(H, lb=0.0)
    Pe = m.addVars(H, lb=0.0)
    Ex = m.addVars(H, lb=0.0)
    for t in H:
        m.addConstr(gp.quicksum(v["q"][t] for v in vs) == Pi[t] - Pe[t])
        m.addConstr(Ex[t] >= Pi[t] - contract["cap"][t])
    if minimize_exceedance:
        m.setObjective(gp.quicksum(Ex[t] for t in H), GRB.MINIMIZE)
        m.optimize()
        return float(m.ObjVal)
    m.setObjective(dso_cost_expr(day, contract, Pi, Pe, Ex) + gp.quicksum(v["op"] for v in vs), GRB.MINIMIZE)
    m.optimize()
    if return_exc:
        return float(m.ObjVal), float(sum(Ex[t].X for t in H))
    return float(m.ObjVal)


# ======================================================================================
# 3. MEMBER KKT BLOCK
# ======================================================================================
def price_bounds(cfg, contract, day):
    if cfg["x_bounds"] != "auto":
        return tuple(cfg["x_bounds"])
    b, a = contract["beta"], contract["alpha"]
    lo = min(p - (1 - b) * day["tau_exp"] for p in day["p_da"]) - 1.0
    hi = max(p + (1 - b) * day["tau_imp"] for p in day["p_da"]) + a
    return (math.floor(lo), math.ceil(hi))


def add_member_kkt(m, x, d, tag, xabs):
    """Adds KKT conditions of member d's problem at prices x and returns (primal_vars, dual_cost_expr)."""
    v = add_member_primal(m, d, tag)
    nb = [0]

    def B():
        nb[0] += 1
        return m.addVar(vtype=GRB.BINARY)

    def cs(slack, Mp, dual, Md):
        if Mp <= 1e-9:
            return
        z = B()
        m.addConstr(slack <= Mp * z)
        m.addConstr(dual <= Md * (1 - z))

    cL = d["c_L"]
    lref, lmin, lmax = d["l_ref"], d["l_min"], d["l_max"]
    maxdev = max(max(lr - lo, hi - lr) for lr, lo, hi in zip(lref, lmin, lmax))
    Md_load = 2 * xabs + 2 * cL + 1.0
    Md_E = xabs + cL + 1.0

    muE = m.addVar(lb=0.0, name=f"muE_{tag}")
    cs(gp.quicksum(v["l"][t] for t in H) - d["min_daily_energy"], sum(lmax) - d["min_daily_energy"], muE, Md_E)

    mp = {t: m.addVar(lb=0.0, ub=cL) for t in H}
    mn = {t: m.addVar(lb=0.0, ub=cL) for t in H}
    mlo = {t: m.addVar(lb=0.0) for t in H}
    mhi = {t: m.addVar(lb=0.0) for t in H}
    for t in H:
        m.addConstr(x[t] + mp[t] - mn[t] - mlo[t] + mhi[t] - muE == 0)
        m.addConstr(mp[t] + mn[t] <= cL)
        cs(v["dev"][t] - (v["l"][t] - lref[t]), 2 * maxdev, mp[t], cL)
        cs(v["dev"][t] - (lref[t] - v["l"][t]), 2 * maxdev, mn[t], cL)
        cs(v["dev"][t], maxdev, cL - mp[t] - mn[t], cL)
        cs(v["l"][t] - lmin[t], lmax[t] - lmin[t], mlo[t], Md_load)
        cs(lmax[t] - v["l"][t], lmax[t] - lmin[t], mhi[t], Md_load)
    dual = muE * d["min_daily_energy"] + gp.quicksum(
        -mp[t] * lref[t] + mn[t] * lref[t] + mlo[t] * lmin[t] - mhi[t] * lmax[t] for t in H
    )

    if d["has_pv"]:
        Md_pv = xabs + d["c_pv"] + 1.0
        for t in H:
            if d["pv_max"][t] <= 1e-9:
                continue
            g0 = m.addVar(lb=0.0)
            g1 = m.addVar(lb=0.0)
            m.addConstr(d["c_pv"] - x[t] - g0 + g1 == 0)
            cs(v["g"][t], d["pv_max"][t], g0, Md_pv)
            cs(d["pv_max"][t] - v["g"][t], d["pv_max"][t], g1, Md_pv)
            dual -= g1 * d["pv_max"][t]

    if d["has_battery"]:
        ec, ed, s0 = d["eta_ch"], d["eta_dis"], d["s_init"]
        Md_b = 3.0 * (xabs / min(ec, ed) + xabs) + 10.0
        lam = {t: m.addVar(lb=-GRB.INFINITY, name=f"lam_{tag}_{t}") for t in H}
        c0 = {t: m.addVar(lb=0.0) for t in H}
        c1 = {t: m.addVar(lb=0.0) for t in H}
        d0 = {t: m.addVar(lb=0.0) for t in H}
        d1 = {t: m.addVar(lb=0.0) for t in H}
        s0v = {t: m.addVar(lb=0.0) for t in H}
        s1v = {t: m.addVar(lb=0.0) for t in H}
        for t in H:
            m.addConstr(x[t] - ec * lam[t] - c0[t] + c1[t] == 0)
            m.addConstr(-x[t] + lam[t] / ed - d0[t] + d1[t] == 0)
            if t < 23:
                m.addConstr(lam[t] - lam[t + 1] - s0v[t] + s1v[t] == 0)
            m.addConstr(lam[t] <= Md_b)
            m.addConstr(lam[t] >= -Md_b)
            cs(v["pch"][t], d["p_ch_max"], c0[t], Md_b)
            cs(d["p_ch_max"] - v["pch"][t], d["p_ch_max"], c1[t], Md_b)
            cs(v["pdis"][t], d["p_dis_max"], d0[t], Md_b)
            cs(d["p_dis_max"] - v["pdis"][t], d["p_dis_max"], d1[t], Md_b)
            cs(v["s"][t] - d["s_min"], d["s_max"] - d["s_min"], s0v[t], 2 * Md_b)
            cs(d["s_max"] - v["s"][t], d["s_max"] - d["s_min"], s1v[t], 2 * Md_b)
        dual += (-lam[0] + lam[23] - s0v[23] + s1v[23]) * s0
        dual += gp.quicksum(
            -c1[t] * d["p_ch_max"] - d1[t] * d["p_dis_max"] + s0v[t] * d["s_min"] - s1v[t] * d["s_max"]
            for t in H
        )
    v["n_bin"] = nb[0]
    return v, dual


# ======================================================================================
# 4. PARAMETERISED SDP MODEL
# ======================================================================================
class SDP:
    """Stochastic dynamic pricing MILP with KKT lower-level equilibrium."""

    def __init__(
        self,
        scenarios,
        contract,
        day,
        cfg,
        name="SDP",
        bb="expectation",
        ir="expectation",
        ir_bench=None,
        risk_lambda=0.0,
        cvar_alpha=0.8,
        cap="penalty",
        eps=0.2,
        soft_penalty=None,
    ):
        self.sc, self.contract, self.day, self.cfg = scenarios, contract, day, cfg
        self.name, self.bb, self.ir, self.ir_bench = name, bb, ir, ir_bench
        self.lam, self.a, self.cap, self.eps, self.soft = risk_lambda, cvar_alpha, cap, eps, soft_penalty
        self.xlo, self.xhi = price_bounds(cfg, contract, day)
        self.m = _new_model(name, cfg, mip=True)
        self.time_limit = cfg["time_limit"]

    def set_limits(self, time_limit=None, mip_gap=None):
        if time_limit is not None:
            self.time_limit = time_limit
            self.m.setParam("TimeLimit", time_limit)
        if mip_gap is not None:
            self.m.setParam("MIPGap", mip_gap)
        return self

    def build(self):
        m, W = self.m, range(len(self.sc))
        xabs = max(abs(self.xlo), abs(self.xhi))
        self.x = {t: m.addVar(lb=self.xlo, ub=self.xhi, name=f"x_price[{t}]") for t in H}
        self.Pi, self.Pe, self.Ex, self.dso, self.op, self.phi = {}, {}, {}, {}, {}, {}
        self.psi, self.bill, self.mv, self.y = {}, {}, {}, {}
        n_bin = 0
        for w in W:
            mem = self.sc[w]["members"]
            Pi = {t: m.addVar(lb=0.0) for t in H}
            Pe = {t: m.addVar(lb=0.0) for t in H}
            Ex = {t: m.addVar(lb=0.0) for t in H}
            vs = []
            for i, d in enumerate(mem):
                v, dual = add_member_kkt(m, self.x, d, f"{w}_{i}", xabs)
                n_bin += v["n_bin"]
                vs.append(v)
                self.psi[w, i] = dual
                self.bill[w, i] = dual - v["op"]
            for t in H:
                m.addConstr(gp.quicksum(v["q"][t] for v in vs) == Pi[t] - Pe[t])
                m.addConstr(Ex[t] >= Pi[t] - self.contract["cap"][t])
            self.Pi[w], self.Pe[w], self.Ex[w], self.mv[w] = Pi, Pe, Ex, vs
            self.dso[w] = dso_cost_expr(self.day, self.contract, Pi, Pe, Ex)
            self.op[w] = gp.quicksum(v["op"] for v in vs)
            self.phi[w] = self.dso[w] + self.op[w]
            if self.cap == "chance":
                raw_mcap = sum(
                    max(0.0, sum(d["l_max"][t] + (d["p_ch_max"] if d["has_battery"] else 0.0) for d in mem)
                    - self.contract["cap"][t])
                    for t in H
                )
                Mcap = max(1.0, min(raw_mcap, 30.0))
                self.y[w] = m.addVar(vtype=GRB.BINARY, name=f"y_viol[{w}]")
                n_bin += 1
                m.addConstr(gp.quicksum(Ex[t] for t in H) <= Mcap * self.y[w])

        pi = [s["prob"] for s in self.sc]
        ids = [d["id"] for d in self.sc[0]["members"]]
        n_m = len(ids)
        soft_w = 1.0 if self.soft is None else float(self.soft)
        penalty_expr = 0.0
        slack = lambda: m.addVar(lb=0.0) if self.soft is not None else 0.0  # noqa: E731
        self.slacks = []

        if self.bb == "expectation":
            rev = gp.quicksum(pi[w] * gp.quicksum(self.bill[w, i] for i in range(n_m)) for w in W)
            cost = gp.quicksum(pi[w] * self.dso[w] for w in W)
            s_ = slack()
            self.slacks.append(("BB (expectation)", s_))
            m.addConstr(rev - cost <= self.cfg["bb_tol"] + s_)
            m.addConstr(rev - cost >= -self.cfg["bb_tol"] - s_)
            penalty_expr += soft_w * s_
        elif self.bb == "scenario":
            for w in W:
                s_ = slack()
                self.slacks.append((f"BB deficit w{w}", s_))
                m.addConstr(gp.quicksum(self.bill[w, i] for i in range(n_m)) >= self.dso[w] - s_)
                penalty_expr += soft_w * pi[w] * s_

        if self.ir != "none":
            assert self.ir_bench is not None
            for i in range(n_m):
                if self.ir == "expectation":
                    s_ = slack()
                    self.slacks.append((f"IR {ids[i]}", s_))
                    m.addConstr(
                        gp.quicksum(pi[w] * self.psi[w, i] for w in W)
                        <= sum(pi[w] * self.ir_bench[w][i] for w in W) + s_
                    )
                    penalty_expr += soft_w * s_
                else:
                    for w in W:
                        s_ = slack()
                        self.slacks.append((f"IR {ids[i]} w{w}", s_))
                        m.addConstr(self.psi[w, i] <= self.ir_bench[w][i] + s_)
                        penalty_expr += soft_w * pi[w] * s_

        if self.cap == "chance":
            cc_pen = self.cfg.get("cc_penalty")
            s_cc = m.addVar(lb=0.0) if cc_pen is not None else 0.0
            m.addConstr(gp.quicksum(pi[w] * self.y[w] for w in W) <= self.eps + s_cc)
            if cc_pen is not None:
                self.slacks.append(("CC prob. above eps", s_cc))
                penalty_expr += float(cc_pen) * s_cc

        exp_cost = gp.quicksum(pi[w] * self.phi[w] for w in W)
        obj = exp_cost
        if self.lam > 0:
            self.eta = m.addVar(lb=-GRB.INFINITY, name="eta_var")
            u = {w: m.addVar(lb=0.0) for w in W}
            for w in W:
                m.addConstr(u[w] >= self.phi[w] - self.eta)
            cvar_expr = self.eta + gp.quicksum(pi[w] * u[w] for w in W) / (1 - self.a)
            obj = (1 - self.lam) * exp_cost + self.lam * cvar_expr
        if self.slacks:
            obj = obj + penalty_expr

        m.setObjective(obj, GRB.MINIMIZE)
        m.update()
        self.size = {"vars": m.NumVars, "bin": m.NumBinVars, "constrs": m.NumConstrs}
        return self

    def solve(self, x_starts=None):
        t0 = time.perf_counter()
        self.start_used = 0
        x_starts = _as_candidates(x_starts)
        sols = []
        if x_starts:
            self.m.setParam("TimeLimit", self.cfg["start_time_limit"])
            for xs in x_starts:
                for t in H:
                    self.x[t].LB = self.x[t].UB = float(np.clip(xs[t], self.xlo, self.xhi))
                self.m.optimize()
                if self.m.SolCount > 0:
                    sols.append([v.X for v in self.m.getVars()])
            for t in H:
                self.x[t].LB, self.x[t].UB = self.xlo, self.xhi
            self.m.setParam("TimeLimit", self.time_limit)
            if sols:
                self.m.NumStart = len(sols)
                self.m.update()
                for k, vals in enumerate(sols):
                    self.m.setParam("StartNumber", k)
                    for v, val in zip(self.m.getVars(), vals):
                        v.Start = val
                self.start_used = len(sols)
        self.m.optimize()
        self.time = time.perf_counter() - t0
        st = self.m.Status
        self.status = {
            GRB.OPTIMAL: "optimal",
            GRB.TIME_LIMIT: "time_limit",
            GRB.INFEASIBLE: "infeasible",
            GRB.INF_OR_UNBD: "inf_or_unbd",
        }.get(st, f"status_{st}")
        if self.m.SolCount == 0:
            self.prices = None
            return None
        self.prices = [self.x[t].X for t in H]
        self.obj = float(self.m.ObjVal)
        self.gap = float(self.m.MIPGap) if self.m.IsMIP else 0.0
        return self.prices

    def in_sample_report(self):
        W, n_m = range(len(self.sc)), len(self.sc[0]["members"])
        phi = np.array([_val(self.phi[w]) for w in W])
        pi = np.array([s["prob"] for s in self.sc])
        sd_res, br_res = 0.0, 0.0
        for w in W:
            for i, d in enumerate(self.sc[w]["members"]):
                v = self.mv[w][i]
                prim = sum(self.prices[t] * _val(v["q"][t]) for t in H) + _val(v["op"])
                sd_res = max(sd_res, abs(_val(self.psi[w, i]) - prim))
                br_res = max(br_res, prim - best_response_value(d, self.prices))
        exc = np.array([sum(self.Ex[w][t].X for t in H) for w in W])
        bb = sum(pi[w] * (sum(_val(self.bill[w, i]) for i in range(n_m)) - _val(self.dso[w])) for w in W)
        return {
            "in_obj": self.obj,
            "in_exp_cost": float(pi @ phi),
            "in_cvar": cvar(phi, pi, self.a),
            "in_viol_freq": float(pi @ (exc > 1e-4)),
            "in_exp_exc": float(pi @ exc),
            "in_bb_surplus": float(bb),
            "sd_residual": sd_res,
            "br_residual": br_res,
            "slack_total": float(sum(_val(s) for k, s in self.slacks if not k.startswith("CC"))),
            "violated_requirements": [
                (k, round(_val(s), 3))
                for k, s in self.slacks
                if not isinstance(s, float) and _val(s) > 1e-3
            ],
        }


def _as_candidates(x):
    if x is None:
        return []
    if len(x) == 24 and all(isinstance(v, (int, float, np.floating)) for v in x):
        return [list(x)]
    return [list(c) for c in x if c is not None]


def cvar(costs, probs, alpha):
    costs, probs = np.asarray(costs, float), np.asarray(probs, float)
    best = math.inf
    for eta in costs:
        best = min(best, eta + float(probs @ np.maximum(costs - eta, 0.0)) / (1 - alpha))
    return best


# ======================================================================================
# 5. EVALUATION AT FIXED PRICES
# ======================================================================================
def evaluate(prices, scenarios, contract, day, ir_bench=None, tie="optimistic"):
    rows = []
    for w, sc in enumerate(scenarios):
        mem = sc["members"]
        vstar = [best_response_value(d, prices) for d in mem]
        m = _new_model("eval")
        vs = []
        for i, d in enumerate(mem):
            v = add_member_primal(m, d, f"{i}")
            cost_i = gp.quicksum(prices[t] * v["q"][t] for t in H) + v["op"]
            m.addConstr(cost_i <= vstar[i] + 1e-6 * (1 + abs(vstar[i])))
            vs.append(v)
        Pi = m.addVars(H, lb=0.0)
        Pe = m.addVars(H, lb=0.0)
        Ex = m.addVars(H, lb=0.0)
        for t in H:
            m.addConstr(gp.quicksum(v["q"][t] for v in vs) == Pi[t] - Pe[t])
            m.addConstr(Ex[t] >= Pi[t] - contract["cap"][t])
        if tie == "optimistic":
            m.setObjective(dso_cost_expr(day, contract, Pi, Pe, Ex) + gp.quicksum(v["op"] for v in vs), GRB.MINIMIZE)
        else:
            m.setObjective(
                gp.quicksum(v["dev"][t] for v in vs for t in H)
                + 1e-4 * (dso_cost_expr(day, contract, Pi, Pe, Ex)),
                GRB.MINIMIZE,
            )
        m.optimize()
        q = np.array([[_val(v["q"][t]) for t in H] for v in vs])
        qtot = q.sum(0)
        pim, pex = np.maximum(qtot, 0), np.maximum(-qtot, 0)
        exc = np.maximum(pim - np.array(contract["cap"]), 0)
        b = contract["beta"]
        dso = float(
            sum(
                day["p_da"][t] * (pim[t] - pex[t])
                + (1 - b) * (day["tau_imp"] * pim[t] + day["tau_exp"] * pex[t])
                + contract["alpha"] * exc[t]
                for t in H
            )
        )
        op = np.array([_val(v["op"]) for v in vs])
        bills = q @ np.array(prices)
        member_cost = bills + op
        r = {
            "social": dso + op.sum(),
            "dso": dso,
            "op": float(op.sum()),
            "exc": float(exc.sum()),
            "exc_hours": int((exc > 1e-4).sum()),
            "exc_max": float(exc.max()),
            "viol": int(exc.sum() > 1e-4),
            "bb_surplus": float(bills.sum() - dso),
            "net": qtot,
            "member_cost": member_cost,
        }
        if ir_bench is not None:
            iv = np.maximum(member_cost - np.array(ir_bench[w]), 0)
            r.update({"ir_viol_sum": float(iv.sum()), "ir_any": int((iv > 1e-3).any()), "ir_n": int((iv > 1e-3).sum())})
        rows.append(r)
    return rows


def summarize(rows, probs=None, alpha=0.9, ir_bench=None):
    c = np.array([r["social"] for r in rows])
    p = np.full(len(c), 1 / len(c)) if probs is None else np.asarray(probs)
    s = {
        "mean": float(p @ c),
        "std": float(np.sqrt(p @ (c - p @ c) ** 2)),
        "q90": float(np.quantile(c, 0.9)),
        "cvar90": cvar(c, p, alpha),
        "max": float(c.max()),
        "viol_freq": float(p @ np.array([r["viol"] for r in rows])),
        "exc_mean": float(p @ np.array([r["exc"] for r in rows])),
        "exc_max": float(max(r["exc_max"] for r in rows)),
        "bb_mean": float(p @ np.array([r["bb_surplus"] for r in rows])),
        "bb_deficit_freq": float(p @ (np.array([r["bb_surplus"] for r in rows]) < -1e-3)),
    }
    if "ir_any" in rows[0]:
        s["ir_any_freq"] = float(p @ np.array([r["ir_any"] for r in rows]))
        s["ir_viol_mean"] = float(p @ np.array([r["ir_viol_sum"] for r in rows]))
        if ir_bench is not None:
            mc = np.array([r["member_cost"] for r in rows])
            bench = np.array(ir_bench)
            s["ir_exp_members_violated"] = int(((p @ mc) - (p @ bench) > 1e-3).sum())
    return s


# ======================================================================================
# 6. EXPERIMENTS & REPORTING
# ======================================================================================
class _Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout

    def write(self, x):
        self.out.write(x)
        self.f.write(x)
        self.f.flush()

    def flush(self):
        self.out.flush()
        self.f.flush()


def run(cfg=CONFIG):
    t_run = time.perf_counter()
    cfg = {**cfg, **PRESETS.get(cfg.get("preset") or "", {})}
    out_dir = PROJECT_ROOT / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = PROJECT_ROOT / cfg["fig_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    tee = _Tee(out_dir / "q3_log.txt")
    sys.stdout = tee
    try:
        return _run(cfg, out_dir, fig_dir, t_run)
    finally:
        sys.stdout = tee.out
        tee.f.close()


def _run(cfg, out_dir, fig_dir, t_run):
    com = load_community("base", day=cfg["day"])
    base, contract, day = build_base(com, cfg)
    n_m = len(base)
    lo, hi, mu, ka = cfg["theta_lo"], cfg["theta_hi"], cfg["theta_mean"], cfg["theta_kappa"]
    soft = cfg["soft_penalty"]

    n_max = max(cfg["N_sweep"] + [cfg["N_in"], cfg["eps_noreq_N"]])
    th_in = draw_theta(n_m, n_max, cfg["seed_in"], lo, hi, mu, ka)
    th_cv = draw_theta(n_m, n_max, cfg["seed_in_cv"], lo, hi, mu, ka)
    th_oos = draw_theta(n_m, cfg["N_oos"], cfg["seed_oos"], lo, hi, mu, ka)
    scen_det = scenarios_from_theta(base, np.ones((1, n_m)))
    sub = lambda th, N: scenarios_from_theta(base, th[:N])  # noqa: E731
    scen_in = sub(th_in, cfg["N_in"])
    scen_oos = scenarios_from_theta(base, th_oos)
    assert check_scenarios(scen_in + scen_oos, lo, hi), "scenario check failed"

    hdr = ",".join(m["id"] for m in base)
    np.savetxt(out_dir / "theta_in.csv", th_in, delimiter=",", header=hdr, fmt="%.5f")
    np.savetxt(out_dir / "theta_oos.csv", th_oos, delimiter=",", header=hdr, fmt="%.5f")

    E_lref_det = sum(sum(d["l_ref"]) for d in scen_det[0]["members"])
    E_lref_oos = np.mean([sum(sum(d["l_ref"]) for d in s["members"]) for s in scen_oos])

    bench = lambda sc: [[individual_cost(d, contract, day) for d in s["members"]] for s in sc]  # noqa: E731
    I_det, I_in, I_oos = bench(scen_det), bench(scen_in), bench(scen_oos)
    C_det = centralized_cost(scen_det[0]["members"], contract, day)
    C_res = [centralized_cost(s["members"], contract, day, return_exc=True) for s in scen_oos]
    C_oos, C_exc = np.array([c for c, _ in C_res]), np.array([e for _, e in C_res])
    min_exc_oos = np.array([centralized_cost(s["members"], contract, day, minimize_exceedance=True) for s in scen_oos])
    min_exc_in = np.array([centralized_cost(s["members"], contract, day, minimize_exceedance=True) for s in scen_in])
    pi_cvar = cvar(C_oos, np.full(len(C_oos), 1 / len(C_oos)), 0.9)

    R = {
        "config": {k: v for k, v in cfg.items()},
        "benchmarks": {
            "C_det": C_det,
            "C_oos_mean": float(C_oos.mean()),
            "C_oos_cvar90": pi_cvar,
            "C_oos_viol_freq": float(np.mean(C_exc > 1e-4)),
            "min_exc_oos_freq": float(np.mean(min_exc_oos > 1e-4)),
            "sum_I_det": float(sum(I_det[0])),
            "sum_I_oos_mean": float(np.mean([sum(r) for r in I_oos])),
            "E_lref_det": float(E_lref_det),
            "E_lref_oos": float(E_lref_oos),
        },
    }
    cache = {}
    main = []

    def fit_and_eval(label, scen, Ibench, x_start=None, time_limit=None, mip_gap=None, cache_key=None, **kw):
        if cache_key is not None and cache_key in cache:
            rec, pr = cache[cache_key]
            print(f"  {label:<28} = {rec['label']} (identical model, result reused)")
            return {**rec, "label": label, "reused_from": rec["label"]}, pr
        if "soft_penalty" not in kw and (kw.get("bb", "none") != "none" or kw.get("ir", "none") != "none"):
            kw["soft_penalty"] = soft
        mdl = SDP(scen, contract, day, cfg, name=label, ir_bench=Ibench, **kw).build().set_limits(time_limit, mip_gap)
        pr = mdl.solve(x_start)
        if pr is None:
            print(f"  {label:<28} {mdl.status}, no solution found ({mdl.time:.1f}s, {mdl.size['bin']} binaries)")
            return {"label": label, "status": mdl.status, "time": mdl.time, "N": len(scen), **mdl.size}, None
        ins = mdl.in_sample_report()
        rows = evaluate(pr, scen_oos, contract, day, I_oos)
        oos = summarize(rows, ir_bench=I_oos)
        same = any(np.max(np.abs(np.array(pr) - np.array(c))) < 1e-4 for c in _as_candidates(x_start))
        rec = {
            "label": label,
            "status": mdl.status,
            "gap": mdl.gap,
            "time": mdl.time,
            "starts": mdl.start_used,
            "N": len(scen),
            **mdl.size,
            **ins,
            "prices": pr,
            **{f"oos_{k}": v for k, v in oos.items()},
            "oos_costs": [r["social"] for r in rows],
            "oos_exc": [r["exc"] for r in rows],
            "oos_net": [list(r["net"]) for r in rows],
            "is_start": bool(same),
        }
        print(
            f"  {label:<28} {mdl.status:<10} gap={mdl.gap:.1e} t={mdl.time:6.1f}s bin={mdl.size['bin']:6d} | "
            f"in-sample E={ins['in_exp_cost']:8.2f} | OOS mean={oos['mean']:8.2f} CVaR90={oos['cvar90']:8.2f} "
            f"P(exc)={oos['viol_freq']:.2f} E[BB]={oos['bb_mean']:+7.2f} P(IRv)={oos.get('ir_any_freq', 0):.2f} "
            f"| SD-res={ins['sd_residual']:.1e} BR-res={ins['br_residual']:.1e}"
        )
        if ins["violated_requirements"]:
            print(f"      violated requirements: {ins['violated_requirements']}")
        if cache_key is not None:
            cache[cache_key] = (rec, pr)
        return rec, pr

    common = dict(bb="expectation", ir="expectation")
    noreq = dict(bb="none", ir="none")
    TL_main = cfg["time_limit_main"]

    if cfg["run_validation"]:
        print("\n[1. Validation] expected scenario (theta=1), no requirements -> must reproduce C(theta=1)")
        rec, _ = fit_and_eval("DP_cap(theta=1)", scen_det, I_det, bb="none", ir="none", mip_gap=cfg["mip_gap_validation"])
        if rec.get("in_obj") is not None:
            print(f"  DP_cap = {rec['in_obj']:.3f} vs C = {C_det:.3f}  (diff {rec['in_obj'] - C_det:+.4f}, gap {rec['gap']:.1e})")
        R["validation"] = rec

    key_RN = ("RN", cfg["N_in"], "A")
    print(f"\n[2. Model comparison] in-sample N={cfg['N_in']}, OOS={cfg['N_oos']}, time limit {TL_main}s")
    r, x_det = fit_and_eval("DP_det (theta=1)", scen_det, I_det, time_limit=TL_main, **common)
    main.append(r)
    r, x_RN = fit_and_eval("SDP_RN", scen_in, I_in, x_start=[x_det], time_limit=TL_main, cache_key=key_RN, **common)
    main.append(r)
    starts = [x_det, x_RN]
    if cfg["run_main"]:
        r, _ = fit_and_eval(
            f"SDP_CVaR(l={cfg['cvar_lambda']})", scen_in, I_in, x_start=starts, time_limit=TL_main,
            cache_key=("CVaR", cfg["cvar_lambda"]), risk_lambda=cfg["cvar_lambda"], cvar_alpha=cfg["cvar_alpha"], **common
        )
        main.append(r)
        r, _ = fit_and_eval(
            f"SDP_CC(eps={cfg['cc_eps']})", scen_in, I_in, x_start=starts, time_limit=TL_main,
            cache_key=("CC", cfg["cc_eps"]), cap="chance", eps=cfg["cc_eps"], **common
        )
        main.append(r)
        r, _ = fit_and_eval(
            "SDP_AS (IR per scenario)", scen_in, I_in, x_start=starts, time_limit=TL_main,
            bb="expectation", ir="scenario"
        )
        main.append(r)

    if main and main[0].get("oos_mean") is not None:
        for r_item in main:
            if r_item.get("oos_mean") is not None:
                r_item["VSS_vs_det"] = main[0]["oos_mean"] - r_item["oos_mean"]
                r_item["gap_to_perfect_info"] = r_item["oos_mean"] - float(C_oos.mean())
    R["main"] = main
    _fig_cdf(main, C_oos, fig_dir, "q3_oos_cdf.png")
    _fig_net(main, contract, fig_dir)
    _save(R, out_dir)

    if cfg["run_N_study"]:
        sets = (("A", th_in), ("B", th_cv)) if cfg["N_study_cv"] else (("A", th_in),)
        recs = []
        for tag, th in sets:
            x_prev = None
            for N in cfg["N_sweep"]:
                sc = sub(th, N)
                r_n, pr = fit_and_eval(
                    f"SDP_RN N={N} ({tag})", sc, bench(sc), x_start=[x_det, x_RN, x_prev],
                    cache_key=("RN", N, tag), **common
                )
                r_n.update({"N": N, "set": tag})
                recs.append(r_n)
                x_prev = pr if pr is not None else x_prev
        R["N_study"] = recs
        _fig_N(recs, fig_dir)
        _save(R, out_dir)

    if cfg["run_eps_study"]:
        recs, x_prev = [], None
        for eps in cfg["eps_sweep"]:
            r_e, pr = fit_and_eval(
                f"SDP_CC eps={eps}", scen_in, I_in, x_start=[x_det, x_RN, x_prev], cache_key=("CC", eps),
                cap="chance", eps=eps, **common
            )
            r_e["eps"] = eps
            recs.append(r_e)
            x_prev = pr if pr is not None else x_prev
        R["eps_study_BBIR"] = recs
        _fig_eps(recs, fig_dir, cfg["N_in"], "WITH BB+IR", "q3_eps_sweep_BBIR.png")
        _save(R, out_dir)

    x_noreq = None
    if cfg["run_eps_noreq_study"]:
        Ne = cfg["eps_noreq_N"]
        sc_e = sub(th_in, Ne)
        I_e = I_in if Ne == cfg["N_in"] else bench(sc_e)
        recs, x_prev = [], None
        for eps in cfg["eps_sweep"]:
            r_e, pr = fit_and_eval(
                f"SDP_CC eps={eps} noBB/IR", sc_e, I_e, x_start=[x_det, x_RN, x_prev],
                cache_key=("CCnoreq", eps, Ne), cap="chance", eps=eps, **noreq
            )
            r_e["eps"] = eps
            recs.append(r_e)
            x_prev = pr if pr is not None else x_prev
            if eps == min(cfg["eps_sweep"]):
                x_noreq = pr
        R["eps_study_noBBIR"] = recs
        _fig_eps(recs, fig_dir, Ne, "WITHOUT BB/IR", "q3_eps_sweep_noBBIR.png")
        _save(R, out_dir)

    if cfg["run_lambda_study"]:
        recs, x_prev = [], None
        for lam in cfg["lambda_sweep"]:
            key = key_RN if lam == 0 else ("CVaR", lam)
            r_l, pr = fit_and_eval(
                f"SDP_CVaR l={lam}", scen_in, I_in, x_start=[x_det, x_RN, x_prev], cache_key=key,
                risk_lambda=lam, cvar_alpha=cfg["cvar_alpha"], **common
            )
            r_l["lambda"] = lam
            recs.append(r_l)
            x_prev = pr if pr is not None else x_prev
        R["lambda_study"] = recs
        _fig_frontier(recs, fig_dir)
        _save(R, out_dir)

    if cfg["run_robustness_study"]:
        cand = [("DP_det", x_det), ("SDP_RN", x_RN)] + ([("SDP_CC eps=0 noBB/IR", x_noreq)] if x_noreq is not None else [])
        cand = [(n, x) for n, x in cand if x is not None]
        unc = []
        for (l2, h2) in cfg["unc_levels"]:
            if (l2, h2) == (lo, hi):
                sc2, I2, C2 = scen_oos, I_oos, C_oos
            else:
                sc2 = scenarios_from_theta(base, draw_theta(n_m, cfg["N_oos"], cfg["seed_oos"], l2, h2, mu, ka))
                I2 = bench(sc2)
                C2 = np.array([centralized_cost(s["members"], contract, day) for s in sc2])
            for name, x in cand:
                rows = evaluate(x, sc2, contract, day, I2)
                sm = summarize(rows, ir_bench=I2)
                unc.append({
                    "theta_lo": l2,
                    "theta_hi": h2,
                    "model": name,
                    "C_mean": float(C2.mean()),
                    **sm,
                    "gap_to_PI": sm["mean"] - float(C2.mean()),
                })
        R["robustness_uncertainty"] = unc

        pen = []
        for r_item in [m_ for m_ in main if m_.get("oos_costs")]:
            c_, e_ = np.array(r_item["oos_costs"]), np.array(r_item["oos_exc"])
            for a2 in cfg["alpha_whatif"]:
                c2 = c_ + (a2 - contract["alpha"]) * e_
                pen.append({
                    "model": r_item["label"],
                    "alpha": a2,
                    "mean": float(c2.mean()),
                    "cvar90": cvar(c2, np.full(len(c2), 1 / len(c2)), 0.9),
                    "exc_mean": float(e_.mean()),
                })
        R["robustness_penalty"] = pen
        _fig_robust(unc, fig_dir)
        _save(R, out_dir)

    txt = _summary(R, cfg, contract)
    (out_dir / "q3_summary.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)
    print(f"\nFinished in {(time.perf_counter() - t_run) / 60:.1f} min.")
    return R


# ------------------------------------------------------------------------------ output
def _save(R, out_dir):
    with open(out_dir / "q3_all_results.json", "w") as f:
        json.dump(R, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def _fmt(v, f):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    try:
        return f.format(v)
    except (ValueError, TypeError):
        return str(v)


def _table(title, recs, cols, notes=""):
    head = [h for _, h, _ in cols]
    body = [[_fmt(r.get(k), f) for k, _, f in cols] for r in recs]
    w = [max(len(h), *(len(b[j]) for b in body)) if body else len(h) for j, h in enumerate(head)]
    line = lambda cells: " | ".join(c.rjust(w[j]) if j else c.ljust(w[j]) for j, c in enumerate(cells))  # noqa: E731
    out = [title, "-" * len(title), line(head), "-+-".join("-" * x for x in w)] + [line(b) for b in body]
    if notes:
        out.append(notes)
    return "\n".join(out) + "\n"


COLS_MODEL = [
    ("label", "Model", "{}"), ("N", "N", "{:d}"), ("time", "t[s]", "{:.0f}"), ("gap", "gap", "{:.1e}"),
    ("bin", "#bin", "{:d}"), ("in_exp_cost", "E_in", "{:.2f}"), ("in_viol_freq", "Pexc_in", "{:.2f}"),
    ("in_bb_surplus", "BB_in", "{:+.2f}"), ("slack_total", "viol_req", "{:.2f}"),
    ("oos_mean", "E_oos", "{:.2f}"), ("oos_std", "std", "{:.2f}"), ("oos_cvar90", "CVaR90", "{:.2f}"),
    ("oos_max", "max", "{:.2f}"), ("oos_viol_freq", "Pexc", "{:.2f}"), ("oos_exc_mean", "E[exc]", "{:.2f}"),
    ("oos_bb_mean", "E[BB]", "{:+.2f}"), ("oos_bb_deficit_freq", "Pdef", "{:.2f}"),
    ("oos_ir_any_freq", "P(IRv)", "{:.2f}"), ("oos_ir_exp_members_violated", "#IR_E", "{:d}"),
    ("is_start", "=start", "{}"),
]


def _summary(R, cfg, contract):
    b = R["benchmarks"]
    S = [
        "QUESTION 3 - SUMMARY OF ALL RESULTS",
        "=" * 72,
        f"Seeds: in-sample {cfg['seed_in']}, OOS {cfg['seed_oos']} ({cfg['N_oos']} scenarios); theta ~ [{cfg['theta_lo']},"
        f"{cfg['theta_hi']}], kappa={cfg['theta_kappa']}; soft_penalty={cfg['soft_penalty']}, cc_penalty={cfg['cc_penalty']}",
        f"Benchmarks: C(theta=1)={b['C_det']:.2f}, E_oos[C_w]={b['C_oos_mean']:.2f} (CVaR90={b['C_oos_cvar90']:.2f}); "
        f"E[l_ref] {b['E_lref_det']:.1f} vs {b['E_lref_oos']:.1f} kWh",
        "",
    ]
    legend = (
        "Pexc: share of OOS scenarios with cap exceedance; E[BB]: manager surplus(+)/deficit(-); "
        "P(IRv): share of OOS scenarios with >= 1 member above individual contract cost I; "
        "#IR_E: members violating IR in expectation OOS."
    )
    if R.get("main"):
        S.append(_table(
            f"Table A - Model comparison (N={cfg['N_in']}, OOS={cfg['N_oos']})",
            R["main"],
            COLS_MODEL + [("VSS_vs_det", "VSS", "{:+.2f}"), ("gap_to_perfect_info", "gap_PI", "{:+.2f}")],
            legend,
        ))
    if R.get("N_study"):
        S.append(_table(
            "Table B - Accuracy vs performance: SDP_RN as N grows",
            R["N_study"],
            [
                ("N", "N", "{:d}"), ("set", "set", "{}"), ("vars", "#vars", "{:d}"), ("bin", "#bin", "{:d}"),
                ("constrs", "#constr", "{:d}"), ("time", "t[s]", "{:.0f}"), ("gap", "gap", "{:.1e}"),
                ("in_exp_cost", "E_in", "{:.2f}"), ("oos_mean", "E_oos", "{:.2f}"),
                ("oos_cvar90", "CVaR90", "{:.2f}"), ("oos_viol_freq", "Pexc", "{:.2f}"),
                ("oos_bb_mean", "E[BB]", "{:+.2f}"), ("is_start", "=start", "{}"),
            ],
        ))
    if R.get("eps_study_BBIR"):
        S.append(_table(f"Table C1 - Sensitivity on eps WITH BB+IR (N={cfg['N_in']})", R["eps_study_BBIR"], [("eps", "eps", "{}")] + COLS_MODEL[2:]))
    if R.get("eps_study_noBBIR"):
        S.append(_table(f"Table C2 - Sensitivity on eps WITHOUT BB/IR (N={cfg['eps_noreq_N']})", R["eps_study_noBBIR"], [("eps", "eps", "{}")] + COLS_MODEL[2:]))
    if R.get("lambda_study"):
        S.append(_table("Table D - Sensitivity on lambda", R["lambda_study"], [("lambda", "lambda", "{}")] + COLS_MODEL[2:]))
    if R.get("robustness_uncertainty"):
        S.append(_table(
            f"Table E - Robustness to uncertainty width ({cfg['N_oos']} OOS scenarios each)",
            R["robustness_uncertainty"],
            [
                ("theta_lo", "lo", "{}"), ("theta_hi", "hi", "{}"), ("model", "Prices from", "{}"),
                ("C_mean", "PI", "{:.2f}"), ("mean", "E_oos", "{:.2f}"), ("gap_to_PI", "gap_PI", "{:+.2f}"),
                ("cvar90", "CVaR90", "{:.2f}"), ("viol_freq", "Pexc", "{:.2f}"), ("exc_mean", "E[exc]", "{:.2f}"),
                ("bb_mean", "E[BB]", "{:+.2f}"), ("bb_deficit_freq", "Pdef", "{:.2f}"), ("ir_any_freq", "P(IRv)", "{:.2f}"),
            ],
        ))
    if R.get("robustness_penalty"):
        S.append(_table(
            "Table F - Penalty-level what-if",
            R["robustness_penalty"],
            [("model", "Model", "{}"), ("alpha", "alpha", "{}"), ("mean", "E_oos", "{:.2f}"), ("cvar90", "CVaR90", "{:.2f}"), ("exc_mean", "E[exc]", "{:.2f}")],
            f"Base alpha = {contract['alpha']} DKK/kWh.",
        ))
    return "\n".join(S)


def _fig_cdf(main, C_oos, fig_dir, fname):
    fig, ax = plt.subplots(figsize=(9, 5))
    for r in main:
        if r.get("oos_costs"):
            c = np.sort(r["oos_costs"])
            ax.step(c, np.arange(1, len(c) + 1) / len(c), where="post", lw=2, label=f"{r['label']} (E={np.mean(c):.1f})")
    c = np.sort(C_oos)
    ax.step(c, np.arange(1, len(c) + 1) / len(c), where="post", color="grey", ls="--", label=f"Perfect information C (E={c.mean():.1f})")
    ax.set_xlabel("Realized community cost, out-of-sample (DKK)")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("Q3: realized cost distribution on unseen scenarios")
    ax.grid(ls=":", alpha=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / fname, dpi=200)
    plt.close(fig)


def _fig_net(main, contract, fig_dir):
    sel = [r for r in main if r.get("oos_net")][:2]
    if not sel:
        return
    fig, axes = plt.subplots(1, len(sel), figsize=(6 * len(sel), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, sel):
        net = np.array(r["oos_net"])
        ax.fill_between(H, net.min(0), net.max(0), alpha=0.25, label="min-max over OOS scenarios")
        ax.plot(H, np.median(net, 0), lw=2, label="median")
        ax.plot(H, contract["cap"], "k--", label="DSO cap")
        ax.set_title(r["label"])
        ax.set_xlabel("Hour")
        ax.grid(ls=":", alpha=0.6)
    axes[0].set_ylabel("Net import (kW)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "q3_oos_net_import.png", dpi=200)
    plt.close(fig)


def _fig_N(recs, fig_dir):
    ok = [r for r in recs if r.get("oos_mean") is not None]
    if not ok:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax2 = ax.twinx()
    for tag, mk in (("A", "o"), ("B", "s")):
        rr = sorted([r for r in ok if r.get("set") == tag], key=lambda r: r["N"])
        if not rr:
            continue
        N = [r["N"] for r in rr]
        ax.plot(N, [r["in_exp_cost"] for r in rr], f"--{mk}", color="tab:blue", label=f"in-sample expected cost ({tag})")
        ax.plot(N, [r["oos_mean"] for r in rr], f"-{mk}", color="tab:blue", label=f"OOS expected cost ({tag})")
        ax2.plot(N, [r["time"] for r in rr], f":{mk}", color="tab:red", label=f"solve time ({tag})")
    ax.set_xlabel("In-sample scenarios N")
    ax.set_ylabel("Cost (DKK)", color="tab:blue")
    ax2.set_ylabel("Solve time (s)", color="tab:red")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)
    ax.grid(ls=":", alpha=0.6)
    ax.set_title("Q3: in-sample vs out-of-sample cost as N grows (SDP_RN)")
    fig.tight_layout()
    fig.savefig(fig_dir / "q3_N_convergence.png", dpi=200)
    plt.close(fig)


def _fig_frontier(recs, fig_dir):
    ok = [r for r in recs if r.get("oos_mean") is not None]
    if not ok:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([r["oos_mean"] for r in ok], [r["oos_cvar90"] for r in ok], "-o", color="purple", label="out-of-sample (CVaR_0.9)")
    ax.plot([r["in_exp_cost"] for r in ok], [r["in_cvar"] for r in ok], "--s", color="grey", label="in-sample (CVaR_0.8)")
    for r in ok:
        ax.annotate(f"λ={r['lambda']}", (r["oos_mean"], r["oos_cvar90"]), xytext=(5, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Expected cost (DKK)")
    ax.set_ylabel("CVaR (DKK)")
    ax.grid(ls=":", alpha=0.6)
    ax.legend(fontsize=8)
    ax.set_title("Q3: mean-CVaR trade-off")
    fig.tight_layout()
    fig.savefig(fig_dir / "q3_lambda_frontier.png", dpi=200)
    plt.close(fig)


def _fig_eps(recs, fig_dir, N, tag, fname):
    ok = [r for r in recs if r.get("oos_mean") is not None]
    if not ok:
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    e = [r["eps"] for r in ok]
    ax[0].plot(e, e, "k:", label="target ε")
    ax[0].plot(e, [r["in_viol_freq"] for r in ok], "--s", label="in-sample")
    ax[0].plot(e, [r["oos_viol_freq"] for r in ok], "-o", label="out-of-sample")
    ax[0].set_xlabel("ε")
    ax[0].set_ylabel("P(cap exceeded)")
    ax[0].legend(fontsize=8)
    ax[0].grid(ls=":", alpha=0.6)
    ax[1].plot(e, [r["oos_mean"] for r in ok], "-o", label="OOS expected cost")
    ax[1].plot(e, [r["in_exp_cost"] for r in ok], "--s", label="in-sample expected cost")
    ax[1].set_xlabel("ε")
    ax[1].set_ylabel("DKK")
    ax[1].legend(fontsize=8)
    ax[1].grid(ls=":", alpha=0.6)
    ax[2].plot(e, [r["oos_bb_mean"] for r in ok], "-o", label="E[BB] OOS (manager surplus)")
    ax[2].plot(e, [r.get("oos_ir_any_freq", np.nan) for r in ok], "-s", label="P(IR violated) OOS")
    ax[2].set_xlabel("ε")
    ax[2].legend(fontsize=8)
    ax[2].grid(ls=":", alpha=0.6)
    fig.suptitle(f"Q3: chance-constrained cap {tag}, N={N}")
    fig.tight_layout()
    fig.savefig(fig_dir / fname, dpi=200)
    plt.close(fig)


def _fig_robust(unc, fig_dir):
    if not unc:
        return
    models = list(dict.fromkeys(u["model"] for u in unc))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for mname in models:
        rr = sorted([u for u in unc if u["model"] == mname], key=lambda u: u["theta_hi"] - u["theta_lo"])
        wdt = [u["theta_hi"] - u["theta_lo"] for u in rr]
        ax[0].plot(wdt, [u["gap_to_PI"] for u in rr], "-o", label=mname)
        ax[1].plot(wdt, [u["viol_freq"] for u in rr], "-o", label=mname)
    ax[0].set_xlabel("width of theta range (hi - lo)")
    ax[0].set_ylabel("OOS mean - perfect information (DKK)")
    ax[1].set_xlabel("width of theta range (hi - lo)")
    ax[1].set_ylabel("P(cap exceeded) OOS")
    for a in ax:
        a.grid(ls=":", alpha=0.6)
        a.legend(fontsize=8)
    fig.suptitle("Q3: robustness of the prices to the level of uncertainty (prices not re-optimised)")
    fig.tight_layout()
    fig.savefig(fig_dir / "q3_robustness_uncertainty.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    run(CONFIG)