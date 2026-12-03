import os
import sys
from pathlib import Path
import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt

# Dynamic search for the directory containing 'src' and 'data'
current_file_dir = Path(__file__).resolve().parent
project_root = current_file_dir
while project_root != project_root.parent:
    if (project_root / "src").is_dir() and (project_root / "data").is_dir():
        break
    project_root = project_root.pareimport os
import sys
from pathlib import Path
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import matplotlib.pyplot as plt

# Dynamic search for the directory containing 'src' and 'data'
current_file_dir = Path(__file__).resolve().parent
project_root = current_file_dir
while project_root != project_root.parent:
    if (project_root / "src").is_dir() and (project_root / "data").is_dir():
        break
    project_root = project_root.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data_loader import load_community
from src.reference_model import ReferenceModel
from src.individual_model import IndividualModel
from src.community_model import CommunityModel


# [NEW] time limits (s). With 60 s several sensitivity models stopped without a solution and were wrongly
# reported as "Infeasible". Now: longer limits, warm starts from the DP_cap prices, and the status is reported.
TL_BASE = 300      # base-case models
TL_SENS = 180      # each model of the cap sensitivity study
MIP_GAP = 1e-4


def status_tag(mdl):
    """'opt' | 'TL gap x%' (time limit, solution found) | 'INFEASIBLE' (proven) | 'NO SOL (TL)' (time limit, none found)."""
    st = mdl.model.Status
    if st == GRB.INFEASIBLE:
        return "INFEASIBLE"
    if mdl.model.SolCount == 0:
        return "NO SOL (TL)" if st == GRB.TIME_LIMIT else f"status {st}"
    gap = getattr(mdl, "best_gap", None)
    gap = mdl.model.MIPGap if gap is None else gap
    if getattr(mdl, "feasibility_only", False):
        return "feasible (feasibility check)"
    return "opt" if (st == GRB.OPTIMAL or gap <= MIP_GAP + 1e-12) else f"TL gap {100 * gap:.2f}%"


def solve_best(make_model, starts, ir_bounds=None):
    """Solves the same model once per warm start (None = no start) and keeps the best solution.
    Every run gives a valid lower bound (ObjBound), so the reported gap uses the best incumbent and the best bound.
    Different starts send Gurobi down different search paths: with KKT models this matters a lot."""
    runs = []
    for xs in starts:
        mdl = make_model()
        mdl.build_model(ir_bounds=ir_bounds)
        mdl.solve(x_start=xs)
        runs.append(mdl)
    sols = [r for r in runs if r.model.SolCount > 0]
    if not sols:
        proven = [r for r in runs if r.model.Status == GRB.INFEASIBLE]
        return proven[0] if proven else runs[-1]
    best = min(sols, key=lambda r: r.model.ObjVal)
    bounds = []
    for r in runs:
        try:
            bounds.append(r.model.ObjBound)
        except Exception:
            pass
    if bounds:
        lb = max(bounds)
        best.best_gap = max(0.0, (best.model.ObjVal - lb) / max(1e-9, abs(best.model.ObjVal)))
    return best


def cell(mdl, res):
    """Table cell: cost, cost* (time limit, not proven optimal), 'Infeas.' (proven) or 'NoSol' (time limit, none found)."""
    if res is not None:
        return f"{res['total_cost']:.2f}" + ("" if status_tag(mdl) == "opt" else "*")
    return "Infeas." if mdl.model.Status == GRB.INFEASIBLE else "NoSol"


class DynamicPricingModel:
    """
    Parameterized MILP formulation of Question 2: Dynamic Pricing (DP).
    Supports:
      - Uniform hourly prices x_t (default) or per-consumer discriminated prices x_{i,t}
      - Budget Balance (enable_bb)
      - Individual Rationality (enable_ir) against per-member benchmark costs
      - Minimum IR slack relaxation (relax_ir_slack) to identify blocking members when infeasible
      - Contract parameter overrides (cap_scale, alpha_override, beta_override) for sensitivity studies
    """
    def __init__(self, community_data, contract_data, day_data,
                 enable_bb=False, enable_ir=False,
                 allow_discrimination=False, relax_ir_slack=False,
                 M=200.0, cap_scale=1.0, alpha_override=None, beta_override=None, time_limit=TL_BASE,
                 feasibility_only=False):
        self.members = community_data
        self.contract = {
            'beta': float(beta_override) if beta_override is not None else float(contract_data['beta']),
            'alpha': float(alpha_override) if alpha_override is not None else float(contract_data['alpha']),
            'cap': [float(v) * float(cap_scale) for v in contract_data['cap']],
        }
        self.day = day_data
        self.enable_bb = enable_bb
        self.enable_ir = enable_ir
        self.allow_discrimination = allow_discrimination
        self.relax_ir_slack = relax_ir_slack
        self.feasibility_only = feasibility_only     # objective 0: only asks "do prices satisfying everything exist?"
        self.M = M

        self.hours = list(range(24))
        self.model = gp.Model("DynamicPricing_DP")
        self.model.setParam('OutputFlag', 0)
        self.model.setParam('TimeLimit', time_limit)
        self.model.setParam('MIPGap', MIP_GAP)
        if feasibility_only:
            self.model.setParam('MIPFocus', 1)

    def build_model(self, ir_bounds=None):
        m = self.model
        H = self.hours
        I = self.members
        n_members = len(I)

        # 1. Upper-level decision variables (Community Manager)
        if self.allow_discrimination:
            x = m.addVars(n_members, H, lb=-50.0, ub=50.0, name="x_price")
        else:
            x_uniform = m.addVars(H, lb=-50.0, ub=50.0, name="x_price")
            x = {(i_idx, t): x_uniform[t] for i_idx in range(n_members) for t in H}

        P_imp = m.addVars(H, lb=0.0, name="P_imp")
        P_exp = m.addVars(H, lb=0.0, name="P_exp")
        E_exc = m.addVars(H, lb=0.0, name="E_exc")

        # Optional non-negative IR slack variables to identify blocking members
        ir_slack = m.addVars(n_members, lb=0.0, name="ir_slack") if self.relax_ir_slack else {i_idx: 0.0 for i_idx in range(n_members)}

        # 2. Lower-level primal variables
        q, l, delta = {}, {}, {}
        p_ch, p_dis, s, g = {}, {}, {}, {}

        for i_idx, i in enumerate(I):
            for t in H:
                q[i_idx, t] = m.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"q_{i_idx}_{t}")
                l[i_idx, t] = m.addVar(lb=i['l_min'][t], ub=i['l_max'][t], name=f"l_{i_idx}_{t}")
                delta[i_idx, t] = m.addVar(lb=0.0, name=f"delta_{i_idx}_{t}")

                if i['has_battery']:
                    p_ch[i_idx, t] = m.addVar(lb=0.0, ub=i['p_ch_max'], name=f"p_ch_{i_idx}_{t}")
                    p_dis[i_idx, t] = m.addVar(lb=0.0, ub=i['p_dis_max'], name=f"p_dis_{i_idx}_{t}")
                    s[i_idx, t] = m.addVar(lb=i['s_min'], ub=i['s_max'], name=f"s_{i_idx}_{t}")
                else:
                    p_ch[i_idx, t], p_dis[i_idx, t], s[i_idx, t] = 0.0, 0.0, 0.0

                if i['has_pv']:
                    g[i_idx, t] = m.addVar(lb=0.0, ub=i['pv_max'][t], name=f"g_{i_idx}_{t}")
                else:
                    g[i_idx, t] = 0.0

        # 3. KKT Dual & Binary variables for Big-M linearization
        mu_dev_pos, mu_dev_neg, z_dev_pos, z_dev_neg, z_delta = {}, {}, {}, {}, {}
        mu_l_min, mu_l_max, z_l_min, z_l_max = {}, {}, {}, {}
        mu_energy, z_energy = {}, {}
        mu_g_min, mu_g_max, z_g_min, z_g_max = {}, {}, {}, {}
        lambda_soc = {}
        mu_ch_min, mu_ch_max, z_ch_min, z_ch_max = {}, {}, {}, {}
        mu_dis_min, mu_dis_max, z_dis_min, z_dis_max = {}, {}, {}, {}
        mu_s_min, mu_s_max, z_s_min, z_s_max = {}, {}, {}, {}

        for i_idx, i in enumerate(I):
            mu_energy[i_idx] = m.addVar(lb=0.0, name=f"mu_energy_{i_idx}")
            z_energy[i_idx] = m.addVar(vtype=GRB.BINARY, name=f"z_energy_{i_idx}")

            for t in H:
                mu_dev_pos[i_idx, t] = m.addVar(lb=0.0, name=f"mu_dev_pos_{i_idx}_{t}")
                mu_dev_neg[i_idx, t] = m.addVar(lb=0.0, name=f"mu_dev_neg_{i_idx}_{t}")
                z_dev_pos[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_dev_pos_{i_idx}_{t}")
                z_dev_neg[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_dev_neg_{i_idx}_{t}")
                z_delta[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_delta_{i_idx}_{t}")

                mu_l_min[i_idx, t] = m.addVar(lb=0.0, name=f"mu_l_min_{i_idx}_{t}")
                mu_l_max[i_idx, t] = m.addVar(lb=0.0, name=f"mu_l_max_{i_idx}_{t}")
                z_l_min[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_l_min_{i_idx}_{t}")
                z_l_max[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_l_max_{i_idx}_{t}")

                if i['has_pv']:
                    mu_g_min[i_idx, t] = m.addVar(lb=0.0, name=f"mu_g_min_{i_idx}_{t}")
                    mu_g_max[i_idx, t] = m.addVar(lb=0.0, name=f"mu_g_max_{i_idx}_{t}")
                    z_g_min[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_g_min_{i_idx}_{t}")
                    z_g_max[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_g_max_{i_idx}_{t}")

                if i['has_battery']:
                    lambda_soc[i_idx, t] = m.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"lam_soc_{i_idx}_{t}")
                    mu_ch_min[i_idx, t] = m.addVar(lb=0.0, name=f"mu_ch_min_{i_idx}_{t}")
                    mu_ch_max[i_idx, t] = m.addVar(lb=0.0, name=f"mu_ch_max_{i_idx}_{t}")
                    z_ch_min[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_ch_min_{i_idx}_{t}")
                    z_ch_max[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_ch_max_{i_idx}_{t}")

                    mu_dis_min[i_idx, t] = m.addVar(lb=0.0, name=f"mu_dis_min_{i_idx}_{t}")
                    mu_dis_max[i_idx, t] = m.addVar(lb=0.0, name=f"mu_dis_max_{i_idx}_{t}")
                    z_dis_min[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_dis_min_{i_idx}_{t}")
                    z_dis_max[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_dis_max_{i_idx}_{t}")

                    mu_s_min[i_idx, t] = m.addVar(lb=0.0, name=f"mu_s_min_{i_idx}_{t}")
                    mu_s_max[i_idx, t] = m.addVar(lb=0.0, name=f"mu_s_max_{i_idx}_{t}")
                    z_s_min[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_s_min_{i_idx}_{t}")
                    z_s_max[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_s_max_{i_idx}_{t}")

        # 4. Upper-level grid balance and capacity constraints
        for t in H:
            m.addConstr(gp.quicksum(q[i_idx, t] for i_idx in range(n_members)) == P_imp[t] - P_exp[t], name=f"grid_bal_{t}")
            m.addConstr(E_exc[t] >= P_imp[t] - self.contract['cap'][t], name=f"cap_exc_{t}")

        # 5. Lower-level KKT conditions per member
        for i_idx, i in enumerate(I):
            E_ref_total = i['min_daily_energy']
            m.addConstr(gp.quicksum(l[i_idx, t] for t in H) >= E_ref_total, name=f"energy_min_{i_idx}")
            m.addConstr(gp.quicksum(l[i_idx, t] for t in H) - E_ref_total <= self.M * z_energy[i_idx])
            m.addConstr(mu_energy[i_idx] <= self.M * (1 - z_energy[i_idx]))

            for t in H:
                x_it = x[i_idx, t]
                m.addConstr(q[i_idx, t] == l[i_idx, t] + p_ch[i_idx, t] - p_dis[i_idx, t] - g[i_idx, t])

                # Stationarity wrt l_{i,t} and delta_{i,t}
                m.addConstr(
                    x_it + mu_dev_pos[i_idx, t] - mu_dev_neg[i_idx, t]
                    - mu_l_min[i_idx, t] + mu_l_max[i_idx, t] - mu_energy[i_idx] == 0
                )
                m.addConstr(mu_dev_pos[i_idx, t] + mu_dev_neg[i_idx, t] <= i['c_L'])
                # [FIX] complementarity of delta >= 0:  delta * (c_L - mu_dev_pos - mu_dev_neg) = 0
                # (without it, when l != l_ref the model accepts mu_dev_pos < c_L -> NON-optimal member response)
                m.addConstr(delta[i_idx, t] <= self.M * z_delta[i_idx, t])
                m.addConstr(i['c_L'] - mu_dev_pos[i_idx, t] - mu_dev_neg[i_idx, t] <= i['c_L'] * (1 - z_delta[i_idx, t]))

                # Complementary slackness: load bounds
                m.addConstr(l[i_idx, t] - i['l_min'][t] <= self.M * z_l_min[i_idx, t])
                m.addConstr(mu_l_min[i_idx, t] <= self.M * (1 - z_l_min[i_idx, t]))
                m.addConstr(i['l_max'][t] - l[i_idx, t] <= self.M * z_l_max[i_idx, t])
                m.addConstr(mu_l_max[i_idx, t] <= self.M * (1 - z_l_max[i_idx, t]))

                # Complementary slackness: positive & negative deviations
                m.addConstr(l[i_idx, t] - i['l_ref'][t] - delta[i_idx, t] <= 0)
                m.addConstr(delta[i_idx, t] - l[i_idx, t] + i['l_ref'][t] <= self.M * z_dev_pos[i_idx, t])
                m.addConstr(mu_dev_pos[i_idx, t] <= self.M * (1 - z_dev_pos[i_idx, t]))

                m.addConstr(i['l_ref'][t] - l[i_idx, t] - delta[i_idx, t] <= 0)
                m.addConstr(delta[i_idx, t] - i['l_ref'][t] + l[i_idx, t] <= self.M * z_dev_neg[i_idx, t])
                m.addConstr(mu_dev_neg[i_idx, t] <= self.M * (1 - z_dev_neg[i_idx, t]))

                # PV KKT conditions
                if i['has_pv']:
                    m.addConstr(i['c_pv'] - x_it - mu_g_min[i_idx, t] + mu_g_max[i_idx, t] == 0)
                    m.addConstr(g[i_idx, t] <= self.M * z_g_min[i_idx, t])
                    m.addConstr(mu_g_min[i_idx, t] <= self.M * (1 - z_g_min[i_idx, t]))
                    m.addConstr(i['pv_max'][t] - g[i_idx, t] <= self.M * z_g_max[i_idx, t])
                    m.addConstr(mu_g_max[i_idx, t] <= self.M * (1 - z_g_max[i_idx, t]))

                # Battery KKT conditions (cyclic SOC s[23] == s_init)
                if i['has_battery']:
                    eta_ch = i['eta_ch']
                    eta_dis = i['eta_dis']
                    s_init = i['s_init']

                    if t == 0:
                        m.addConstr(s[i_idx, t] == s_init + eta_ch * p_ch[i_idx, t] - (1.0 / eta_dis) * p_dis[i_idx, t])
                    else:
                        m.addConstr(s[i_idx, t] == s[i_idx, t - 1] + eta_ch * p_ch[i_idx, t] - (1.0 / eta_dis) * p_dis[i_idx, t])

                    if t == 23:
                        m.addConstr(s[i_idx, t] == s_init)

                    m.addConstr(x_it - eta_ch * lambda_soc[i_idx, t] - mu_ch_min[i_idx, t] + mu_ch_max[i_idx, t] == 0)
                    m.addConstr(-x_it + (1.0 / eta_dis) * lambda_soc[i_idx, t] - mu_dis_min[i_idx, t] + mu_dis_max[i_idx, t] == 0)

                    if t < 23:
                        m.addConstr(lambda_soc[i_idx, t] - lambda_soc[i_idx, t + 1] - mu_s_min[i_idx, t] + mu_s_max[i_idx, t] == 0)

                    m.addConstr(p_ch[i_idx, t] <= self.M * z_ch_min[i_idx, t])
                    m.addConstr(mu_ch_min[i_idx, t] <= self.M * (1 - z_ch_min[i_idx, t]))
                    m.addConstr(i['p_ch_max'] - p_ch[i_idx, t] <= self.M * z_ch_max[i_idx, t])
                    m.addConstr(mu_ch_max[i_idx, t] <= self.M * (1 - z_ch_max[i_idx, t]))

                    m.addConstr(p_dis[i_idx, t] <= self.M * z_dis_min[i_idx, t])
                    m.addConstr(mu_dis_min[i_idx, t] <= self.M * (1 - z_dis_min[i_idx, t]))
                    m.addConstr(i['p_dis_max'] - p_dis[i_idx, t] <= self.M * z_dis_max[i_idx, t])
                    m.addConstr(mu_dis_max[i_idx, t] <= self.M * (1 - z_dis_max[i_idx, t]))

                    m.addConstr(s[i_idx, t] - i['s_min'] <= self.M * z_s_min[i_idx, t])
                    m.addConstr(mu_s_min[i_idx, t] <= self.M * (1 - z_s_min[i_idx, t]))
                    m.addConstr(i['s_max'] - s[i_idx, t] <= self.M * z_s_max[i_idx, t])
                    m.addConstr(mu_s_max[i_idx, t] <= self.M * (1 - z_s_max[i_idx, t]))

        # Exact dual objective (= primal bill + disutility + pv_cost) per member via Strong Duality
        dual_obj = {}
        for i_idx, i in enumerate(I):
            d_i = (
                mu_energy[i_idx] * i['min_daily_energy']
                + gp.quicksum(
                    - mu_dev_pos[i_idx, t] * i['l_ref'][t]      # [FIX] sign (constraint l - l_ref - delta <= 0)
                    + mu_dev_neg[i_idx, t] * i['l_ref'][t]      # [FIX] sign (constraint l_ref - l - delta <= 0)
                    + mu_l_min[i_idx, t] * i['l_min'][t]
                    - mu_l_max[i_idx, t] * i['l_max'][t]
                    for t in H
                )
            )
            if i['has_pv']:
                d_i -= gp.quicksum(mu_g_max[i_idx, t] * i['pv_max'][t] for t in H)
            if i['has_battery']:
                d_i += (
                    # [FIX] sign: constant terms of s_0 = s_init (multiplier lambda_0) and of s_23 = s_init (phi)
                    (-lambda_soc[i_idx, 0] + lambda_soc[i_idx, 23] - mu_s_min[i_idx, 23] + mu_s_max[i_idx, 23]) * i['s_init']
                    + gp.quicksum(
                        - mu_ch_max[i_idx, t] * i['p_ch_max']
                        - mu_dis_max[i_idx, t] * i['p_dis_max']
                        + mu_s_min[i_idx, t] * i['s_min']
                        - mu_s_max[i_idx, t] * i['s_max']
                        for t in H
                    )
                )
            dual_obj[i_idx] = d_i
        self._dual_obj = dual_obj          # stored for validate()

        # 6. Budget Balance constraint (DP_BB variant) via Strong Duality
        if self.enable_bb:
            total_dso_cost_expr = gp.quicksum(
                self.day['p_da'][t] * (P_imp[t] - P_exp[t]) +
                (1.0 - self.contract['beta']) * self.day['tau_imp'] * P_imp[t] +
                (1.0 - self.contract['beta']) * self.day['tau_exp'] * P_exp[t] +
                self.contract['alpha'] * E_exc[t]
                for t in H
            )
            total_internal_revenue = gp.quicksum(
                dual_obj[i_idx]
                - gp.quicksum(
                    i['c_L'] * delta[i_idx, t] + (i['c_pv'] * g[i_idx, t] if i['has_pv'] else 0.0)
                    for t in H
                )
                for i_idx, i in enumerate(I)
            )
            m.addConstr(total_internal_revenue == total_dso_cost_expr, name="BudgetBalance")

        # 7. Individual Rationality constraint (DP_IR variant) via Strong Duality
        if self.enable_ir and ir_bounds is not None:
            for i_idx in range(n_members):
                m.addConstr(dual_obj[i_idx] <= ir_bounds[i_idx] + ir_slack[i_idx], name=f"IR_member_{i_idx}")

        # 8. Objective Function
        total_dso_cost = gp.quicksum(
            self.day['p_da'][t] * (P_imp[t] - P_exp[t]) +
            (1.0 - self.contract['beta']) * self.day['tau_imp'] * P_imp[t] +
            (1.0 - self.contract['beta']) * self.day['tau_exp'] * P_exp[t] +
            self.contract['alpha'] * E_exc[t]
            for t in H
        )
        total_member_op_cost = gp.quicksum(
            I[i_idx]['c_L'] * delta[i_idx, t] + (I[i_idx]['c_pv'] * g[i_idx, t] if I[i_idx]['has_pv'] else 0.0)
            for i_idx in range(n_members) for t in H
        )

        if self.feasibility_only:
            m.setObjective(0.0, GRB.MINIMIZE)
        elif self.relax_ir_slack:
            # Lexicographic-style penalty: minimize total IR slack first, then social cost
            m.setObjective(1000.0 * gp.quicksum(ir_slack[i_idx] for i_idx in range(n_members)) + total_dso_cost + total_member_op_cost, GRB.MINIMIZE)
        else:
            m.setObjective(total_dso_cost + total_member_op_cost, GRB.MINIMIZE)

    def solve(self, x_start=None):
        """x_start: uniform price vector (24) used as partial MIP start (e.g. the DP_cap prices)."""
        if x_start is not None:
            self.model.update()
            for t in self.hours:
                if self.allow_discrimination:
                    for i_idx in range(len(self.members)):
                        self.model.getVarByName(f"x_price[{i_idx},{t}]").Start = x_start[t]
                else:
                    self.model.getVarByName(f"x_price[{t}]").Start = x_start[t]
        self.model.optimize()
        if self.model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT] and self.model.SolCount > 0:
            if self.allow_discrimination:
                posted_prices = [[self.model.getVarByName(f"x_price[{i_idx},{t}]").X for t in self.hours] for i_idx in range(len(self.members))]
            else:
                posted_prices = [self.model.getVarByName(f"x_price[{t}]").X for t in self.hours]
            return posted_prices, self.model.ObjVal
        return None, None

    def extract_summary_metrics(self):
        if self.model.status not in [GRB.OPTIMAL, GRB.TIME_LIMIT] or self.model.SolCount == 0:
            return None
        p_imp = [self.model.getVarByName(f"P_imp[{t}]").X for t in self.hours]
        p_exp = [self.model.getVarByName(f"P_exp[{t}]").X for t in self.hours]
        e_exc = [self.model.getVarByName(f"E_exc[{t}]").X for t in self.hours]

        C_cost = sum(
            self.day['p_da'][t] * (p_imp[t] - p_exp[t])
            + (1.0 - self.contract['beta']) * self.day['tau_imp'] * p_imp[t]
            + (1.0 - self.contract['beta']) * self.day['tau_exp'] * p_exp[t]
            for t in self.hours
        )
        D_cost = sum(
            self.members[i_idx]['c_L'] * self.model.getVarByName(f"delta_{i_idx}_{t}").X
            + (self.members[i_idx]['c_pv'] * self.model.getVarByName(f"g_{i_idx}_{t}").X if self.members[i_idx]['has_pv'] else 0.0)
            for i_idx in range(len(self.members)) for t in self.hours
        )
        P_cost = sum(self.contract['alpha'] * e_exc[t] for t in self.hours)
        social_cost = C_cost + D_cost + P_cost

        blocking = []
        if self.relax_ir_slack:
            for i_idx, i in enumerate(self.members):
                sv = self.model.getVarByName(f"ir_slack[{i_idx}]").X
                if sv > 1e-3:
                    blocking.append((i['id'], sv))

        return {
            'daily_import': sum(p_imp),
            'peak_import': max(p_imp),
            'exceedance': sum(e_exc),
            'C': C_cost,
            'D': D_cost,
            'P': P_cost,
            'total_cost': social_cost,
            'net_import': [p_imp[t] - p_exp[t] for t in self.hours],
            'blocking_members': blocking,
        }

    def extract_member_metrics(self, baseline_costs):
        metrics = []
        for i_idx, i in enumerate(self.members):
            if self.allow_discrimination:
                bill = sum(
                    self.model.getVarByName(f"x_price[{i_idx},{t}]").X * self.model.getVarByName(f"q_{i_idx}_{t}").X
                    for t in self.hours
                )
            else:
                bill = sum(
                    self.model.getVarByName(f"x_price[{t}]").X * self.model.getVarByName(f"q_{i_idx}_{t}").X
                    for t in self.hours
                )
            disutil = sum(
                i['c_L'] * self.model.getVarByName(f"delta_{i_idx}_{t}").X
                + (i['c_pv'] * self.model.getVarByName(f"g_{i_idx}_{t}").X if i['has_pv'] else 0.0)
                for t in self.hours
            )
            m_cost = bill + disutil
            baseline = baseline_costs[i_idx]
            metrics.append({
                'member_id': i['id'],
                'bill': bill,
                'disutility': disutil,
                'actual_cost': m_cost,
                'baseline_cost': baseline,
                'savings': baseline - m_cost
            })
        return metrics

    def validate(self, ir_bounds=None, tol=1e-3):
        """Post-solve checks: (a) strong duality per member, (b) every member is in best response (LP),
        (c) budget-balance residual, (d) IR evaluated on the primal cost."""
        if self.model.SolCount == 0:
            return None
        V = lambda n: self.model.getVarByName(n).X
        n = len(self.members)
        prices = [[V(f"x_price[{i},{t}]") if self.allow_discrimination else V(f"x_price[{t}]") for t in self.hours] for i in range(n)]
        sd, br, bills, ir_viol = 0.0, 0.0, 0.0, []
        for i_idx, i in enumerate(self.members):
            q = [V(f"q_{i_idx}_{t}") for t in self.hours]
            op = sum(i['c_L'] * V(f"delta_{i_idx}_{t}") + (i['c_pv'] * V(f"g_{i_idx}_{t}") if i['has_pv'] else 0.0) for t in self.hours)
            bill = sum(prices[i_idx][t] * q[t] for t in self.hours)
            bills += bill
            sd = max(sd, abs(self._dual_obj[i_idx].getValue() - (bill + op)))
            br = max(br, (bill + op) - member_best_response(i, prices[i_idx])[0])
            if ir_bounds is not None and bill + op > ir_bounds[i_idx] + tol:
                ir_viol.append((i['id'], bill + op - ir_bounds[i_idx]))
        s = self.extract_summary_metrics()
        dso = s['C'] + s['P']
        return {'sd_residual': sd, 'br_residual': br, 'bb_surplus': bills - dso, 'ir_violations': ir_viol}

    def detect_indifferent_hours_lp(self, prices, tol=1e-3):
        """Member-hour (i,t) is indifferent if, among the member's OPTIMAL responses to the posted prices, q_{i,t} is not unique.
        For every (i,t), q_{i,t} is minimised and maximised over the optimal face (LP). This is the correct test:
        mu_dev_pos = mu_dev_neg = 0 (old test) does not imply indifference."""
        out = []
        for i_idx, i in enumerate(self.members):
            p_i = prices[i_idx] if self.allow_discrimination else prices
            v_opt, lp, q, obj = member_best_response(i, p_i, keep=True)
            lp.addConstr(obj <= v_opt + 1e-7)
            for t in self.hours:
                lp.setObjective(q[t], GRB.MINIMIZE); lp.optimize(); lo = lp.ObjVal
                lp.setObjective(q[t], GRB.MAXIMIZE); lp.optimize(); hi = lp.ObjVal
                if hi - lo > tol:
                    out.append((i['id'], t, lo, hi))
        return out

    def detect_indifferent_hours(self):
        indifferent = []
        for i_idx, i in enumerate(self.members):
            for t in self.hours:
                mu_pos = self.model.getVarByName(f"mu_dev_pos_{i_idx}_{t}").X
                mu_neg = self.model.getVarByName(f"mu_dev_neg_{i_idx}_{t}").X
                if abs(mu_pos) < 1e-3 and abs(mu_neg) < 1e-3:
                    indifferent.append((i_idx, t))
        return indifferent


def member_best_response(i, prices, keep=False):
    """Member LP at the given prices. Returns (optimal cost[, model, q, objective])."""
    lp = gp.Model(); lp.setParam('OutputFlag', 0)
    H = range(24)
    l = lp.addVars(H, lb=i['l_min'], ub=i['l_max']); d = lp.addVars(H, lb=0.0)
    g = lp.addVars(H, lb=0.0, ub=i['pv_max']) if i['has_pv'] else {t: 0.0 for t in H}
    if i['has_battery']:
        pc = lp.addVars(H, lb=0.0, ub=i['p_ch_max']); pd = lp.addVars(H, lb=0.0, ub=i['p_dis_max'])
        s = lp.addVars(H, lb=i['s_min'], ub=i['s_max'])
    else:
        pc = pd = s = {t: 0.0 for t in H}
    lp.addConstr(gp.quicksum(l[t] for t in H) >= i['min_daily_energy'])
    for t in H:
        lp.addConstr(l[t] - i['l_ref'][t] <= d[t]); lp.addConstr(i['l_ref'][t] - l[t] <= d[t])
        if i['has_battery']:
            prev = i['s_init'] if t == 0 else s[t - 1]
            lp.addConstr(s[t] == prev + i['eta_ch'] * pc[t] - pd[t] / i['eta_dis'])
    if i['has_battery']:
        lp.addConstr(s[23] == i['s_init'])
    q = {t: l[t] + pc[t] - pd[t] - g[t] for t in H}
    obj = gp.quicksum(prices[t] * q[t] + i['c_L'] * d[t] + (i['c_pv'] * g[t] if i['has_pv'] else 0.0) for t in H)
    lp.setObjective(obj, GRB.MINIMIZE); lp.optimize()
    return (lp.ObjVal, lp, q, obj) if keep else (lp.ObjVal,)


def compute_q1_member_costs(data, cap_scale=1.0):
    """Computes per-member costs under Reference (R) and Individual Contract (I) at a given cap_scale."""
    c = data.contract
    ref_costs, ind_costs = [], []
    for m in data.members:
        cap_i = [float(v) * float(cap_scale) for v in c.individual_capacity_limit_kW[m.consumer_id]]
        for mode in ("R", "I"):
            rm = gp.Model()
            rm.setParam('OutputFlag', 0)
            l_r = rm.addVars(24, lb=m.load_lower_kWh, ub=m.load_upper_kWh)
            d_r = rm.addVars(24, lb=0.0)
            p_imp_r = rm.addVars(24, lb=0.0)
            p_exp_r = rm.addVars(24, lb=0.0)
            e_exc_r = rm.addVars(24, lb=0.0)
            g_r = rm.addVars(24, lb=0.0, ub=m.pv_available) if m.has_pv else {t: 0.0 for t in range(24)}
            if m.has_battery:
                pch_r = rm.addVars(24, lb=0.0, ub=m.battery_max_charge_kW)
                pdis_r = rm.addVars(24, lb=0.0, ub=m.battery_max_discharge_kW)
                s_r = rm.addVars(24, lb=0.0, ub=m.battery_capacity_kWh)
            else:
                pch_r = pdis_r = s_r = {t: 0.0 for t in range(24)}

            min_e = float(m.min_daily_energy_kWh) if m.min_daily_energy_kWh is not None else float(sum(m.reference_load))
            rm.addConstr(gp.quicksum(l_r[t] for t in range(24)) >= min_e)
            beta_eff = float(c.tariff_discount_ratio) if mode == "I" else 0.0
            alpha_eff = float(c.penalty_DKK_per_kWh) if mode == "I" else 0.0

            for t in range(24):
                rm.addConstr(l_r[t] - float(m.reference_load[t]) <= d_r[t])
                rm.addConstr(float(m.reference_load[t]) - l_r[t] <= d_r[t])
                rm.addConstr(p_imp_r[t] - p_exp_r[t] == l_r[t] + pch_r[t] - pdis_r[t] - g_r[t])
                if mode == "I":
                    rm.addConstr(e_exc_r[t] >= p_imp_r[t] - cap_i[t])
                if m.has_battery:
                    prev_s = float(m.battery_initial_soc_kWh) if t == 0 else s_r[t - 1]
                    rm.addConstr(
                        s_r[t] == prev_s
                        + float(m.battery_charging_efficiency) * pch_r[t]
                        - (1.0 / float(m.battery_discharging_efficiency)) * pdis_r[t]
                    )
                    if t == 23:
                        rm.addConstr(s_r[t] == float(m.battery_initial_soc_kWh))

            rm.setObjective(
                gp.quicksum(
                    float(data.energy_price[t]) * (p_imp_r[t] - p_exp_r[t])
                    + (1.0 - beta_eff) * float(data.import_tariff) * p_imp_r[t]
                    + (1.0 - beta_eff) * float(data.export_tariff) * p_exp_r[t]
                    + alpha_eff * e_exc_r[t]
                    + float(m.linear_disutility) * d_r[t]
                    + (float(m.pv_marginal_cost) * g_r[t] if m.has_pv else 0.0)
                    for t in range(24)
                ),
                GRB.MINIMIZE,
            )
            rm.optimize()
            if mode == "R":
                ref_costs.append(float(rm.ObjVal))
            else:
                ind_costs.append(float(rm.ObjVal))
    return ref_costs, ind_costs


def solve_centralized_scaled(members_data, contract_data, day_data, cap_scale=1.0):
    """Solves Centralized Community Model (C) at a given cap_scale for sensitivity comparisons."""
    m = gp.Model("Centralized_Scaled")
    m.setParam('OutputFlag', 0)
    H = range(24)
    n_m = len(members_data)
    cap = [float(v) * float(cap_scale) for v in contract_data['cap']]

    P_imp = m.addVars(H, lb=0.0)
    P_exp = m.addVars(H, lb=0.0)
    E_exc = m.addVars(H, lb=0.0)

    q, l, delta, p_ch, p_dis, s, g = {}, {}, {}, {}, {}, {}, {}
    for idx, i in enumerate(members_data):
        m.addConstr(gp.quicksum(l[idx, t] for t in H) >= i['min_daily_energy']) if False else None
        for t in H:
            q[idx, t] = m.addVar(lb=-GRB.INFINITY)
            l[idx, t] = m.addVar(lb=i['l_min'][t], ub=i['l_max'][t])
            delta[idx, t] = m.addVar(lb=0.0)
            g[idx, t] = m.addVar(lb=0.0, ub=i['pv_max'][t]) if i['has_pv'] else 0.0
            if i['has_battery']:
                p_ch[idx, t] = m.addVar(lb=0.0, ub=i['p_ch_max'])
                p_dis[idx, t] = m.addVar(lb=0.0, ub=i['p_dis_max'])
                s[idx, t] = m.addVar(lb=i['s_min'], ub=i['s_max'])
            else:
                p_ch[idx, t] = p_dis[idx, t] = s[idx, t] = 0.0

    for idx, i in enumerate(members_data):
        m.addConstr(gp.quicksum(l[idx, t] for t in H) >= i['min_daily_energy'])
        for t in H:
            m.addConstr(q[idx, t] == l[idx, t] + p_ch[idx, t] - p_dis[idx, t] - g[idx, t])
            m.addConstr(l[idx, t] - i['l_ref'][t] <= delta[idx, t])
            m.addConstr(i['l_ref'][t] - l[idx, t] <= delta[idx, t])
            if i['has_battery']:
                prev_s = i['s_init'] if t == 0 else s[idx, t - 1]
                m.addConstr(s[idx, t] == prev_s + i['eta_ch'] * p_ch[idx, t] - (1.0 / i['eta_dis']) * p_dis[idx, t])
                if t == 23:
                    m.addConstr(s[idx, t] == i['s_init'])

    for t in H:
        m.addConstr(gp.quicksum(q[idx, t] for idx in range(n_m)) == P_imp[t] - P_exp[t])
        m.addConstr(E_exc[t] >= P_imp[t] - cap[t])

    m.setObjective(
        gp.quicksum(
            day_data['p_da'][t] * (P_imp[t] - P_exp[t])
            + (1.0 - contract_data['beta']) * day_data['tau_imp'] * P_imp[t]
            + (1.0 - contract_data['beta']) * day_data['tau_exp'] * P_exp[t]
            + contract_data['alpha'] * E_exc[t]
            for t in H
        ) + gp.quicksum(
            members_data[idx]['c_L'] * delta[idx, t] + (members_data[idx]['c_pv'] * g[idx, t] if members_data[idx]['has_pv'] else 0.0)
            for idx in range(n_m) for t in H
        ),
        GRB.MINIMIZE,
    )
    m.optimize()
    return float(m.ObjVal)



# =============================================================================
# PART D: Sensitivity on the tariff discount beta, with IR measured against R
# =============================================================================
BETA_SWEEP = [0.75, 0.65, 0.55, 0.45, 0.35]


def run_beta_study(members_data, contract_data, day_data, ref_costs_R, fig_dir=None):
    """BB + IR(vs R) under uniform prices, for decreasing beta.
    Key fact (proof by arithmetic, no solver needed): with BB, the members together pay exactly the community cost, so
    sum_i Psi_i = SC(DP) >= SC(C). IR vs R requires sum_i Psi_i <= sum_i C_i^R. Hence BB + IR(vs R) is INFEASIBLE for
    every price scheme (uniform or discriminated) whenever C(beta) > sum_i C_i^R, and any relaxation needs a total IR
    violation of at least C(beta) - sum_i C_i^R. The threshold beta* solves C(beta*) = sum_i C_i^R (bisection on the LP).
    For beta >= beta* the question is open and is answered by the MILP (+ feasibility check)."""
    sum_R = float(sum(ref_costs_R))
    C_of = lambda b: solve_centralized_scaled(members_data, {**contract_data, 'beta': b}, day_data)  # noqa: E731
    lo_b, hi_b = 0.0, 1.0
    if C_of(hi_b) > sum_R:
        beta_star = None
    elif C_of(lo_b) <= sum_R:
        beta_star = 0.0
    else:
        for _ in range(30):
            mid = 0.5 * (lo_b + hi_b)
            lo_b, hi_b = (mid, hi_b) if C_of(mid) > sum_R else (lo_b, mid)
        beta_star = hi_b
    print("\n=== Sensitivity Study: tariff discount beta, BB + IR measured against R (no contract) ===")
    print(f"sum_i C_i^R = {sum_R:.2f} DKK (independent of beta).  Threshold beta* = "
          f"{'none' if beta_star is None else f'{beta_star:.3f}'}: for beta < beta*, C(beta) > sum R, so BB+IR(vs R) is "
          "PROVEN infeasible for any prices.")
    print(f"Time limit {TL_SENS}s per MILP. '*' = not proven optimal; 'NoSol' = nothing found in time (not proven infeasible).")
    print("Columns: DP_BB+IR(R) = uniform prices; Disc. = per-member (discriminated) prices, BB + IR vs R. "
          "'cert.' = the DP_BB prices already satisfy IR vs R for every member (feasibility proven without the MILP).")
    print(f"{'beta':<6} | {'C(beta)':<9} | {'sum R':<9} | {'DP_BB':<9} | {'DP_BB+IR(R)':<12} | {'Disc.':<9} | {'status / blocking members'}")
    print("-" * 140)
    recs = []
    for b in BETA_SWEEP:
        C_b = C_of(b)
        mk = lambda **kw: DynamicPricingModel(members_data, contract_data, day_data, beta_override=b,  # noqa: E731
                                              time_limit=TL_SENS, **kw)
        m_bb = mk(enable_bb=True, enable_ir=False); m_bb.build_model(); m_bb.solve()
        x_bb = [m_bb.model.getVarByName(f"x_price[{t}]").X for t in range(24)] if m_bb.model.SolCount > 0 else None
        r_bb = m_bb.extract_summary_metrics()
        rec = {'beta': b, 'C': C_b, 'sum_R': sum_R, 'DP_BB': r_bb['total_cost'] if r_bb else None, 'DP_BBIR': None,
               'DISC': None}
        cell_disc = "Infeas." if C_b > sum_R + 1e-6 else "-"
        if C_b > sum_R + 1e-6:
            # proven infeasible -> who absorbs the shortfall? (relaxed model; the total slack is at least C - sum R)
            m_rel = mk(enable_bb=True, enable_ir=True, relax_ir_slack=True)
            m_rel.build_model(ir_bounds=ref_costs_R); m_rel.solve(x_start=x_bb)
            r_rel = m_rel.extract_summary_metrics()
            blk = ", ".join(f"{cid}(+{sl:.1f})" for cid, sl in (r_rel['blocking_members'] if r_rel else []))
            cell_bbir = "Infeas."
            note = (f"PROVEN infeasible (C - sum R = {C_b - sum_R:.2f} DKK must be absorbed). Relaxed model "
                    f"[{status_tag(m_rel)}]: {blk or 'n/a'}")
            rec.update({'regime': 'infeasible (proven)', 'blocking': r_rel['blocking_members'] if r_rel else []})
        else:
            # (a) free certificate: do the DP_BB prices (BB already holds) satisfy IR vs R for every member?
            viol_bb = []
            if r_bb is not None:
                viol_bb = [(row['member_id'], -row['savings']) for row in m_bb.extract_member_metrics(ref_costs_R)
                           if row['savings'] < -1e-4]
            # (b) discriminated prices: does ANY price scheme satisfy BB + IR vs R?
            m_d = solve_best(lambda: mk(enable_bb=True, enable_ir=True, allow_discrimination=True), [x_bb], ir_bounds=ref_costs_R)
            r_d = m_d.extract_summary_metrics()
            cell_disc = cell(m_d, r_d)
            rec['DISC'] = r_d['total_cost'] if r_d else None
            hint = ("" if not viol_bb else
                    " | at DP_BB prices IR(R) fails for: " + ", ".join(f"{c}(+{v:.1f})" for c, v in sorted(viol_bb, key=lambda z: -z[1])[:5]))
            if r_bb is not None and not viol_bb:
                cell_bbir, note = "cert.", "FEASIBLE: the DP_BB prices satisfy BB and IR vs R (certificate, cost = C)"
                rec.update({'DP_BBIR': r_bb['total_cost'], 'regime': 'feasible (certificate)'})
                print(f"{b:<6.2f} | {C_b:<9.2f} | {sum_R:<9.2f} | {cell(m_bb, r_bb):<9} | {cell_bbir:<12} | {cell_disc:<9} | {note}")
                recs.append(rec)
                continue
            m_bi = solve_best(lambda: mk(enable_bb=True, enable_ir=True), [None, x_bb], ir_bounds=ref_costs_R)
            r_bi = m_bi.extract_summary_metrics()
            if r_bi is not None:
                cell_bbir = cell(m_bi, r_bi); note = f"feasible [{status_tag(m_bi)}]"
                rec.update({'DP_BBIR': r_bi['total_cost'], 'regime': 'feasible'})
            elif m_bi.model.Status == GRB.INFEASIBLE:
                cell_bbir = "Infeas."; note = "PROVEN infeasible by the solver (uniform prices cannot satisfy IR vs R)"
                rec['regime'] = 'infeasible (solver)'
            else:
                m_fc = mk(enable_bb=True, enable_ir=True, feasibility_only=True)
                m_fc.build_model(ir_bounds=ref_costs_R); m_fc.solve(x_start=x_bb)
                if m_fc.model.SolCount > 0:
                    cell_bbir = "Feas.(chk)"; note = "feasible (feasibility check), cost not optimised"; rec['regime'] = 'feasible'
                elif m_fc.model.Status == GRB.INFEASIBLE:
                    cell_bbir = "Infeas."; note = "PROVEN infeasible (feasibility check)"; rec['regime'] = 'infeasible (solver)'
                else:
                    cell_bbir = "NoSol"; note = "uniform: undecided within the time limit"; rec['regime'] = 'undecided'
            note += hint
        print(f"{b:<6.2f} | {C_b:<9.2f} | {sum_R:<9.2f} | {cell(m_bb, r_bb):<9} | {cell_bbir:<12} | {cell_disc:<9} | {note}")
        recs.append(rec)

    if fig_dir is not None:
        Path(fig_dir).mkdir(parents=True, exist_ok=True)
        bs = [r['beta'] for r in recs]
        plt.figure(figsize=(9, 5))
        bb_grid = np.linspace(min(bs), max(bs), 25)
        plt.plot(bb_grid, [C_of(x) for x in bb_grid], 'b-', lw=2, label='Centralized C(β) = lower bound for any pricing')
        plt.axhline(sum_R, color='k', ls='--', label=r'$\sum_i C_i^R$ (IR vs R budget)')
        pts = [(r['beta'], r['DP_BBIR']) for r in recs if r['DP_BBIR'] is not None]
        if pts:
            plt.plot([p[0] for p in pts], [p[1] for p in pts], 'md', ms=9, label=r'$\mathcal{DP}^{BB+IR}$ (uniform, IR vs R)')
        dpts = [(r['beta'], r['DISC']) for r in recs if r.get('DISC') is not None]
        if dpts:
            plt.plot([p[0] for p in dpts], [p[1] for p in dpts], 'gs', ms=7, mfc='none', mew=2,
                     label=r'$\mathcal{DP}^{BB+IR}$ discriminated (IR vs R)')
        if beta_star is not None and beta_star > min(bs):
            plt.axvspan(min(bs), beta_star, color='red', alpha=.12, label=f'BB+IR(vs R) proven infeasible (β < {beta_star:.2f})')
        plt.xlabel(r'Tariff discount $\beta$'); plt.ylabel('Total community cost (DKK)')
        plt.title('Question 2: feasibility regimes of BB + IR (vs R) as the discount shrinks', fontweight='bold')
        plt.grid(ls=':', alpha=.6); plt.legend(fontsize=9); plt.tight_layout()
        plt.savefig(fig_dir / 'dp_sensitivity_beta.png', dpi=300)
    return beta_star, recs


def main(only_beta=False):
    print("=== Loading Question 1 Community Base Case Data (main.py structure) ===")
    com = load_community("base", day="d1")
    c = com.contract

    # Direct calls to Question 1 models (exact match with main.py)
    results_ref = ReferenceModel(com).solve()
    results_ind = IndividualModel(com).solve()
    results_com = CommunityModel(com).solve()

    total_ref_cost = float(results_ref["total_cost"])
    total_ind_cost = float(results_ind["total_cost"])
    total_comm_cost = float(results_com["total_cost"])
    ref_costs_R, ind_costs_I = compute_q1_member_costs(com, cap_scale=1.0)

    day_data = {
        'p_da': [float(x) for x in com.energy_price],
        'tau_imp': float(com.import_tariff),
        'tau_exp': float(com.export_tariff),
    }
    cap_list = [float(x) for x in c.capacity_limit_kW]
    cap_val_default = cap_list[0]
    contract_data = {
        'beta': float(c.tariff_discount_ratio),
        'alpha': float(c.penalty_DKK_per_kWh),
        'cap': cap_list,
    }

    members_data = []
    for m in com.members:
        l_ref = [float(x) for x in m.reference_load]
        l_min = [float(x) for x in m.load_lower_kWh] if m.load_lower_kWh is not None else [float(m.load_min_kWh)] * 24
        l_max = [float(x) for x in m.load_upper_kWh] if m.load_upper_kWh is not None else [float(m.load_max_kWh)] * 24
        min_daily_e = float(m.min_daily_energy_kWh) if m.min_daily_energy_kWh is not None else sum(l_ref)

        m_dict = {
            'id': m.consumer_id,
            'l_ref': l_ref,
            'min_daily_energy': min_daily_e,
            'c_L': float(m.linear_disutility),
            'l_min': l_min,
            'l_max': l_max,
            'has_pv': m.has_pv,
            'pv_max': [float(x) for x in m.pv_available] if m.has_pv else [0.0] * 24,
            'c_pv': float(m.pv_marginal_cost) if m.has_pv else 0.0,
            'has_battery': m.has_battery,
        }
        if m.has_battery:
            m_dict.update({
                'p_ch_max': float(m.battery_max_charge_kW),
                'p_dis_max': float(m.battery_max_discharge_kW),
                's_min': 0.0,
                's_max': float(m.battery_capacity_kWh),
                's_init': float(m.battery_initial_soc_kWh),
                'eta_ch': float(m.battery_charging_efficiency),
                'eta_dis': float(m.battery_discharging_efficiency),
            })
        members_data.append(m_dict)

    if only_beta:                                   # python point2.py beta  -> runs Part D only
        fd = project_root / "figures"; fd.mkdir(parents=True, exist_ok=True)
        run_beta_study(members_data, contract_data, day_data, ref_costs_R, fig_dir=fd)
        return

    # =========================================================================
    # PART A: Base Case Three-Step Decomposition + Combined BB+IR & Discrimination
    # =========================================================================
    print("\n[Step 1/5] Solving DP_cap (Cap only)...")
    dp_cap = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=False, enable_ir=False)
    dp_cap.build_model()
    prices_cap, _ = dp_cap.solve()
    res_cap = dp_cap.extract_summary_metrics()

    print("[Step 2/5] Solving DP_BB (Budget Balance)...")
    dp_bb = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=False)
    dp_bb.build_model()
    prices_bb, _ = dp_bb.solve(x_start=prices_cap)
    res_bb = dp_bb.extract_summary_metrics()

    print("[Step 3/5] Solving DP_IR (Individual Rationality vs Model I)...")
    dp_ir = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=False, enable_ir=True)
    dp_ir.build_model(ir_bounds=ind_costs_I)
    prices_ir, _ = dp_ir.solve(x_start=prices_cap)
    res_ir = dp_ir.extract_summary_metrics()

    print("[Step 4/5] Solving DP_BB+IR (Combined BB + IR under uniform prices)...")
    # best of two runs: no warm start / warm start from the DP_BB prices (which already satisfy BB)
    dp_bb_ir = solve_best(lambda: DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True),
                          [None, prices_bb], ir_bounds=ind_costs_I)
    prices_bb_ir = ([dp_bb_ir.model.getVarByName(f"x_price[{t}]").X for t in range(24)]
                    if dp_bb_ir.model.SolCount > 0 else None)
    res_bb_ir = dp_bb_ir.extract_summary_metrics()

    blocking_base = []
    if res_bb_ir is None:
        print(f"   -> Uniform DP_BB+IR: {status_tag(dp_bb_ir)}. Identifying blocking members via minimum IR slack...")
        dp_relax = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True, relax_ir_slack=True)
        dp_relax.build_model(ir_bounds=ind_costs_I)
        dp_relax.solve(x_start=prices_cap)
        res_relax = dp_relax.extract_summary_metrics()
        blocking_base = res_relax['blocking_members'] if res_relax else []

    print("[Step 5/5] Solving DP_BB+IR_disc (Per-consumer price discrimination x_{i,t})...")
    dp_disc = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True, allow_discrimination=True)
    dp_disc.build_model(ir_bounds=ind_costs_I)
    _, _ = dp_disc.solve(x_start=prices_bb_ir if prices_bb_ir is not None else prices_cap)
    res_disc = dp_disc.extract_summary_metrics()

    # --- Summary Table ---
    print("\n" + "=" * 122)
    print(f"{'Model / Pricing Variant':<28} | {'Cost (DKK)':<10} | {'Daily Imp':<10} | {'Peak Imp':<9} | {'Exceed.':<8} | {'WR vs I':<8} | {'WR vs R':<8} | {'Solver status'}")
    print("=" * 122)
    print(f"{'Reference (R)':<28} | {total_ref_cost:<10.2f} | {results_ref['daily_import']:<10.2f} | {results_ref['peak_import']:<9.2f} | {results_ref['exceedance']:<8.2f} | {'--':<8} | {'0.0%':<8}")
    print(f"{'Individual (I)':<28} | {total_ind_cost:<10.2f} | {results_ind['daily_import']:<10.2f} | {results_ind['peak_import']:<9.2f} | {results_ind['exceedance']:<8.2f} | {'0.0%':<8} | {'--':<8}")
    print(f"{'Centralized (C)':<28} | {total_comm_cost:<10.2f} | {results_com['daily_import']:<10.2f} | {results_com['peak_import']:<9.2f} | {results_com['exceedance']:<8.2f} | {'100.0%':<8} | {'100.0%':<8}")
    for name, res, mdl in [('DP_cap (Cap only)', res_cap, dp_cap),
                           ('DP_BB (Budget Balance)', res_bb, dp_bb),
                           ('DP_IR (Ind. Rationality)', res_ir, dp_ir),
                           ('DP_BB+IR (Uniform)', res_bb_ir, dp_bb_ir),
                           ('DP_BB+IR (Discriminated)', res_disc, dp_disc)]:
        if res is not None:
            val = res['total_cost']
            wr_I = 100.0 * (total_ind_cost - val) / (total_ind_cost - total_comm_cost)
            wr_R = 100.0 * (total_ref_cost - val) / (total_ref_cost - total_comm_cost)
            print(f"{name:<28} | {val:<10.2f} | {res['daily_import']:<10.2f} | {res['peak_import']:<9.2f} | {res['exceedance']:<8.2f} | {wr_I:>6.1f}% | {wr_R:>6.1f}% | {status_tag(mdl)}")
        else:
            print(f"{name:<28} | {cell(mdl, None):<10} | {'--':<10} | {'--':<9} | {'--':<8} | {'N/A':<8} | {'N/A':<8} | {status_tag(mdl)}")
    print("=" * 122)
    print("If the status is 'TL gap x%', the cost is an upper bound: the true optimum can be up to x% lower.")

    if blocking_base:
        print("Blocking members preventing uniform DP_BB+IR:", ", ".join(f"{cid} (+{sl:.2f} DKK)" for cid, sl in blocking_base))

    # --- Per-member breakdown under DP_IR ---
    if res_bb_ir is not None:
        print("\n=== Per-Member Metrics & Savings under DP_BB+IR (vs Individual Contract I) ===")
        print("(DP_IR alone is not shown: without BB the manager can pay members arbitrary transfers at the same social cost,")
        print(" so its per-member bills are not meaningful. Under BB+IR the money is balanced.)")
        print(f"{'Member ID':<10} | {'Bill (DKK)':<12} | {'Disutil.':<10} | {'DP Cost':<12} | {'Model I':<12} | {'Savings':<10}")
        print("-" * 80)
        for m_row in dp_bb_ir.extract_member_metrics(ind_costs_I):
            print(f"{m_row['member_id']:<10} | {m_row['bill']:<12.2f} | {m_row['disutility']:<10.2f} | "
                  f"{m_row['actual_cost']:<12.2f} | {m_row['baseline_cost']:<12.2f} | {m_row['savings']:<10.2f}")

    # --- [NEW] validation: strong duality, best response, BB and IR on the primal cost
    print("\n=== Validation (sd = |dual_obj - primal cost|, br = cost - LP best response) ===")
    for name, mdl, bnd in [('DP_cap', dp_cap, None), ('DP_BB', dp_bb, None), ('DP_IR', dp_ir, ind_costs_I),
                           ('DP_BB+IR', dp_bb_ir, ind_costs_I), ('DP_BB+IR_disc', dp_disc, ind_costs_I)]:
        v = mdl.validate(bnd)
        if v:
            print(f"{name:<15} sd={v['sd_residual']:.1e}  br={v['br_residual']:.1e}  BB surplus={v['bb_surplus']:+.3f} DKK  "
                  f"IR violations={v['ir_violations'] if bnd is not None else '-'}")

    if res_cap is not None:
        indiff = dp_cap.detect_indifferent_hours_lp(prices_cap)
        print(f"\n[Analysis] {len(indiff)}/{24 * len(members_data)} member-hours with non-unique optimal q_(i,t) under DP_cap prices.")

    # =========================================================================
    # PART B: Sensitivity Study on DSO Capacity Cap (1.0x, 0.8x, 0.6x, 0.4x)
    # =========================================================================
    print("\n=== Sensitivity Study: Tightening DSO Import Cap (cap_scale) ===")
    print(f"Time limit {TL_SENS}s per model; warm start from the DP_cap prices at the same cap. "
          "'*' = time limit reached (cost not proven optimal), 'NoSol' = no solution found in the time limit (NOT proven "
          "infeasible), 'Infeas.' = proven infeasible, 'Feas.(chk)' = a feasibility check found prices satisfying BB+IR "
          "(cost not optimised). DP_BB+IR = best of two runs (no warm start / warm start from DP_BB).")
    print(f"{'Cap Scale':<10} | {'Cap (kW)':<9} | {'Model I':<9} | {'Central C':<9} | {'DP_cap':<9} | {'DP_BB':<9} | {'DP_IR':<9} | {'DP_BB+IR':<11} | {'Blocking Members (if BB+IR not solved)'}")
    print("-" * 135)

    cap_scales = [1.0, 0.8, 0.6, 0.4]
    sens_records = []
    for sc in cap_scales:
        _, ind_sc = compute_q1_member_costs(com, cap_scale=sc)
        tot_I_sc = sum(ind_sc)
        tot_C_sc = solve_centralized_scaled(members_data, contract_data, day_data, cap_scale=sc)

        m_cap = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=False, enable_ir=False, cap_scale=sc, time_limit=TL_SENS)
        m_cap.build_model()
        x_cap_sc, _ = m_cap.solve()
        r_cap = m_cap.extract_summary_metrics()

        m_bb = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=False, cap_scale=sc, time_limit=TL_SENS)
        m_bb.build_model()
        m_bb.solve(x_start=x_cap_sc)
        r_bb = m_bb.extract_summary_metrics()

        m_ir = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=False, enable_ir=True, cap_scale=sc, time_limit=TL_SENS)
        m_ir.build_model(ir_bounds=ind_sc)
        x_ir_sc, _ = m_ir.solve(x_start=x_cap_sc)
        r_ir = m_ir.extract_summary_metrics()

        x_bb_sc = ([m_bb.model.getVarByName(f"x_price[{t}]").X for t in range(24)] if m_bb.model.SolCount > 0 else None)
        m_bbir = solve_best(lambda: DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True,
                                                        cap_scale=sc, time_limit=TL_SENS),
                            [None, x_bb_sc], ir_bounds=ind_sc)
        r_bbir = m_bbir.extract_summary_metrics()
        feas_note = ""
        if r_bbir is None and m_bbir.model.Status != GRB.INFEASIBLE:
            # pure feasibility check (objective 0): much easier than optimising; either finds prices or proves none exist
            m_fc = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True,
                                       cap_scale=sc, time_limit=TL_SENS, feasibility_only=True)
            m_fc.build_model(ir_bounds=ind_sc)
            m_fc.solve(x_start=x_bb_sc)
            if m_fc.model.SolCount > 0:
                feas_note = f"FEASIBLE (feasibility check found prices, cost {m_fc.extract_summary_metrics()['total_cost']:.2f}, not optimised)"
            elif m_fc.model.Status == GRB.INFEASIBLE:
                m_bbir = m_fc                       # proven infeasible -> blocking-member analysis below is meaningful
            else:
                feas_note = "feasibility check: no answer in time"

        blk_str = "None (Feasible)"
        if feas_note.startswith("FEASIBLE"):
            blk_str = feas_note
        elif r_bbir is None:
            m_rel = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True, relax_ir_slack=True, cap_scale=sc, time_limit=TL_SENS)
            m_rel.build_model(ir_bounds=ind_sc)
            m_rel.solve(x_start=x_cap_sc)
            r_rel = m_rel.extract_summary_metrics()
            proven = "proven infeasible" if m_bbir.model.Status == GRB.INFEASIBLE else "NOT proven infeasible"
            if r_rel and r_rel['blocking_members']:
                blk_str = ", ".join(f"{cid}(+{sl:.1f})" for cid, sl in r_rel['blocking_members'][:4])
                if len(r_rel['blocking_members']) > 4:
                    blk_str += f" (+{len(r_rel['blocking_members']) - 4} more)"
                blk_str += f" [{proven}; relaxed model {status_tag(m_rel)}]"
            elif r_rel:
                blk_str = f"no IR slack needed -> BB+IR feasible, solver just slow [{proven}; relaxed {status_tag(m_rel)}]"
            else:
                blk_str = f"relaxed model: {status_tag(m_rel)} [{proven}]"
            if feas_note:
                blk_str += f" | {feas_note}"

        s_cap, s_bb, s_ir, s_bbir = cell(m_cap, r_cap), cell(m_bb, r_bb), cell(m_ir, r_ir), cell(m_bbir, r_bbir)
        if feas_note.startswith("FEASIBLE"):
            s_bbir = "Feas.(chk)"

        print(f"{sc:<10.1f} | {cap_val_default * sc:<9.2f} | {tot_I_sc:<9.2f} | {tot_C_sc:<9.2f} | {s_cap:<9} | {s_bb:<9} | {s_ir:<9} | {s_bbir:<11} | {blk_str}")
        print(f"{'':<10}   status: DP_cap {status_tag(m_cap)}, DP_BB {status_tag(m_bb)}, DP_IR {status_tag(m_ir)}, DP_BB+IR {status_tag(m_bbir)}")
        sens_records.append((sc, tot_I_sc, tot_C_sc,
                             r_cap['total_cost'] if r_cap else None,
                             r_bb['total_cost'] if r_bb else None,
                             r_ir['total_cost'] if r_ir else None,
                             r_bbir['total_cost'] if r_bbir else None))

    # PART D (beta sensitivity, IR vs R): shows both regimes, one of them proven analytically
    run_beta_study(members_data, contract_data, day_data, ref_costs_R, fig_dir=project_root / "figures")

    # =========================================================================
    # PART C: Save Plots to root and figures/
    # =========================================================================
    fig_dir = project_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    hours = list(range(24))

    # Figure 1: Prices Comparison
    plt.figure(figsize=(10, 5))
    if 'dual_power_balance' in results_com:
        plt.step(hours, results_com['dual_power_balance'], where='mid',
                 label=r'Centralized Dual $\lambda_t$ ($\mathcal{C}$)', color='skyblue', linewidth=5, alpha=0.6)
    if prices_cap:
        plt.plot(hours, prices_cap, label=r'$\mathcal{DP}^{cap}$ (Cap Only)', color='blue', linewidth=2, marker='o')
    if prices_bb:
        plt.plot(hours, prices_bb, label=r'$\mathcal{DP}^{BB}$ (Budget Balance)', color='green', linewidth=2, marker='s')
    if prices_ir:
        plt.plot(hours, prices_ir, label=r'$\mathcal{DP}^{IR}$ (Indiv. Rationality)', color='red', linewidth=2, marker='^')
    if prices_bb_ir:
        plt.plot(hours, prices_bb_ir, label=r'$\mathcal{DP}^{BB+IR}$ (Combined)', color='purple', linewidth=2, linestyle='-.', marker='d')

    plt.plot(hours, day_data['p_da'], label=r'Day-Ahead Price ($p_t$)', color='black', linestyle='--', alpha=0.7)
    plt.xlabel('Hour of Day', fontsize=12)
    plt.ylabel('Internal Price (DKK/kWh)', fontsize=12)
    plt.title('Question 2: Dynamic Pricing Profiles Comparison (Base Case)', fontsize=13, fontweight='bold')
    plt.xticks(hours)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('dp_prices_comparison.png', dpi=300)
    plt.savefig(fig_dir / 'dp_prices_comparison.png', dpi=300)

    # Figure 2: Net Import Profile
    plt.figure(figsize=(10, 5))
    if res_cap:
        plt.plot(hours, res_cap['net_import'], label=r'$\mathcal{DP}^{cap}$ (Cap Only)', color='blue', linewidth=2, marker='o')
    if res_bb:
        plt.plot(hours, res_bb['net_import'], label=r'$\mathcal{DP}^{BB}$ (Budget Balance)', color='green', linewidth=2, marker='s')
    if res_ir:
        plt.plot(hours, res_ir['net_import'], label=r'$\mathcal{DP}^{IR}$ (Indiv. Rationality)', color='red', linewidth=2, marker='^')
    if res_bb_ir:
        plt.plot(hours, res_bb_ir['net_import'], label=r'$\mathcal{DP}^{BB+IR}$ (Combined)', color='purple', linewidth=2, linestyle='-.', marker='d')

    plt.plot(hours, contract_data['cap'], label=rf'DSO Import Cap ($\overline{{P}}_t^{{DSO}} = {cap_val_default:.2f}$ kW)',
             color='black', linestyle='--', alpha=0.8)
    plt.axhline(0, color='gray', linestyle=':', linewidth=1.0)
    plt.xlabel('Hour of Day', fontsize=12)
    plt.ylabel('Net Power Import (kW)', fontsize=12)
    plt.title('Question 2: Aggregated Community Net Power Profile (Base Case)', fontsize=13, fontweight='bold')
    plt.xticks(hours)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('community_net_profile.png', dpi=300)
    plt.savefig(fig_dir / 'community_net_profile.png', dpi=300)

    # Figure 3: Sensitivity Study Plot
    plt.figure(figsize=(9, 5))
    x_sc = [r[0] * 100 for r in sens_records]
    plt.plot(x_sc, [r[1] for r in sens_records], 'k--', marker='x', label=r'Individual Contract ($\mathcal{I}$)')
    plt.plot(x_sc, [r[2] for r in sens_records], 'b-', linewidth=3, marker='o', label=r'Centralized ($\mathcal{C}$) & $\mathcal{DP}^{cap}$')
    bb_pts = [(r[0] * 100, r[4]) for r in sens_records if r[4] is not None]
    ir_pts = [(r[0] * 100, r[5]) for r in sens_records if r[5] is not None]
    bbir_pts = [(r[0] * 100, r[6]) for r in sens_records if r[6] is not None]
    if bb_pts:
        plt.plot([p[0] for p in bb_pts], [p[1] for p in bb_pts], 'g-.', marker='s', label=r'$\mathcal{DP}^{BB}$')
    if ir_pts:
        plt.plot([p[0] for p in ir_pts], [p[1] for p in ir_pts], 'r:', marker='^', label=r'$\mathcal{DP}^{IR}$')
    if bbir_pts:
        plt.plot([p[0] for p in bbir_pts], [p[1] for p in bbir_pts], color='purple', linestyle='-', marker='d', label=r'$\mathcal{DP}^{BB+IR}$')
    plt.gca().invert_xaxis()
    plt.xlabel('DSO Import Cap (% of Base Case)', fontsize=12)
    plt.ylabel('Total Community Cost (DKK)', fontsize=12)
    plt.title('Question 2: Sensitivity to DSO Import Cap Tightening', fontsize=13, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('dp_sensitivity_cap.png', dpi=300)
    plt.savefig(fig_dir / 'dp_sensitivity_cap.png', dpi=300)

    print(f"\n[Success] Saved all 3 figures to root and '{fig_dir}'.")


if __name__ == "__main__":
    main(only_beta=len(sys.argv) > 1 and sys.argv[1].lower() == "beta")nt

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data_loader import load_community
from src.reference_model import ReferenceModel
from src.individual_model import IndividualModel
from src.community_model import CommunityModel


class DynamicPricingModel:
    """
    Parameterized MILP formulation of Question 2: Dynamic Pricing (DP).
    Supports:
      - Uniform hourly prices x_t (default) or per-consumer discriminated prices x_{i,t}
      - Budget Balance (enable_bb)
      - Individual Rationality (enable_ir) against per-member benchmark costs
      - Minimum IR slack relaxation (relax_ir_slack) to identify blocking members when infeasible
      - Contract parameter overrides (cap_scale, alpha_override, beta_override) for sensitivity studies
    """
    def __init__(self, community_data, contract_data, day_data,
                 enable_bb=False, enable_ir=False,
                 allow_discrimination=False, relax_ir_slack=False,
                 M=200.0, cap_scale=1.0, alpha_override=None, beta_override=None):
        self.members = community_data
        self.contract = {
            'beta': float(beta_override) if beta_override is not None else float(contract_data['beta']),
            'alpha': float(alpha_override) if alpha_override is not None else float(contract_data['alpha']),
            'cap': [float(v) * float(cap_scale) for v in contract_data['cap']],
        }
        self.day = day_data
        self.enable_bb = enable_bb
        self.enable_ir = enable_ir
        self.allow_discrimination = allow_discrimination
        self.relax_ir_slack = relax_ir_slack
        self.M = M

        self.hours = list(range(24))
        self.model = gp.Model("DynamicPricing_DP")
        self.model.setParam('OutputFlag', 0)
        self.model.setParam('TimeLimit', 60)
        self.model.setParam('MIPGap', 1e-4)

    def build_model(self, ir_bounds=None):
        m = self.model
        H = self.hours
        I = self.members
        n_members = len(I)

        # 1. Upper-level decision variables (Community Manager)
        if self.allow_discrimination:
            x = m.addVars(n_members, H, lb=-50.0, ub=50.0, name="x_price")
        else:
            x_uniform = m.addVars(H, lb=-50.0, ub=50.0, name="x_price")
            x = {(i_idx, t): x_uniform[t] for i_idx in range(n_members) for t in H}

        P_imp = m.addVars(H, lb=0.0, name="P_imp")
        P_exp = m.addVars(H, lb=0.0, name="P_exp")
        E_exc = m.addVars(H, lb=0.0, name="E_exc")

        # Optional non-negative IR slack variables to identify blocking members
        ir_slack = m.addVars(n_members, lb=0.0, name="ir_slack") if self.relax_ir_slack else {i_idx: 0.0 for i_idx in range(n_members)}

        # 2. Lower-level primal variables
        q, l, delta = {}, {}, {}
        p_ch, p_dis, s, g = {}, {}, {}, {}

        for i_idx, i in enumerate(I):
            for t in H:
                q[i_idx, t] = m.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"q_{i_idx}_{t}")
                l[i_idx, t] = m.addVar(lb=i['l_min'][t], ub=i['l_max'][t], name=f"l_{i_idx}_{t}")
                delta[i_idx, t] = m.addVar(lb=0.0, name=f"delta_{i_idx}_{t}")

                if i['has_battery']:
                    p_ch[i_idx, t] = m.addVar(lb=0.0, ub=i['p_ch_max'], name=f"p_ch_{i_idx}_{t}")
                    p_dis[i_idx, t] = m.addVar(lb=0.0, ub=i['p_dis_max'], name=f"p_dis_{i_idx}_{t}")
                    s[i_idx, t] = m.addVar(lb=i['s_min'], ub=i['s_max'], name=f"s_{i_idx}_{t}")
                else:
                    p_ch[i_idx, t], p_dis[i_idx, t], s[i_idx, t] = 0.0, 0.0, 0.0

                if i['has_pv']:
                    g[i_idx, t] = m.addVar(lb=0.0, ub=i['pv_max'][t], name=f"g_{i_idx}_{t}")
                else:
                    g[i_idx, t] = 0.0

        # 3. KKT Dual & Binary variables for Big-M linearization
        mu_dev_pos, mu_dev_neg, z_dev_pos, z_dev_neg = {}, {}, {}, {}
        mu_l_min, mu_l_max, z_l_min, z_l_max = {}, {}, {}, {}
        mu_energy, z_energy = {}, {}
        mu_g_min, mu_g_max, z_g_min, z_g_max = {}, {}, {}, {}
        lambda_soc = {}
        mu_ch_min, mu_ch_max, z_ch_min, z_ch_max = {}, {}, {}, {}
        mu_dis_min, mu_dis_max, z_dis_min, z_dis_max = {}, {}, {}, {}
        mu_s_min, mu_s_max, z_s_min, z_s_max = {}, {}, {}, {}

        for i_idx, i in enumerate(I):
            mu_energy[i_idx] = m.addVar(lb=0.0, name=f"mu_energy_{i_idx}")
            z_energy[i_idx] = m.addVar(vtype=GRB.BINARY, name=f"z_energy_{i_idx}")

            for t in H:
                mu_dev_pos[i_idx, t] = m.addVar(lb=0.0, name=f"mu_dev_pos_{i_idx}_{t}")
                mu_dev_neg[i_idx, t] = m.addVar(lb=0.0, name=f"mu_dev_neg_{i_idx}_{t}")
                z_dev_pos[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_dev_pos_{i_idx}_{t}")
                z_dev_neg[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_dev_neg_{i_idx}_{t}")

                mu_l_min[i_idx, t] = m.addVar(lb=0.0, name=f"mu_l_min_{i_idx}_{t}")
                mu_l_max[i_idx, t] = m.addVar(lb=0.0, name=f"mu_l_max_{i_idx}_{t}")
                z_l_min[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_l_min_{i_idx}_{t}")
                z_l_max[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_l_max_{i_idx}_{t}")

                if i['has_pv']:
                    mu_g_min[i_idx, t] = m.addVar(lb=0.0, name=f"mu_g_min_{i_idx}_{t}")
                    mu_g_max[i_idx, t] = m.addVar(lb=0.0, name=f"mu_g_max_{i_idx}_{t}")
                    z_g_min[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_g_min_{i_idx}_{t}")
                    z_g_max[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_g_max_{i_idx}_{t}")

                if i['has_battery']:
                    lambda_soc[i_idx, t] = m.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"lam_soc_{i_idx}_{t}")
                    mu_ch_min[i_idx, t] = m.addVar(lb=0.0, name=f"mu_ch_min_{i_idx}_{t}")
                    mu_ch_max[i_idx, t] = m.addVar(lb=0.0, name=f"mu_ch_max_{i_idx}_{t}")
                    z_ch_min[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_ch_min_{i_idx}_{t}")
                    z_ch_max[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_ch_max_{i_idx}_{t}")

                    mu_dis_min[i_idx, t] = m.addVar(lb=0.0, name=f"mu_dis_min_{i_idx}_{t}")
                    mu_dis_max[i_idx, t] = m.addVar(lb=0.0, name=f"mu_dis_max_{i_idx}_{t}")
                    z_dis_min[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_dis_min_{i_idx}_{t}")
                    z_dis_max[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_dis_max_{i_idx}_{t}")

                    mu_s_min[i_idx, t] = m.addVar(lb=0.0, name=f"mu_s_min_{i_idx}_{t}")
                    mu_s_max[i_idx, t] = m.addVar(lb=0.0, name=f"mu_s_max_{i_idx}_{t}")
                    z_s_min[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_s_min_{i_idx}_{t}")
                    z_s_max[i_idx, t] = m.addVar(vtype=GRB.BINARY, name=f"z_s_max_{i_idx}_{t}")

        # 4. Upper-level grid balance and capacity constraints
        for t in H:
            m.addConstr(gp.quicksum(q[i_idx, t] for i_idx in range(n_members)) == P_imp[t] - P_exp[t], name=f"grid_bal_{t}")
            m.addConstr(E_exc[t] >= P_imp[t] - self.contract['cap'][t], name=f"cap_exc_{t}")

        # 5. Lower-level KKT conditions per member
        for i_idx, i in enumerate(I):
            E_ref_total = i['min_daily_energy']
            m.addConstr(gp.quicksum(l[i_idx, t] for t in H) >= E_ref_total, name=f"energy_min_{i_idx}")
            m.addConstr(gp.quicksum(l[i_idx, t] for t in H) - E_ref_total <= self.M * z_energy[i_idx])
            m.addConstr(mu_energy[i_idx] <= self.M * (1 - z_energy[i_idx]))

            for t in H:
                x_it = x[i_idx, t]
                m.addConstr(q[i_idx, t] == l[i_idx, t] + p_ch[i_idx, t] - p_dis[i_idx, t] - g[i_idx, t])

                # Stationarity wrt l_{i,t} and delta_{i,t}
                m.addConstr(
                    x_it + mu_dev_pos[i_idx, t] - mu_dev_neg[i_idx, t]
                    - mu_l_min[i_idx, t] + mu_l_max[i_idx, t] - mu_energy[i_idx] == 0
                )
                m.addConstr(mu_dev_pos[i_idx, t] + mu_dev_neg[i_idx, t] <= i['c_L'])

                # Complementary slackness: load bounds
                m.addConstr(l[i_idx, t] - i['l_min'][t] <= self.M * z_l_min[i_idx, t])
                m.addConstr(mu_l_min[i_idx, t] <= self.M * (1 - z_l_min[i_idx, t]))
                m.addConstr(i['l_max'][t] - l[i_idx, t] <= self.M * z_l_max[i_idx, t])
                m.addConstr(mu_l_max[i_idx, t] <= self.M * (1 - z_l_max[i_idx, t]))

                # Complementary slackness: positive & negative deviations
                m.addConstr(l[i_idx, t] - i['l_ref'][t] - delta[i_idx, t] <= 0)
                m.addConstr(delta[i_idx, t] - l[i_idx, t] + i['l_ref'][t] <= self.M * z_dev_pos[i_idx, t])
                m.addConstr(mu_dev_pos[i_idx, t] <= self.M * (1 - z_dev_pos[i_idx, t]))

                m.addConstr(i['l_ref'][t] - l[i_idx, t] - delta[i_idx, t] <= 0)
                m.addConstr(delta[i_idx, t] - i['l_ref'][t] + l[i_idx, t] <= self.M * z_dev_neg[i_idx, t])
                m.addConstr(mu_dev_neg[i_idx, t] <= self.M * (1 - z_dev_neg[i_idx, t]))

                # PV KKT conditions
                if i['has_pv']:
                    m.addConstr(i['c_pv'] - x_it - mu_g_min[i_idx, t] + mu_g_max[i_idx, t] == 0)
                    m.addConstr(g[i_idx, t] <= self.M * z_g_min[i_idx, t])
                    m.addConstr(mu_g_min[i_idx, t] <= self.M * (1 - z_g_min[i_idx, t]))
                    m.addConstr(i['pv_max'][t] - g[i_idx, t] <= self.M * z_g_max[i_idx, t])
                    m.addConstr(mu_g_max[i_idx, t] <= self.M * (1 - z_g_max[i_idx, t]))

                # Battery KKT conditions (cyclic SOC s[23] == s_init)
                if i['has_battery']:
                    eta_ch = i['eta_ch']
                    eta_dis = i['eta_dis']
                    s_init = i['s_init']

                    if t == 0:
                        m.addConstr(s[i_idx, t] == s_init + eta_ch * p_ch[i_idx, t] - (1.0 / eta_dis) * p_dis[i_idx, t])
                    else:
                        m.addConstr(s[i_idx, t] == s[i_idx, t - 1] + eta_ch * p_ch[i_idx, t] - (1.0 / eta_dis) * p_dis[i_idx, t])

                    if t == 23:
                        m.addConstr(s[i_idx, t] == s_init)

                    m.addConstr(x_it - eta_ch * lambda_soc[i_idx, t] - mu_ch_min[i_idx, t] + mu_ch_max[i_idx, t] == 0)
                    m.addConstr(-x_it + (1.0 / eta_dis) * lambda_soc[i_idx, t] - mu_dis_min[i_idx, t] + mu_dis_max[i_idx, t] == 0)

                    if t < 23:
                        m.addConstr(lambda_soc[i_idx, t] - lambda_soc[i_idx, t + 1] - mu_s_min[i_idx, t] + mu_s_max[i_idx, t] == 0)

                    m.addConstr(p_ch[i_idx, t] <= self.M * z_ch_min[i_idx, t])
                    m.addConstr(mu_ch_min[i_idx, t] <= self.M * (1 - z_ch_min[i_idx, t]))
                    m.addConstr(i['p_ch_max'] - p_ch[i_idx, t] <= self.M * z_ch_max[i_idx, t])
                    m.addConstr(mu_ch_max[i_idx, t] <= self.M * (1 - z_ch_max[i_idx, t]))

                    m.addConstr(p_dis[i_idx, t] <= self.M * z_dis_min[i_idx, t])
                    m.addConstr(mu_dis_min[i_idx, t] <= self.M * (1 - z_dis_min[i_idx, t]))
                    m.addConstr(i['p_dis_max'] - p_dis[i_idx, t] <= self.M * z_dis_max[i_idx, t])
                    m.addConstr(mu_dis_max[i_idx, t] <= self.M * (1 - z_dis_max[i_idx, t]))

                    m.addConstr(s[i_idx, t] - i['s_min'] <= self.M * z_s_min[i_idx, t])
                    m.addConstr(mu_s_min[i_idx, t] <= self.M * (1 - z_s_min[i_idx, t]))
                    m.addConstr(i['s_max'] - s[i_idx, t] <= self.M * z_s_max[i_idx, t])
                    m.addConstr(mu_s_max[i_idx, t] <= self.M * (1 - z_s_max[i_idx, t]))

        # Exact dual objective (= primal bill + disutility + pv_cost) per member via Strong Duality
        dual_obj = {}
        for i_idx, i in enumerate(I):
            d_i = (
                mu_energy[i_idx] * i['min_daily_energy']
                + gp.quicksum(
                    mu_dev_pos[i_idx, t] * i['l_ref'][t]
                    - mu_dev_neg[i_idx, t] * i['l_ref'][t]
                    + mu_l_min[i_idx, t] * i['l_min'][t]
                    - mu_l_max[i_idx, t] * i['l_max'][t]
                    for t in H
                )
            )
            if i['has_pv']:
                d_i -= gp.quicksum(mu_g_max[i_idx, t] * i['pv_max'][t] for t in H)
            if i['has_battery']:
                d_i += (
                    (lambda_soc[i_idx, 0] - (lambda_soc[i_idx, 23] - mu_s_min[i_idx, 23] + mu_s_max[i_idx, 23])) * i['s_init']
                    + gp.quicksum(
                        - mu_ch_max[i_idx, t] * i['p_ch_max']
                        - mu_dis_max[i_idx, t] * i['p_dis_max']
                        + mu_s_min[i_idx, t] * i['s_min']
                        - mu_s_max[i_idx, t] * i['s_max']
                        for t in H
                    )
                )
            dual_obj[i_idx] = d_i

        # 6. Budget Balance constraint (DP_BB variant) via Strong Duality
        if self.enable_bb:
            total_dso_cost_expr = gp.quicksum(
                self.day['p_da'][t] * (P_imp[t] - P_exp[t]) +
                (1.0 - self.contract['beta']) * self.day['tau_imp'] * P_imp[t] +
                (1.0 - self.contract['beta']) * self.day['tau_exp'] * P_exp[t] +
                self.contract['alpha'] * E_exc[t]
                for t in H
            )
            total_internal_revenue = gp.quicksum(
                dual_obj[i_idx]
                - gp.quicksum(
                    i['c_L'] * delta[i_idx, t] + (i['c_pv'] * g[i_idx, t] if i['has_pv'] else 0.0)
                    for t in H
                )
                for i_idx, i in enumerate(I)
            )
            m.addConstr(total_internal_revenue == total_dso_cost_expr, name="BudgetBalance")

        # 7. Individual Rationality constraint (DP_IR variant) via Strong Duality
        if self.enable_ir and ir_bounds is not None:
            for i_idx in range(n_members):
                m.addConstr(dual_obj[i_idx] <= ir_bounds[i_idx] + ir_slack[i_idx], name=f"IR_member_{i_idx}")

        # 8. Objective Function
        total_dso_cost = gp.quicksum(
            self.day['p_da'][t] * (P_imp[t] - P_exp[t]) +
            (1.0 - self.contract['beta']) * self.day['tau_imp'] * P_imp[t] +
            (1.0 - self.contract['beta']) * self.day['tau_exp'] * P_exp[t] +
            self.contract['alpha'] * E_exc[t]
            for t in H
        )
        total_member_op_cost = gp.quicksum(
            I[i_idx]['c_L'] * delta[i_idx, t] + (I[i_idx]['c_pv'] * g[i_idx, t] if I[i_idx]['has_pv'] else 0.0)
            for i_idx in range(n_members) for t in H
        )

        if self.relax_ir_slack:
            # Lexicographic-style penalty: minimize total IR slack first, then social cost
            m.setObjective(1000.0 * gp.quicksum(ir_slack[i_idx] for i_idx in range(n_members)) + total_dso_cost + total_member_op_cost, GRB.MINIMIZE)
        else:
            m.setObjective(total_dso_cost + total_member_op_cost, GRB.MINIMIZE)

    def solve(self):
        self.model.optimize()
        if self.model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT] and self.model.SolCount > 0:
            if self.allow_discrimination:
                posted_prices = [[self.model.getVarByName(f"x_price[{i_idx},{t}]").X for t in self.hours] for i_idx in range(len(self.members))]
            else:
                posted_prices = [self.model.getVarByName(f"x_price[{t}]").X for t in self.hours]
            return posted_prices, self.model.ObjVal
        return None, None

    def extract_summary_metrics(self):
        if self.model.status not in [GRB.OPTIMAL, GRB.TIME_LIMIT] or self.model.SolCount == 0:
            return None
        p_imp = [self.model.getVarByName(f"P_imp[{t}]").X for t in self.hours]
        p_exp = [self.model.getVarByName(f"P_exp[{t}]").X for t in self.hours]
        e_exc = [self.model.getVarByName(f"E_exc[{t}]").X for t in self.hours]

        C_cost = sum(
            self.day['p_da'][t] * (p_imp[t] - p_exp[t])
            + (1.0 - self.contract['beta']) * self.day['tau_imp'] * p_imp[t]
            + (1.0 - self.contract['beta']) * self.day['tau_exp'] * p_exp[t]
            for t in self.hours
        )
        D_cost = sum(
            self.members[i_idx]['c_L'] * self.model.getVarByName(f"delta_{i_idx}_{t}").X
            + (self.members[i_idx]['c_pv'] * self.model.getVarByName(f"g_{i_idx}_{t}").X if self.members[i_idx]['has_pv'] else 0.0)
            for i_idx in range(len(self.members)) for t in self.hours
        )
        P_cost = sum(self.contract['alpha'] * e_exc[t] for t in self.hours)
        social_cost = C_cost + D_cost + P_cost

        blocking = []
        if self.relax_ir_slack:
            for i_idx, i in enumerate(self.members):
                sv = self.model.getVarByName(f"ir_slack[{i_idx}]").X
                if sv > 1e-3:
                    blocking.append((i['id'], sv))

        return {
            'daily_import': sum(p_imp),
            'peak_import': max(p_imp),
            'exceedance': sum(e_exc),
            'C': C_cost,
            'D': D_cost,
            'P': P_cost,
            'total_cost': social_cost,
            'net_import': [p_imp[t] - p_exp[t] for t in self.hours],
            'blocking_members': blocking,
        }

    def extract_member_metrics(self, baseline_costs):
        metrics = []
        for i_idx, i in enumerate(self.members):
            if self.allow_discrimination:
                bill = sum(
                    self.model.getVarByName(f"x_price[{i_idx},{t}]").X * self.model.getVarByName(f"q_{i_idx}_{t}").X
                    for t in self.hours
                )
            else:
                bill = sum(
                    self.model.getVarByName(f"x_price[{t}]").X * self.model.getVarByName(f"q_{i_idx}_{t}").X
                    for t in self.hours
                )
            disutil = sum(
                i['c_L'] * self.model.getVarByName(f"delta_{i_idx}_{t}").X
                + (i['c_pv'] * self.model.getVarByName(f"g_{i_idx}_{t}").X if i['has_pv'] else 0.0)
                for t in self.hours
            )
            m_cost = bill + disutil
            baseline = baseline_costs[i_idx]
            metrics.append({
                'member_id': i['id'],
                'bill': bill,
                'disutility': disutil,
                'actual_cost': m_cost,
                'baseline_cost': baseline,
                'savings': baseline - m_cost
            })
        return metrics

    def detect_indifferent_hours(self):
        indifferent = []
        for i_idx, i in enumerate(self.members):
            for t in self.hours:
                mu_pos = self.model.getVarByName(f"mu_dev_pos_{i_idx}_{t}").X
                mu_neg = self.model.getVarByName(f"mu_dev_neg_{i_idx}_{t}").X
                if abs(mu_pos) < 1e-3 and abs(mu_neg) < 1e-3:
                    indifferent.append((i_idx, t))
        return indifferent


def compute_q1_member_costs(data, cap_scale=1.0):
    """Computes per-member costs under Reference (R) and Individual Contract (I) at a given cap_scale."""
    c = data.contract
    ref_costs, ind_costs = [], []
    for m in data.members:
        cap_i = [float(v) * float(cap_scale) for v in c.individual_capacity_limit_kW[m.consumer_id]]
        for mode in ("R", "I"):
            rm = gp.Model()
            rm.setParam('OutputFlag', 0)
            l_r = rm.addVars(24, lb=m.load_lower_kWh, ub=m.load_upper_kWh)
            d_r = rm.addVars(24, lb=0.0)
            p_imp_r = rm.addVars(24, lb=0.0)
            p_exp_r = rm.addVars(24, lb=0.0)
            e_exc_r = rm.addVars(24, lb=0.0)
            g_r = rm.addVars(24, lb=0.0, ub=m.pv_available) if m.has_pv else {t: 0.0 for t in range(24)}
            if m.has_battery:
                pch_r = rm.addVars(24, lb=0.0, ub=m.battery_max_charge_kW)
                pdis_r = rm.addVars(24, lb=0.0, ub=m.battery_max_discharge_kW)
                s_r = rm.addVars(24, lb=0.0, ub=m.battery_capacity_kWh)
            else:
                pch_r = pdis_r = s_r = {t: 0.0 for t in range(24)}

            min_e = float(m.min_daily_energy_kWh) if m.min_daily_energy_kWh is not None else float(sum(m.reference_load))
            rm.addConstr(gp.quicksum(l_r[t] for t in range(24)) >= min_e)
            beta_eff = float(c.tariff_discount_ratio) if mode == "I" else 0.0
            alpha_eff = float(c.penalty_DKK_per_kWh) if mode == "I" else 0.0

            for t in range(24):
                rm.addConstr(l_r[t] - float(m.reference_load[t]) <= d_r[t])
                rm.addConstr(float(m.reference_load[t]) - l_r[t] <= d_r[t])
                rm.addConstr(p_imp_r[t] - p_exp_r[t] == l_r[t] + pch_r[t] - pdis_r[t] - g_r[t])
                if mode == "I":
                    rm.addConstr(e_exc_r[t] >= p_imp_r[t] - cap_i[t])
                if m.has_battery:
                    prev_s = float(m.battery_initial_soc_kWh) if t == 0 else s_r[t - 1]
                    rm.addConstr(
                        s_r[t] == prev_s
                        + float(m.battery_charging_efficiency) * pch_r[t]
                        - (1.0 / float(m.battery_discharging_efficiency)) * pdis_r[t]
                    )
                    if t == 23:
                        rm.addConstr(s_r[t] == float(m.battery_initial_soc_kWh))

            rm.setObjective(
                gp.quicksum(
                    float(data.energy_price[t]) * (p_imp_r[t] - p_exp_r[t])
                    + (1.0 - beta_eff) * float(data.import_tariff) * p_imp_r[t]
                    + (1.0 - beta_eff) * float(data.export_tariff) * p_exp_r[t]
                    + alpha_eff * e_exc_r[t]
                    + float(m.linear_disutility) * d_r[t]
                    + (float(m.pv_marginal_cost) * g_r[t] if m.has_pv else 0.0)
                    for t in range(24)
                ),
                GRB.MINIMIZE,
            )
            rm.optimize()
            if mode == "R":
                ref_costs.append(float(rm.ObjVal))
            else:
                ind_costs.append(float(rm.ObjVal))
    return ref_costs, ind_costs


def solve_centralized_scaled(members_data, contract_data, day_data, cap_scale=1.0):
    """Solves Centralized Community Model (C) at a given cap_scale for sensitivity comparisons."""
    m = gp.Model("Centralized_Scaled")
    m.setParam('OutputFlag', 0)
    H = range(24)
    n_m = len(members_data)
    cap = [float(v) * float(cap_scale) for v in contract_data['cap']]

    P_imp = m.addVars(H, lb=0.0)
    P_exp = m.addVars(H, lb=0.0)
    E_exc = m.addVars(H, lb=0.0)

    q, l, delta, p_ch, p_dis, s, g = {}, {}, {}, {}, {}, {}, {}
    for idx, i in enumerate(members_data):
        m.addConstr(gp.quicksum(l[idx, t] for t in H) >= i['min_daily_energy']) if False else None
        for t in H:
            q[idx, t] = m.addVar(lb=-GRB.INFINITY)
            l[idx, t] = m.addVar(lb=i['l_min'][t], ub=i['l_max'][t])
            delta[idx, t] = m.addVar(lb=0.0)
            g[idx, t] = m.addVar(lb=0.0, ub=i['pv_max'][t]) if i['has_pv'] else 0.0
            if i['has_battery']:
                p_ch[idx, t] = m.addVar(lb=0.0, ub=i['p_ch_max'])
                p_dis[idx, t] = m.addVar(lb=0.0, ub=i['p_dis_max'])
                s[idx, t] = m.addVar(lb=i['s_min'], ub=i['s_max'])
            else:
                p_ch[idx, t] = p_dis[idx, t] = s[idx, t] = 0.0

    for idx, i in enumerate(members_data):
        m.addConstr(gp.quicksum(l[idx, t] for t in H) >= i['min_daily_energy'])
        for t in H:
            m.addConstr(q[idx, t] == l[idx, t] + p_ch[idx, t] - p_dis[idx, t] - g[idx, t])
            m.addConstr(l[idx, t] - i['l_ref'][t] <= delta[idx, t])
            m.addConstr(i['l_ref'][t] - l[idx, t] <= delta[idx, t])
            if i['has_battery']:
                prev_s = i['s_init'] if t == 0 else s[idx, t - 1]
                m.addConstr(s[idx, t] == prev_s + i['eta_ch'] * p_ch[idx, t] - (1.0 / i['eta_dis']) * p_dis[idx, t])
                if t == 23:
                    m.addConstr(s[idx, t] == i['s_init'])

    for t in H:
        m.addConstr(gp.quicksum(q[idx, t] for idx in range(n_m)) == P_imp[t] - P_exp[t])
        m.addConstr(E_exc[t] >= P_imp[t] - cap[t])

    m.setObjective(
        gp.quicksum(
            day_data['p_da'][t] * (P_imp[t] - P_exp[t])
            + (1.0 - contract_data['beta']) * day_data['tau_imp'] * P_imp[t]
            + (1.0 - contract_data['beta']) * day_data['tau_exp'] * P_exp[t]
            + contract_data['alpha'] * E_exc[t]
            for t in H
        ) + gp.quicksum(
            members_data[idx]['c_L'] * delta[idx, t] + (members_data[idx]['c_pv'] * g[idx, t] if members_data[idx]['has_pv'] else 0.0)
            for idx in range(n_m) for t in H
        ),
        GRB.MINIMIZE,
    )
    m.optimize()
    return float(m.ObjVal)


def main():
    print("=== Loading Question 1 Community Base Case Data (main.py structure) ===")
    com = load_community("base", day="d1")
    c = com.contract

    # Direct calls to Question 1 models (exact match with main.py)
    results_ref = ReferenceModel(com).solve()
    results_ind = IndividualModel(com).solve()
    results_com = CommunityModel(com).solve()

    total_ref_cost = float(results_ref["total_cost"])
    total_ind_cost = float(results_ind["total_cost"])
    total_comm_cost = float(results_com["total_cost"])
    ref_costs_R, ind_costs_I = compute_q1_member_costs(com, cap_scale=1.0)

    day_data = {
        'p_da': [float(x) for x in com.energy_price],
        'tau_imp': float(com.import_tariff),
        'tau_exp': float(com.export_tariff),
    }
    cap_list = [float(x) for x in c.capacity_limit_kW]
    cap_val_default = cap_list[0]
    contract_data = {
        'beta': float(c.tariff_discount_ratio),
        'alpha': float(c.penalty_DKK_per_kWh),
        'cap': cap_list,
    }

    members_data = []
    for m in com.members:
        l_ref = [float(x) for x in m.reference_load]
        l_min = [float(x) for x in m.load_lower_kWh] if m.load_lower_kWh is not None else [float(m.load_min_kWh)] * 24
        l_max = [float(x) for x in m.load_upper_kWh] if m.load_upper_kWh is not None else [float(m.load_max_kWh)] * 24
        min_daily_e = float(m.min_daily_energy_kWh) if m.min_daily_energy_kWh is not None else sum(l_ref)

        m_dict = {
            'id': m.consumer_id,
            'l_ref': l_ref,
            'min_daily_energy': min_daily_e,
            'c_L': float(m.linear_disutility),
            'l_min': l_min,
            'l_max': l_max,
            'has_pv': m.has_pv,
            'pv_max': [float(x) for x in m.pv_available] if m.has_pv else [0.0] * 24,
            'c_pv': float(m.pv_marginal_cost) if m.has_pv else 0.0,
            'has_battery': m.has_battery,
        }
        if m.has_battery:
            m_dict.update({
                'p_ch_max': float(m.battery_max_charge_kW),
                'p_dis_max': float(m.battery_max_discharge_kW),
                's_min': 0.0,
                's_max': float(m.battery_capacity_kWh),
                's_init': float(m.battery_initial_soc_kWh),
                'eta_ch': float(m.battery_charging_efficiency),
                'eta_dis': float(m.battery_discharging_efficiency),
            })
        members_data.append(m_dict)

    # =========================================================================
    # PART A: Base Case Three-Step Decomposition + Combined BB+IR & Discrimination
    # =========================================================================
    print("\n[Step 1/5] Solving DP_cap (Cap only)...")
    dp_cap = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=False, enable_ir=False)
    dp_cap.build_model()
    prices_cap, _ = dp_cap.solve()
    res_cap = dp_cap.extract_summary_metrics()

    print("[Step 2/5] Solving DP_BB (Budget Balance)...")
    dp_bb = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=False)
    dp_bb.build_model()
    prices_bb, _ = dp_bb.solve()
    res_bb = dp_bb.extract_summary_metrics()

    print("[Step 3/5] Solving DP_IR (Individual Rationality vs Model I)...")
    dp_ir = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=False, enable_ir=True)
    dp_ir.build_model(ir_bounds=ind_costs_I)
    prices_ir, _ = dp_ir.solve()
    res_ir = dp_ir.extract_summary_metrics()

    print("[Step 4/5] Solving DP_BB+IR (Combined BB + IR under uniform prices)...")
    dp_bb_ir = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True)
    dp_bb_ir.build_model(ir_bounds=ind_costs_I)
    prices_bb_ir, _ = dp_bb_ir.solve()
    res_bb_ir = dp_bb_ir.extract_summary_metrics()

    blocking_base = []
    if res_bb_ir is None:
        print("   -> Uniform DP_BB+IR infeasible! Identifying blocking members via minimum IR slack...")
        dp_relax = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True, relax_ir_slack=True)
        dp_relax.build_model(ir_bounds=ind_costs_I)
        dp_relax.solve()
        res_relax = dp_relax.extract_summary_metrics()
        blocking_base = res_relax['blocking_members'] if res_relax else []

    print("[Step 5/5] Solving DP_BB+IR_disc (Per-consumer price discrimination x_{i,t})...")
    dp_disc = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True, allow_discrimination=True)
    dp_disc.build_model(ir_bounds=ind_costs_I)
    _, _ = dp_disc.solve()
    res_disc = dp_disc.extract_summary_metrics()

    # --- Summary Table ---
    print("\n" + "=" * 105)
    print(f"{'Model / Pricing Variant':<28} | {'Cost (DKK)':<10} | {'Daily Imp':<10} | {'Peak Imp':<9} | {'Exceed.':<8} | {'WR vs I':<8} | {'WR vs R':<8}")
    print("=" * 105)
    print(f"{'Reference (R)':<28} | {total_ref_cost:<10.2f} | {results_ref['daily_import']:<10.2f} | {results_ref['peak_import']:<9.2f} | {results_ref['exceedance']:<8.2f} | {'--':<8} | {'0.0%':<8}")
    print(f"{'Individual (I)':<28} | {total_ind_cost:<10.2f} | {results_ind['daily_import']:<10.2f} | {results_ind['peak_import']:<9.2f} | {results_ind['exceedance']:<8.2f} | {'0.0%':<8} | {'--':<8}")
    print(f"{'Centralized (C)':<28} | {total_comm_cost:<10.2f} | {results_com['daily_import']:<10.2f} | {results_com['peak_import']:<9.2f} | {results_com['exceedance']:<8.2f} | {'100.0%':<8} | {'100.0%':<8}")
    for name, res in [('DP_cap (Cap only)', res_cap),
                      ('DP_BB (Budget Balance)', res_bb),
                      ('DP_IR (Ind. Rationality)', res_ir),
                      ('DP_BB+IR (Uniform)', res_bb_ir),
                      ('DP_BB+IR (Discriminated)', res_disc)]:
        if res is not None:
            val = res['total_cost']
            wr_I = 100.0 * (total_ind_cost - val) / (total_ind_cost - total_comm_cost)
            wr_R = 100.0 * (total_ref_cost - val) / (total_ref_cost - total_comm_cost)
            print(f"{name:<28} | {val:<10.2f} | {res['daily_import']:<10.2f} | {res['peak_import']:<9.2f} | {res['exceedance']:<8.2f} | {wr_I:>6.1f}% | {wr_R:>6.1f}%")
        else:
            print(f"{name:<28} | {'Infeasible':<10} | {'--':<10} | {'--':<9} | {'--':<8} | {'N/A':<8} | {'N/A':<8}")
    print("=" * 105)

    if blocking_base:
        print("Blocking members preventing uniform DP_BB+IR:", ", ".join(f"{cid} (+{sl:.2f} DKK)" for cid, sl in blocking_base))

    # --- Per-member breakdown under DP_IR ---
    if res_ir is not None:
        print("\n=== Per-Member Metrics & Savings under DP_IR (vs Individual Contract I) ===")
        print(f"{'Member ID':<10} | {'Bill (DKK)':<12} | {'Disutil.':<10} | {'DP Cost':<12} | {'Model I':<12} | {'Savings':<10}")
        print("-" * 80)
        for m_row in dp_ir.extract_member_metrics(ind_costs_I):
            print(f"{m_row['member_id']:<10} | {m_row['bill']:<12.2f} | {m_row['disutility']:<10.2f} | "
                  f"{m_row['actual_cost']:<12.2f} | {m_row['baseline_cost']:<12.2f} | {m_row['savings']:<10.2f}")

    if res_cap is not None:
        indiff = dp_cap.detect_indifferent_hours()
        print(f"\n[Analysis] Detected {len(indiff)}/384 indifferent member-hour instances under DP_cap.")

    # =========================================================================
    # PART B: Sensitivity Study on DSO Capacity Cap (1.0x, 0.8x, 0.6x, 0.4x)
    # =========================================================================
    print("\n=== Sensitivity Study: Tightening DSO Import Cap (cap_scale) ===")
    print(f"{'Cap Scale':<10} | {'Cap (kW)':<9} | {'Model I':<9} | {'Central C':<9} | {'DP_cap':<9} | {'DP_BB':<9} | {'DP_IR':<9} | {'DP_BB+IR':<11} | {'Blocking Members (if infeasible)'}")
    print("-" * 125)

    cap_scales = [1.0, 0.8, 0.6, 0.4]
    sens_records = []
    for sc in cap_scales:
        _, ind_sc = compute_q1_member_costs(com, cap_scale=sc)
        tot_I_sc = sum(ind_sc)
        tot_C_sc = solve_centralized_scaled(members_data, contract_data, day_data, cap_scale=sc)

        m_cap = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=False, enable_ir=False, cap_scale=sc)
        m_cap.build_model()
        m_cap.solve()
        r_cap = m_cap.extract_summary_metrics()

        m_bb = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=False, cap_scale=sc)
        m_bb.build_model()
        m_bb.solve()
        r_bb = m_bb.extract_summary_metrics()

        m_ir = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=False, enable_ir=True, cap_scale=sc)
        m_ir.build_model(ir_bounds=ind_sc)
        m_ir.solve()
        r_ir = m_ir.extract_summary_metrics()

        m_bbir = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True, cap_scale=sc)
        m_bbir.build_model(ir_bounds=ind_sc)
        m_bbir.solve()
        r_bbir = m_bbir.extract_summary_metrics()

        blk_str = "None (Feasible)"
        if r_bbir is None:
            m_rel = DynamicPricingModel(members_data, contract_data, day_data, enable_bb=True, enable_ir=True, relax_ir_slack=True, cap_scale=sc)
            m_rel.build_model(ir_bounds=ind_sc)
            m_rel.solve()
            r_rel = m_rel.extract_summary_metrics()
            if r_rel and r_rel['blocking_members']:
                blk_str = ", ".join(f"{cid}(+{sl:.1f})" for cid, sl in r_rel['blocking_members'][:4])
                if len(r_rel['blocking_members']) > 4:
                    blk_str += f" (+{len(r_rel['blocking_members']) - 4} more)"
            else:
                blk_str = "BB+IR incompatible"

        s_cap = f"{r_cap['total_cost']:.2f}" if r_cap else "Infeas."
        s_bb = f"{r_bb['total_cost']:.2f}" if r_bb else "Infeas."
        s_ir = f"{r_ir['total_cost']:.2f}" if r_ir else "Infeas."
        s_bbir = f"{r_bbir['total_cost']:.2f}" if r_bbir else "Infeasible"

        print(f"{sc:<10.1f} | {cap_val_default * sc:<9.2f} | {tot_I_sc:<9.2f} | {tot_C_sc:<9.2f} | {s_cap:<9} | {s_bb:<9} | {s_ir:<9} | {s_bbir:<11} | {blk_str}")
        sens_records.append((sc, tot_I_sc, tot_C_sc,
                             r_cap['total_cost'] if r_cap else None,
                             r_bb['total_cost'] if r_bb else None,
                             r_ir['total_cost'] if r_ir else None,
                             r_bbir['total_cost'] if r_bbir else None))

    # =========================================================================
    # PART C: Save Plots to root and figures/
    # =========================================================================
    fig_dir = project_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    hours = list(range(24))

    # Figure 1: Prices Comparison
    plt.figure(figsize=(10, 5))
    if 'dual_power_balance' in results_com:
        plt.step(hours, results_com['dual_power_balance'], where='mid',
                 label=r'Centralized Dual $\lambda_t$ ($\mathcal{C}$)', color='skyblue', linewidth=5, alpha=0.6)
    if prices_cap:
        plt.plot(hours, prices_cap, label=r'$\mathcal{DP}^{cap}$ (Cap Only)', color='blue', linewidth=2, marker='o')
    if prices_bb:
        plt.plot(hours, prices_bb, label=r'$\mathcal{DP}^{BB}$ (Budget Balance)', color='green', linewidth=2, marker='s')
    if prices_ir:
        plt.plot(hours, prices_ir, label=r'$\mathcal{DP}^{IR}$ (Indiv. Rationality)', color='red', linewidth=2, marker='^')
    if prices_bb_ir:
        plt.plot(hours, prices_bb_ir, label=r'$\mathcal{DP}^{BB+IR}$ (Combined)', color='purple', linewidth=2, linestyle='-.', marker='d')

    plt.plot(hours, day_data['p_da'], label=r'Day-Ahead Price ($p_t$)', color='black', linestyle='--', alpha=0.7)
    plt.xlabel('Hour of Day', fontsize=12)
    plt.ylabel('Internal Price (DKK/kWh)', fontsize=12)
    plt.title('Question 2: Dynamic Pricing Profiles Comparison (Base Case)', fontsize=13, fontweight='bold')
    plt.xticks(hours)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('dp_prices_comparison.png', dpi=300)
    plt.savefig(fig_dir / 'dp_prices_comparison.png', dpi=300)

    # Figure 2: Net Import Profile
    plt.figure(figsize=(10, 5))
    if res_cap:
        plt.plot(hours, res_cap['net_import'], label=r'$\mathcal{DP}^{cap}$ (Cap Only)', color='blue', linewidth=2, marker='o')
    if res_bb:
        plt.plot(hours, res_bb['net_import'], label=r'$\mathcal{DP}^{BB}$ (Budget Balance)', color='green', linewidth=2, marker='s')
    if res_ir:
        plt.plot(hours, res_ir['net_import'], label=r'$\mathcal{DP}^{IR}$ (Indiv. Rationality)', color='red', linewidth=2, marker='^')
    if res_bb_ir:
        plt.plot(hours, res_bb_ir['net_import'], label=r'$\mathcal{DP}^{BB+IR}$ (Combined)', color='purple', linewidth=2, linestyle='-.', marker='d')

    plt.plot(hours, contract_data['cap'], label=rf'DSO Import Cap ($\overline{{P}}_t^{{DSO}} = {cap_val_default:.2f}$ kW)',
             color='black', linestyle='--', alpha=0.8)
    plt.axhline(0, color='gray', linestyle=':', linewidth=1.0)
    plt.xlabel('Hour of Day', fontsize=12)
    plt.ylabel('Net Power Import (kW)', fontsize=12)
    plt.title('Question 2: Aggregated Community Net Power Profile (Base Case)', fontsize=13, fontweight='bold')
    plt.xticks(hours)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('community_net_profile.png', dpi=300)
    plt.savefig(fig_dir / 'community_net_profile.png', dpi=300)

    # Figure 3: Sensitivity Study Plot
    plt.figure(figsize=(9, 5))
    x_sc = [r[0] * 100 for r in sens_records]
    plt.plot(x_sc, [r[1] for r in sens_records], 'k--', marker='x', label=r'Individual Contract ($\mathcal{I}$)')
    plt.plot(x_sc, [r[2] for r in sens_records], 'b-', linewidth=3, marker='o', label=r'Centralized ($\mathcal{C}$) & $\mathcal{DP}^{cap}$')
    bb_pts = [(r[0] * 100, r[4]) for r in sens_records if r[4] is not None]
    ir_pts = [(r[0] * 100, r[5]) for r in sens_records if r[5] is not None]
    bbir_pts = [(r[0] * 100, r[6]) for r in sens_records if r[6] is not None]
    if bb_pts:
        plt.plot([p[0] for p in bb_pts], [p[1] for p in bb_pts], 'g-.', marker='s', label=r'$\mathcal{DP}^{BB}$')
    if ir_pts:
        plt.plot([p[0] for p in ir_pts], [p[1] for p in ir_pts], 'r:', marker='^', label=r'$\mathcal{DP}^{IR}$')
    if bbir_pts:
        plt.plot([p[0] for p in bbir_pts], [p[1] for p in bbir_pts], color='purple', linestyle='-', marker='d', label=r'$\mathcal{DP}^{BB+IR}$')
    plt.gca().invert_xaxis()
    plt.xlabel('DSO Import Cap (% of Base Case)', fontsize=12)
    plt.ylabel('Total Community Cost (DKK)', fontsize=12)
    plt.title('Question 2: Sensitivity to DSO Import Cap Tightening', fontsize=13, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('dp_sensitivity_cap.png', dpi=300)
    plt.savefig(fig_dir / 'dp_sensitivity_cap.png', dpi=300)

    print(f"\n[Success] Saved all 3 figures to root and '{fig_dir}'.")


if __name__ == "__main__":
    main()
