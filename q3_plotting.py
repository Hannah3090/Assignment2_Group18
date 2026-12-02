import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Repository root & concise output directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(
    r"C:\Users\diwhi\OneDrive\Documents\DTU\Semsester 2\OMPS\Assignment2_Group18-edo\Assignment2_Group18-edo\Assignment2_Group18-edo"
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_community  # noqa: E402

RESULTS_PATH = PROJECT_ROOT / "results/q3/q3_all_results.json"
FIG_DIR = PROJECT_ROOT / "figures/q3"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Styling & Unified Labels
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.linestyle": ":",
    "grid.alpha": 0.45,
})

PALETTE = {
    "DP_det (theta=1)": "#4E79A7",
    "SDP_RN": "#F28E2B",
    "SDP_CVaR(l=0.5)": "#B07AA1",
    "SDP_CC(eps=0.2)": "#59A14F",
    "SDP_AS (IR per scenario)": "#76B7B2",
}

DISPLAY_NAMES = {
    "DP_det (theta=1)": r"$\mathrm{DP}_{\mathrm{det}}$ ($\theta=1$)",
    "SDP_RN": r"$\mathrm{SDP}_{\mathrm{RN}}$",
    "SDP_CVaR(l=0.5)": r"$\mathrm{SDP}_{\mathrm{CVaR}}$ ($\lambda=0.5$)",
    "SDP_CC(eps=0.2)": r"$\mathrm{SDP}_{\mathrm{CC}}$ ($\varepsilon=0.2$)",
    "SDP_AS (IR per scenario)": r"$\mathrm{SDP}_{\mathrm{AS}}$ (scenario IR)",
    "SDP_CC eps=0.0 noBB/IR": r"$\mathrm{SDP}_{\mathrm{CC}}$ ($\varepsilon=0.0$, no BB/IR)",
    "SDP_CC eps=0.2 noBB/IR": r"$\mathrm{SDP}_{\mathrm{CC}}$ ($\varepsilon=0.2$, no BB/IR)",
}

H = np.arange(24)


def fmt_lbl(raw: str) -> str:
    return DISPLAY_NAMES.get(raw, raw)


def _save(fig, fname: str):
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=240, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Clean ε-sweep plots (padded twin y-axes & time-limit annotation)
# ---------------------------------------------------------------------------
def plot_eps_clean(recs, title: str, fname: str):
    if not recs:
        return
    recs = sorted(recs, key=lambda r: r["eps"])
    eps = [r["eps"] for r in recs]

    fig, ax = plt.subplots(1, 3, figsize=(16.2, 4.4))

    ax[0].plot(eps, eps, "k:", lw=1.5, label=r"Target bound ($\varepsilon$)")
    ax[0].plot(eps, [r["in_viol_freq"] for r in recs], "--s", color="#1f77b4", lw=1.8, label=r"In-sample $P(\mathrm{exc} > 0)$")
    ax[0].plot(eps, [r["oos_viol_freq"] for r in recs], "-o", color="#ff7f0e", lw=2.0, label=r"Out-of-sample $P(\mathrm{exc} > 0)$")
    r0 = recs[0]
    if r0["eps"] == 0.0 and r0["in_viol_freq"] > 0.1:
        ax[0].annotate(
            "180s MILP limit\n(stays on warm start)",
            xy=(0.0, r0["oos_viol_freq"]),
            xytext=(0.055, r0["oos_viol_freq"] - 0.14),
            arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
            fontsize=8,
            color="#333333",
        )
    ax[0].set_title("Cap-Exceedance Probability")
    ax[0].set_xlabel(r"Chance-constraint tolerance $\varepsilon$")
    ax[0].set_ylabel("Exceedance probability")
    ax[0].set_xticks(eps)
    ax[0].set_ylim(-0.05, 0.95)
    ax[0].grid(True)
    ax[0].legend(loc="upper right")

    ax[1].plot(eps, [r["in_exp_cost"] for r in recs], "--s", color="#1f77b4", lw=1.8, label="In-sample expected cost")
    ax[1].plot(eps, [r["oos_mean"] for r in recs], "-o", color="#ff7f0e", lw=2.0, label="Out-of-sample expected cost")
    ax[1].set_title("Expected Community Cost")
    ax[1].set_xlabel(r"Chance-constraint tolerance $\varepsilon$")
    ax[1].set_ylabel("Cost (DKK)")
    ax[1].set_xticks(eps)
    ax[1].grid(True)
    ax[1].legend(loc="upper right")

    ax3_r = ax[2].twinx()
    ax3_r.spines["top"].set_visible(False)
    l1 = ax[2].plot(eps, [r["oos_bb_mean"] for r in recs], "-o", color="#2ca02c", lw=2.0, label=r"OOS Manager Surplus $\mathbb{E}[\mathrm{BB}]$ (DKK)")
    l2 = ax3_r.plot(eps, [r["oos_ir_any_freq"] for r in recs], "--s", color="#d62728", lw=2.0, label=r"OOS IR Violation Freq. $P(\mathrm{IRv})$")
    ax[2].axhline(0, color="grey", lw=0.8, ls="--")
    ax[2].set_title("Budget Balance vs. Individual Rationality")
    ax[2].set_xlabel(r"Chance-constraint tolerance $\varepsilon$")
    ax[2].set_ylabel(r"Manager Surplus $\mathbb{E}[\mathrm{BB}]$ (DKK)", color="#2ca02c")
    ax3_r.set_ylabel(r"Scenario IR Violation Freq. $P(\mathrm{IRv})$", color="#d62728", labelpad=10)
    ax3_r.set_ylim(-0.05, 1.15)
    ax[2].set_xticks(eps)
    ax[2].grid(True)
    lines = l1 + l2
    ax[2].legend(lines, [l.get_label() for l in lines], loc="center", framealpha=0.92)

    fig.suptitle(title, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.34, right=0.93)
    fig.savefig(FIG_DIR / fname, dpi=240, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Clean Robustness Plot (uncertainty width)
# ---------------------------------------------------------------------------
def plot_robustness_clean(unc):
    if not unc:
        return
    styles = {
        "DP_det": {"color": "#4E79A7", "ls": "--", "marker": "s", "lw": 2.2, "label": r"$\mathrm{DP}_{\mathrm{det}}$ ($\theta=1$)"},
        "SDP_RN": {"color": "#F28E2B", "ls": "-", "marker": "o", "lw": 2.0, "label": r"$\mathrm{SDP}_{\mathrm{RN}}$ (risk-neutral)"},
        "SDP_CC eps=0 noBB/IR": {"color": "#59A14F", "ls": "-.", "marker": "^", "lw": 2.0, "label": r"$\mathrm{SDP}_{\mathrm{CC}}$ (no BB/IR)"},
    }
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.3))
    for mname, st in styles.items():
        rr = sorted([u for u in unc if u["model"] == mname], key=lambda u: u["theta_hi"] - u["theta_lo"])
        if not rr:
            continue
        wdt = [round(u["theta_hi"] - u["theta_lo"], 2) for u in rr]
        ax[0].plot(wdt, [u["gap_to_PI"] for u in rr], **st)
        ax[1].plot(wdt, [u["bb_mean"] for u in rr], **st)
        ax[2].plot(wdt, [u["ir_any_freq"] for u in rr], **st)

    ax[0].set_title("Suboptimality vs. Hindsight Oracle")
    ax[0].set_xlabel(r"Uncertainty width ($\theta_{\max} - \theta_{\min}$)")
    ax[0].set_ylabel(r"$\mathbb{E}_{\mathrm{OOS}}[\mathrm{Cost}] - \mathrm{PI}$ (DKK)")

    ax[1].axhline(0, color="k", lw=0.9, ls=":")
    ax[1].set_title("Manager Budget Surplus / Deficit")
    ax[1].set_xlabel(r"Uncertainty width ($\theta_{\max} - \theta_{\min}$)")
    ax[1].set_ylabel(r"Expected Budget Balance $\mathbb{E}[\mathrm{BB}]$ (DKK)")

    ax[2].set_title("Scenario-Level IR Violation Rate")
    ax[2].set_xlabel(r"Uncertainty width ($\theta_{\max} - \theta_{\min}$)")
    ax[2].set_ylabel(r"$P(\mathrm{IR\ violated})$")
    ax[2].set_ylim(0, 1.05)

    xticks = sorted({round(u["theta_hi"] - u["theta_lo"], 2) for u in unc})
    for a in ax:
        a.set_xticks(xticks)
        a.grid(True)
        a.legend(loc="best")

    fig.suptitle("Out-of-Sample Robustness Across Preference Dispersion Widths (Fixed Prices)", fontweight="bold", y=1.02)
    _save(fig, "q3_robustness_clean.png")


# ---------------------------------------------------------------------------
# 3. Hourly Community Price Profiles
# ---------------------------------------------------------------------------
def plot_price_profiles(main_map):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for lbl, col, ls in [
        ("DP_det (theta=1)", "#4E79A7", "--"),
        ("SDP_RN", "#F28E2B", "-"),
        ("SDP_CC(eps=0.2)", "#59A14F", "-"),
    ]:
        if lbl in main_map and main_map[lbl].get("prices"):
            ax.step(H, main_map[lbl]["prices"], where="mid", color=col, ls=ls, lw=2.2, label=fmt_lbl(lbl))

    ax.set_title("Optimal Community Tariff Profiles $x_t$ Across Models")
    ax.set_xlabel("Hour of Day $t$")
    ax.set_ylabel("Community Price $x_t$ (DKK/kWh)")
    ax.set_xticks(H)
    ax.grid(True)
    ax.legend()
    _save(fig, "q3_price_profiles.png")


# ---------------------------------------------------------------------------
# 4. Out-of-Sample Cost Distributions (Box + Jitter + Mean/CVaR Markers)
# ---------------------------------------------------------------------------
def plot_cost_distributions(main, pi_mean: float):
    short_map = {
        "DP_det (theta=1)": "$\\mathrm{DP}_{\\mathrm{det}}$\n($\\theta=1$)",
        "SDP_RN": "$\\mathrm{SDP}_{\\mathrm{RN}}$\n(Risk-Neutral)",
        "SDP_CVaR(l=0.5)": "$\\mathrm{SDP}_{\\mathrm{CVaR}}$\n($\\lambda=0.5$)",
        "SDP_CC(eps=0.2)": "$\\mathrm{SDP}_{\\mathrm{CC}}$\n($\\varepsilon=0.2$)",
        "SDP_AS (IR per scenario)": "$\\mathrm{SDP}_{\\mathrm{AS}}$\n(Scen. IR)",
    }
    rows = [r for r in main if r.get("oos_costs")]
    if not rows:
        return
    short_labels = [short_map.get(r["label"], fmt_lbl(r["label"])) for r in rows]
    costs_list = [np.array(r["oos_costs"]) for r in rows]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    rng = np.random.default_rng(42)
    positions = np.arange(len(rows))

    bp = ax.boxplot(
        costs_list, positions=positions, vert=False, widths=0.45,
        patch_artist=True, showfliers=False,
        medianprops=dict(color="black", lw=1.8),
        boxprops=dict(lw=1.2), whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2),
    )

    for idx, (patch, r, c) in enumerate(zip(bp["boxes"], rows, costs_list)):
        col = PALETTE.get(r["label"], "#888888")
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        jitter = rng.uniform(-0.14, 0.14, size=len(c))
        ax.scatter(c, np.full_like(c, idx) + jitter, color=col, alpha=0.55, s=16, zorder=3)
        ax.scatter([r["oos_mean"]], [idx], color="black", marker="D", s=38, zorder=5,
                   label="Mean" if idx == 0 else "")
        ax.scatter([r["oos_cvar90"]], [idx], color="#D62728", marker="v", s=55, zorder=5,
                   label=r"$\mathrm{CVaR}_{0.90}$" if idx == 0 else "")

    ax.axvline(pi_mean, color="#333333", ls="--", lw=1.4, label=f"Hindsight Oracle Mean ({pi_mean:.2f} DKK)")
    ax.set_yticks(positions)
    ax.set_yticklabels(short_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Realized Daily Community Cost, Out-of-Sample (DKK)")
    ax.set_title(r"Out-of-Sample Cost Dispersion & Tail Risk Across Pricing Models ($N_{\mathrm{OOS}}=100$)")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", frameon=True)
    _save(fig, "q3_cost_distributions.png")


# ---------------------------------------------------------------------------
# 5. 3-Panel Hourly Net Import Envelope
# ---------------------------------------------------------------------------
def plot_net_import_3panel(main, cap):
    sel_models = [r for r in main if r["label"] in ("DP_det (theta=1)", "SDP_RN", "SDP_CC(eps=0.2)") and r.get("oos_net")]
    if not sel_models:
        return
    fig, axes = plt.subplots(1, len(sel_models), figsize=(5.2 * len(sel_models), 4.2), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, r in zip(axes, sel_models):
        net = np.array(r["oos_net"])
        col = PALETTE.get(r["label"], "#4E79A7")
        ax.fill_between(H, net.min(0), net.max(0), color=col, alpha=0.14, label="Min–Max envelope")
        ax.fill_between(H, np.percentile(net, 10, axis=0), np.percentile(net, 90, axis=0), color=col, alpha=0.32, label="10th–90th percentile")
        ax.plot(H, np.median(net, axis=0), color=col, lw=2.2, label="Median net import")
        ax.plot(H, cap, color="black", ls="--", lw=1.6, label="DSO capacity limit")
        ax.axhline(0, color="grey", lw=0.7, ls=":")
        ax.set_title(
            f"{fmt_lbl(r['label'])}\n"
            + rf"$P(\mathrm{{exc}})={r['oos_viol_freq']:.2f}$, $\mathbb{{E}}[\mathrm{{exc}}]={r['oos_exc_mean']:.2f}\ \mathrm{{kWh}}$"
        )
        ax.set_xlabel("Hour of Day $t$")
        ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
        ax.grid(True)

    axes[0].set_ylabel("Community Net Import (kW)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Out-of-Sample Community Net Import Profiles vs. DSO Capacity Cap", fontweight="bold", y=1.03)
    _save(fig, "q3_net_import_3panel.png")


# ---------------------------------------------------------------------------
# 6. Penalty Escalation Sensitivity (Table F)
# ---------------------------------------------------------------------------
def plot_penalty_escalation(pen, base_alpha: float):
    if not pen:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for lbl, col, ls, mk in [
        ("DP_det (theta=1)", "#4E79A7", "--", "s"),
        ("SDP_RN", "#F28E2B", "-", "o"),
        ("SDP_CC(eps=0.2)", "#59A14F", "-", "^"),
    ]:
        rr = sorted([p for p in pen if p["model"] == lbl], key=lambda x: x["alpha"])
        if not rr:
            continue
        alphas = [x["alpha"] for x in rr]
        ax[0].plot(alphas, [x["mean"] for x in rr], color=col, ls=ls, marker=mk, lw=2.1, label=fmt_lbl(lbl))
        ax[1].plot(alphas, [x["cvar90"] for x in rr], color=col, ls=ls, marker=mk, lw=2.1, label=fmt_lbl(lbl))

    xticks = sorted({p["alpha"] for p in pen})
    for a in ax:
        a.axvline(base_alpha, color="grey", ls=":", lw=1.1, label=rf"Base $\alpha={base_alpha:g}$ DKK/kWh")
        a.set_xlabel(r"DSO Exceedance Penalty $\alpha$ (DKK/kWh)")
        a.set_xticks(xticks)
        a.grid(True)
        a.legend(loc="upper left")

    ax[0].set_title(r"Expected Cost vs. DSO Penalty Rate $\alpha$")
    ax[0].set_ylabel("Out-of-Sample Expected Cost (DKK)")
    ax[1].set_title(r"Tail Risk ($\mathrm{CVaR}_{0.90}$) vs. DSO Penalty Rate $\alpha$")
    ax[1].set_ylabel(r"Out-of-Sample $\mathrm{CVaR}_{0.90}$ (DKK)")
    fig.suptitle("Sensitivity to DSO Exceedance Penalty Escalation (Fixed Tariffs)", fontweight="bold", y=1.02)
    _save(fig, "q3_penalty_escalation.png")


# ---------------------------------------------------------------------------
# 7. N-Convergence & Budget Balance Stabilization (Table B)
# ---------------------------------------------------------------------------
def plot_n_convergence(n_study):
    n_recs = sorted([r for r in n_study if r.get("set", "A") == "A" and r.get("oos_mean") is not None], key=lambda r: r["N"])
    if not n_recs:
        return
    Ns = [r["N"] for r in n_recs]

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].plot(Ns, [r["in_exp_cost"] for r in n_recs], "--s", color="#4E79A7", lw=1.9, label=r"In-sample $\mathbb{E}_{\mathrm{in}}[\mathrm{Cost}]$")
    ax[0].plot(Ns, [r["oos_mean"] for r in n_recs], "-o", color="#F28E2B", lw=2.2, label=r"Out-of-sample $\mathbb{E}_{\mathrm{OOS}}[\mathrm{Cost}]$")
    ax[0].fill_between(Ns, [r["in_exp_cost"] for r in n_recs], [r["oos_mean"] for r in n_recs], color="#F28E2B", alpha=0.12, label="Optimism gap")
    ax[0].set_title("In-Sample vs. Out-of-Sample Cost Convergence")
    ax[0].set_xlabel("In-Sample Scenario Count $N$")
    ax[0].set_ylabel("Expected Daily Cost (DKK)")
    ax[0].set_xticks(Ns)
    ax[0].grid(True)
    ax[0].legend()

    ax[1].axhline(0, color="black", ls="--", lw=1.0)
    ax[1].plot(Ns, [r["oos_bb_mean"] for r in n_recs], "-o", color="#59A14F", lw=2.2, label=r"OOS Manager Surplus $\mathbb{E}[\mathrm{BB}]$ (DKK)")
    ax[1].set_title("Out-of-Sample Budget Balance Stabilization")
    ax[1].set_xlabel("In-Sample Scenario Count $N$")
    ax[1].set_ylabel(r"Expected Budget Balance $\mathbb{E}[\mathrm{BB}]$ (DKK)")
    ax[1].set_xticks(Ns)
    ax[1].grid(True)
    ax[1].legend(loc="lower right")

    fig.suptitle(r"Sample Size ($N$) Convergence for Risk-Neutral Stochastic Pricing ($\mathrm{SDP}_{\mathrm{RN}}$)", fontweight="bold", y=1.02)
    _save(fig, "q3_N_convergence_clean.png")


# ---------------------------------------------------------------------------
# 8. Policy Trade-Off Multi-Panel Scorecard
# ---------------------------------------------------------------------------
def plot_policy_scorecard(main, eps_no_bbir):
    candidates = [r for r in main if r.get("oos_mean") is not None] + [
        r for r in (eps_no_bbir or []) if r.get("oos_mean") is not None and r.get("eps") in (0.0, 0.2)
    ]
    if not candidates:
        return

    rows = sorted(candidates, key=lambda r: r["oos_mean"])
    y_labels = [fmt_lbl(r["label"]) for r in rows]
    y = np.arange(len(rows))

    p_exc = np.array([r["oos_viol_freq"] for r in rows], dtype=float)
    p_irv = np.array([r["oos_ir_any_freq"] for r in rows], dtype=float)
    e_bb = np.array([r["oos_bb_mean"] for r in rows], dtype=float)
    e_cost = np.array([r["oos_mean"] for r in rows], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), sharey=True)

    axes[0].hlines(y, 0.0, p_exc, color="#4E79A7", lw=2.5, alpha=0.85)
    axes[0].scatter(p_exc, y, color="#4E79A7", s=65, zorder=4)
    for idx, val in enumerate(p_exc):
        axes[0].text(val + 0.025, idx, f"{val:.2f}", va="center", ha="left", fontsize=8.5)
    axes[0].set_xlim(-0.03, 1.05)
    axes[0].set_xlabel(r"Cap Exceedance Freq. $P(\mathrm{exc} > 0)$")
    axes[0].set_title("Grid Cap Reliability")
    axes[0].grid(True, axis="x")

    axes[1].hlines(y, 0.0, p_irv, color="#E15759", lw=2.5, alpha=0.85)
    axes[1].scatter(p_irv, y, color="#E15759", s=65, zorder=4)
    for idx, val in enumerate(p_irv):
        axes[1].text(val + 0.025, idx, f"{val:.2f}", va="center", ha="left", fontsize=8.5)
    axes[1].set_xlim(-0.03, 1.16)
    axes[1].set_xlabel(r"Scenario IR Violation $P(\mathrm{IRv})$")
    axes[1].set_title("Member IR Exposure")
    axes[1].grid(True, axis="x")

    bb_colors = ["#59A14F" if v >= 0 else "#F28E2B" for v in e_bb]
    axes[2].barh(y, e_bb, height=0.48, color=bb_colors, alpha=0.88, edgecolor="black", lw=0.6)
    axes[2].axvline(0.0, color="black", lw=1.0, ls="--")
    bb_span = max(abs(e_bb.min()), abs(e_bb.max()), 10.0)
    axes[2].set_xlim(-bb_span * 1.25, bb_span * 1.75)
    for idx, (bb_val, c_val) in enumerate(zip(e_bb, e_cost)):
        if bb_val >= 0:
            axes[2].text(
                bb_val + bb_span * 0.04, idx, f"{bb_val:+.1f}  [{c_val:.1f} DKK]",
                va="center", ha="left", fontsize=8.2,
            )
        else:
            axes[2].text(
                bb_val - bb_span * 0.04, idx, f"{bb_val:+.1f}  [{c_val:.1f} DKK]",
                va="center", ha="right", fontsize=8.2,
            )
    axes[2].set_xlabel(r"Expected Budget Balance $\mathbb{E}[\mathrm{BB}]$ (DKK)  [$\mathbb{E}_{\mathrm{OOS}}[\mathrm{Cost}]$]")
    axes[2].set_title("Budget Balance & Expected Cost")
    axes[2].grid(True, axis="x")

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(y_labels)
    axes[0].invert_yaxis()

    fig.suptitle("Policy Trade-Off Scorecard Across Pricing Formulations (Sorted by OOS Cost)", fontweight="bold", y=1.02)
    _save(fig, "q3_policy_scorecard.png")


# ---------------------------------------------------------------------------
# 9. Cost Decomposition Bar Chart
# ---------------------------------------------------------------------------
def plot_cost_decomposition(main_map, pi_mean: float, alpha_base: float):
    sel = [k for k in ("DP_det (theta=1)", "SDP_RN", "SDP_CC(eps=0.2)") if k in main_map and main_map[k].get("oos_mean") is not None]
    if not sel:
        return
    sel_short = [fmt_lbl(k) for k in sel]
    pen_costs = [alpha_base * main_map[k]["oos_exc_mean"] for k in sel]
    non_pen_costs = [main_map[k]["oos_mean"] - p for k, p in zip(sel, pen_costs)]

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = np.arange(len(sel))
    ax.bar(x, non_pen_costs, width=0.48, color="#4E79A7", label="Energy, Grid Tariffs & Discomfort")
    ax.bar(x, pen_costs, width=0.48, bottom=non_pen_costs, color="#E15759", label=r"DSO Cap Exceedance Penalty ($\alpha \cdot \mathbb{E}[\mathrm{exc}]$)")

    for i, (base_c, pen_c) in enumerate(zip(non_pen_costs, pen_costs)):
        tot = base_c + pen_c
        ax.text(i, tot + 0.15, f"{tot:.2f} DKK", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
        if pen_c > 0.5:
            ax.text(i, base_c + pen_c / 2, f"+{pen_c:.2f}", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)

    ax.axhline(pi_mean, color="black", ls="--", lw=1.2, label=f"Hindsight Oracle ({pi_mean:.2f} DKK)")
    ax.set_xticks(x)
    ax.set_xticklabels(sel_short)
    lo_y = min(355.0, min(non_pen_costs) - 5.0)
    hi_y = max(385.0, max(b + p for b, p in zip(non_pen_costs, pen_costs)) + 3.0)
    ax.set_ylim(lo_y, hi_y)
    ax.set_ylabel("Out-of-Sample Expected Cost (DKK)")
    ax.set_title("Cost Composition: Tariff/Discomfort vs. DSO Cap Penalty")
    ax.grid(True, axis="y")
    ax.legend(loc="lower right")
    _save(fig, "q3_cost_decomposition.png")


# ---------------------------------------------------------------------------
# 10. Hourly Tariff Band + Hourly Cap Exceedance Frequency
# ---------------------------------------------------------------------------
def plot_tariffs_and_hourly_violations(main_map, p_da, b: float, t_imp: float, t_exp: float, cap):
    sel = [(k, col, ls) for k, col, ls in [
        ("DP_det (theta=1)", "#4E79A7", "--"),
        ("SDP_RN", "#F28E2B", "-"),
        ("SDP_CC(eps=0.2)", "#59A14F", "-"),
    ] if k in main_map and main_map[k].get("prices") and main_map[k].get("oos_net")]
    if not sel:
        return

    fig, ax = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})
    ax[0].fill_between(
        H, p_da - (1 - b) * t_exp, p_da + (1 - b) * t_imp,
        color="grey", alpha=0.18,
        label=r"Individual tariff band $[p^{\mathrm{DA}}-(1-\beta)\tau^{\mathrm{exp}},\; p^{\mathrm{DA}}+(1-\beta)\tau^{\mathrm{imp}}]$",
    )
    for lbl, col, ls in sel:
        ax[0].step(H, main_map[lbl]["prices"], where="mid", color=col, ls=ls, lw=2.2, label=fmt_lbl(lbl))
    ax[0].set_ylabel("Price (DKK/kWh)")
    ax[0].set_title("Optimal Community Tariffs Relative to Individual Tariff Band & Hourly Cap Violations")
    ax[0].grid(True)
    ax[0].legend(loc="upper left", fontsize=8.5)

    w_bar = 0.28
    for idx, (lbl, col, _) in enumerate(sel):
        net = np.array(main_map[lbl]["oos_net"])
        viol_hr = np.mean(net > cap[None, :] + 1e-4, axis=0)
        ax[1].bar(H + (idx - 1) * w_bar, viol_hr, width=w_bar, color=col, label=fmt_lbl(lbl))

    ax[1].set_ylabel("OOS Cap Violation Freq.")
    ax[1].set_xlabel("Hour of Day $t$")
    ax[1].set_xticks(H)
    ax[1].set_ylim(0, 1.0)
    ax[1].grid(True, axis="y")
    _save(fig, "q3_tariffs_and_hourly_violations.png")


# ---------------------------------------------------------------------------
# 11. Paired Scenario Cost Comparison (Common Random Numbers)
# ---------------------------------------------------------------------------
def plot_paired_scenario_scatter(main_map):
    det = main_map.get("DP_det (theta=1)")
    cc = main_map.get("SDP_CC(eps=0.2)")
    if not (det and cc and det.get("oos_costs") and cc.get("oos_costs")):
        return
    c_det = np.array(det["oos_costs"])
    c_cc = np.array(cc["oos_costs"])
    exc_det = np.array(det.get("oos_exc", np.zeros_like(c_det)))

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    sc = ax.scatter(c_det, c_cc, c=exc_det, cmap="magma_r", s=42, alpha=0.85, edgecolors="black", lw=0.5)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label(r"$\mathrm{DP}_{\mathrm{det}}$ Daily Cap Exceedance ($\mathrm{kWh}$)")

    lo_lim, hi_lim = min(c_det.min(), c_cc.min()) - 3, max(c_det.max(), c_cc.max()) + 3
    ax.plot([lo_lim, hi_lim], [lo_lim, hi_lim], "k--", lw=1.3, label=r"Parity line ($\mathrm{Cost}_{\mathrm{CC}} = \mathrm{Cost}_{\mathrm{det}}$)")
    ax.set_xlim(lo_lim, hi_lim)
    ax.set_ylim(lo_lim, hi_lim)
    ax.set_xlabel(r"Realized Cost under $\mathrm{DP}_{\mathrm{det}}$ (DKK)")
    ax.set_ylabel(r"Realized Cost under $\mathrm{SDP}_{\mathrm{CC}}$ ($\varepsilon=0.2$) (DKK)")
    ax.set_title(r"Paired Scenario Cost Comparison ($N_{\mathrm{OOS}}=100$)")
    ax.grid(True)
    ax.legend(loc="upper left")
    _save(fig, "q3_paired_scenario_scatter.png")


def main():
    R = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    com = load_community("base", day=R["config"]["day"])
    p_da = np.array(com.energy_price, dtype=float)
    b = float(com.contract.tariff_discount_ratio)
    t_imp, t_exp = float(com.import_tariff), float(com.export_tariff)
    cap = np.array(com.contract.capacity_limit_kW, dtype=float)
    alpha_base = float(com.contract.penalty_DKK_per_kWh)

    main_list = R.get("main", [])
    main_map = {r["label"]: r for r in main_list}
    pi_mean = float(R["benchmarks"]["C_oos_mean"])

    plot_eps_clean(
        R.get("eps_study_BBIR"),
        r"Chance-Constrained DSO Cap WITH BB & IR Requirements ($N_{\mathrm{in}}=5$)",
        "q3_eps_sweep_BBIR_clean.png",
    )
    plot_eps_clean(
        R.get("eps_study_noBBIR"),
        r"Chance-Constrained DSO Cap WITHOUT BB & IR Requirements ($N_{\mathrm{in}}=3$)",
        "q3_eps_sweep_noBBIR_clean.png",
    )
    plot_robustness_clean(R.get("robustness_uncertainty"))
    plot_price_profiles(main_map)
    plot_cost_distributions(main_list, pi_mean)
    plot_net_import_3panel(main_list, cap)
    plot_penalty_escalation(R.get("robustness_penalty"), alpha_base)
    plot_n_convergence(R.get("N_study"))
    plot_policy_scorecard(main_list, R.get("eps_study_noBBIR"))
    plot_cost_decomposition(main_map, pi_mean, alpha_base)
    plot_tariffs_and_hourly_violations(main_map, p_da, b, t_imp, t_exp, cap)
    plot_paired_scenario_scatter(main_map)

    print(f"All plots saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()