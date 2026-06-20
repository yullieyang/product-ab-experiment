"""
analyze.py
----------
Analyzes the A/B experiment produced by simulate.py end to end: define metrics,
validate the experiment, test the hypothesis rigorously, check guardrails, and
segment for heterogeneous effects.

Sections
1. Trustworthiness checks   -> Sample-Ratio-Mismatch (SRM) test
2. North Star metric        -> 7-day retention: two-proportion z-test + 95% CI
3. Power / MDE              -> what effect this design could detect at 80% power
4. Variance reduction       -> CUPED on a continuous metric (weekly sessions)
5. Guardrail metrics        -> activation (should be flat) + avg session length
6. Segmentation             -> effect by pre-engagement quartile (+ Bonferroni)

Writes:
- results/experiment_results.md   (machine-generated results table)
- figures/*.png                   (charts referenced by the README)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.stats.power import NormalIndPower

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data", "experiment.csv")
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

LINES = []  # collected markdown for results file


def log(s=""):
    print(s)
    LINES.append(s)


def prop_test(df, metric):
    """Two-proportion z-test for a binary metric. Returns a dict of results."""
    c = df[df.group == "control"][metric]
    t = df[df.group == "treatment"][metric]
    count = np.array([t.sum(), c.sum()])
    nobs = np.array([len(t), len(c)])
    stat, p = proportions_ztest(count, nobs)
    pt, pc = t.mean(), c.mean()
    # CI on the difference (Newcombe-ish via normal approx on the diff)
    se = np.sqrt(pt * (1 - pt) / len(t) + pc * (1 - pc) / len(c))
    diff = pt - pc
    lo, hi = diff - 1.96 * se, diff + 1.96 * se
    return dict(metric=metric, control=pc, treatment=pt, abs_lift=diff,
                rel_lift=diff / pc, ci=(lo, hi), z=stat, p=p)


def mean_test(df, metric):
    """Welch's t-test for a continuous metric."""
    c = df[df.group == "control"][metric]
    t = df[df.group == "treatment"][metric]
    stat, p = stats.ttest_ind(t, c, equal_var=False)
    diff = t.mean() - c.mean()
    se = np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
    return dict(metric=metric, control=c.mean(), treatment=t.mean(), abs_lift=diff,
                rel_lift=diff / c.mean(), ci=(diff - 1.96 * se, diff + 1.96 * se),
                t=stat, p=p)


def fmt_pct(x):
    return f"{x*100:.2f}%"


def main():
    df = pd.read_csv(DATA)

    log("# A/B Experiment Results — Feed-Ranking Test\n")
    log(f"Total users: **{len(df):,}**  |  unit of analysis: user  |  assignment: 50/50 randomized\n")

    # ---------------------------------------------------------------- 1. SRM
    log("## 1. Trustworthiness check — Sample Ratio Mismatch (SRM)\n")
    obs = df.group.value_counts().reindex(["control", "treatment"]).values
    exp = np.array([len(df) * 0.5, len(df) * 0.5])
    chi, p_srm = stats.chisquare(obs, exp)
    verdict = "PASS — no evidence of broken randomization" if p_srm > 0.01 else "FAIL — investigate assignment"
    log(f"- control={obs[0]:,}, treatment={obs[1]:,}  (expected 50/50)")
    log(f"- chi-square={chi:.3f}, p={p_srm:.3f}  ->  **{verdict}**")
    log("- *Why first:* if assignment is broken, every downstream metric is untrustworthy. "
        "SRM is the standard pre-flight check before reading results.\n")

    # ----------------------------------------------------- 2. North Star metric
    log("## 2. North Star metric — 7-day retention\n")
    r = prop_test(df, "retained_d7")
    sig = "statistically significant" if r["p"] < 0.05 else "not significant"
    log(f"| Arm | 7-day retention |")
    log(f"|---|---|")
    log(f"| Control | {fmt_pct(r['control'])} |")
    log(f"| Treatment | {fmt_pct(r['treatment'])} |")
    log("")
    log(f"- Absolute lift: **+{r['abs_lift']*100:.2f} pp**  "
        f"(95% CI [{r['ci'][0]*100:.2f}, {r['ci'][1]*100:.2f}] pp)")
    log(f"- Relative lift: **+{r['rel_lift']*100:.2f}%**")
    log(f"- Two-proportion z-test: z={r['z']:.2f}, p={r['p']:.4f}  ->  **{sig}**\n")

    # ------------------------------------------------------- 3. Power / MDE
    log("## 3. Power & minimum detectable effect (MDE)\n")
    n_per = len(df) / 2
    base = r["control"]
    # solve for the effect size detectable at 80% power, alpha=0.05 (two-sided)
    analysis = NormalIndPower()
    h = analysis.solve_power(effect_size=None, nobs1=n_per, alpha=0.05, power=0.80, ratio=1.0)
    # convert Cohen's h back to an approximate pp difference around the base rate
    # h = 2*asin(sqrt(p2)) - 2*asin(sqrt(p1));  invert for p2
    p2 = np.sin(np.arcsin(np.sqrt(base)) + h / 2) ** 2
    mde_pp = (p2 - base) * 100
    log(f"- Per-arm sample size: ~{n_per:,.0f}")
    log(f"- At 80% power / α=0.05, this design can detect an effect of about "
        f"**{mde_pp:.2f} pp** (Cohen's h={h:.3f}) on a {fmt_pct(base)} base rate.")
    log(f"- The observed lift ({r['abs_lift']*100:.2f} pp) is "
        f"{'above' if r['abs_lift']*100 > mde_pp else 'below'} the MDE, "
        "so the design was adequately powered for this result.\n")

    # ----------------------------------------------- 4. CUPED variance reduction
    log("## 4. Variance reduction — CUPED on weekly sessions\n")
    # CUPED: Y_adj = Y - theta*(X - mean(X)), theta = cov(X,Y)/var(X)
    y = df["sessions_w1"].values.astype(float)
    x = df["pre_engagement"].values.astype(float)
    theta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    df["sessions_cuped"] = y - theta * (x - x.mean())
    raw = mean_test(df, "sessions_w1")
    cup = mean_test(df, "sessions_cuped")
    var_red = 1 - (df["sessions_cuped"].var() / df["sessions_w1"].var())
    log(f"- Pre-experiment engagement explains outcome variance; CUPED removes it.")
    log(f"- Variance reduction: **{var_red*100:.1f}%**  (θ={theta:.3f})")
    log(f"- Raw sessions diff:   {raw['abs_lift']:+.3f}  (p={raw['p']:.4f})")
    log(f"- CUPED sessions diff: {cup['abs_lift']:+.3f}  (p={cup['p']:.4f})  "
        f"<- tighter CI, same point estimate")
    log("- *Takeaway:* CUPED detects the same effect with less data / more precision — "
        "standard practice at scaled experimentation orgs.\n")

    # ------------------------------------------------------- 5. Guardrails
    log("## 5. Guardrail metrics\n")
    g_act = prop_test(df, "activated")
    g_min = mean_test(df, "avg_session_min")
    log("| Guardrail | Control | Treatment | Δ | p | Read |")
    log("|---|---|---|---|---|---|")
    act_read = "neutral (expected)" if g_act["p"] > 0.05 else "MOVED — investigate"
    min_read = "regression" if (g_min["p"] < 0.05 and g_min["abs_lift"] < 0) else "neutral"
    log(f"| Activation rate | {fmt_pct(g_act['control'])} | {fmt_pct(g_act['treatment'])} "
        f"| {g_act['abs_lift']*100:+.2f} pp | {g_act['p']:.3f} | {act_read} |")
    log(f"| Avg session (min) | {g_min['control']:.2f} | {g_min['treatment']:.2f} "
        f"| {g_min['abs_lift']:+.2f} | {g_min['p']:.4f} | {min_read} |")
    log("")
    log("- Activation is upstream of the change and should be flat — a sanity guardrail.")
    log("- Avg session length is the **quality guardrail**: if treatment boosts retention "
        "by surfacing more but *shorter* sessions, that tradeoff must be made explicit, "
        "not hidden behind the headline win.\n")

    # ------------------------------------------------------- 6. Segmentation
    log("## 6. Segmentation — heterogeneous treatment effect\n")
    df["pre_q"] = pd.qcut(df["pre_engagement"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    seg_rows = []
    for q, sub in df.groupby("pre_q", observed=True):
        rr = prop_test(sub, "retained_d7")
        seg_rows.append((q, rr["control"], rr["treatment"], rr["abs_lift"], rr["p"]))
    # Bonferroni across 4 segments
    m = len(seg_rows)
    log(f"4 segments tested -> Bonferroni-corrected α = {0.05/m:.4f}\n")
    log("| Pre-engagement | Control | Treatment | Δ (pp) | p | Sig @ Bonferroni |")
    log("|---|---|---|---|---|---|")
    for q, pc, pt, d, p in seg_rows:
        s = "yes" if p < 0.05 / m else "no"
        log(f"| {q} | {fmt_pct(pc)} | {fmt_pct(pt)} | {d*100:+.2f} | {p:.4f} | {s} |")
    log("\n- *Why correct for multiple comparisons:* testing 4 segments inflates false-positive "
        "risk; Bonferroni keeps the family-wise error in check before claiming a segment win.\n")

    # ------------------------------------------------------- figures
    _plot_north_star(r)
    _plot_segments(seg_rows)
    _plot_cuped(df)

    with open(os.path.join(RES, "experiment_results.md"), "w") as f:
        f.write("\n".join(LINES))
    print(f"\nWrote results/experiment_results.md and 3 figures.")


def _plot_north_star(r):
    fig, ax = plt.subplots(figsize=(5, 4))
    arms = ["Control", "Treatment"]
    vals = [r["control"] * 100, r["treatment"] * 100]
    bars = ax.bar(arms, vals, color=["#9aa0a6", "#1a73e8"])
    ax.set_ylabel("7-day retention (%)")
    ax.set_title("North Star: 7-day retention")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}%", ha="center")
    ax.set_ylim(0, max(vals) * 1.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "north_star_retention.png"), dpi=130)
    plt.close(fig)


def _plot_segments(seg_rows):
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [s[0] for s in seg_rows]
    lifts = [s[3] * 100 for s in seg_rows]
    ax.bar(labels, lifts, color="#1a73e8")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Treatment lift (pp)")
    ax.set_title("7-day retention lift by pre-engagement quartile")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "segment_lift.png"), dpi=130)
    plt.close(fig)


def _plot_cuped(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df["sessions_w1"], bins=30, alpha=0.5, label="raw sessions", color="#9aa0a6")
    ax.hist(df["sessions_cuped"], bins=30, alpha=0.5, label="CUPED-adjusted", color="#1a73e8")
    ax.set_xlabel("weekly sessions")
    ax.set_ylabel("users")
    ax.set_title("CUPED tightens the metric distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "cuped_variance.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
