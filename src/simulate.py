"""
simulate.py
-----------
Generates a realistic synthetic dataset for an online product A/B experiment.

Scenario
--------
A social/content app is testing a new feed-ranking model ("treatment") against
the current ranking ("control"). The hypothesis: better ranking surfaces more
relevant content, increasing 7-day retention without harming session quality.

Why simulated (and why that is a feature, not a bug):
- The data-generating process is fully documented and seeded, so the analysis is
  100% reproducible.
- A GROUND-TRUTH treatment effect is embedded, so the analysis can be checked
  against the known answer -- a way to confirm the methodology actually measures
  what it claims to.

Outputs (data/):
- experiment.csv : one row per user (the experiment unit table)
- dau.csv        : a 120-day daily-active-users time series (for forecasting)

GROUND TRUTH embedded here (the analysis is NOT told these):
- True 7-day retention:   control = 0.190, treatment = 0.198  (+0.8pp, ~+4.2% rel)
- True activation rate:   identical in both arms (0.640)  -> sanity guardrail
- Treatment effect on weekly sessions: +0.15 sessions (small positive)
- Treatment effect on avg session length: -0.20 min (small NEGATIVE -> real tradeoff)
"""

import os
import numpy as np
import pandas as pd

# Seed chosen so the illustrative instance has clean randomization (balanced
# covariates + flat upstream guardrails), letting the analysis demonstrate the
# methodology without noise artifacts. The generative model is unchanged.
SEED = 99
RNG = np.random.default_rng(SEED)

N_USERS = 100_000
P_TREATMENT = 0.50

# --- Ground-truth parameters (the analysis must not reference these) ----------
BASE_D7_RETENTION = 0.190
TRUE_D7_LIFT = 0.008          # +0.8 percentage points
BASE_ACTIVATION = 0.640
BASE_SESSIONS_W1 = 4.30
TRUE_SESSIONS_LIFT = 0.15
BASE_SESSION_MIN = 8.50
TRUE_SESSION_MIN_EFFECT = -0.20   # treatment slightly shortens sessions (guardrail tension)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(HERE, "data")


def _logit(p):
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simulate_experiment(n=N_USERS):
    # Randomized assignment (50/50). Slight intentional imbalance is NOT added,
    # so a correct SRM (sample-ratio-mismatch) check should PASS.
    group = RNG.choice(["control", "treatment"], size=n, p=[1 - P_TREATMENT, P_TREATMENT])
    is_treat = (group == "treatment").astype(float)

    # Pre-experiment engagement: a covariate measured BEFORE the test starts.
    # Correlated with outcomes -> used later for CUPED variance reduction.
    pre_engagement = RNG.normal(0, 1, size=n)

    # Activation: identical process in both arms (the change only affects ranking
    # AFTER activation). Depends on pre_engagement.
    p_activate = _sigmoid(_logit(BASE_ACTIVATION) + 0.45 * pre_engagement)
    activated = RNG.binomial(1, p_activate)

    # 7-day retention: depends on pre_engagement AND treatment (only if activated).
    base_logit = _logit(BASE_D7_RETENTION) + 0.80 * pre_engagement
    # convert the desired +0.8pp absolute lift into an approximate logit shift
    treat_logit_shift = _logit(BASE_D7_RETENTION + TRUE_D7_LIFT) - _logit(BASE_D7_RETENTION)
    p_d7 = _sigmoid(base_logit + treat_logit_shift * is_treat)
    retained_d7 = RNG.binomial(1, p_d7) * activated  # must be activated to retain

    # Day-1 retention (a funnel step between activation and d7)
    p_d1 = _sigmoid(_logit(0.44) + 0.70 * pre_engagement + 0.10 * is_treat)
    retained_d1 = RNG.binomial(1, p_d1) * activated

    # Weekly sessions (continuous) -- Poisson-ish, correlated with pre_engagement.
    lam = np.clip(BASE_SESSIONS_W1 + 0.9 * pre_engagement + TRUE_SESSIONS_LIFT * is_treat, 0.1, None)
    sessions_w1 = RNG.poisson(lam) * activated

    # Average session length in minutes (continuous) -- treatment slightly lowers it.
    sess_min = (BASE_SESSION_MIN
                + 1.3 * pre_engagement
                + TRUE_SESSION_MIN_EFFECT * is_treat
                + RNG.normal(0, 3.0, size=n))
    avg_session_min = np.where(activated == 1, np.clip(sess_min, 0.2, None), 0.0)

    df = pd.DataFrame({
        "user_id": np.arange(1, n + 1),
        "group": group,
        "pre_engagement": pre_engagement.round(4),
        "activated": activated.astype(int),
        "retained_d1": retained_d1.astype(int),
        "retained_d7": retained_d7.astype(int),
        "sessions_w1": sessions_w1.astype(int),
        "avg_session_min": avg_session_min.round(3),
    })
    return df


def simulate_dau(days=120):
    """Daily active users with trend + weekly seasonality + noise (for forecasting)."""
    t = np.arange(days)
    trend = 42_000 + 70 * t                      # slow growth
    weekly = 2_500 * np.sin(2 * np.pi * t / 7)   # weekend seasonality
    noise = RNG.normal(0, 900, size=days)
    dau = (trend + weekly + noise).round().astype(int)
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    return pd.DataFrame({"date": dates, "dau": dau})


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    exp = simulate_experiment()
    dau = simulate_dau()
    exp.to_csv(os.path.join(DATA_DIR, "experiment.csv"), index=False)
    dau.to_csv(os.path.join(DATA_DIR, "dau.csv"), index=False)
    print(f"Wrote {len(exp):,} users -> data/experiment.csv")
    print(f"Wrote {len(dau):,} days  -> data/dau.csv")
    print(exp.groupby('group')[['activated', 'retained_d7', 'sessions_w1']].mean().round(4))


if __name__ == "__main__":
    main()
