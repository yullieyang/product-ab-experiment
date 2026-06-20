# Experimentation & Metrics Analysis — Feed-Ranking A/B Test

**An end-to-end experimentation case study: define a North Star metric, validate an
experiment, test the hypothesis rigorously, check guardrails, segment for heterogeneous
effects, and write the ship / no-ship decision memo.**

A personal project I built to work through how an online experiment is analyzed end to
end — from trust checks to a final ship decision. A social/content app tests a new
**feed-ranking model** (treatment) against the current ranking (control), and the workflow
walks through the question any experiment ultimately has to answer: *should we ship it?*

I built it mostly to deepen my own experimentation toolkit — SRM checks, power analysis,
CUPED, and guardrail design — on a clean, reproducible example where I could verify the
methods against a known answer.

> **Why synthetic data?** The data-generating process is fully documented and seeded, so
> every number here is reproducible — and a **ground-truth effect is embedded**, which lets
> the analysis demonstrate that its methodology *recovers the known truth*. That validation
> discipline (does the method actually measure what it claims?) is the core of the work.

---

## TL;DR — Decision Memo

**Recommendation: SHIP to 100%, with a session-length guardrail on a monitoring dashboard.**

| Metric | Control | Treatment | Δ | Verdict |
|---|---|---|---|---|
| **7-day retention** (North Star) | 14.66% | 15.49% | **+0.84 pp / +5.7%** (p=0.0002) | ✅ significant win |
| Activation (upstream guardrail) | 63.31% | 63.60% | +0.30 pp (p=0.33) | ✅ neutral, as expected |
| Avg session length (quality guardrail) | 5.51 min | 5.41 min | **−0.10 min (p=0.0015)** | ⚠️ small regression — monitor |

**The story:** the new ranking meaningfully lifts retention — the metric the business cares
about most — and randomization is clean (SRM passes). The one caution is a small but real
**drop in average session length**: the model appears to drive *more frequent but slightly
shorter* sessions. That tradeoff is acceptable given the retention win, but it should be
named explicitly and watched, not buried under the headline. Effect is **positive across all
user segments**, so no group is harmed.

![North Star](figures/north_star_retention.png)

---

## Methods covered

A compact, reproducible tour of the techniques that make an A/B readout trustworthy:

| Technique | Where it appears |
|---|---|
| North Star + guardrail metric design | §2, §5 |
| Two-proportion z-test, 95% CI, p-values | §2 |
| Power / MDE analysis | §3 |
| CUPED variance reduction | §4 |
| Sample-Ratio-Mismatch (SRM) trust check | §1 |
| Bonferroni-corrected segmentation | §6 |
| ARIMA forecasting with a hold-out backtest | Forecasting |
| Turning the numbers into a ship / no-ship call | TL;DR memo |

---

## Analysis walkthrough

**1. Trustworthiness first — Sample Ratio Mismatch (SRM).** Before reading any result, confirm
the 50/50 split actually held (chi-square p=0.23 → pass). If assignment is broken, nothing
downstream is trustworthy.

**2. North Star — 7-day retention.** Two-proportion z-test: **+0.84 pp, 95% CI [0.39, 1.28],
p=0.0002.** A real, significant lift.

**3. Power / MDE.** With ~50k per arm this design can detect ~0.63 pp at 80% power; the observed
0.84 pp sits above that floor, so the test was adequately powered — not an underpowered fluke.

**4. CUPED variance reduction.** Using pre-experiment engagement as a covariate cuts metric
variance **~12%**, recovering the same effect with tighter confidence — standard practice in
scaled experimentation.

![CUPED](figures/cuped_variance.png)

**5. Guardrails.** Activation (upstream of the change) is flat, as it should be. Average session
length shows a small significant regression — the explicit tradeoff behind the win.

**6. Segmentation + multiple comparisons.** Retention lift is positive in every pre-engagement
quartile; testing 4 segments, Bonferroni keeps false positives in check before claiming any
segment-specific story.

![Segments](figures/segment_lift.png)

**Forecasting (monitoring).** An ARIMA model forecasts daily active users with a 28-day hold-out
backtest (**MAPE 2.4%**), the kind of band used to tell a real metric move from noise.

![Forecast](figures/dau_forecast.png)

Full machine-generated results: [`results/experiment_results.md`](results/experiment_results.md)
and [`results/forecast_results.md`](results/forecast_results.md).

---

## Run it

```bash
pip install -r requirements.txt
python src/simulate.py    # writes data/experiment.csv, data/dau.csv
python src/analyze.py     # writes results/experiment_results.md + figures/
python src/forecast.py    # writes results/forecast_results.md + forecast figure
```

Fully reproducible (fixed seed). Python 3.11.

## Project structure

```
src/simulate.py   # documented generative model with an embedded ground-truth effect
src/analyze.py    # SRM, z-test, power/MDE, CUPED, guardrails, segmentation
src/forecast.py   # ARIMA forecast of DAU with hold-out backtest
results/          # machine-generated result tables
figures/          # charts referenced above
```

## Notes & honest limitations

- Data is **simulated**, not from a live product; the value is in the *methodology and
  decision framing*, and in showing the analysis recovers a known ground truth.
- CUPED here uses a single pre-period covariate; production setups use richer pre-period
  features and often a regression-adjustment / variance-reduction pipeline.
- A real readout would also cover novelty/primacy effects over time, sequential-testing
  corrections if peeking, and network interference for social features — flagged as the
  natural next steps.
