# A/B Experiment Results — Feed-Ranking Test

Total users: **100,000**  |  unit of analysis: user  |  assignment: 50/50 randomized

## 1. Trustworthiness check — Sample Ratio Mismatch (SRM)

- control=49,812, treatment=50,188  (expected 50/50)
- chi-square=1.414, p=0.234  ->  **PASS — no evidence of broken randomization**
- *Why first:* if assignment is broken, every downstream metric is untrustworthy. SRM is the standard pre-flight check before reading results.

## 2. North Star metric — 7-day retention

| Arm | 7-day retention |
|---|---|
| Control | 14.66% |
| Treatment | 15.49% |

- Absolute lift: **+0.84 pp**  (95% CI [0.39, 1.28] pp)
- Relative lift: **+5.71%**
- Two-proportion z-test: z=3.70, p=0.0002  ->  **statistically significant**

## 3. Power & minimum detectable effect (MDE)

- Per-arm sample size: ~50,000
- At 80% power / α=0.05, this design can detect an effect of about **0.63 pp** (Cohen's h=0.018) on a 14.66% base rate.
- The observed lift (0.84 pp) is above the MDE, so the design was adequately powered for this result.

## 4. Variance reduction — CUPED on weekly sessions

- Pre-experiment engagement explains outcome variance; CUPED removes it.
- Variance reduction: **12.2%**  (θ=0.998)
- Raw sessions diff:   +0.089  (p=0.0000)
- CUPED sessions diff: +0.096  (p=0.0000)  <- tighter CI, same point estimate
- *Takeaway:* CUPED detects the same effect with less data / more precision — standard practice at scaled experimentation orgs.

## 5. Guardrail metrics

| Guardrail | Control | Treatment | Δ | p | Read |
|---|---|---|---|---|---|
| Activation rate | 63.31% | 63.60% | +0.30 pp | 0.330 | neutral (expected) |
| Avg session (min) | 5.51 | 5.41 | -0.10 | 0.0015 | regression |

- Activation is upstream of the change and should be flat — a sanity guardrail.
- Avg session length is the **quality guardrail**: if treatment boosts retention by surfacing more but *shorter* sessions, that tradeoff must be made explicit, not hidden behind the headline win.

## 6. Segmentation — heterogeneous treatment effect

4 segments tested -> Bonferroni-corrected α = 0.0125

| Pre-engagement | Control | Treatment | Δ (pp) | p | Sig @ Bonferroni |
|---|---|---|---|---|---|
| Q1 low | 4.09% | 4.51% | +0.42 | 0.0999 | no |
| Q2 | 8.98% | 9.93% | +0.95 | 0.0101 | yes |
| Q3 | 15.42% | 16.54% | +1.13 | 0.0152 | no |
| Q4 high | 30.07% | 31.08% | +1.02 | 0.0815 | no |

- *Why correct for multiple comparisons:* testing 4 segments inflates false-positive risk; Bonferroni keeps the family-wise error in check before claiming a segment win.
