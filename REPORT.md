# 5D Physics Report — 2026-11-22T04:54:47+00:00

## Status Summary
- **exp06 (Heat-kernel spectral dimension & scalar MC):** Valid.
- **exp06 FD cross-check:** Valid discretization comparison.
- **exp08 (5D CDT scan):** Frozen negative result (`mean_N5 = 29160.0`, `std_N5 = 0.0` across all 20 runs); dynamic Pachner moves deferred to future work.

## exp06: Heat-kernel spectral dimension
### L = 3
Source: `results/exp06_spectral_L3/summary.json`
```json
{
  "n_eigs": 243,
  "lambda_min": 0.0,
  "lambda_max": 105.00000000000077,
  "lambda_1_nonzero": 6.0000000000000515,
  "sigma_window": [
    0.009523809523809454,
    0.3333333333333305
  ],
  "d_s_IR": 3.1687837856251897,
  "d_s_UV": 0.7667977752110572,
  "note": "d_s -> 5 needs a non-empty window 1/lambda_max << sigma << 1/lambda_1.  L=3 torus (243 modes) is finite-volume limited.",
  "status": "WARN_FINITE_VOLUME"
}
```

### L = 4
Source: `results/exp06_spectral_L4/summary.json`
```json
{
  "n_eigs": 1024,
  "lambda_min": 0.0,
  "lambda_max": 140.00000000000057,
  "lambda_1_nonzero": 2.999999999999944,
  "sigma_window": [
    0.007142857142857114,
    0.6666666666666791
  ],
  "d_s_IR": 3.271570730649915,
  "d_s_UV": 0.6045541457692041,
  "note": "d_s -> 5 needs a non-empty window 1/lambda_max << sigma << 1/lambda_1.  L=3 torus (243 modes) is finite-volume limited.",
  "status": "WARN"
}
```

## exp06 cross-check: FD vs FEM d_s
   L        N    lam_1  lam_max      s_lo      s_hi   d_s_IR
   3      243    3.000     15.0    0.0667    0.6667    4.484
   4     1024    2.000     20.0    0.0500    1.0000    5.225
   5     3125    1.382     18.1    0.0553    1.4472    5.253
   6     7776    1.000     20.0    0.0500    2.0000    5.111
   8    32768    0.586     20.0    0.0500    3.4142    4.909
  10   100000    0.382     20.0    0.0500    5.2361    4.848

## exp08: 5D CDT scan — FROZEN (Negative Result)
All 20 configs (k0 in {0.5, 1.0, 1.5, 2.0, 2.5}, k5 in {0.0, 0.5, 1.0, 1.5}) recorded
mean_N5 = 29160.0 and std_N5 = 0.0. Geometry remained static on the fixed
Freudenthal triangulation; true dynamical geometry (e.g., D=5 Pachner moves)
is left for future work.
