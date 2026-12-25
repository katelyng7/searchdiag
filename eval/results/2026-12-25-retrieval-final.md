| Test set | Queries | Condition | System | hit@1 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|---|
| seen diagnoses | 100 | clean | bm25 | 0.120 | 0.230 | 0.310 | 0.181 |
| seen diagnoses | 100 | clean | base | 0.070 | 0.210 | 0.240 | 0.138 |
| seen diagnoses | 100 | clean | ft-300 | 0.090 | 0.220 | 0.310 | 0.157 |
| seen diagnoses | 100 | clean | ft-3000 | 0.100 | 0.260 | 0.330 | 0.175 |
| seen diagnoses | 100 | noisy | bm25 | 0.140 | 0.240 | 0.310 | 0.204 |
| seen diagnoses | 100 | noisy | base | 0.060 | 0.150 | 0.240 | 0.114 |
| seen diagnoses | 100 | noisy | ft-300 | 0.060 | 0.190 | 0.270 | 0.123 |
| seen diagnoses | 100 | noisy | ft-3000 | 0.060 | 0.200 | 0.260 | 0.130 |
| unseen diagnoses | 50 | clean | bm25 | 0.140 | 0.240 | 0.340 | 0.195 |
| unseen diagnoses | 50 | clean | base | 0.060 | 0.240 | 0.280 | 0.147 |
| unseen diagnoses | 50 | clean | ft-300 | 0.140 | 0.280 | 0.300 | 0.201 |
| unseen diagnoses | 50 | clean | ft-3000 | 0.240 | 0.340 | 0.400 | 0.299 |
| unseen diagnoses | 50 | noisy | bm25 | 0.120 | 0.240 | 0.300 | 0.188 |
| unseen diagnoses | 50 | noisy | base | 0.080 | 0.140 | 0.200 | 0.118 |
| unseen diagnoses | 50 | noisy | ft-300 | 0.140 | 0.200 | 0.240 | 0.188 |
| unseen diagnoses | 50 | noisy | ft-3000 | 0.120 | 0.280 | 0.300 | 0.201 |

Difference, with a paired bootstrap 95% interval. An interval that includes 0 is not a clear difference.

| Test set | Condition | Comparison | hit@1 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|
| seen diagnoses | clean | ft-300 minus base | +0.020 (-0.030 to +0.070) | +0.010 (-0.030 to +0.060) | +0.070 (+0.020 to +0.130) | +0.019 (-0.008 to +0.048) |
| seen diagnoses | clean | ft-300 minus bm25 | -0.030 (-0.100 to +0.030) | -0.010 (-0.100 to +0.080) | +0.000 (-0.100 to +0.100) | -0.024 (-0.082 to +0.035) |
| seen diagnoses | clean | ft-3000 minus base | +0.030 (-0.030 to +0.090) | +0.050 (-0.030 to +0.130) | +0.090 (+0.020 to +0.170) | +0.037 (-0.009 to +0.084) |
| seen diagnoses | clean | ft-3000 minus bm25 | -0.020 (-0.080 to +0.040) | +0.030 (-0.070 to +0.120) | +0.020 (-0.080 to +0.120) | -0.006 (-0.062 to +0.050) |
| seen diagnoses | noisy | ft-300 minus base | +0.000 (-0.040 to +0.040) | +0.040 (-0.030 to +0.110) | +0.030 (-0.030 to +0.100) | +0.009 (-0.021 to +0.039) |
| seen diagnoses | noisy | ft-300 minus bm25 | -0.080 (-0.160 to -0.010) | -0.050 (-0.150 to +0.040) | -0.040 (-0.130 to +0.050) | -0.081 (-0.151 to -0.016) |
| seen diagnoses | noisy | ft-3000 minus base | +0.000 (-0.050 to +0.050) | +0.050 (-0.030 to +0.140) | +0.020 (-0.060 to +0.100) | +0.016 (-0.030 to +0.063) |
| seen diagnoses | noisy | ft-3000 minus bm25 | -0.080 (-0.150 to -0.010) | -0.040 (-0.130 to +0.050) | -0.050 (-0.150 to +0.050) | -0.074 (-0.141 to -0.009) |
| unseen diagnoses | clean | ft-300 minus base | +0.080 (+0.000 to +0.180) | +0.040 (+0.000 to +0.100) | +0.020 (+0.000 to +0.060) | +0.054 (-0.005 to +0.113) |
| unseen diagnoses | clean | ft-300 minus bm25 | +0.000 (-0.080 to +0.080) | +0.040 (-0.080 to +0.160) | -0.040 (-0.180 to +0.100) | +0.006 (-0.065 to +0.079) |
| unseen diagnoses | clean | ft-3000 minus base | +0.180 (+0.080 to +0.300) | +0.100 (+0.000 to +0.200) | +0.120 (+0.020 to +0.220) | +0.152 (+0.077 to +0.236) |
| unseen diagnoses | clean | ft-3000 minus bm25 | +0.100 (-0.020 to +0.220) | +0.100 (-0.040 to +0.240) | +0.060 (-0.100 to +0.220) | +0.104 (-0.003 to +0.213) |
| unseen diagnoses | noisy | ft-300 minus base | +0.060 (+0.000 to +0.140) | +0.060 (-0.020 to +0.160) | +0.040 (-0.060 to +0.140) | +0.070 (+0.018 to +0.135) |
| unseen diagnoses | noisy | ft-300 minus bm25 | +0.020 (-0.080 to +0.120) | -0.040 (-0.180 to +0.100) | -0.060 (-0.200 to +0.080) | -0.000 (-0.100 to +0.100) |
| unseen diagnoses | noisy | ft-3000 minus base | +0.040 (+0.000 to +0.100) | +0.140 (+0.060 to +0.240) | +0.100 (+0.000 to +0.200) | +0.083 (+0.036 to +0.140) |
| unseen diagnoses | noisy | ft-3000 minus bm25 | +0.000 (-0.100 to +0.100) | +0.040 (-0.120 to +0.200) | +0.000 (-0.140 to +0.140) | +0.012 (-0.090 to +0.109) |
