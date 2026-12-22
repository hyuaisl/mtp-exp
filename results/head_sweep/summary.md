# Summary

## Latency per head count

| H | scenes | tokens/round | decode (s) | speedup | end-to-end (s) | speedup | same tokens as H=1 |
|---|---|---|---|---|---|---|---|
| 1 | 72 | 1.00 | 2.732 | 1.00x | 3.674 | 1.00x | 72/72 |
| 2 | 72 | 1.91 | 1.528 | 1.79x | 2.483 | 1.48x | 72/72 |
| 3 | 72 | 2.43 | 1.242 | 2.20x | 2.208 | 1.66x | 72/72 |
| 4 | 72 | 2.96 | 1.048 | 2.61x | 2.024 | 1.82x | 72/72 |
| 5 | 72 | 3.14 | 1.021 | 2.67x | 2.008 | 1.83x | 72/72 |
| 6 | 72 | 3.44 | 0.953 | 2.87x | 1.951 | 1.88x | 72/72 |
| 7 | 72 | 3.49 | 0.964 | 2.83x | 1.972 | 1.86x | 72/72 |
| 8 | 72 | 3.67 | 0.942 | 2.90x | 1.961 | 1.87x | 72/72 |

Fastest H: decode 8, end-to-end 6.

## Survival probability per head

Rounds of H = 8: 2813 (all scenes).

| head k | p_k (joint survival) | a_k (conditional) |
|---|---|---|
| 1 | 1.000 | 1.000 |
| 2 | 0.857 | 0.857 |
| 3 | 0.484 | 0.564 |
| 4 | 0.429 | 0.886 |
| 5 | 0.295 | 0.688 |
| 6 | 0.272 | 0.922 |
| 7 | 0.226 | 0.830 |
| 8 | 0.216 | 0.957 |

Sum of p_k (expected tokens per round): 3.78.
