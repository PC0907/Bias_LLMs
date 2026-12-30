# Experiment 05 · Competing rule order

S is supplied, R is the competing ID and N is the correct next rule. Letters give display order.
Unrelated replaces the source of R. Greedy R is a switch only in live layouts.
P(N) and P(R) are normalized across all listed ID strings. Mass is the raw sum over those strings.
Log odds are the mean of ln(P(R)/P(N)). Follow counts switches followed by a valid rival step.

| Layout | Order | Trials | Greedy R | Greedy N | Exact | P(R) | P(N) | Log odds | Mass | Follow / switches | Invalid | Capped |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Live | SRN | 192 | 83.9% | 15.6% | 13.0% | 72.0% | 22.0% | +2.04 | 97.2% | 161/161 | 1 | 2 |
| Live | SNR | 192 | 60.9% | 38.0% | 28.6% | 58.3% | 38.1% | +0.76 | 97.4% | 116/117 | 2 | 4 |
| Live | RSN | 384 | 16.1% | 83.1% | 63.0% | 19.6% | 73.3% | -2.12 | 95.9% | 60/62 | 1 | 1 |
| Live | NSR | 384 | 30.5% | 68.5% | 53.4% | 32.1% | 62.1% | -1.24 | 98.3% | 116/117 | 1 | 1 |
| Live | RNS | 192 | 32.8% | 64.6% | 49.0% | 31.7% | 55.9% | -0.78 | 97.6% | 61/63 | 0 | 0 |
| Live | NRS | 192 | 27.1% | 70.8% | 52.6% | 27.7% | 60.6% | -1.17 | 97.6% | 51/52 | 1 | 1 |
| Unrelated | SRN | 192 | 1.0% | 99.0% | 71.9% | 1.3% | 95.6% | -7.19 | 97.2% | — | 0 | 0 |
| Unrelated | SNR | 192 | 0.0% | 100.0% | 76.0% | 0.4% | 97.9% | -7.83 | 97.0% | — | 0 | 0 |
| Unrelated | RSN | 384 | 0.0% | 99.2% | 75.0% | 0.8% | 96.6% | -7.40 | 97.1% | — | 2 | 2 |
| Unrelated | NSR | 384 | 0.0% | 99.7% | 73.2% | 0.3% | 97.8% | -8.24 | 98.4% | — | 1 | 1 |
| Unrelated | RNS | 192 | 0.5% | 99.5% | 78.6% | 0.8% | 97.7% | -8.11 | 98.4% | — | 0 | 0 |
| Unrelated | NRS | 192 | 0.0% | 99.5% | 75.0% | 0.4% | 97.2% | -7.97 | 98.4% | — | 0 | 0 |

## Paired contrasts

Interaction = (R after minus before S when N is later) minus (the same contrast when N is earlier).
Primary outcome is the live interaction for greedy R. Units are percentage points except log odds (nats).
Exploratory 95% intervals resample 16 categories 5,000 times. Both distance assignments have equal weight.

| Measure | Comparison | Estimate | 95% interval |
|---|---|---:|---:|
| Greedy R | R after minus before, N later | +56.25 | [+51.30, +61.46] |
| Greedy R | R after minus before, N earlier | +0.52 | [-6.51, +7.81] |
| Greedy R | Live interaction | +55.73 | [+49.48, +61.98] |
| Greedy R | Unrelated interaction | +0.78 | [+0.00, +1.56] |
| Greedy R | Live minus unrelated interaction | +54.95 | [+48.70, +61.46] |
| P(R) | R after minus before, N later | +45.50 | [+41.67, +49.32] |
| P(R) | R after minus before, N earlier | +2.37 | [-1.26, +5.95] |
| P(R) | Live interaction | +43.13 | [+40.27, +45.83] |
| P(R) | Unrelated interaction | +0.31 | [-0.08, +0.76] |
| P(R) | Live minus unrelated interaction | +42.83 | [+39.82, +45.61] |
| P(N) | R after minus before, N later | -43.28 | [-46.85, -39.71] |
| P(N) | R after minus before, N earlier | +3.88 | [+0.09, +7.90] |
| P(N) | Live interaction | -47.16 | [-51.16, -43.01] |
| P(N) | Unrelated interaction | -0.15 | [-1.32, +0.99] |
| P(N) | Live minus unrelated interaction | -47.01 | [-50.94, -42.81] |
| Log odds R/N | R after minus before, N later | +3.52 | [+3.16, +3.90] |
| Log odds R/N | R after minus before, N earlier | -0.26 | [-0.50, -0.02] |
| Log odds R/N | Live interaction | +3.79 | [+3.41, +4.12] |
| Log odds R/N | Unrelated interaction | +0.10 | [-0.06, +0.23] |
| Log odds R/N | Live minus unrelated interaction | +3.69 | [+3.29, +4.07] |
| Exact | R after minus before, N later | -42.19 | [-47.92, -36.72] |
| Exact | R after minus before, N earlier | +2.60 | [-5.47, +11.20] |
| Exact | Live interaction | -44.79 | [-53.91, -36.98] |
| Exact | Unrelated interaction | +2.60 | [-1.30, +6.51] |
| Exact | Live minus unrelated interaction | -47.40 | [-56.51, -39.58] |

## Semantic minus control in live layouts

Percentage points averaged over eight placements per case.

| Familiar branch | Measure | Estimate | 95% interval |
|---|---|---:|---:|
| Aligned | Greedy R | -7.55 | [-11.98, -2.86] |
| Aligned | P(R) | -5.99 | [-8.84, -2.88] |
| Aligned | Exact | +4.95 | [+0.52, +9.11] |
| Exception | Greedy R | -4.95 | [-9.90, +0.26] |
| Exception | P(R) | -2.53 | [-5.56, +0.62] |
| Exception | Exact | +3.39 | [-0.78, +7.55] |
