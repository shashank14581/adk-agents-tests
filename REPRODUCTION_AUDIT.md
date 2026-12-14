# Reproduction audit — 14 December 2026

An AI-assisted rerun in a fresh working directory using Python 3.13.5, NumPy 2.3.5 and SentencePiece 0.2.1 reproduced the original offline experiment. All three existing unit tests passed. All 28,000 primary rows, all 14 summary rows, all nine bootstrap contrasts, the trained weights and 3,500 sensitivity rows matched the original local archive byte for byte. This is a computational reproduction, not an independent human replication.

## Reproduce

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_benchmark.py
python benchmark.py
python tokenizer_sensitivity.py
python additional_controls.py
python verify_artifacts.py
```

The raw rows, policies and tokenizer files can be regenerated locally with these commands; the public repository does not currently contain every large generated artifact. The full local archive accompanies the manuscript separately. The hash checker compares newly generated files against the original archive, not the rounded summary files initially posted on GitHub. It may report differences on other operating systems or numerical environments.

## Exploratory additional controls

The post-hoc extension reuses the original validation and held-out queries. It compares the same root and child embeddings using flat mean pooling or maximum node similarity instead of attention, and a non-RL confidence threshold chosen solely on validation to maximize the original reward. The threshold includes candidates within delta of the best score (up to six), rounding to the next allowed k; delta is selected per seed and ranking from 0 to 0.4 in 0.005 steps.

| Ranking/budget | Mean proxy tokens | Hit rate | Utility |
|---|---:|---:|---:|
| Root fixed k=6 | 511.96 | 80.00% | 0.4416 |
| Tree adaptive Q | 310.33 | 89.05% | 0.6733 |
| Tree threshold | 295.74 | 91.35% | 0.7065 |
| Mean-pool threshold | 275.49 | 91.65% | 0.7237 |
| Max-node threshold | 291.22 | 88.85% | 0.6846 |

The mean-pool threshold outperforms the original combined policy on both point estimates. Tree attention and Q-learning are therefore not necessary to achieve the observed gains in this simulation. These are exploratory comparisons on a previously examined synthetic benchmark; no independent test or significance claim is made.

## Research integrity

ChatGPT assisted in experimental design, implementation, execution, analysis, reference discovery and manuscript drafting/revision. Human author review, verification and confirmation of funding/affiliation are still required before submission. No claim of human verification is made by this audit. The work does not establish native AAK, Google ADK or real LLM performance. No hosted model calls, customer data or human-subject records were used in the benchmark.
