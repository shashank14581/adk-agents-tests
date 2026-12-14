# AAK retrieval-budget ablation pilot

**Status:** Executed synthetic offline pilot; not an end-to-end Google ADK or installed-AAK evaluation.  
**Upstream reference:** [AAK commit e4d787e](https://github.com/shashank14581/agentic-ai-kit/commit/e4d787ead45cf91e1c8850b59c82f997e862ad70), package version 0.5.5 at inspection.

## Research question

Can query-conditioned tree attention and a learned retrieval budget improve the cost–evidence-recall frontier relative to fixed-budget root-semantic retrieval?

AAK's native retriever uses a fixed `final_top_k=6`. Its tree-attention output is a weighted embedding used for reranking; it is not textual context compression. Its linear Q learner does not natively decide retrieval depth. This pilot adds an experimental budget-selection wrapper around the two algorithms. A result for the wrapper must not be attributed to the unmodified AAK package.

## Design

Five independent seeds (11,22,33,44,55), 800 training, 200 validation and 400 held-out synthetic queries per seed. Each query has ten candidate episodes, one gold evidence episode, and three evidence children per root. Easy/hard cases are equally probable. Root and child embedding similarities are generated from different distributions for relevant versus distractor episodes; this intentionally creates a controlled setting favorable to evidence-level reranking. Documents are synthetic random text with independent lengths. All candidates pass the 0.55 gate, all trajectories are distinct, and retention/salience are held constant. Therefore this does not test gating, deduplication, emotional retention, real semantic embeddings or an end-to-end memory system.

Two ranking conditions: root cosine only; or 50/50 root cosine and cosine of query-conditioned tree embedding (default AAK parameters). Each uses fixed k in {1,2,3,4,6}, validation-selected fixed k, and a linear Q policy choosing k. The policy sees rank-confidence features only, learns from terminal training rewards, and is frozen at test time. Reward = evidence hit − 0.35 × context-token proxy / 500. The Q-learning setup is a one-step contextual bandit, not a long-horizon sequential agent. Train/validation/test corpora are independently generated. All methods see the same query/candidates and use identical context serialization. Five seeds yield 2,000 test queries and 28,000 query-condition rows. Paired hierarchical bootstrap intervals (1,000 resamples) are exploratory and not adjusted for multiple comparisons.

Primary cost measure: regex token proxy over serialized retrieved text only. Secondary sensitivity: count tokens using an independently trained synthetic SentencePiece BPE tokenizer, on the first 50 held-out queries per seed, without policy retraining. Neither is Gemini billing-token measurement. Evidence hit is whether the gold document is in the selected context, not answer accuracy. No LLM, Google ADK, hosted API, or actual AAK installation was executed.

## Results

| Condition | Mean proxy tokens | Evidence hit | Mean k | Utility |
|---|---:|---:|---:|---:|
| Root, fixed k=6 | 511.96 | 80.00% | 6.00 | 0.4416 |
| Root, adaptive Q | 226.66 | 61.15% | 2.66 | 0.4528 |
| Tree, fixed k=6 | 512.47 | 96.80% | 6.00 | 0.6093 |
| Tree, fixed k=3 | 256.25 | 79.85% | 3.00 | 0.6191 |
| Tree, fixed k=4 | 341.54 | 87.10% | 4.00 | 0.6319 |
| Tree + adaptive Q | 310.33 | 89.05% | 3.64 | 0.6733 |

The combined policy uses 39.38% fewer proxy tokens than root fixed k=6 and improves evidence hit by 9.05 percentage points. Paired token difference −201.63 (95% bootstrap CI −259.84 to −156.20); hit difference +9.05 pp (4.55 to 12.60 pp). Against tree fixed k=6, it uses 39.44% fewer proxy tokens but loses 7.75 pp evidence hit (CI −12.0 to −3.75 pp). Against tree fixed k=4, savings are 9.14%, with +1.95 pp evidence hit; both individual differences have intervals crossing zero. Tree fixed k=3 uses 49.95% fewer proxy tokens than root fixed k=6 at a point-estimate evidence hit difference of −0.15 pp (CI −2.25 to +1.55 pp); no noninferiority claim is warranted. Compared with validation-tuned fixed k under tree attention, adaptive Q spends **more** tokens (+71.05) and achieves higher evidence hit (+11.30 pp) and utility (+0.0633). Its benefit is a cost–quality tradeoff rather than universal token reduction.

The post-hoc SentencePiece sensitivity gives 334.09 vs 554.49 mean tokens, or 39.75% savings, for full vs root k=6 on 250 queries (88.8% vs 79.2% evidence hit). The tokenizer is synthetic, not a deployed LLM tokenizer.

## Reproduce

```bash
python -m pip install -r requirements.txt
python benchmark.py
python tokenizer_sensitivity.py
python -m unittest -v test_benchmark.py
```

To rerun using the **native upstream tree-attention and Q-learner classes** rather than the reduced offline transcription, in an environment with network access:

```bash
python -m pip install 'agentic-ai-kit @ git+https://github.com/shashank14581/agentic-ai-kit.git@e4d787ead45cf91e1c8850b59c82f997e862ad70'
python benchmark.py --backend upstream --out results_upstream
```

This path is provided but has not been executed here. It still uses the benchmark's ranking and budget wrapper rather than the complete upstream retriever. Optional model-family tokenizer `--tokenizer cl100k_base` requires `tiktoken`; it is not Gemini. A separate full retraining option `--tokenizer sentencepiece` is available but did not finish within the execution timeout here; the completed sensitivity script is a distinct frozen-policy analysis.

## Paper next steps

1. Reproduce with the pinned native AAK classes and check parity of rankings/actions.
2. Integrate `RelevanceFirstRetriever` and a fixed ADK agent; compare matched corpus, embeddings, prompt, model and decoding. Measure exact input tokens via the target provider and answer EM/F1, latency, total tool calls and cost. Include all memory/control overhead.
3. Evaluate on public long-term memory QA data and multi-hop questions, with disjoint training, validation and test conversations. Add strong flat retrieval, reranking and non-RL confidence-threshold baselines, reward-weight sweep, tree-structure controls, and a predeclared accuracy noninferiority margin. Report negative results.

## Files

`benchmark.py` generates all episodes, executes factorial comparisons, writes per-query rows, summary, contrasts, learned weights and metadata. `aak_core.py` is the offline reduced transcription. `tokenizer_sensitivity.py` re-tokenizes frozen policy outputs. `results/` and `tokenizer_sensitivity/` hold the completed outputs. `run.log` is the primary execution log. The `LICENSE` file reproduces the upstream MIT notice for the algorithm transcription.

## Reproduction audit and stronger controls (14 December 2026)

See [REPRODUCTION_AUDIT.md](REPRODUCTION_AUDIT.md) for the exact rerun, artifact verification and exploratory additional controls. A simple validation-tuned threshold on flat mean-pooled evidence achieves **275.49 proxy tokens and 91.65% hit rate**, compared with 310.33 and 89.05% for tree + Q. Thus the original result against root fixed k=6 does not establish a unique tree-attention or RL advantage. Run `python additional_controls.py` for all 18 new comparison rows and `python verify_artifacts.py` after regenerating the primary and tokenizer outputs.
