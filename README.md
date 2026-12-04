# RCC v0.1: finite-state neural operator compilation

CPU pilot, not a language-model retrofit. Requires Python 3, PyTorch, NumPy; pytest for tests.

Run `python experiment.py` to reproduce 20 runs (2 environments x 2 primitive-data budgets x 5 seeds). Each condition trains an operator bank and an MLP bank for 200 steps. `python -m pytest -q` runs correctness checks. `results.json` contains per-seed accuracy, gate coverage, parity and CPU timings. `run.log` and `tests.log` are actual execution logs. Timing is machine dependent.

Training: known operator IDs, one-hot states, random primitive mappings, 32/64 possible ordered pairs, 8 initial states per seen pair (256 pair examples), plus either 64 or 256 primitive examples. Tests: remaining 32 pairs and 48 randomly sampled chains per depth 4, 8 and 16, all 32 initial states. Teacher labels are not used by the compiler. Accuracy is exact final-state match. Test cases within a seed are correlated; use seed-level statistics.

Compiler: hard argmax transition tables, recursively composed and cached by operator sequence. Exhaustive parity check against soft sequential execution over the 32 possible one-hot input states. If rejected, use soft sequential execution. This is a parity check, not a correctness guarantee. Compilation takes a frozen snapshot; recreate it after training updates. It does not discover operator IDs, induce arbitrary abstractions or process text. The exact gate cannot scale directly to continuous or large latent spaces. Cache memory grows with distinct prefixes and programs; no eviction is implemented.

Timing: per program, batch of 64 initial states; median of 7 repetitions over up to 24 accepted programs for each depth; full-coverage conditions only. Cold includes compiler initialization amortized across programs, prefix composition and exhaustive verification. Warm includes cache retrieval and output lookup. Compare against hard recurrent table lookups and soft recurrent neural execution. No claim about LLM throughput, FLOPs or general intelligence.

Main results: at limited coverage RCC improves over the near-parameter-matched nonlinear MLP on both synthetic families, while matching its own uncompiled operator bank exactly. At full coverage both neural models are near perfect. Reuse of accepted macros reduces CPU time for repeated programs, but incurs cold costs. No novelty search or transformer comparison was performed. The compiled table is classical finite-state memoization applied to learned transitions.
