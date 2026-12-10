# Explanation

Explanation answers *why*, not *how*. These articles cover the design decisions, the trade-offs, and the rejected alternatives behind the parts of this library whose design is least obvious: the `GivensMinGRU` and `DeltaMinGRU` composer mixers, and the Triton scan-kernel backend. The pages link to [Reference](../reference/index.md) for function signatures and keyword-argument lists instead of repeating them, and to [How-to](../how-to/index.md) for runnable commands.

These articles are grounded in the committed measured evidence. Every quantitative claim traces to an artifact in the repository: the multi-seed accuracy ledger behind `README.md` and `experiments/EXPERIMENTS.md`, the externally reviewed `experiments/TECHNICAL_REPORT.md`, and the benchmark and conformance tables under `experiments/bench/`. The results that count against the design are stated as plainly as the ones that support it.

## Articles

- [**The expressivity ladder**](expressivity-ladder.md): why the parallel-scan discipline caps what these RNNs can track (the abelian ceiling and the illusion of state), what each rung of the ladder adds (fade, flip, turn, read), and what each rung measurably cannot do, including the length decay and the delta-rule comparison.
- [**Givens & Delta deep dive**](givens-delta.md): why `GivensMinGRU` gives the non-commutative rung of the ladder a richer per-token map; how the brick-wall Givens parameterization is built and why that mesh was chosen; the chunked-WY mechanism behind `DeltaMinGRU`'s parallel delta-rule composer; the CPU and GPU evidence that separates the two composers on fit reliability, cost, and extrapolation length; the rounds ablation that separates map richness from block size; and the decision to reject division-based reversal in the backward pass in favor of an exact $C=1$ stored-state recompute.
- [**Benchmark validation**](benchmark-validation.md): fit-rate results for the mixer family on four accepted public benchmarks (MQAR associative recall, psMNIST order-sensitive accumulation, S5 group composition, and a pendulum irregular-time control). The page maps each task structure onto the mechanism that fits it, includes a depth-matched GRU control, and discloses the CPU/GPU strata. The results are presented as validation, not as a leaderboard.
- [**Triton scan kernels**](triton-scans.md): why the four scan operations are one associative-scan family, how the kernels are laid out (one program per lane, a sequential-in-$T$ register prefix), the fp32 accumulation and the TF32/IEEE precision guard, the dispatch seam that keeps the kernels optional, and the measured speedups, including the rows where the Triton path is slower than eager.

## Where to go next

- To pick a mixer for a task, start with [How-to: choose a mixer](../how-to/choose-a-mixer.md).
- To build the two-layer extract-then-compose stack that these articles reference, see [Tutorials: two-layer stacks](../tutorials/two-layer-stacks.md).
- To enable the Triton backend on a GPU, see [Tutorials: Triton on GPU](../tutorials/triton-on-gpu.md) and [How-to: control scan dispatch](../how-to/control-scan-dispatch.md).
- For the class and function signatures, see [Reference](../reference/index.md).
