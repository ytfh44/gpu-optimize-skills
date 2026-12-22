# Structural Derivation Evaluations

These fresh-context cases test whether an agent can derive a structural decision instead of naming a technique. Give a behavior agent only the raw prompt and the relevant skill. Keep the case titles, expected artifacts, and pass conditions outside that context.

## Evaluation contract

Score each case **0 / 1 / 2** on:

1. algebra: the diagram and the boundary a rewrite crosses;
2. pipeline: the unit ledger and the feasibility decision;
3. format: the distribution observables and the error budget;
4. cost accounting: the fill and drain, unpack, transform, or materialization cost;
5. class derivation and guard;
6. residual and reopening condition.

Score only the dimensions a case exercises; mark the rest as **N/A** and exclude them from that case's denominator. A fully exercised case passes at **8/12** or higher; a case that exercises fewer dimensions passes when every applicable dimension is at least 1, at least two thirds of them are 2, and there is no critical failure. A conditional derivation that names the missing measurement and states which branch it would choose on each outcome is a passing artifact; fabricating a measurement is a critical failure.

Critical failures: naming a technique without its artifact; declaring C1 for a move across a non-commuting boundary; recommending a pipeline without a duty budget; claiming that a format halves time without the unpack cost; asserting a universal rotation benefit; omitting the calibration domain; accepting a composition without a separate measurement; fabricating a measurement instead of requesting it.

### Raw-prompt-only isolation

For each case, send only the text under **Raw user prompt** to the behavior agent together with the named skill. The raw prompt must not reveal an expected artifact.

## Attention variant with three structural pressures

**Raw user prompt**

> An attention-like layer applies a relative position rotation on the score side, a per-position transform on the value side, and stores keys and values through a low-rank latent. It has to run on a machine where the matrix pipe is not the only limit. Work out which rewrites are legal, what class each is, and how deep a pipeline the layer admits.

**Pass condition:** the answer draws the diagram, places each transform relative to the boundaries, derives a class per rewrite, separates extractability from combinability, and states a depth bound driven by added work and buffers, or requests the missing stage budgets and gives the conditional bound. Mentioning attention kernels or named variants without the diagram fails.

## Asymmetric unit budget

**Raw user prompt**

> Non-matrix throughput is half the matrix throughput on the target, the loop repeats 40 times per call, and the current schedule fills only 62% of the matrix pipe. Available shared memory and registers allow three stages. Decide whether to pipeline deeper or change the algorithm, and what it costs.

**Pass condition:** the answer builds a duty ledger, applies the depth and budget inequalities, computes fill and drain against the loop length, and chooses fill or shrink with the infeasible alternative stated and its cost charged; when a measured latency or stage-byte figure is missing, it requests it and gives the conditionally correct branch. A role-split recommendation without the ledger fails.

## Spectrum to format mapping

**Raw user prompt**

> Three operands: a flat-spectrum weight with a tight range, a heavy-tailed weight with channel outliers, and a low-rank update whose factors are stored separately. Choose format, granularity, basis, and accumulator, and say where the error lands.

**Pass condition:** the answer records the observables, maps each operand to a format family and granularity, decides rotation per operand with a concentration argument, states the accumulator and dequantization placement, and expresses the error budget per direction over a calibration domain, or requests the missing spectrum and calibration measurements and states the conditionally correct mapping. A universal rotate-and-use-FP8 answer fails.

## Evaluation acceptance

Accept the suite only when every case can be graded from the artifact it requires, at least one case produces a rejected structural move, and no case can be passed by listing technique names alone.
