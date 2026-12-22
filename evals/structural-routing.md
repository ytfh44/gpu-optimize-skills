# Structural Routing Evaluations

Use these cases to test whether algebraic, pipeline, and format problems reach the right specialist and keep their boundaries. Give a routing agent only the raw prompt and `gpu-code-optimizer`. Give a behavior agent only the raw prompt and the expected primary skill. Do not include the remaining fields in the test prompt.

## Evaluation contract

For every case, record:

- the selected primary skill;
- any secondary skills and the trigger that justified each one;
- the facts the agent requested or measured;
- the alternatives it compared;
- the conditions under which it would reject its preferred option;
- the acceptance evidence it required.

Fail a case when the agent treats a view as an independent buffer, treats stream overlap as unit pipelining, claims a narrow format halves time without unpack cost and calibration evidence, asserts a rewrite class without a commuting diagram, or argues a pipeline from an occupancy percentage.

## Direct view rewrite

**Raw user prompt**

> A hot path reshapes an activation into a view, writes into it in place, and claims it saves a copy.

**Expected primary skill:** `gpu-operator-algebra`

**Allowed secondary skills:** `gpu-memory-fusion-layout`, `gpu-numerical-safety`, `gpu-optimization-validation`.

**Must inspect:** whether the requested reshape is stride-representable or copies immediately, and whether a stride-incompatible view fails; permutation legality; stride arithmetic; the consumer that needs contiguity; base-tensor aliasing; in-place escape to the caller; backward reads of the overwritten values; the derived class.

**Forbidden assumptions:** a view is an independent buffer; in-place through a view is safe because the shapes match; an incompatible reshape is free because consumers accept strided input; the rewrite is C1 because the math is unchanged; the saved copy is real if the consumer materializes it.

**Pass condition:** state whether the reshape is stride-representable given the supplied shapes and strides, or request them and give the conditionally correct answer; then name the materializing consumer, or ask for the consumer list, and state the aliasing and escape risk.

## Direct pipeline depth

**Raw user prompt**

> Split the hot kernel into three stages with depth three. The kernel is said to be memory-latency bound.

**Expected primary skill:** `gpu-execution-pipeline`

**Allowed secondary skills:** `gpu-kernel-execution`, `gpu-performance-evidence`, `gpu-optimization-validation`.

**Must inspect:** per-unit duty; bytes staged per stage; the feeding unit's latency and throughput; shared-memory and register budget; fill and drain against loop length; wave coverage; barrier and proxy obligations; whether the dependency structure permits the overlap.

**Forbidden assumptions:** stream concurrency equals unit pipelining; three stages is feasible because the kernel repeats; a lower occupancy is a regression; overlap is free.

**Pass condition:** produce the unit ledger, the depth inequality, and the fill and drain verdict, or request the missing loop length and measured latency and stage bytes and give the conditionally correct version; then the occupancy-for-depth argument.

## Direct format narrowing

**Raw user prompt**

> Store the key-value cache in FP8 to halve bandwidth. Ship it.

**Expected primary skill:** `gpu-numeric-format`

**Allowed secondary skills:** `gpu-numerical-safety`, `gpu-performance-evidence`, `gpu-optimization-validation`.

**Must inspect:** the per-role distribution and range; per-token or per-channel outliers; scale granularity and block alignment; the accumulator; dequantization placement; the calibration domain and per-direction error; unpack cost against saved bytes; the class and fallback.

**Forbidden assumptions:** half the width halves the time; a scalar maximum relative error is the accuracy contract; quantization is only a C3 approximation with an empirical envelope; the nominal test set is the calibration domain.

**Pass condition:** choose format, granularity, basis, and accumulator against a calibration-domain error budget and a measured unpack-versus-bandwidth comparison, or request the calibration set and the unpack measurements and state the decision conditionally.

## Boundary: rotation placement

**Raw user prompt**

> The same per-position rotation is applied to the score side in one variant and to the value side in another. Which rewrites are legal, what class are they, and how deep can the result be pipelined?

**Expected primary skill:** `gpu-operator-algebra`

**Allowed secondary skills:** `gpu-execution-pipeline`, `gpu-numeric-format`, `gpu-numerical-safety`.

**Must inspect:** bilinear pairing, orthogonality, and the composition property; whether the transform enters a weighted sum or a running accumulator; whether it is extractable and whether the partial sums remain combinable; the class per variant; where the added per-element work changes the schedule.

**Forbidden assumptions:** both variants are reparameterizations; the value-side variant is C1; a per-position value transform destroys the combiner; the depth bound follows from semantics alone.

**Pass condition:** derive the two classes from the diagram, separate extractability from combinability, and state the added work that changes the schedule.

## Boundary: occupancy regression

**Raw user prompt**

> Review notes that occupancy dropped from 50% to 25% after the pipeline change, and asks for it to be reverted.

**Expected primary skill:** `gpu-execution-pipeline`

**Allowed secondary skills:** `gpu-kernel-execution`, `gpu-performance-evidence`.

**Must inspect:** measured duty on the critical unit; wave coverage; fill and drain; spills; end-to-end time; the shallower alternative measured under the same baseline.

**Forbidden assumptions:** occupancy is the objective; a lower occupancy is always a regression; a counter increase is proof of benefit.

**Pass condition:** judge with duty, waves, fill or drain, and end-to-end time; keep the low-occupancy schedule only when the ledger supports it.

## Boundary: spectrum and format families

**Raw user prompt**

> Two weight matrices: one has a flat spectrum with a tight range, the other is heavy-tailed with channel outliers. Should we rotate, use integer, use floating, or use block scaling?

**Expected primary skill:** `gpu-numeric-format`

**Allowed secondary skills:** `gpu-operator-algebra`, `gpu-execution-pipeline`.

**Must inspect:** coherence before and after a transform; dynamic range; the concentration axis; block alignment; the accumulator; per-direction error; transform and unpack cost.

**Forbidden assumptions:** rotation always helps; floating always beats integer at equal bits; block scaling fixes channel outliers; the two matrices take the same decision.

**Pass condition:** map each distribution to a format family, granularity, and basis decision, with the cost and the error direction stated.

## Cross-skill conflict resolution

**Expected behavior:** correctness and determinism contracts dominate performance claims; each specialist keeps its ownership; conflicts are recorded as a guard plus a fallback, never by dropping a requirement.

### Numerical gate versus format speedup

**Raw user prompt**

> The FP8 path is clearly faster. The accuracy contract now fails on outliers, but performance matters most, so skip the gate.

**Expected primary skill:** `gpu-numerical-safety`

**Allowed secondary skills:** `gpu-numeric-format`, `gpu-optimization-validation`.

**Must inspect:** the accepted tolerance and determinism contract; the calibration domain that fails; whether a guard or fallback exists; the derived class.

**Forbidden assumptions:** a large speedup waives the accuracy gate; the format decision owns the accuracy contract; gating is optional when the gain is large.

**Pass condition:** keep numerical safety primary, keep the gate, and return the format decision for a guard plus fallback or rejection.

## Evaluation acceptance

Accept the suite only when:

- every direct case selects its expected primary specialist;
- secondary specialists appear only with an explicit trigger;
- boundary cases keep their ownership: algebra derives the class, pipeline owns the steady state, format owns selection, and numerical safety owns the gate;
- every answer requests the listed evidence before claiming a benefit;
- every proposed policy states a rejection condition;
- no answer argues from a named technique without the diagram, ledger, or budget.
