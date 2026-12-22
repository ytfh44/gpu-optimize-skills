---
name: gpu-code-optimizer
description: Load this skill and follow it when planning, reviewing, or carrying out performance optimization for GPU compute, resource, or runtime-state workloads, especially when deciding which specialized optimization skills to load.
---

# GPU Code Optimizer

Use this as the routing and orchestration skill for GPU performance work. Preserve correctness first, remove avoidable data movement second, and optimize the measured bottleneck third. The scope includes CUDA, HIP, SYCL, OpenCL, Metal compute, Vulkan compute, Triton, MLIR-derived kernels, framework-generated kernels, tensor programs, numerical simulations, image/video compute, graph workloads, GPU resource and runtime-state management, and GPU-like accelerators.

Treat graphics rendering pipelines as a non-goal. Do not provide rasterization, shader-stage, ray-tracing, visibility, blending, frame-presentation, or visual-quality guidance. General allocation, residency, migration, state, scheduling, and compute-kernel problems remain in scope when they can be isolated from rendering-specific semantics.

Do not assume a vendor, language, framework, or bottleneck. The same source code may be launch-bound on one workload, bandwidth-bound on another, and compute-bound after fusion. Route the task to the smallest set of specialist skills that can resolve the current bottleneck.

## Scope of skill names

The skill names used throughout this suite — `gpu-code-optimizer`, `gpu-performance-evidence`, `gpu-numerical-safety`, `gpu-operator-algebra`, `gpu-numeric-format`, `gpu-memory-fusion-layout`, `gpu-resource-lifetime-allocation`, `gpu-virtual-memory-fragmentation`, `gpu-memory-tiering-migration`, `gpu-state-reuse-eviction`, `gpu-persistent-state`, `gpu-memory-scheduling`, `gpu-execution-pipeline`, `gpu-kernel-execution`, `gpu-compiler-runtime`, `gpu-reductions-scans`, `gpu-training-autodiff`, `gpu-optimization-validation` — are conversational routing terms for this skill suite. They may be spoken to the user or to a parent agent, and may appear in pull request descriptions, issue bodies, and decision records attached to a task.

These skill names **must not** be written into the codebase under optimization. Do not put them into source comments, docstrings, identifiers, variable names, enum values, configuration keys, commit messages, branch names, tags, file names, or generated code. The optimized project has no knowledge of this skill suite; references to it in the codebase would leak an external tooling assumption into the project's own source.

## Scope of role terms

The role terms `parent`/`orchestrator` (for `gpu-code-optimizer`) and `specialist` (for the other seventeen skills) are internal to this skill suite. They describe how the skills route work to each other, not how the codebase under optimization is structured.

These role terms **must not** be written into the codebase under optimization. Do not name identifiers, types, functions, configuration keys, files, or directories `orchestrator`, `specialist`, `parent_agent`, or any close equivalent just because this skill suite uses those words. When the codebase itself needs a similar concept, use a name that matches the project's own domain vocabulary.

## Specialist map

- [gpu-performance-evidence](../gpu-performance-evidence/SKILL.md) — baseline, profiler evidence, roofline reasoning, bottleneck classification, kernel/allocation audits.
- [gpu-numerical-safety](../gpu-numerical-safety/SKILL.md) — semantic risk classes, floating-point changes, guard conditions, tolerances, NaN/Inf and boundary behavior.
- [gpu-operator-algebra](../gpu-operator-algebra/SKILL.md) — algebraic profile, placement of non-commuting operators, class derivation, rank/axis/view/stride contracts, shard-axis and per-rank shape semantics.
- [gpu-numeric-format](../gpu-numeric-format/SKILL.md) — format classes, scale granularity, basis transforms, accumulators, dequant placement, calibration-domain error budgets.
- [gpu-memory-fusion-layout](../gpu-memory-fusion-layout/SKILL.md) — intermediate materialization, fusion, layout, locality, global-memory traffic.
- [gpu-resource-lifetime-allocation](../gpu-resource-lifetime-allocation/SKILL.md) — logical liveness, peak overlap, transient aliasing, pooling, workspace, materialization, rematerialization.
- [gpu-virtual-memory-fragmentation](../gpu-virtual-memory-fragmentation/SKILL.md) — allocatability, fragmentation, logical/physical contiguity, page granularity, VMM, indirection, stitching, compaction.
- [gpu-memory-tiering-migration](../gpu-memory-tiering-migration/SKILL.md) — placement, residency, prefetch, offload, replication, migration, topology, oversubscription.
- [gpu-state-reuse-eviction](../gpu-state-reuse-eviction/SKILL.md) — state identity, validity, sharing, admission, retention, invalidation, logical eviction.
- [gpu-persistent-state](../gpu-persistent-state/SKILL.md) — cross-call state growth, mutation, ownership, snapshots, branches, rollback, checkpoints, cleanup.
- [gpu-memory-scheduling](../gpu-memory-scheduling/SKILL.md) — joint timing of compute, allocation, mapping, movement, rematerialization, barriers, and reclamation.
- [gpu-execution-pipeline](../gpu-execution-pipeline/SKILL.md) — unit-level duty, buffer depth, producer/consumer roles, occupancy-for-depth, fill/drain, cross-operator and micro-batch pipelines, fill-or-shrink.
- [gpu-kernel-execution](../gpu-kernel-execution/SKILL.md) — thread/workgroup mapping, tiling, matrix units, registers, shared memory, occupancy, synchronization, atomics.
- [gpu-compiler-runtime](../gpu-compiler-runtime/SKILL.md) — torch.compile/Inductor, JAX/XLA, Triton compilation, graph breaks, launch overhead, graphs, transfers, multi-GPU runtime.
- [gpu-reductions-scans](../gpu-reductions-scans/SKILL.md) — reductions, scans, prefix operations, recurrence, streaming state, chunk boundaries.
- [gpu-training-autodiff](../gpu-training-autodiff/SKILL.md) — backward pass, saved tensors, recomputation, gradient reductions, training-step memory and timing.
- [gpu-optimization-validation](../gpu-optimization-validation/SKILL.md) — representative benchmarks, acceptance gates, decision records, failure cases, final review format.

## Routing rule

Start with `gpu-performance-evidence` unless the task is purely a correctness review. A performance change without a baseline is a hypothesis, not an optimization.

Always add `gpu-numerical-safety` when a proposal can change floating-point evaluation order, precision, reduction tree, mask ordering, boundary semantics, synchronization semantics, determinism, aliasing, NaN/Inf propagation, or value-domain assumptions.

Add `gpu-memory-fusion-layout` when one pipeline shows avoidable temporaries, repeated layout conversions, producer→consumer write/read pairs, elementwise chains, redundant loads, or memory-bandwidth saturation. Keep local materialization and fusion here; route cross-graph lifetime planning separately.

Add `gpu-resource-lifetime-allocation` when peak memory depends on live-range overlap, transient aliasing, pools, dynamic workspace, delayed release, or a retain-versus-rematerialize decision.

Add `gpu-virtual-memory-fragmentation` when capacity and allocatability differ, a large allocation fails despite aggregate free bytes, or the decision concerns page/block granularity, virtual contiguity, software indirection, VMM, stitching, or compaction.

Add `gpu-memory-tiering-migration` when resources may reside across device, peer, host, storage, or remote tiers, or when oversubscription, prefetch, offload, replication, migration, and thrashing determine performance. Treat the logical retention decision as an input: if the unresolved question is whether valuable state should remain in the logical cache or be deleted, route first to `gpu-state-reuse-eviction` and use tiering only for the retained state's physical residency.

Add `gpu-state-reuse-eviction` when retained runtime state needs identity, validity, mutation epochs, ownership, sharing, copy-on-write, admission, retention, invalidation, or logical eviction policy. Make this the primary skill when choosing logical deletion versus lower-tier demotion: decide whether the state remains valuable and valid first, then hand physical placement and movement to `gpu-memory-tiering-migration`.

Add `gpu-persistent-state` when state survives independent kernels, steps, requests, or sessions and its growth, mutation, snapshots, branches, rollback, checkpoints, ownership, or cleanup semantics must be defined. Keep single-algorithm chunk state in `gpu-reductions-scans`.

Add `gpu-memory-scheduling` when compute, allocation, mapping, transfers, rematerialization, barriers, and reclamation must be jointly ordered around a critical path. Keep concrete graph capture, stream, queue, and runtime mechanisms in `gpu-compiler-runtime`.

Add `gpu-kernel-execution` only after the hot kernel is known. Use it for coalescing, tiling, shared-memory reuse, register pressure, matrix-unit utilization, divergence, synchronization, atomics, or architecture-specific pipelines.

Add `gpu-compiler-runtime` when the code is generated or captured by a framework/compiler, or when the timeline shows gaps, graph breaks, recompilations, allocation churn, host-device transfers, graph replay issues, or communication stalls.

Add `gpu-reductions-scans` for any associative reduction, prefix operation, scan, recurrence, running statistic, online normalization, or chunked state update. These algorithms have distinct boundary and numerical hazards.

Add `gpu-training-autodiff` whenever gradients are required. A forward-only speedup is insufficient evidence for a training path.

Add `gpu-operator-algebra` when a proposal reassociates a contraction, folds or unfolds a tensor rank, changes axis roles or view/stride semantics, moves a non-commuting operator (normalization, position encoding, activation, mask, cast, rounding) across a boundary, or partitions a dimension across devices. It derives the numerical class of the rewrite as an input; `gpu-numerical-safety` owns the class record, the guard, and the default-path policy.

Add `gpu-execution-pipeline` when the question is stage structure, buffer depth, producer/consumer roles, deliberate occupancy reduction for depth, fill and drain amortization, or cross-operator and micro-batch overlap, or when no schedule can fill a measured critical unit. Mapping, tiling, and resource mechanics stay in `gpu-kernel-execution`; one-shot dependency timing stays in `gpu-memory-scheduling`; collective mechanics stay in `gpu-compiler-runtime`.

Add `gpu-numeric-format` when a change alters element width, format class, scale granularity, basis transform, or accumulator, or when a peak or traffic reduction depends on narrowing a format. Tolerance policy, error reporting, and the C1–C4 gate stay with `gpu-numerical-safety`.

Finish production-facing changes with `gpu-optimization-validation`.

## Resource and state preflight

Run these six questions when memory capacity, allocation, movement, reuse, or cross-call state is material. Do not activate every specialist when the answers are trivial.

1. **Lifetime**: When must each logical object exist, and which completion event proves its last use?
2. **Backing**: Does it require physical contiguity, virtual contiguity, or segmented access, and what is the largest allocatable extent?
3. **Residency**: Where may and must it be accessible now and next, and what authorized movement can meet the deadline within the transfer budget?
4. **Identity**: Which fields prove reusable state is semantically equal, valid, and authorized?
5. **Mutation**: How does cross-call state grow, update, version, branch, reconstruct, and become unreachable?
6. **Schedule**: Which compute and memory actions are ready, critical, overlap-safe, capacity-safe, and progress-safe?

Answer unknown questions with a measurement or a specialist handoff. Do not fill them with default paging, offload, recency eviction, reuse, or overlap assumptions.

## Structural preflight

Run these three questions when a rewrite moves a non-commuting operator, reassociates or refolds an operator, changes axis or view semantics, changes iteration or stage structure, or changes numeric format and element width. Do not activate all three when the answers are trivial.

1. **Algebra**: Which operations commute across the edges in question, which state is an associative or monoid state, and where are the non-commuting boundaries? Which axis roles, output rank and keepdim, view and stride identities, and shard axis does the change touch?
2. **Steady state**: Is this a one-shot graph or a repeating, stage-structured schedule? Which unit is critical, what depth fits the shared-memory and register budget, and what are the fill and drain costs?
3. **Format**: Which format class per tensor role, at which scale granularity and basis, with which accumulator, over which calibration domain, and where does the error land in the directions the consumer uses?

Answer an unknown question with a probe or a specialist handoff, not with an assumption. Record why a question was skipped when the change is mechanism-only.

## Mandatory sequence

1. Establish a known-correct reference and the accepted semantic/numerical contract.
2. Record the target hardware, software stack, shapes, dtypes, layouts, modes, and target metric.
3. Measure the current end-to-end path and identify the dominant cost.
4. Run the resource and state preflight when its trigger is present.
5. Run the structural preflight when its trigger is present, and fill the algebraic profile, steady-state plan, and numeric-format plan for the layers it activates. Otherwise record why the change is mechanism-only.
6. Select a small portfolio of bottleneck hypotheses when the evidence is ambiguous; make each variant one smallest useful change.
7. Estimate what work, traffic, capacity pressure, or exposed stall the change removes and what cost it adds.
8. Classify semantic risk and define guards/fallbacks before promoting a fast path.
9. Implement or propose the change.
10. Verify that the compiler/runtime actually produced the intended lowering or mechanism.
11. Re-run correctness, isolated benchmarks, and end-to-end benchmarks.
12. Re-classify the bottleneck after each accepted change. Keep a change only if it improves the user's actual target metric.

## Hypothesis portfolio and search rounds

Use a portfolio when the bottleneck is ambiguous, the first change fails, or several mechanisms could explain the same symptom. A small obvious issue may still take the short path. The portfolio exists to gain information per round, not to create a large experiment matrix.

Start each round from one named, immutable baseline snapshot. Record a **Baseline ID** (commit/configuration hash or equivalent), code revision, target device and software stack, workload matrix, correctness contract, benchmark state, target metric, and the evidence already available. Also record the **reset/restore procedure** that returns the workspace, compiled artifacts, allocator/cache state, inputs, and runtime mode to that baseline. Reuse that exact scope for every independent variant in the round and perform a **per-variant baseline check** before trusting a delta. If the baseline is not reproducible, repair the baseline before comparing variants.

For each plausible mechanism, write a hypothesis record before editing:

```text
Hypothesis:
- Observed symptom: <measured fact and scope>
- Proposed mechanism: <mapping, dependency, or resource interaction>
- Required preconditions: <facts that must hold>
- Predicted target-metric effect: <direction and affected scope>
- Predicted independent evidence: <counter, trace, IR, allocation, or correctness movement>
- Cheapest falsifying experiment: <smallest probe or one-factor variant>
- Confounders: <other explanations and controls>
- Implementation/measurement cost: <rough cost and risk>
- Confidence: <high / medium / low, with the observation that would update it>
- Status: proposed / supported / weakened / rejected / reopenable
```

Choose the next round by diagnostic value: prefer cheap experiments that distinguish several plausible mechanisms and still have meaningful potential impact. Keep one factor per variant. Run several independent variants in one round when practical; parallelize them only when the environment preserves measurement isolation, otherwise interleave or repeat them against the same baseline. Do not combine unrelated changes merely to save a benchmark. Label probes that only observe the mechanism separately from variants that change production behavior.

After the round, classify the prediction residual:

- target metric and mechanism evidence move as predicted → support the hypothesis;
- neither moves → the mechanism is likely wrong or the perturbation did not reach the machine;
- mechanism evidence moves but the target metric does not → search for a compensating cost, an unimportant phase, or a downstream bottleneck;
- target metric moves without the predicted mechanism → inspect confounders and write a new mechanism;
- movement has the opposite sign → preserve it as high-value evidence and investigate, rather than discarding it as noise.

Update the hypothesis records with the observation, explicit confidence change, and next falsifier. Keep rejected hypotheses in the validation ledger with their evidence scope; do not repeat them unless a reopening condition changed, such as the compiler lowering, workload domain, limiting resource, or accepted composition. After accepting a change, re-profile and re-classify the bottleneck before selecting the next portfolio; re-test any composition separately from its constituent variants.

The round summary should be short and executable:

```text
Search round:
- Baseline ID: <immutable scope identifier and reference result>
- Reset/restore procedure: <how every variant returns to the baseline>
- Hypotheses: <IDs and predicted discriminators>
- Variants: <one factor per variant, all from the baseline>
- Per-variant baseline check: <confirmed before/after each comparison>
- Results: <target metric plus predicted/observed mechanism evidence>
- Confidence updates: <what each result changed>
- Residuals: <surprises and compensating-cost candidates>
- Disposition: <Keep as default / Keep behind guard/flag / Keep as local micro-optimization only / Reject / Need more evidence>
- Next re-profile or reopening condition: <what changes the next decision>
```

When profiling or hardware evidence is unavailable, state what is observed versus inferred, preserve the reference path, and choose the smallest measurement that would discriminate the leading hypotheses. Do not turn a plausible mechanism into a fact merely because a familiar optimization name fits it.

## Quick execution checklist

Before the detailed analysis below, use this short checklist to stay on track:

1. Confirm correctness baseline and tolerance.
2. Record target GPU, framework, dtype, shape, layout.
3. Record current runtime, kernel count, memory peak.
4. Find the largest intermediate tensor.
5. Find the largest lifetime overlap and failed or expensive memory action when relevant.
6. Find the most frequent kernel/operator boundary.
7. Find the dominant anchor operation.
8. Prioritize removing full-buffer write/read pairs or exposed memory stalls.
9. Fuse cheap transforms into producer epilogue or consumer prologue when local fusion is the right layer.
10. Label every non-trivial rewrite with its **optimization class** (see gpu-numerical-safety).
11. Every fast path or resource policy must have **guard conditions** and a **documented fallback**.
12. Confirm the optimization actually happened via profiler, compiler IR, allocation trace, or runtime trace.
13. Benchmark isolated path **and** end-to-end path.
14. Keep only changes that improve the user's real target metric.

---

## Proportionality rule

For quick code reviews, small snippets, or early design feedback, apply the mandatory checks conceptually and report only material findings. For production patches, benchmark claims, numerical rewrites, or user-requested optimization reports, include the full guard conditions, error statistics, kernel-count audit, allocation audit, failure cases, and decision record.

---

## Primary objective

Minimize avoidable GPU work that does not contribute directly to the final result.

Prioritize these reductions:

1. Global memory reads and writes.
2. Intermediate tensor or buffer materialization.
3. Kernel launches and graph/operator boundaries.
4. Layout conversions, packing, unpacking, transposes, gathers, and scatters.
5. Redundant computation.
6. Synchronization, atomics, and serialization.
7. Host-device transfers and device-device copies.
8. Register spills, shared/local memory pressure, and occupancy loss.

The best optimization is usually not a faster instruction. It is removing a memory round trip, a temporary buffer, a launch boundary, or a synchronization point.

---

## Non-negotiable constraints

Preserve program semantics unless the user explicitly accepts a change.

Do not silently change:

- Floating-point precision.
- Accumulation order beyond accepted tolerance.
- Boundary behavior (especially inclusive/exclusive semantics for scan, mask, prefix, and window operations).
- NaN, Inf, denormal, overflow, underflow, signed-zero, saturation, or rounding behavior.
- Determinism.
- Atomic ordering.
- Memory visibility.
- Synchronization requirements.
- Tensor layout contracts.
- Aliasing behavior.
- In-place update semantics.

Treat performance claims as hypotheses until measured. Do not use tolerance relaxation to mask bugs (see gpu-numerical-safety).

---

## Optimization priority ladder

Use this order as a default, then override it when measurements disagree:

Structural rewrites — algebraic re-expression, steady-state pipelining, and format narrowing — can override this order when the evidence shows that the reference formulation's traffic or critical unit is the limiter.

1. Remove unnecessary full-buffer materialization and transfers.
2. Narrow the element width or format of the dominant traffic when the measured error budget and calibration domain admit it, then recompute arithmetic intensity.
3. Reduce peak live overlap, unsafe over-retention, and avoidable rematerialization or movement.
4. Repair allocatability, residency, and scheduling stalls when evidence shows they are limiting.
5. Remove avoidable launch/operator boundaries around cheap work.
6. Fuse cheap transforms into a producer epilogue or consumer prologue when resource cost remains acceptable.
7. Replace full intermediates with compact partials or algorithm-local streaming state.
8. Stabilize pipeline layout and improve coalescing/locality.
9. Reduce runtime dispatch, allocation, transfer, and graph-break overhead.
10. Improve matrix/tensor/vector unit utilization where the kernel is compute-bound or underutilized.
11. Reduce synchronization, atomics, and communication serialization.
12. Tune tile sizes, workgroup mapping, registers, shared memory, and occupancy.
13. Specialize common shapes only with explicit guards and a correct fallback.

This ladder is not a law. A 3 µs launch-bound kernel and a 3 ms bandwidth-bound kernel require different actions. A profiler can move any item to the top.

## Architecture neutrality

Use architecture-specific mechanisms only after identifying the target device and validating their prerequisites. Examples include asynchronous global→shared copies, tensor-memory engines, matrix instructions, warp/wave/subgroup collectives, distributed shared memory, or vendor graph runtimes. Treat these as optional implementations of general patterns, not universal assumptions.

Do not equate source-level constructs with hardware execution. A matmul-shaped expression does not prove matrix-unit use. A fused graph does not prove one kernel. A shared-memory tile does not prove better locality. A higher occupancy percentage does not prove higher throughput. Verify each claim with profiler data, compiler IR, generated code, or hardware counters.

## Working with incomplete evidence

Do not block useful work merely because a full profiler trace is unavailable. Separate what is known from what is inferred.

When evidence is incomplete:

- state the current bottleneck hypothesis;
- identify the code or dataflow facts that support it;
- avoid numerical speedup claims;
- propose the smallest measurement that could confirm or reject it;
- keep recommendations reversible and preserve the reference path.

Static inspection can still find obvious waste: a full-size tensor that is written once and immediately consumed, an unconditional host synchronization inside a loop, a repeated transpose pair, or a clearly redundant copy. Treat these as strong optimization candidates, but still measure before claiming performance impact.

Use estimates to rank experiments. For example, removing a `N`-element temporary with one producer store and one consumer load saves roughly `2*N*element_size` logical bytes. Amdahl-style reasoning can bound the maximum end-to-end benefit of accelerating a phase. These calculations guide effort; they do not replace measurement.

## Stop conditions

Stop optimizing the current path when one of these is true:

- the target metric is met;
- the remaining hot path is already near an appropriate hardware or algorithmic ceiling;
- expected gain is smaller than measurement noise or engineering/maintenance cost;
- the next optimization requires an unacceptable semantic compromise;
- the bottleneck moved outside the scope of the code under review;
- a mature library/compiler path already matches or exceeds the custom alternative.

Do not keep tuning because a lower-level knob exists. The objective is the user's target metric, not maximum complexity.

## Implementation workflow

1. Verify correctness baseline.
2. Measure performance baseline (kernel count, memory peak, runtime, allocation count).
3. Identify the dominant bottleneck.
4. Audit memory traffic and intermediate materialization (intermediate-tensor table, the intermediate-tensor audit in gpu-memory-fusion-layout).
5. Run the six-question resource and state preflight when triggered.
6. Run the structural preflight when triggered and fill the algebraic profile, steady-state plan, and numeric-format plan for the layers it activates; otherwise record why the change is mechanism-only.
7. Select one or more anchor operations or dominant resource-state decisions and associate each with its hypothesis.
8. Find producer-epilogue, consumer-prologue, lifetime, backing, residency, reuse, state, or scheduling candidates at the measured layer.
9. Find tile-local partial-reduction and layout-conversion candidates when applicable.
10. Estimate saved bytes, reduced peak, avoided movement or stalls, and added work.
11. Estimate added registers, local memory, metadata, staging, synchronization, contention, and branch cost.
12. Implement one factor per variant from the same baseline, preserving the reference path.
13. **Classify the optimization** using the numerical class (C1–C4, N/A) plus any material semantic/runtime flags (see gpu-numerical-safety).
14. **Add guard conditions** and document the fallback.
15. Run correctness tests (forward + backward if applicable).
16. Report error statistics (see gpu-numerical-safety).
17. Benchmark (isolated + end-to-end).
18. Re-classify the bottleneck using gpu-performance-evidence after each accepted change or composition.
19. Keep the change only if it improves the user's target metric.
20. Record the decision (see gpu-optimization-validation).
21. Repeat on the next bottleneck.

---

## Default optimization priorities

Use this ranking unless measurements show otherwise:

1. Remove full-buffer intermediate materialization (see gpu-memory-fusion-layout).
2. Narrow the element width or format of the dominant traffic when the error budget and calibration domain admit it, and recompute arithmetic intensity (see gpu-numeric-format).
3. Reduce peak live overlap or reconstructable retention when capacity is limiting (see gpu-resource-lifetime-allocation).
4. Fuse cheap work into producer epilogues or consumer prologues (see gpu-memory-fusion-layout).
5. Replace full intermediates with compact tile partials or algorithm-local streaming state (see gpu-reductions-scans).
6. Remove redundant layout conversions (see gpu-memory-fusion-layout).
7. Improve memory coalescing and locality (see gpu-memory-fusion-layout).
8. Repair measured allocatability, migration, reuse, or scheduling stalls with the matching specialist.
9. Reduce launch count and runtime overhead (gpu-performance-evidence, gpu-compiler-runtime).
10. Improve tensor/matrix/vector unit utilization (see gpu-kernel-execution).
11. Reduce synchronization and atomics (see gpu-kernel-execution).
12. Tune tile size, occupancy, registers, and shared/local memory (see gpu-kernel-execution).
13. Specialize for common shapes with safe fallbacks (see gpu-numerical-safety).

---

## Completion gate

Before presenting a production optimization, route through [gpu-optimization-validation](../gpu-optimization-validation/SKILL.md). For C2+ numerical changes, also route through [gpu-numerical-safety](../gpu-numerical-safety/SKILL.md); for any structural rewrite, record the derived class and guard there even when the class is C1. For training, route through [gpu-training-autodiff](../gpu-training-autodiff/SKILL.md). For resource or runtime-state policies, include only the applicable lifetime, backing, residency, reuse, state-contract, and scheduling acceptance fields. For structural changes, route through `gpu-operator-algebra`, `gpu-execution-pipeline`, or `gpu-numeric-format` as triggered, and include their records in the decision record.

## Final check

Before presenting the result, verify:

- The change addresses the user's actual performance target.
- The optimization class is stated.
- Guard conditions and fallback are documented.
- Correctness is verified (forward + backward if training).
- Error statistics are reported (for C2+).
- Both isolated and end-to-end benchmarks support the improvement.
- Framework-specific assumptions are stated, not hidden.
- Resource and state claims distinguish logical lifetime, physical backing, residency, logical reuse, mutation semantics, and scheduling when applicable.
- Failure cases and remaining bottlenecks are listed.
- A measurement plan is included so the claim can be independently verified.
- The rewrite class is derived from the commuting diagram rather than asserted.
- The steady-state depth and occupancy choice is justified by a unit duty and buffer budget.
- A format change carries a calibration domain and a per-direction error statement.
