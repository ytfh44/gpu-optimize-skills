---
name: gpu-execution-pipeline
description: Load this skill and follow it when a change alters stage structure, buffer depth, producer/consumer roles, occupancy-for-depth, or cross-operator and micro-batch overlap, or when scheduling alone cannot fill a measured critical unit and the algorithm's work per unit must be reduced instead.
---

# GPU Execution Pipelines

## Skill navigation

- Parent router: [gpu-code-optimizer](../gpu-code-optimizer/SKILL.md)
- Evidence: [gpu-performance-evidence](../gpu-performance-evidence/SKILL.md)
- Kernel mapping, tiling, and resource mechanics: [gpu-kernel-execution](../gpu-kernel-execution/SKILL.md)
- One-shot dependency timing: [gpu-memory-scheduling](../gpu-memory-scheduling/SKILL.md)
- Algebraic legality of the schedule: [gpu-operator-algebra](../gpu-operator-algebra/SKILL.md)
- Numeric format and unpack cost: [gpu-numeric-format](../gpu-numeric-format/SKILL.md)
- Compiler and runtime mechanisms: [gpu-compiler-runtime](../gpu-compiler-runtime/SKILL.md)
- Micro-batch and training semantics: [gpu-training-autodiff](../gpu-training-autodiff/SKILL.md)
- Validation: [gpu-optimization-validation](../gpu-optimization-validation/SKILL.md)

Load linked skills only when their trigger applies. Do not duplicate their full workflow here.

## Core principle

A pipeline is a plan for how much time each execution unit is busy, not a set of overlapping streams. Stream concurrency decides which whole kernels may run at the same time, on different streaming multiprocessors or co-resident on the same one when their resource occupancy allows; the scheduler, not the programmer, decides co-residency. Unit-level pipelining decides which instructions occupy the asynchronous copy path, the matrix pipe, the vector and special-function units, shared-memory bandwidth, and issue slots at each moment.

Those two levels answer different questions. Concurrency can hide one kernel behind another only when the kernels are independent and resources exist to host them, whether on separate multiprocessors or by co-residency on one. Pipelining can hide a dependency inside one kernel only when the dependent work uses a different unit, and the handoff between stages is explicit.

State the steady state explicitly: for each unit `u`, `duty(u) = sum over stages assigned to u of time that stage occupies u / total steady-state time`. A schedule is feasible when no unit exceeds `duty = 1` and the buffers and register budget fit. Anything else is a wish.

If no feasible schedule keeps the interval-setting unit within its service time, the answer is not a better schedule. It is less work on that unit or on the dependency that sets the interval, which is an algorithm-level decision (see Fill or shrink). The interval-setting unit is the one with the largest per-iteration service time under the depth and buffer constraints; underfill on any other unit is not evidence of excess work.

## Scope of the labels

The terms used here — unit, stage, duty, steady state, fill and drain, occupancy-for-depth, fill or shrink — are conversational routing and review terms for this suite. They may be spoken to the user or to a parent agent, and may appear in decision records.

They must not be written into the codebase under optimization. Do not put them into comments, docstrings, identifiers, enum values, configuration keys, commit messages, branch names, tags, file names, or generated code. Use the project's own vocabulary when the codebase needs the concept.

## Stream concurrency is not unit pipelining

| Layer | What it schedules | What it can see | What it cannot do |
|:---|:---|:---|:---|
| Stream or queue concurrency | whole kernels and copies | multiprocessor occupancy, kernel boundaries, dependency events | keep a unit busy while a dependent operation runs inside the same kernel |
| Unit-level software pipeline | instructions across stages inside one kernel | unit issue, buffer readiness, barriers, register and shared-memory budgets | create parallelism that the algorithm's dependency structure forbids |

Check before reaching for streams: is the gap between kernels, or is it a serialized dependency inside a kernel whose other units are idle? If two dependent stages use different units, streams cannot interleave them and only a stage schedule inside the kernel can.

Conversely, do not present a stage schedule as a substitute for eliminating unnecessary work. A perfectly filled pipeline that runs twice as much work is not an optimization.

## Resource ledger

Build the ledger before proposing any pipeline change. For each material unit list: the work assigned to it, the stage that owns it, the resource it consumes, and the measured utilization. Also record the target initiation interval implied by the target metric; duty measured against the achieved period is feasible by construction and cannot serve as the test.

| Unit | Typical work | Resource that limits it | Evidence |
|:---|:---|:---|:---|
| asynchronous copy path | global to on-chip staging, on-chip to global write-back | transfer latency, in-flight bytes, queue depth | timeline plus copy counters |
| matrix pipe | contractions, matrix instructions | tile throughput, accumulator registers, issue eligibility | pipe utilization counters, IR/ISA |
| vector and special-function units | elementwise math, exponentials, reductions, masks, casts | issue slots, latency, dependency chains | issue and stall counters |
| shared-memory and register bandwidth | staging loads and stores, operand fetches | bank conflicts, width, per-cycle bandwidth | bank conflict and bandwidth counters |
| load/store and address units | addressing, boundary checks, gathers | issue slots, translation | stall reasons, transaction counts |

Required quantities:

- `depth`: stages in flight per unit;
- `stage_bytes`: bytes staged per stage per buffer;
- `latency` and `throughput` of the unit that feeds the stage;
- shared-memory and register budget per workgroup and per resident workgroup;
- resident workgroups and waves per multiprocessor;
- measured duty per unit, not modeled duty alone.

Feasibility constraints:

```text
interval_lower_bound = max over all modeled units of service_time   # resource bound
iteration_interval >= max(interval_lower_bound, dependency_cycle_bound)  # dependency bound too
in_flight >= ceil(copy_latency / iteration_interval)               # lookahead to hide latency
buffers = in_flight + 1                                            # plus the stage under consumption
buffers * stage_bytes <= shared_memory_budget                      # stage_bytes sums every distinct buffer of a stage
register_footprint <= register_budget                              # per workgroup
duty(u) <= 1 for every unit u                                      # feasibility against the target interval
fill + drain << steady_state_time                                  # amortization
```

The lookahead is sized against the interval at which the consumer actually consumes a stage, not against the copy service time. The interval is at least the largest per-iteration service time among every unit modeled in the ledger, including vector, special-function, and issue-limited units. It is also at least any dependency cycle that crosses iterations: with dependencies `A_i -> B_i -> A_(i+1)`, two service times are needed per iteration even when each unit serves in one. Derive the achievable interval from the dependence graph and the resource bounds; a single-unit maximum alone understates it and overstates the buffer requirement. Using the copy service time alone is correct only when the goal is to saturate the copy path. Keep the units consistent: bytes with a sustained byte bandwidth, or items with an item rate. When a stage uses several independent buffers, sum them into `stage_bytes`; a per-buffer byte count multiplied by depth understates the footprint.

Charge every buffer to the budget that actually limits it. A deeper pipeline that shrinks the resident workgroup count is not automatically worse: price the lost resident workgroups against the measured duty and wave coverage, and keep it when duty rises while waves remain covered. Spills that add memory traffic are the case that moves the stall rather than removing it.

## Roles and decoupling

A stage schedule usually needs role separation: one set of execution instances issues the asynchronous movement, another consumes it into the compute unit, and a third handles elementwise or normalization work. The general pattern is decoupled access and execute.

Concrete mechanisms are instances, not requirements. Asynchronous staged copies, tensor-memory staging, asynchronous matrix issue, and producer or consumer workgroup specialization all implement the same pattern on architectures that expose them. Before using any of them, check that the architecture supports the primitive, that the dependency structure permits the overlap, and that the handoff is explicit.

Correctness obligations that the pipeline does not remove:

- memory ordering and visibility for the staged buffer, including proxy or scope requirements where the architecture defines them;
- barrier placement: enough to publish stage results, not so much that it serializes the pipeline;
- a consumer-release handoff per buffer generation: the producer may reuse a stage only after every consumer, synchronous or asynchronous, has completed it; a publish barrier alone does not prove the read finished;
- the number of in-flight stages the hardware actually allows;
- numerical order: a reordered accumulation is a class change, not a scheduling detail;
- interaction with collectives and other externally ordered operations; a deeper local pipeline that delays a collective can lose more than it gains.

Do not copy barrier code between generations or vendors. Re-establish the publisher and consumer barriers for the target memory model.

Phase offsetting is a scheduling pattern, not a requirement: when two instances of the same role would otherwise contend for the same unit at the same time, offset them by half a stage so the critical unit sees continuous work.

## Depth versus occupancy

Deep pipelines invert the usual occupancy heuristic. Holding several stages in flight needs shared memory and registers; serving one workgroup per multiprocessor can be the correct choice when the pipeline keeps the critical unit busy.

Therefore:

- occupancy is a constraint on the schedule, not the objective;
- a lower occupancy is acceptable when measured duty on the critical unit rises and the wave count still covers the work;
- a lower occupancy is a regression when it reduces duty, exposes drain stalls, or leaves the last wave underfilled;
- never justify a pipeline with an occupancy percentage. Justify it with duty, wave coverage, fill and drain, and end-to-end time.

Record the choice and its alternative: how many resident workgroups, how many stages each holds, and what the measured duty was for the shallower schedule.

## Fill, drain, and steady state

The steady state excludes the prologue that fills the pipeline and the epilogue that drains it. Both are real costs:

- iteration count: `fill + drain` is roughly `2 * depth` stages; a loop shorter than that may have few or no steady-state iterations, so charge the fill and drain instead of assuming a steady state exists;
- tail tiles and masked boundaries: a short final iteration drains early and idles the critical unit;
- small kernels: if the kernel itself is shorter than the pipeline depth, there is no steady state at all.

Steady-state throughput is one iteration per initiation interval. The initiation interval is at least the per-iteration service time of the busiest unit under the chosen depth and buffer constraints, so derive it from per-iteration service times, not from duty. Duty is a utilization measure: it says how much of that interval a unit is busy, and `1 / max_u duty(u)` is dimensionless rather than a throughput. A pipeline that improves a microbenchmark but lengthens the end-to-end path because fill and drain dominate has not improved the target metric.

## Cross-operator and micro-batch pipelines

Pipelines also exist above a single kernel:

- Operator chains: stage `k` of operator `A` overlaps stage `k-1` of operator `B` when the dependency allows it and the buffers are distinct. This is legal only when the algebra permits it; a normalizer that depends on the full output of the previous stage cannot be overlapped with it.
- Micro-batch loops: splitting a logical batch into micro-batches creates a repeating schedule. Report the bubble fraction, the activation retention per stage, the weight-gradient readiness, and the buffer capacity per stage.
- Communication overlap: whether a collective can overlap compute depends on readiness buckets, dependency, and the critical path. The collective mechanics and placement stay with [gpu-compiler-runtime](../gpu-compiler-runtime/SKILL.md); this skill owns only the schedule that decides when the buffer must be ready.

Micro-batch semantics, gradient accumulation, and saved-value legality stay with [gpu-training-autodiff](../gpu-training-autodiff/SKILL.md). One-shot dependency timing, including the slack of a single graph, stays with [gpu-memory-scheduling](../gpu-memory-scheduling/SKILL.md). This skill owns the repeating, stage-structured schedule.

## Fill or shrink

Decide with the ledger, not by preference:

1. Enumerate the stage assignments, role splits, and depths that the resource budgets allow, and record the target initiation interval implied by the target metric.
2. Compute `max_u duty(u)` against the recorded target initiation interval. If some schedule keeps every unit within its target service time with acceptable fill and drain, choose it and stop. Feasibility alone is not success: a serialized schedule also satisfies `duty <= 1` against its own stretched period, and that case belongs to step 3.
3. If no feasible schedule fills the unit that sets the initiation interval, that interval is longer than the work allows. Reduce the algorithmic work on the limiting unit, or shorten the dependency that sets the interval: fewer operations, fewer passes over the same data, a different decomposition of the same operator, or a format that changes what the unit must do. Do not shrink an underfilled unit that is not the limiter. With 1 ms of matrix work and 2 ms of vector work, the matrix pipe runs at 50% duty, and halving matrix work only lowers its duty without changing throughput.
4. Charge the cost of the work reduction: added preprocessing, changed accuracy, extra memory, or a different operator family. A reduction that changes semantics is a class change and belongs to the algebra and numerical skills.

This is the difference between scheduling and algorithm and kernel co-design. The schedule sees the work it is given. When the resource ratios between units change across generations, the unit that was cheap becomes the binding constraint and the algorithm itself must change.

Record which branch was taken and the evidence that the other branch was infeasible.

## Measurement and evidence

Collect at least:

- per-unit utilization or duty over the steady-state window;
- elapsed time of the filled and drained portions;
- achieved versus requested buffer depth, and in-flight transfer counts;
- shared memory per workgroup, registers per thread, resident workgroups, waves;
- stall reasons grouped by the unit that stalled;
- generated code or IR showing the async primitives and barriers that were intended;
- end-to-end time, not only the isolated kernel time.

If counters cannot separate the units, use targeted experiments: change only the depth; change only the role split; shorten the loop below the fill cost. A single measurement that moves both is not evidence for a specific mechanism.

## Decision record

```text
Steady-state plan:
- Workload shape: <one-shot or repeating; iteration count; micro-batch count>
- Stages and roles: <stage table with the unit each stage occupies>
- Duty: <per-unit modeled and measured duty>
- Depth and buffers: <depth, stage bytes, shared memory and register budget>
- Fill and drain: <estimated and measured; amortization verdict>
- Occupancy choice: <resident workgroups and why; alternative measured>
- Barriers and ordering: <publish and consume barriers, proxy or scope requirements>
- Fill or shrink: <which branch, the infeasible alternative, and the cost charged>
- Remaining risk: <spills, tail waves, unsupported primitives, numerical order>
Reopen if:
- <hardware ratio, tile size, buffer budget, format, or dependency structure changes>
```

## Counterexamples and failure conditions

| Situation | Why the reasoning is wrong |
|:---|:---|
| Overlap via streams is claimed to equal unit pipelining | streams schedule kernels, not unit time inside one kernel |
| Deeper is assumed better | depth costs shared memory and registers; it can reduce resident workgroups and expose drain stalls |
| Occupancy dropped, so it is a regression | without duty measurement this is not a regression; with reduced duty it is |
| The pipeline hides all latency | a stage whose producer and consumer share one unit cannot overlap with itself |
| A microbenchmark improved, so the pipeline is accepted | fill and drain, tail waves, and end-to-end time may dominate |
| Reordering the accumulation is just scheduling | changed accumulation order is a class change with a numerical contract |
| The collective can simply be moved later | moving it can delay a dependency and reduce overlap; readiness and critical path decide |
| The depth works on one generation | the unit ratios and buffer budgets are generation-specific; re-run the ledger for the target |

## Where this skill stops

- Mapping, tiles, registers, shared-memory conflicts, and instruction selection: [gpu-kernel-execution](../gpu-kernel-execution/SKILL.md).
- One-shot graph timing, allocation placement, and reclamation: [gpu-memory-scheduling](../gpu-memory-scheduling/SKILL.md).
- Algebraic legality of the stages: [gpu-operator-algebra](../gpu-operator-algebra/SKILL.md).
- Format, unpack cost, and accumulator effects on the units: [gpu-numeric-format](../gpu-numeric-format/SKILL.md).
- Stream, queue, event, graph-capture, and collective mechanics: [gpu-compiler-runtime](../gpu-compiler-runtime/SKILL.md).
- Micro-batch semantics and saved values: [gpu-training-autodiff](../gpu-training-autodiff/SKILL.md).
- Final keep-or-reject: [gpu-optimization-validation](../gpu-optimization-validation/SKILL.md).

## Acceptance gate

Accept a pipeline change only when:

- the unit ledger exists, with measured duty for the critical unit;
- the depth follows from latency, throughput, stage bytes, and the shared-memory and register budgets;
- fill and drain are estimated and, where material, measured against the steady state;
- the occupancy choice is justified by duty and wave coverage rather than by the percentage;
- the scheduling-or-reduction branch is recorded with its infeasible alternative;
- barriers, ordering, and numerical-order obligations are stated for the target memory model;
- both isolated and end-to-end measurements support the change, and the bottleneck is re-classified afterward.

If the ledger cannot be built from available counters, say which units are unmeasured, keep the change reversible, and choose the smallest experiment that separates depth from role split.
