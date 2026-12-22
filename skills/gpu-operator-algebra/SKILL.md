---
name: gpu-operator-algebra
description: Load this skill and follow it when deciding which rewrites of an operator are legal, where a non-commuting operator (normalization, position encoding, activation, mask, cast, rounding) may be moved, which associative or monoid structure a tiled, scanned, or pipelined decomposition depends on, how tensor rank, axis, view, stride, broadcast, and flattening contracts constrain folding, or how a shard axis and per-rank shape contract constrain parallelism.
---

# GPU Operator Algebra and Index Space

## Skill navigation

- Parent router: [gpu-code-optimizer](../gpu-code-optimizer/SKILL.md)
- Evidence: [gpu-performance-evidence](../gpu-performance-evidence/SKILL.md)
- Class policy and guards: [gpu-numerical-safety](../gpu-numerical-safety/SKILL.md)
- Local fusion and layout: [gpu-memory-fusion-layout](../gpu-memory-fusion-layout/SKILL.md)
- Steady-state depth: [gpu-execution-pipeline](../gpu-execution-pipeline/SKILL.md)
- Numeric format: [gpu-numeric-format](../gpu-numeric-format/SKILL.md)
- Reductions and scans: [gpu-reductions-scans](../gpu-reductions-scans/SKILL.md)
- Multi-device runtime: [gpu-compiler-runtime](../gpu-compiler-runtime/SKILL.md)
- Validation: [gpu-optimization-validation](../gpu-optimization-validation/SKILL.md)

Load linked skills only when their trigger applies. Do not duplicate their full workflow here.

## Core principle

The legality of a rewrite is a property of the operator's commuting diagram, not of the technique's name. Before proposing a fusion, reassociation, fold, layout change, latent compression, or format change, write down which operations are linear, which state is associative or a monoid, and where the non-commuting boundaries are. Then check which side of a boundary the moved work crosses.

Most illegitimate optimizations are illegal moves across a non-commuting boundary: a normalization, an activation, a position-dependent transform, a mask, a rounding, a quantization. Most legitimate ones stay inside one linear or associative region. The difference is derivable, not a matter of taste.

Index space is the same kind of contract. Rank, axis roles, view and stride identity, broadcast and keepdim behavior, flattening legality for matrix units, and the shard axis determine what a reshape costs, what a fusion means, and which dimension is communicated. A fold that looks free at the source level can force a copy, break an alias, or change the meaning of a reduction.

## Scope of the labels

The terms used here — algebraic profile, breaking boundary, index-space contract, axis role, shard axis, class derivation, re-expression — are conversational routing and review terms for this suite. They may be spoken to the user or to a parent agent, and may appear in decision records attached to a task.

They must not be written into the codebase under optimization. Do not put them into source comments, docstrings, identifiers, enum values, configuration keys, commit messages, branch names, tags, file names, or generated code. When the codebase itself needs the concept, use a name drawn from the project's own domain vocabulary.

## Algebraic profile

Record the operator as a graph before proposing any rewrite. Each edge carries one of four properties:

| Edge property | What it means | What it allows |
|:---|:---|:---|
| linear | crosses a linear reduction when it applies to each summand (`T(sum w_i x_i) = sum w_i T(x_i)`); crossing a contraction requires its matching adjoint or pairing; norm preservation is not a commutation argument, and nonlinear reductions such as max or argmax are not linear | reassociation of contractions, movement of fixed scaling factors, folding into a producer or consumer |
| associative | grouping does not change the result in exact arithmetic | tiling, chunking, tree reduction, split factors |
| monoid state | an associative combine operator with an identity; regrouping chunks is legal, while permuting them additionally requires commutativity | chunked scan, streaming reduction, online normalization state, cross-iteration pipelining |
| non-commuting | a boundary where moving an operation across it changes the result; it describes a boundary-and-operation pair, not an edge by itself | nothing without declaring a new semantic class and its accuracy contract |

Associativity and commutativity are different licenses. A monoid permits regrouping — chunking, tree combination, split factors — but not reordering. Permuting chunks or combining partials out of order additionally requires the operation to commute, and that property needs its own argument. A matrix-valued combine is associative and generally noncommutative.

For every node, answer:

- Is it elementwise, a contraction, a reduction, a normalization, or a data movement?
- Does it own state that persists across chunks or iterations (a running max or sum, a running normalizer, a cache, an optimizer moment)?
- Is its output consumed once or by several consumers? Fan-out changes whether a re-expression recomputes or stores.
- Which inputs are position-dependent (indices, positions, timestamps, masks, sequence endpoints)?
- Where does rounding happen, in which dtype, and does the move cross that point?
- Does the move change the axis or rank its consumers index?

The graph is a working artifact. Keep it short enough to review, and keep every unverified edge labeled as assumed.

## Breaking boundaries and placement

A breaking boundary separates a region that is linear or associative from one that is not. The placement of the non-commuting operator relative to that boundary is the design degree of freedom. Three placement predicates cover most cases:

1. Inside a bilinear contraction, paired, orthogonal, and composable. When the per-position transforms form a one-parameter family with `R_m^T R_n = R_{n-m}` (for example powers of a single orthogonal generator), the contraction collapses into a relative kernel: `(R_m q)^T (R_n k) = q^T R_m^T R_n k = q^T R_{n-m} k`. This is a reparameterization when the pairing, orthogonality, the composition property, the accumulator dtype, and the representable range all hold. Pairwise orthogonality alone does not produce a relative kernel: independent rotations per position leave `q^T R_m^T R_n k` with a position pair inside.
2. Inside a weighted sum or a running accumulator. A position-dependent transform cannot be pulled out of `sum_n w_n R_n v_n`. The available choices are: pay the per-element transform inside the mixing loop; change the operator so the transform becomes global (different semantics); or split the space into a transform-invariant part and a small participating part.
3. Across a compression or low-rank projection. A transform commutes with a projection only when the projection is block-structured along that transform's invariant subspaces. When it does not commute, decoupling is a design action: carry a small transformed component separately and keep the compressed component untransformed.

Also classify the transform by scope. Global scope is not a license to cross a reduction. A transform crosses only the reduction it provably commutes with: a linear transform crosses the linear reductions (sum, weighted sum, mean) when it carries its pairing or adjoint; norm preservation says nothing about crossing a sum, since a norm-preserving map such as an absolute value still changes it; max, argmax, top-k, and other nonlinear reductions need an identity for that specific pair. A per-position or per-index transform cannot cross a weighted sum at all. Global transforms are cheap to move only when their commutation is shown. Per-index transforms are only absorbable when they stay outside the accumulation; inside it they are added work, not a reparameterization.

Typical boundaries to check, by kind (the list is not exhaustive):

- row normalization and softmax-type normalization, including the running normalizer used for online chunking;
- activations, clamps, saturations, and thresholding;
- per-position rotation, relative bias, positional embedding, and attention sinks;
- mask application before versus after a nonlinearity, and inclusive versus exclusive boundaries;
- clipping or range limiting before versus after normalization;
- rounding, cast, dequantization, and quantization points;
- a fixed scale applied inside versus outside a reduction;
- index transforms (gather, scatter, permutation) that reorder the reduction domain.

**Do not claim a speedup by restoring associativity through a different operator.** Replacing a nonlinearity with a feature map, or a per-position transform with a global one, selects a different operator family. Declare the new operator, its class, its accuracy contract, and obtain explicit approval before treating it as an optimization.

## Worked checks

### Position-dependent transforms

For each transform record: the operand side (score side, value side, output side), whether the transform is orthogonal or norm-preserving, whether it is applied per position or globally, and whether it enters a running accumulator.

- Score side, paired orthogonal transform: legal reparameterization only when the composition property `R_m^T R_n = R_{n-m}` holds; check that norms are preserved so normalization range behavior does not change.
- Value side, per-position transform: not extractable from the weighted sum. Either charge `sequence_length * width` elementwise work, split the width into a transformed part and an invariant part, or change the operator and declare the new class.
- Output side, global transform: usually extractable, but it may change the normalization that follows.

A per-position transform placed inside the value aggregation enters the partial sums but not their combiner: each value is transformed before it is weighted, so the running transformed sum still combines under the same rescaling. Chunking therefore remains legal, while the transform cannot be absorbed into the value projection. Keep the two questions separate: extractability is a property of the sum, combinability is a property of the state.

The value-side move still changes the operator, so declare its class, and it adds per-element work inside the accumulation. That added work and the buffers it needs bound the schedule; a destroyed combiner is not the reason. A state that must apply position-indexed data at combine time is the case that actually breaks the combiner (see [gpu-execution-pipeline](../gpu-execution-pipeline/SKILL.md)).

### Normalization folding

Folding a normalization into a neighboring contraction is legal only when the contraction is scale-equivariant and the epsilon, affine parameters, and dtype of the normalization are preserved. Check:

- whether the normalizer is computed over an axis that the fold changes;
- whether epsilon and the affine parameters survive the fold at the same precision;
- whether the consumer relied on the normalized value being materialized (for example as a saved tensor);
- whether the fold changes the reduction length used for the statistics.

### Mask placement

Masking before versus after a nonlinearity changes NaN propagation, signed zero, and dense-accumulator behavior. Record:

- whether masked positions carry `-inf`, zero, or a finite sentinel;
- whether they are multiplied by something that may be Inf;
- whether the mask is applied inside a reduction that later divides by a count;
- whether the fast path can skip masked tiles entirely (which is a different optimization and must preserve the same visible result).

### Scale in or out of a reduction

Moving a fixed scale inside a reduction is legal only when the reduction is linear, the scale is data-independent, the scale is constant along the reduced axis, and the dtype does not underflow or overflow earlier. A scale that varies along the reduced axis is part of the weighted reduction: it stays inside the sum as weights and cannot be extracted before the reduction; only a factor constant along the reduced axis may be moved across. A data-dependent scale (a per-row maximum, a norm, a quantizer scale) is not a fixed scale either: it must stay outside or be proven equivalent with the same rounding.

## Class derivation

Deriving the class is this skill's job. Recording the class, defining guards, and deciding whether the change may be the default path belong to [gpu-numerical-safety](../gpu-numerical-safety/SKILL.md).

| Move relative to the diagram | Class |
|:---|:---|
| stays inside one linear region without changing evaluation order, rounding points, or dtype; expected bitwise identity | C1 |
| reassociates inside an associative region, or permutes only inside a region that is both associative and commutative (swapping the two operands of one combine node needs commutativity alone), without changing the operator; expected differences bounded by the accepted tolerance | C2 |
| crosses a non-commuting boundary through an explicit, documented approximation, or applies a bounded, documented approximation inside one region — including a narrowed format or element width that changes the representable range but not the intended operator | C3 |
| changes the operator, its boundary semantics, or the accepted result-level semantics | C4 |
| changes only allocation, placement, or runtime state, without computing a different value | N/A |

A format or width change is C3 when the operator and its boundary semantics stay the same and the error is bounded over its calibration domain; it is C4 only when the intended operator or the accepted result changes. `gpu-numeric-format` selects the format; `gpu-numerical-safety` records the class and the default-path policy.

Record the edge that was crossed and the region that was preserved. Mathematical equivalence in real arithmetic is not a derivation: check the accumulator dtype, the rounding points, mask ordering, the accepted tolerance, and the reordering of state.

## Index-space contract

Rank means three different things in practice. Every structural record must name which one it touches, because the failure modes differ.

### Tensor rank and axis roles

| Field | Question |
|:---|:---|
| axis roles | which axis is batch, which is reduced, which is free or tiled, which is channel, which is sharded |
| output rank and keepdim | is the reduced axis kept as size one, merged, or dropped; does the consumer require a specific rank |
| broadcast | which operands are broadcast, along which axes, and does the rewrite change the broadcast shape |
| axis order | logical order versus physical stride order; which order the anchor and its neighbors prefer |
| tail behavior | masked, padded, or partial tiles at the axis boundary |

A rewrite that changes the reduced axis, the keepdim status, or the broadcast shape is a semantic change, not a local speedup. Check the consumer's indexing and the backward pass before accepting it.

### View, stride, and aliasing

- A `reshape`, `view`, `permute`, `flatten`, `unflatten`, `squeeze`, `unsqueeze`, or batch-merge is a stride rewrite. A stride-compatible reshape or view is free; a reshape whose requested shape cannot be represented by the input strides may copy immediately, even when later consumers accept strided input, and a stride-incompatible view may fail outright. Otherwise it materializes only when a consumer requires contiguity, a vectorized access pattern, a bank-conflict-free layout, or a matrix-unit fragment layout.
- In-place writes through a view modify the base tensor. When the reshape already copied, in-place writes modify the copy and the saving disappears. Record the aliasing: who else reads the base, whether the buffer escapes to the caller, and whether the backward pass needs the overwritten values.
- A free view becomes a full copy at the first consumer that needs a different layout. Charge that copy to the rewrite, not to the consumer.
- An `expand` or broadcast is a zero-stride read. Folding the expanded value back into a materialized buffer re-inflates the traffic the rewrite was supposed to remove.
- A transpose is free until a consumer that needs contiguous access; a permuted store can be free when the epilogue can store in the target order.

### Flattening into matrix units

Check four conditions before folding a rank into a contraction:

1. shape algebra: the folded dimensions multiply to the intended extents, with no padding, interleaving, or dropped axis;
2. stride arithmetic: the folded layout is affine, with one stride per folded axis, and the merged dimensions are stride-compatible, meaning each inner extent is fully covered by the next outer stride; a layout that is affine per axis but not contiguous under the fold requires a copy;
3. tile and alignment: the folded extents satisfy the unit's tile, alignment, and tail constraints;
4. fragment layout: the operand layout matches the expected register fragment, or the conversion cost is charged.

A fold that fails condition 2 or 4 turns a free view into a copy. A fold that fails condition 1 silently changes the computation.

### Shard axis and per-rank shape

For a multi-device decomposition the contract is:

- which axis is partitioned, which are replicated, and which are reduced;
- whether each operator is legal along that axis: a normalization along a sharded axis, a reduction whose partials must be combined, a mask that depends on sharded indices, a position encoding along a sharded sequence;
- the per-rank shape and the agreement the specific collective requires: some collectives require identical counts and offsets, others permit per-rank counts or offsets that sum to a declared total; record which contract applies and verify the receiver's expectation;
- determinism: whether cross-rank partial reductions have a fixed order;
- rank-local state: buffers sized per rank, cached state keyed per rank, and any rank-dependent control flow.

Collective algorithms, placement, topology, and communication overlap stay with [gpu-compiler-runtime](../gpu-compiler-runtime/SKILL.md) and [gpu-training-autodiff](../gpu-training-autodiff/SKILL.md). This skill owns only the axis and shape legality that decides whether a collective is required and what it must move.

## Low-rank re-expression

Before re-expressing an operator through a factorized or low-rank form, record:

- Is the rank exact (structural zeros, a known factorization) or approximate (truncation, data-dependent)?
- If the rank is data-dependent, the rank computation is a runtime cost. It is a C3 entry only when the rank choice or the factorization approximates the operator; an exact adaptive factorization is a runtime-cost decision, not a numerical approximation. It cannot be assumed free or stable either way.
- Do the factors stay on chip, or does each call materialize them? A factor materialized per call can be worse than the dense product.
- How many consumers read the factors? One consumer may absorb the factor into its prologue; several consumers may re-inflate it or duplicate the recomputation.
- Does conditioning amplify the error? Record the condition number of the product, not only of each factor.
- Does the factorized form change the axis or layout contract of the consumer?
- Does an approximate form change the operator family, and therefore the class?

Do not assume low rank means cheaper. The rewrite is better only when the removed FLOPs or bytes exceed the rank computation, the factor materialization, and the added layout or accuracy cost.

## Decision record

```text
Algebraic profile:
- Operator and edges: <edges by property: linear / associative / monoid state / non-commuting>
- Monoid state: <state carried across chunks or iterations, or none>
- Breaking boundaries: <where they are and which side the moved work lands on>
- Rounding points: <dtype and cast sites the move crosses>
Index space:
- Axis roles and output rank: <batch / reduce / free / channel / shard; keepdim; merged or dropped>
- View, stride, and aliasing: <views introduced, base-tensor writes, consumer contiguity>
- Shard axis and per-rank shape: <partitioned and replicated axes, shape agreement, or single device>
- Flattening legality: <fold conditions met, or the copy that was charged>
Class derivation:
- Class: C1 / C2 / C3 / C4 / N/A, with the boundary crossed or the region preserved
- Handoff: <class, guard, and fallback recorded by gpu-numerical-safety>
Reopen if:
- <lowering, layout, value domain, shard axis, or accepted tolerance changes>
```

## Counterexamples and failure conditions

| Situation | Why the reasoning is wrong |
|:---|:---|
| Mathematically equivalent, so C1 | equivalence in real arithmetic does not survive rounding, masking, or a changed accumulation order |
| We restored associativity | restoring it by changing the nonlinearity selects a different operator family |
| The rotation is just a reparameterization | true only inside a bilinear form with correct pairing; inside a weighted sum it is a semantic change or a per-element cost |
| The reshape is free | free only while the strides represent the requested shape and every consumer accepts them; otherwise it copies at the reshape, and a stride-incompatible view fails |
| The transpose costs nothing | free only until a consumer needs a contiguous layout |
| Low rank makes it cheaper | not without charging rank computation, factor materialization, fan-out, and conditioning |
| The shard axis is arbitrary | it decides communication volume, operator legality, per-rank shape, and determinism |
| Fusion halves the bytes | verify the output rank, keepdim status, and broadcast the consumer actually requires |
| The layout is internal, so it cannot matter | a layout change is visible in saved tensors, external APIs, and backward passes |

When the diagram cannot be drawn from available evidence, name the unknown edges and run the smallest probe that distinguishes a commuting from a non-commuting placement. Do not assert legality from familiarity.

## Where this skill stops

- Fusion cost and benefit, local materialization, and layout strategy: [gpu-memory-fusion-layout](../gpu-memory-fusion-layout/SKILL.md).
- Class policy, error reporting, guards, and default-path decisions: [gpu-numerical-safety](../gpu-numerical-safety/SKILL.md).
- Stage depth, buffer budgets, and steady-state scheduling: [gpu-execution-pipeline](../gpu-execution-pipeline/SKILL.md).
- Format class, scale granularity, basis transforms, and accumulators: [gpu-numeric-format](../gpu-numeric-format/SKILL.md).
- Collective mechanics, topology, and overlap: [gpu-compiler-runtime](../gpu-compiler-runtime/SKILL.md).
- Final keep-or-reject, benchmark protocol, and decision records: [gpu-optimization-validation](../gpu-optimization-validation/SKILL.md).

## Acceptance gate

Accept a structural rewrite only when:

- the commuting diagram is present and every moved operation has a named boundary;
- the class is derived from the diagram, and the class, guard, and fallback are recorded with `gpu-numerical-safety`;
- axis roles, output rank and keepdim, view and stride aliasing, and flattening legality are recorded;
- a shard axis, if any, has a per-rank shape statement and a collective shape agreement statement;
- the claim has a falsifier: a measurement, an IR or code check, or a correctness comparison that would expose an illegal move;
- failure cases and the reopening condition are listed.

If the diagram is incomplete, return the decision to the caller with the missing edges and the probe that would resolve them. Do not accept a rewrite whose legality rests on an unrecorded assumption.
