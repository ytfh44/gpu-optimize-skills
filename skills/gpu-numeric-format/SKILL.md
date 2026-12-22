---
name: gpu-numeric-format
description: Load this skill and follow it when selecting or changing a numeric format, element width, scale granularity, basis transform, or accumulator (block-scaled micro-float, FP8 variants, integer, weight-only), or when a narrow-format path's accuracy and unpack cost decide whether the traffic saving survives.
---

# GPU Numeric Formats and Quantization

## Skill navigation

- Parent router: [gpu-code-optimizer](../gpu-code-optimizer/SKILL.md)
- Evidence: [gpu-performance-evidence](../gpu-performance-evidence/SKILL.md)
- Class policy, error reporting, and guards: [gpu-numerical-safety](../gpu-numerical-safety/SKILL.md)
- Traffic and materialization: [gpu-memory-fusion-layout](../gpu-memory-fusion-layout/SKILL.md)
- Dequantization placement: [gpu-memory-fusion-layout](../gpu-memory-fusion-layout/SKILL.md) for the fusion pattern, with [gpu-execution-pipeline](../gpu-execution-pipeline/SKILL.md) for the unpack cost
- Algebraic legality of scale and cast placement: [gpu-operator-algebra](../gpu-operator-algebra/SKILL.md)
- Training and optimizer-state precision: [gpu-training-autodiff](../gpu-training-autodiff/SKILL.md)
- Validation: [gpu-optimization-validation](../gpu-optimization-validation/SKILL.md)

Load linked skills only when their trigger applies. Do not duplicate their full workflow here.

## Core principle

A format is a projection of the operand's distribution onto a representable set, not a bit width. The same eight bits behave differently on a narrow flat distribution, a heavy-tailed one, a matrix whose energy sits in a few directions, and a matrix whose energy is spread evenly.

Decide format class, scale granularity, basis transform, and accumulator together, against an error budget expressed in the directions that matter downstream, and against the cost of unpacking and converting. A format decision that reports only a scalar tolerance is not a decision; it is a hope.

The traffic benefit is real and large: halving element width halves bytes moved per element. But the benefit survives only if the conversion work stays below the saved bandwidth and the error stays inside the accepted contract.

## Scope of the labels

The terms used here — format class, element width, scale granularity, basis transform, calibration domain, per-direction error budget, density — are conversational routing and review terms for this suite. They may be spoken to the user or to a parent agent, and may appear in decision records.

They must not be written into the codebase under optimization. Do not put them into comments, docstrings, identifiers, enum values, configuration keys, commit messages, branch names, tags, file names, or generated code.

## Format classes as mechanism families

Four families cover most narrow-format work. Each is defined by the shape of its error, not by a vendor or a generation.

| Family | Error shape | Strength | Weakness |
|:---|:---|:---|:---|
| Uniform affine integer | absolute, set by the representable range divided by the number of steps (`qmax - qmin`, for example 255 for an unsigned 8-bit code), not by `2^bits` when codes are unused | optimal step for a tight, bounded range; cheap unpack | a single outlier widens the step for every element in the scale group |
| Floating point with a per-element exponent | relative, roughly uniform across magnitudes | tolerates wide dynamic range | mantissa width limits close values; no range headroom for unbounded tails |
| Block floating point, mantissa-only with one shared exponent per block | absolute step set by the block maximum, so relative error grows for small elements | narrow blocks recover precision when energy is locally uniform | small values in a block dominated by one large element round toward zero |
| Block-scaled micro-float, per-element format plus a shared block scale | the element format's relative precision applies inside the block; the shared scale sets the block's range and can clip its top or amplify underflow | keeps per-element exponents while normalizing the block | the shared scale is an extra quantized parameter with its own error, and clipping at the scale boundary is an additional failure mode |
| Weight-only narrow storage with wider activations | the error shape of whichever quantizer narrows the weights: an affine integer gives an absolute step, a floating or microscaled format gives a relative one | large weight-traffic reduction with a wide, safe activation path | the weight unpack runs on every use; the compute stays wide |

These are two different block designs. A mantissa-only block with one shared exponent is block floating point: the block's largest magnitude sets one absolute step, so small values can round toward zero. A microscaled block keeps a per-element exponent and adds a separate shared scale: its precision comes from the element format, while the shared scale is an extra quantized parameter that can clip the top of the block's range and amplify underflow. Record which design the candidate uses. Weight-only is a storage policy — which operand is narrowed — not a quantizer family; derive its error from the chosen format and scale scheme. For each candidate record: the representable range, the mantissa or step behavior, whether the exponent is per element or shared and at what granularity, and which accumulator the product feeds. A format that fits one role usually does not fit another: weights, activations, key-value state, gradients, and optimizer state have different distributions and different sensitivities.

## Distribution observables

Measure the operand before choosing. These are cheap probes and must be recorded:

- dynamic range: maximum magnitude versus the bulk magnitude, and where it sits;
- tail mass: the fraction of elements beyond a few standard deviations, and the largest few values;
- energy concentration: per-channel, per-token, per-block, and per-row maxima;
- coherence: how much of the energy sits in a small number of entries relative to the total;
- effective rank and conditioning: how many directions carry the energy, and the ratio between the largest and smallest of the directions that matter;
- block alignment: whether the concentrated energy falls inside a scale block or spans blocks;
- outlier persistence across calls, layers, or sequence positions.

A single global maximum is not a distribution. A per-channel maximum explains why per-channel scaling works. A per-block maximum histogram explains why block scaling does or does not help. Sampling and histograms are acceptable evidence; a single worst-case tensor is not.

## Basis transforms

An orthogonal basis transform preserves the spectrum and changes only how the energy is distributed across entries. That is the whole mechanism, and it is also the whole limitation:

- A chosen transform may reduce coherence, so a scale shared across many elements captures the range better. Orthogonality alone does not guarantee that reduction: the identity transform is orthogonal and changes nothing, and some transforms increase concentration. Require measured or modeled coherence before and after, and credit the transform only when the reduction pays for its cost.
- It cannot change the rank, so it cannot substitute for a low-rank re-expression. Rank does not decide eligibility either: a low-rank operand can still be coherent, and whether to transform it is decided by measured coherence and cost, not by rank.
- It benefits most when the operand is coherent: a few large entries or channel-wise outliers. For an already incoherent operand, the benefit approaches zero while the transform cost remains.
- It mixes channels, so a per-channel scale calibrated before the transform no longer describes the transformed values and cannot be carried across it. Scales calibrated on the transformed values are valid quantizer parameters, but they must be re-derived after the transform and that extra calibration cost must be charged. A full-width transform also invalidates any scale a consumer computed in the original basis.
- Its cost includes the butterfly or matrix multiply, the extra pass over the data, the layout change, and the accumulator headroom the transform itself needs.

Record `density` or coherence before and after the transform as a modeled or measured quantity. Do not recommend a transform without a stated reduction in concentration and a stated cost. Learning or calibrating the basis is a different mechanism with its own calibration cost and must not be presented as free.

## Granularity and accumulator

| Granularity | Captures | Cost |
|:---|:---|:---|
| per tensor | one global range | minimal metadata; worst precision on outliers |
| per channel or per token | channel-wise outliers | moderate metadata; needs a layout that keeps the axis accessible |
| per group or per block | locally uniform energy | metadata per block; sensitivity to block alignment |
| mixed per role | the role's own distribution | more code paths and more to verify |

Alignment matters more than the nominal granularity: a block scale buys nothing when the outlier is spread across the block, and a channel scale buys nothing when the outlier is per-token. Match the granularity to the concentration axis found in the observables.

Accumulator rules:

- The accumulation dtype decides whether the narrow inputs are usable at all. Integer formats need an integer accumulator wide enough for the product of the largest representable magnitudes and the reduction length; floating formats need enough accumulator precision for the reduction length and conditioning.
- Record where the cast points sit, and whether the scale multiplication happens before or after the accumulation. Moving a scale across an accumulation is an algebraic move and must satisfy the rule in [gpu-operator-algebra](../gpu-operator-algebra/SKILL.md).
- Saturation, wraparound, and flush-to-zero behavior differ by format family; state the chosen behavior and test it at the extremes.
- A deterministic mode constrains the accumulation order; a narrow format does not relax that contract.

Dequantization placement belongs to the fusion pattern: unpacking in a consumer prologue or folding the scale into an epilogue is legitimate only when the scale placement satisfies the algebra contract and the conversion work does not exceed the saved traffic. Otherwise it is a separate conversion kernel and must be charged as one.

Persistent state — key-value cache entries, saved weights, optimizer state — needs a versioned representation identity. A format or scale change must be recorded in that identity, and entries written under the old scheme must be migrated or invalidated before a reader consumes them. Publication is consistent: while a cache migrates, no reader consumes entries from the partially migrated representation; use a version barrier, a dual-read window, or a fallback (see [gpu-persistent-state](../gpu-persistent-state/SKILL.md)).

## Error budget

Start from the product-level bound rather than from a per-element tolerance:

```text
delta(A B) = delta(A) B + A delta(B) + delta(A) delta(B)
||delta(A B)|| <= ||delta(A)|| ||B|| + ||A|| ||delta(B)|| + ||delta(A)|| ||delta(B)||
```

The relevant quantity is not the largest absolute error of any element; it is the error in the directions the downstream computation actually uses. A low-rank operand whose tails are small can absorb larger elementwise error than one whose output depends on every direction.

Required records:

- the calibration domain: the distribution and range for which the error claim holds, including extreme and outlier inputs;
- the error metric per output direction or per output channel, with the tail statistic that the consumer cares about;
- the sensitivity of downstream stages, including nonlinearities, normalizations, and cross-rank reductions;
- the effect of reduction length and conditioning on the accumulated error;
- the class derived for the change, with the boundary crossed (see [gpu-operator-algebra](../gpu-operator-algebra/SKILL.md));
- the guard and fallback, recorded with [gpu-numerical-safety](../gpu-numerical-safety/SKILL.md).

A single maximum relative error over a nominal distribution does not satisfy this contract. Neither does an empirical envelope that omits the inputs the calibration domain excludes.

## ALU cost versus bandwidth saved

Narrow storage removes bytes per element; it adds unpack and conversion work per element. That trade has a sign, and the sign can flip.

- Estimate the saved bytes from the traffic you would otherwise generate, not from the tensor size alone.
- Estimate the added instructions: unpack, shift, mask, multiply by scale, widen, and branch. Register pressure and issue slots count.
- A branchless unpack is a mechanism class, not a free lunch: check the instruction mix, whether it is vectorized, and whether it competes with the same unit the matrix path needs.
- If the result is arithmetic-bound after the conversion and was bandwidth-bound before, the format change can lose. This is the most common failure mode of weight-only formats.
- Consider whether the conversion can be folded into an adjacent stage or amortized across several consumers before rejecting the format.

Report the comparison in the same scope: end-to-end or isolated, with conversion and staging included.

## Decision procedure

1. Inventory the tensor roles: weights, activations, key-value state, gradients, optimizer state, temporary workspace. Each gets its own budget.
2. Record the distribution observables per role.
3. Propose format classes with their prerequisites, range, and expected error shape.
4. Choose granularity and basis transform, aligned with the concentration axis and block layout; if a basis transform is applied, re-derive the scales on the transformed values.
5. Choose the accumulator and the cast points, then check the algebraic legality of scale and cast placement.
6. Check the error budget against the calibration domain and the directions that matter.
7. Check the cost: saved bytes versus added unpack, conversion, and register pressure, in the same measurement scope.
8. Derive the class and hand it to [gpu-numerical-safety](../gpu-numerical-safety/SKILL.md) for the guard, fallback, and default-path decision.
9. Record the plan and the reopening conditions.

Skipping step 2 or step 7 is what makes format decisions look like preferences.

## Decision record

```text
Numeric-format plan:
- Roles: <weights / activations / state / gradients / optimizer / workspace, and the format per role>
- Distribution observables: <range, tail, concentration axis, coherence, effective rank, block alignment>
- Granularity: <per tensor / channel / token / group / block, and the alignment argument>
- Basis transform: <none or the transform, with measured or modeled concentration before and after, plus cost>
- Accumulator and casts: <accumulator width and type, cast points, saturation or wraparound behavior>
- Error budget: <calibration domain, per-direction or per-channel error, downstream sensitivity, class>
- Cost: <saved bytes versus unpack, conversion, register, and issue cost, in one common metric>
- Persistent state: <format and scale version, migration or invalidation path, or none>
- Guard and fallback: <as recorded with gpu-numerical-safety>
- Reopen if:
  - <distribution drift, layer sensitivity, block layout, instruction support, or calibration set changes>
```

## Counterexamples and failure conditions

| Situation | Why the reasoning is wrong |
|:---|:---|
| Halving the width therefore halves the time | only when the path was bandwidth-bound and the unpack work hides or stays small |
| The rotation always helps | it preserves the spectrum and only reduces coherence; on an already incoherent operand it is pure cost |
| Rotate, then reuse the pre-transform per-channel scales | a full-width rotation mixes channels; only scales calibrated on the transformed values remain valid |
| One scalar tolerance covers the change | the error that matters is directional and distribution-dependent |
| The nominal test set passed | the calibration domain and the extremes are part of the claim |
| The accumulator is wide enough | verify against the largest representable product and the reduction length, not against typical values |
| Weight-only is always safer than also narrowing activations | it depends on where the bandwidth is actually spent and on the unpack cost on every use |
| The format is supported, so the kernel is fine | instruction support, tile constraints, alignment, and accumulator rules all have to hold |
| Calibration was done once and never rechecked | persistent state, sequence length, and traffic mix drift |

## Where this skill stops

- Class policy, error reporting format, guards, and default-path decisions: [gpu-numerical-safety](../gpu-numerical-safety/SKILL.md).
- Traffic accounting, materialization, and dequantization as a fusion pattern: [gpu-memory-fusion-layout](../gpu-memory-fusion-layout/SKILL.md).
- Scale and cast placement legality: [gpu-operator-algebra](../gpu-operator-algebra/SKILL.md).
- Unpack work and its effect on unit duty: [gpu-execution-pipeline](../gpu-execution-pipeline/SKILL.md).
- Instruction support, framework dispatch, and graph capture constraints: [gpu-compiler-runtime](../gpu-compiler-runtime/SKILL.md).
- Gradient and optimizer-state precision: [gpu-training-autodiff](../gpu-training-autodiff/SKILL.md).
- Acceptance and final keep-or-reject: [gpu-optimization-validation](../gpu-optimization-validation/SKILL.md).

## Acceptance gate

Accept a format change only when:

- the tensor roles and their distributions are recorded, with the probes that produced them;
- the granularity is justified against the observed concentration axis;
- a basis transform has a concentration change and a cost, or is absent;
- the accumulator width, cast points, and saturation behavior are stated and tested at the extremes;
- the error claim names the calibration domain and the directions or channels that matter downstream;
- the class is derived and the guard and fallback are recorded;
- the saved traffic and the added unpack, conversion, and register cost are compared in one metric: measured end-to-end time at the same scope, or a conversion to time through sustained bandwidth and issue throughput with the conversion stated;
- the reopening conditions are listed, including distribution drift and layer sensitivity.

If the distribution cannot be measured, keep the reference format, preserve the fallback, and treat the narrow format as an opt-in experiment. Do not convert a distribution assumption into a default path.
