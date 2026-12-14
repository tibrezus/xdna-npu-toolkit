# ADR index

An ADR here is a **decision with a rejected alternative recorded**, not a changelog
entry. Add one when a proposal looks obviously right and is about to be declined
for a reason a future reader would not reconstruct.

| ADR | decision | why it exists |
|---|---|---|
| [0001](0001-frozen-measurement-records.md) | `serve/` and `iron/` are frozen measurement records | so published numbers stay attributable to the code that produced them |
| [0002](0002-frozen-serve-import-seam.md) | production reaches frozen `serve/` through one explicit seam (option b; option a rejected) | the alternative would puncture the freeze for one import line |
| [0003](0003-two-config-vocabularies.md) | two config vocabularies, deliberately not unified | unifying them would change which paths published benchmarks resolved to |
| [0004](0004-bounded-subprocess-diagnoses.md) | every external launch is bounded, and a timeout becomes a printed diagnosis | a hung diagnostic makes the operator fix the wedge, not the tool — and bounds are policy, so each operation class gets one named home |
| [0005](0005-one-exception-taxonomy.md) | exception taxonomy: one base, two categories, deliberately not more (per-message classes, a Result type, and a third category rejected) | the callers distinguish exactly two things; a third category would make bugs catchable by degrade paths |

Read [`../../CONTEXT.md`](../../CONTEXT.md) alongside these: it holds the module
inventory and the vocabulary the decisions assume.
