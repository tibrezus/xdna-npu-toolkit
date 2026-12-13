# ADR index

An ADR here is a **decision with a rejected alternative recorded**, not a changelog
entry. Add one when a proposal looks obviously right and is about to be declined
for a reason a future reader would not reconstruct.

| ADR | decision | why it exists |
|---|---|---|
| [0001](0001-frozen-measurement-records.md) | `serve/` and `iron/` are frozen measurement records | so published numbers stay attributable to the code that produced them |
| [0002](0002-frozen-serve-import-seam.md) | production reaches frozen `serve/` through one explicit seam (option b; option a rejected) | the alternative would puncture the freeze for one import line |
| [0003](0003-two-config-vocabularies.md) | two config vocabularies, deliberately not unified | unifying them would change which paths published benchmarks resolved to |

Read [`../../CONTEXT.md`](../../CONTEXT.md) alongside these: it holds the module
inventory and the vocabulary the decisions assume.
