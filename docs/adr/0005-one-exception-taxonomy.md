# ADR-0005: one exception taxonomy — a base and two categories, deliberately not more

Date: 2026-12 · Status: accepted · Decides: issue #101

## Context

The toolkit had one exception class for every failure mode
(`ioctl.NpuIoctlError`) and raised plain `RuntimeError` at 12 sites where a
caller could reasonably distinguish *why* it failed, plus 20 broad
`except Exception` catches that discarded the distinction. `doctor` could
not group "your environment is wrong" apart from "the device refused", and
tests had to match on message text. #93 already paid the tax once: `detect()`
catches `NpuIoctlError` only, so a vanished-node `FileNotFoundError` escaped
as a crash.

## Decision

One home (`xdna_npu/errors.py`), one base (`XdnaToolkitError`), exactly two
categories — the distinction the code actually branches on:

- **`StackNotReadyError`** — this machine is missing something it needs
  (missing binary, missing 3.12 interpreter, no accelerator, no usable
  node — including the ioctl helpers' MISSING-node arms: with no node there
  is no driver to refuse anything).
  `doctor`/`status`/`enable` diagnose it; the remedy is installing.
- **`DeviceOperationError`** — the device or its driver refused the
  operation (refused SET_STATE/configure, failing GET_INFO ioctl, a driver
  that does not answer within its bound — #99's timeout diagnoses raise
  this category, so `enable()`'s boundary catches them instead of letting
  them escape as tracebacks). `validate`
  diagnoses it; the remedy is permissions/firmware/driver state.
  `ioctl.NpuIoctlError` becomes its leaf, staying *defined* in ioctl.py
  next to its raisers.

The split is OBSERVABLE, not just structural (#101's test plan: "assert on
the category, not the message string"): `enable()`'s diagnosed failures
name the category's remedy — machine-missing prints the `doctor` next step,
device-refused prints the `validate`/`dmesg` next step — pinned per category
by injection tests. One condition, one category: a MISSING device node is
`StackNotReadyError` everywhere (`ioctl.query_*` no-node arms and
`engine/backends.py`'s no-node gate raise the same class, pinned on both
sides); only a driver refusing a query on a KNOWN node is the
`NpuIoctlError` leaf.

Every remaining catch-all in production must carry a `blind:` why-marker
(why the breadth is required, what it degrades into), enforced
structurally by `tests/test_errors.py`.

## Rejected alternatives

- **An exception class per message / error-code registry.** Rejected:
  speculative generality (AGENTS rule 5). Ten raise sites do not need ten
  classes; the callers distinguish exactly two things. Error codes add a
  second vocabulary to keep in sync with the messages, with no new branch
  taken on them anywhere.
- **A `Result` type (return value instead of raise).** Rejected: Python's
  exception machinery is the repo's existing contract — `verdict.py`'s
  "degrade, don't raise" outputs, `Check`/`Status`, and `EmbedResult.error`
  are the places where a *report* is the product; everywhere else a failure
  must interrupt. A Result type would fork the two conventions for no gain
  and would change every signature.
- **A third "configuration error" category** (for `check_npu_geometry`,
  "adapter not implemented", unknown pooling). Rejected on purpose: those
  are bugs/asserts, not machine diagnoses, and putting them in the taxonomy
  makes them *catchable* by the degrade paths — exactly the swallowing #101
  complains about. They stay `RuntimeError`/`ValueError`, loud, and are
  asserted device-free in CI. The taxonomy documents this boundary in its
  module docstring so the next "should this be a subclass?" question lands
  on a recorded answer.
- **Moving `NpuIoctlError` into errors.py.** Rejected: ioctl.py is its only
  raiser; moving the class would create two import paths for the same
  object (a two-homes smell, #94's class of problem). The hierarchy is
  rooted in errors.py; the leaf lives with its raisers.
- **Narrowing the eight probe/transport catches** (engine auto-calibration,
  bench-unavailable, server 503/500/health, batch worker). Rejected: their
  breadth is real — they wrap arbitrary third-party backend code where any
  failure means "unavailable"/"degraded", and each preserves the information
  observably (stderr line, HTTP error body, `fut.set_exception`). Forcing
  them narrow would trade a documented degrade for a crash on the first
  exotic torch error. Instead their breadth is *documented in place*
  (`blind:` marker) and enforced by test.

## Consequences

- `tests/test_errors.py` pins the hierarchy shape, forbids parallel
  exception homes (detected by INHERITANCE, not by name — a differently
  named `BaseException` subclass fails too; the detection resolves the
  file's import bindings, dotted bases for real, and seeds anything it
  cannot name), requires every category to be raised (and the bare base
  to be raised NOWHERE), and makes a new undocumented catch-all a CI
  failure. The marker contract is strict: every form that catches
  everything (bare, `Exception`, or a tuple containing either) needs a
  NON-EMPTY reason after `blind:`, attached to the handler (on its line
  or in the directly-above comment block of pure comment lines).
  `BaseException` is the one form a marker CANNOT license: it is
  forbidden outright in every spelling (`builtins.BaseException`, a
  tuple member included) because it also catches
  `KeyboardInterrupt`/`SystemExit` — a `blind:` handler of that kind
  eats Ctrl-C; the historically-passing bypasses are pinned as failing
  cases, and the documented-site inventory is pinned to exactly eight.
- Every taxonomy-class re-raise inside an `except` must chain `from` —
  enforced structurally over all five wrap sites (3 ioctl + 2 enable
  timeout diagnoses), so dropping any one fails CI.
- Ruff `S110`/`S112` become safe to enable repo-wide after this change
  (zero remaining try-except-pass/continue in production); `BLE001` still
  fires on the eight documented sites and needs a per-site decision (that
  is #96's scope, not this change's).
- CONTEXT.md's vocabulary and Known-coupling entries carry the taxonomy
  facts; LOC rows updated in the same commit.
