"""The toolkit's exception taxonomy (#101).

Two questions, two classes -- exactly the distinction the code branches on,
no more:

* **``StackNotReadyError``** -- *this machine is missing something it needs*:
  a missing binary (``xrt-smi``), a missing interpreter (CPython 3.12 with
  the AMD stack), no accelerator visible to torch, no accessible NPU node,
  an export stack that cannot do its job. This is the diagnosis ``doctor`` /
  ``status`` / ``enable`` report; the remedy is installing or configuring
  the machine.
* **``DeviceOperationError``** -- *the device or its driver refused the
  operation*: a refused SET_STATE / configure, a failing GET_INFO ioctl.
  This is the diagnosis ``validate`` reports; the remedy is permissions,
  firmware, driver state. ``ioctl.NpuIoctlError`` is the leaf of this kind
  (it stays in ioctl.py, next to its raisers -- its ctypes call sites are
  the only place it is raised).

``XdnaToolkitError`` itself is what a *boundary* catches when it must
collect several failures instead of stopping at the first (``enable()``
reports memlock AND power mode; ``cmd_embed_export`` turns one failure into
one red line). Nothing in production raises the bare base: its job is to be
the common catch type, not a category.

Deliberately OUTSIDE this hierarchy: design and configuration errors
(``check_npu_geometry``, "NPU adapter not implemented", unknown pooling) --
they stay ``RuntimeError``/``ValueError`` so no degrade path can swallow
them; they are bugs to fix or registry asserts to run in CI, not machine
diagnoses. Recorded with the rejected alternatives in docs/adr/0005.

Stdlib-only on purpose: ``engine`` imports this (the legal engine ->
xdna_npu direction), and ``xdna_npu.ioctl`` subclasses from here on the
no-torch path, so the taxonomy must not drag in torch or subprocess.
"""

from __future__ import annotations


class XdnaToolkitError(RuntimeError):
    """Base for every failure the toolkit diagnoses instead of crashes on."""


class StackNotReadyError(XdnaToolkitError):
    """The machine is missing a dependency: install/configure it, then retry."""


class DeviceOperationError(XdnaToolkitError):
    """The device or driver refused the operation: fix stack state, then retry."""
