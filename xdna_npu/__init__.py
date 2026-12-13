"""xdna-npu: detect, validate, enable and assess the AMD XDNA NPU on Linux.

A dependency-free toolkit. The read-only commands (detect / validate / doctor)
work for any user with access to the device node; `enable` needs root.
"""

from __future__ import annotations

# Single home of the release version (#94): engine/__init__.py re-exports this
# value and tests/test_single_source.py pins it to the pyproject.toml metadata.
__version__ = "0.1.0"

__all__ = ["__version__"]
