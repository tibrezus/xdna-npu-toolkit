---
name: Benchmark report
about: Paste one machine-readable xdna-embed bench report
title: "bench: <model> on <device>"
labels: benchmark
---

<!-- Produce the report with:
       xdna-embed bench -m <model> -b all --json --verify > report.json
     (or -b cpu / -b npu for a single backend). The JSON is one document with
     schema "xdna-embed-bench/1": model, request, notes and rows; each row has
     samples and min/median/max spread, and verify_cos_min when --verify ran.
     Do NOT paste numbers from a different session next to these rows -- the
     notes field says so; cross-session ms comparisons are invalid (#156). -->

Paste the `report.json` content inside the fence below:

```json
```
