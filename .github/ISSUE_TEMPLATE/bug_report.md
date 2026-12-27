---
name: Bug report
about: Report a defect in xdna-npu-toolkit (diagnostics, engine, CLI or docs)
title: "bug: "
labels: bug
assignees: ""
---

## What happened

<!-- What you ran, what you expected, what you got. Include the exact command line. -->

## Reproduce

```bash
# exact command(s), e.g.
xdna --version
xdna doctor --json
```

## Environment

- OS / distro:
- Kernel:
- NPU generation / firmware:
- XRT / plugin versions (if known):
- Install method (pipx / install.sh / .deb / container):
- `xdna --version`:

## Diagnostics bundle

Generate a **redacted** support bundle and attach it (or paste its contents):

```bash
xdna diagnostics --output diagnostics.json
```

The bundle redacts your home directory, username, hostname and credential-shaped
values; review it before attaching. Do not paste secrets or unredacted logs.

## Additional context

<!-- Container image tag/digest, deployment preset (systemd/compose), relevant logs. -->
