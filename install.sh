#!/usr/bin/env bash
# One-shot bootstrap for xdna-npu-toolkit.
#
#   curl -fsSL https://raw.githubusercontent.com/tibrezus/xdna-npu-toolkit/main/install.sh | bash
#
# Default: install the latest released wheel from PyPI into an isolated venv
# under $PREFIX/share/xdna-npu-toolkit (or XNPU_HOME), verify its SHA-256 from
# the PyPI JSON metadata, and write xdna / xdna-npu / xdna-embed shims into
# $PREFIX/bin.
#
#   install.sh --version v0.1.0
#   install.sh --with-engine
#   install.sh --prefix "$HOME/.local"
#   install.sh --uninstall
#   install.sh --dev                 # explicit source checkout fallback
set -euo pipefail

PACKAGE="xdna-npu-toolkit"
REPO="tibrezus/xdna-npu-toolkit"
PYPI_BASE="https://pypi.org/pypi/${PACKAGE}"
PY="${PYTHON:-python3}"

VERSION=""
PREFIX="${PREFIX:-$HOME/.local}"
WITH_ENGINE=0
UNINSTALL=0
DEV=0
DEST_OVERRIDE="${XNPU_HOME:-}"

usage() {
    cat <<'EOF'
Usage: install.sh [options]

Install a released xdna-npu-toolkit wheel from PyPI in an isolated venv.

Options:
  --version VERSION   Install this release (e.g. v0.1.0 or 0.1.0); default: latest
  --with-engine       Also install the engine extra ([serve])
  --prefix DIR        Install prefix (default: ~/.local)
  --uninstall         Remove the shims and isolated installation
  --dev               Development/offline mode: clone source instead of PyPI wheel
  -h, --help          Show this help
EOF
}

die() {
    echo "install.sh: error: $*" >&2
    exit 1
}

while [ $# -gt 0 ]; do
    case "$1" in
        --version)
            [ $# -ge 2 ] || die "--version needs a value"
            VERSION="$2"
            shift 2
            ;;
        --prefix)
            [ $# -ge 2 ] || die "--prefix needs a value"
            PREFIX="$2"
            shift 2
            ;;
        --with-engine)
            WITH_ENGINE=1
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        --dev)
            DEV=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "install.sh: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ -n "$DEST_OVERRIDE" ]; then
    DEST="$DEST_OVERRIDE"
else
    DEST="$PREFIX/share/xdna-npu-toolkit"
fi
BIN="$PREFIX/bin"
VENV="$DEST/venv"
VENV_PY="$VENV/bin/python"

write_shim() {
    # write_shim <name> <module> [extra env line...]
    local name="$1" module="$2" envline="${3:-}"
    mkdir -p "$BIN"
    local shim="$BIN/$name"
    {
        echo '#!/usr/bin/env bash'
        echo '# xdna-npu-toolkit installer shim'
        if [ -n "$envline" ]; then echo "$envline"; fi
        printf 'exec %q -m %s "$@"\n' "$VENV_PY" "$module"
    } > "$shim"
    chmod +x "$shim"
}

write_dev_shim() {
    local name="$1" module="$2"
    mkdir -p "$BIN"
    local shim="$BIN/$name"
    local py_q
    py_q=$(printf '%q' "$PY")
    {
        echo '#!/usr/bin/env bash'
        echo '# xdna-npu-toolkit installer shim (dev)'
        printf 'export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}\n' "$DEST"
        printf 'exec %s -m %s "$@"\n' "$py_q" "$module"
    } > "$shim"
    chmod +x "$shim"
}

path_warning() {
    case ":$PATH:" in
        *":$BIN:"*) ;;
        *)
            echo
            echo "Warning: $BIN is not on your PATH. Add it with:"
            echo "  export PATH=\"$BIN:\$PATH\""
            ;;
    esac
}

do_uninstall() {
    local removed=0
    for name in xdna xdna-npu xdna-embed; do
        local shim="$BIN/$name"
        if [ -f "$shim" ] && grep -q 'xdna-npu-toolkit installer shim' "$shim"; then
            rm -f "$shim"
            removed=1
        fi
    done
    if [ -d "$VENV" ]; then
        rm -rf "$VENV"
        removed=1
    fi
    if [ "$DEV" = 1 ] && [ -d "$DEST" ]; then
        rm -rf "$DEST"
        removed=1
    fi
    if [ "$removed" = 1 ]; then
        echo "Uninstalled xdna-npu-toolkit from $PREFIX."
    else
        echo "Nothing to uninstall under $PREFIX."
    fi
}

if [ "$UNINSTALL" = 1 ]; then
    do_uninstall
    exit 0
fi

echo "Using: $($PY --version)"

# ---------------------------------------------------------------------------
# Explicit development/offline mode: run straight from source, no install.
# ---------------------------------------------------------------------------
if [ "$DEV" = 1 ]; then
    mkdir -p "$(dirname "$DEST")"
    if [ -d "$DEST/.git" ]; then
        git -C "$DEST" pull -q 2>/dev/null || true
    else
        if ! git clone -q "https://github.com/${REPO}" "$DEST" 2>/dev/null; then
            echo "git clone failed; falling back to tarball"
            mkdir -p "$DEST"
            curl -fsSL "https://github.com/${REPO}/archive/refs/heads/main.tar.gz" \
                | tar xz -C "$DEST" --strip-components=1
        fi
    fi
    write_dev_shim xdna xdna_npu.unified
    write_dev_shim xdna-npu xdna_npu
    write_dev_shim xdna-embed engine
    echo "Installed (dev) in $DEST."
    path_warning
    exit 0
fi

# ---------------------------------------------------------------------------
# Released-artifact path: PyPI JSON -> wheel -> SHA-256 -> isolated venv.
# ---------------------------------------------------------------------------
if [ -n "$VERSION" ]; then
    VERSION="${VERSION#v}"
    META_URL="${PYPI_BASE}/${VERSION}/json"
else
    META_URL="${PYPI_BASE}/json"
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/xdna-npu-install.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

META="$TMP/meta.json"
if ! curl -fsSL "$META_URL" -o "$META"; then
    die "could not fetch PyPI metadata for ${PACKAGE} ${VERSION:-latest} (${META_URL})"
fi

META_INFO=$("$PY" - "$META" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    raise SystemExit(f"invalid PyPI metadata: {exc}")
version = str((d.get("info") or {}).get("version") or "")
if not version:
    raise SystemExit("PyPI metadata has no info.version")
urls = d.get("urls") or []
wheel = next((u for u in urls
              if u.get("packagetype") == "bdist_wheel"
              and str(u.get("filename", "")).endswith(".whl")), None)
if wheel is None:
    raise SystemExit(f"no wheel published for {sys.argv[1]}")
print(version)
print(wheel.get("filename", ""))
print(wheel.get("url", ""))
print((wheel.get("digests") or {}).get("sha256", ""))
PY
) || die "could not resolve a released wheel from PyPI metadata"

META_VERSION=$(printf '%s\n' "$META_INFO" | sed -n '1p')
WHEEL_NAME=$(printf '%s\n' "$META_INFO" | sed -n '2p')
WHEEL_URL=$(printf '%s\n' "$META_INFO" | sed -n '3p')
WHEEL_SHA=$(printf '%s\n' "$META_INFO" | sed -n '4p')
[ -n "$WHEEL_URL" ] && [ -n "$WHEEL_SHA" ] && [ -n "$WHEEL_NAME" ] || die "PyPI metadata has no wheel URL/digest"

WHEEL="$TMP/$WHEEL_NAME"
if ! curl -fsSL "$WHEEL_URL" -o "$WHEEL"; then
    die "could not download wheel ${WHEEL_NAME} from ${WHEEL_URL}"
fi

ACTUAL_SHA=$("$PY" - "$WHEEL" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
print(h.hexdigest())
PY
)
if [ "$ACTUAL_SHA" != "$WHEEL_SHA" ]; then
    die "checksum mismatch for ${WHEEL_NAME}: expected ${WHEEL_SHA}, got ${ACTUAL_SHA}"
fi

if [ ! -x "$VENV_PY" ]; then
    mkdir -p "$DEST"
    if ! "$PY" -m venv "$VENV"; then
        die "could not create an isolated venv at $VENV (install python3-venv?)"
    fi
fi
[ -x "$VENV_PY" ] || die "isolated interpreter missing at $VENV_PY"

if [ "$WITH_ENGINE" = 1 ]; then
    echo "Installing with the engine extra ([serve])..."
    "$VENV_PY" -m pip install --disable-pip-version-check --upgrade "${WHEEL}[serve]" \
        || die "pip install of ${PACKAGE}[serve] ${META_VERSION} failed"
else
    echo "Installing the diagnostics wheel (no engine extra)..."
    "$VENV_PY" -m pip install --disable-pip-version-check --upgrade --no-deps "$WHEEL" \
        || die "pip install of ${PACKAGE} ${META_VERSION} failed"
fi

write_shim xdna xdna_npu.unified
write_shim xdna-npu xdna_npu
write_shim xdna-embed engine

echo
echo "Installed xdna-npu-toolkit ${META_VERSION} in $DEST."
echo "Run:  xdna setup"
path_warning
