"""#211: redacted diagnostics bundle + support template."""
from __future__ import annotations

import json
from pathlib import Path

from xdna_npu import __version__, cli as diagnostic_cli, diagnostics, unified

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.md"


class FakeMachine:
    def __init__(self, note):
        self.note = note

    def to_dict(self):
        return {"device": {"note": self.note}, "checks": [{"name": "x", "detail": self.note}]}


def test_redact_text_hides_home_user_host_and_credentials():
    home = "/home/alice"
    text = (f"path {home}/models read /home/alice/.cache; user alice on "
            "host laptop-123; token=SECRET123 api_key: KEY456 password = pw; "
            "xrt 2.21.75 stays")
    out = diagnostics.redact_text(text, home=home, username="alice",
                                  hostname="laptop-123")
    for secret in ("/home/alice", "alice", "laptop-123",
                   "SECRET123", "KEY456", "pw"):
        assert secret not in out, (secret, out)
    assert "~" in out and "<user>" in out and "<hostname>" in out
    assert "<redacted>" in out and "xrt 2.21.75 stays" in out


def test_build_bundle_is_redacted_json_with_allowlisted_env(tmp_path):
    os_release = tmp_path / "os-release"
    os_release.write_text('ID=arch\nPRETTY_NAME="Arch Linux"\n', encoding="utf-8")
    env = {
        "XDNA_HOME": "/home/alice/.cache/xdna-npu",
        "XDNA_EMBED_MODEL": "minilm",
        "XDNA_EMBED_BACKEND": "cpu",
        "HF_TOKEN": "hf_secret_not_in_bundle",
        "AWS_SECRET_ACCESS_KEY": "also-not-included",
    }
    machine = FakeMachine(
        "/home/alice/project token=SECRET123 on laptop-123 for alice")
    bundle = diagnostics.build_bundle(
        machine=machine, env=env, home="/home/alice", username="alice",
        hostname="laptop-123", now="2026-12-27T00:00:00Z",
        os_release=str(os_release))
    assert bundle["schema"] == diagnostics.SCHEMA
    assert bundle["tool_version"] == __version__
    assert bundle["generated_at"] == "2026-12-27T00:00:00Z"
    assert bundle["distro"] == {"id": "arch", "pretty_name": "Arch Linux"}
    assert set(bundle["platform"]) >= {"system", "release", "machine", "python"}
    assert bundle["env"] == {
        "XDNA_HOME": "~/.cache/xdna-npu",
        "XDNA_EMBED_MODEL": "minilm",
        "XDNA_EMBED_BACKEND": "cpu",
    }
    rendered = diagnostics.render_bundle(bundle)
    for secret in ("/home/alice", "alice", "laptop-123", "SECRET123",
                   "hf_secret_not_in_bundle", "also-not-included"):
        assert secret not in rendered, secret
    assert json.loads(rendered) == bundle
    assert bundle["redaction"]["home"] == "~"


def test_diagnostics_cli_writes_and_prints_redacted_bundle(monkeypatch, capsys,
                                                           tmp_path):
    home = tmp_path / "home" / "alice"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USER", "alice")
    monkeypatch.setenv("LOGNAME", "alice")
    monkeypatch.setenv("XDNA_HOME", str(home / "cache"))
    monkeypatch.setenv("HF_TOKEN", "hf-very-secret")
    monkeypatch.setattr(diagnostics, "_default_hostname", lambda: "laptop-123")
    monkeypatch.setattr(diagnostics, "machine_report",
                        lambda: FakeMachine(f"{home}/artifact token=SECRET on laptop-123"))

    out = tmp_path / "bundle.json"
    rc = diagnostic_cli.main(["diagnostics", "--output", str(out)])
    assert rc == 0
    assert "wrote" in capsys.readouterr().out
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["schema"] == diagnostics.SCHEMA
    text = out.read_text(encoding="utf-8")
    for secret in (str(home), "alice", "laptop-123", "SECRET", "hf-very-secret"):
        assert secret not in text, secret

    rc = diagnostic_cli.main(["diagnostics"])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["schema"] == diagnostics.SCHEMA

    # unified CLI exposes the same command with --json accepted
    out2 = tmp_path / "bundle2.json"
    rc = unified.main(["--json", "diagnostics", "--output", str(out2)])
    assert rc == 0
    assert json.loads(out2.read_text(encoding="utf-8"))["schema"] == diagnostics.SCHEMA


def test_diagnostics_write_failure_is_an_actionable_error(monkeypatch, capsys,
                                                          tmp_path):
    monkeypatch.setattr(diagnostics, "machine_report", lambda: FakeMachine("ok"))
    target = tmp_path / "missing-dir" / "bundle.json"
    rc = diagnostic_cli.main(["diagnostics", "--output", str(target)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "cannot write diagnostics bundle" in err


def test_diagnostics_fallback_helpers_and_distro_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(diagnostics.Path, "home",
                        classmethod(lambda cls: (_ for _ in ()).throw(RuntimeError("no home"))))
    monkeypatch.setenv("HOME", "/fallback/home")
    assert diagnostics._default_home() == "/fallback/home"
    monkeypatch.setattr(diagnostics.socket, "gethostname",
                        lambda: (_ for _ in ()).throw(OSError("no hostname")))
    assert diagnostics._default_hostname() == ""
    assert diagnostics.redact_text(123) == 123
    assert diagnostics.redact_obj(5) == 5
    assert diagnostics.distro_info(str(tmp_path / "no-such-os-release")) == {}


def test_support_template_asks_for_the_redacted_bundle():
    text = TEMPLATE.read_text(encoding="utf-8")
    for needle in ("xdna diagnostics --output diagnostics.json", "redacted",
                   "home directory", "username", "hostname",
                   "Do not paste secrets"):
        assert needle in text, needle
