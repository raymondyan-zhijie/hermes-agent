"""Unit tests for kanban_attach(path=...) workspace confinement (F6, B6).

Covers the B6 hardening fixes:
  - sensitive path components are matched case-insensitively (.GIT / Secrets / .SSH)
  - expanded deny list (credentials.yaml, kubeconfig, token*, *.ovpn, *.kdbx)
  - hard-linked files inside the workspace are refused (cannot launder an external file)
  - traversal / outside absolute path / symlink escape / size cap / non-regular files
"""
from __future__ import annotations

import os
import types

import pytest

from tools import kanban_tools as kt


def _task(ws):
    return types.SimpleNamespace(id="t_attach_test", workspace_path=str(ws))


def _ws(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


def test_read_inside_workspace_ok(tmp_path):
    ws = _ws(tmp_path)
    (ws / "report.txt").write_bytes(b"hello attach")
    data, rel = kt._read_workspace_attachment(_task(ws), "report.txt", 1024)
    assert data == b"hello attach"
    assert rel == "report.txt"


def test_read_absolute_path_inside_workspace_ok(tmp_path):
    ws = _ws(tmp_path)
    f = ws / "abs.txt"
    f.write_bytes(b"abs")
    data, rel = kt._read_workspace_attachment(_task(ws), str(f), 1024)
    assert data == b"abs"
    assert rel == "abs.txt"


def test_traversal_rejected(tmp_path):
    ws = _ws(tmp_path)
    (tmp_path / "outside.txt").write_bytes(b"secret")
    with pytest.raises(Exception, match="traversal"):
        kt._read_workspace_attachment(_task(ws), "../outside.txt", 1024)


def test_absolute_path_outside_rejected(tmp_path):
    ws = _ws(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    with pytest.raises(Exception, match="escapes the task workspace"):
        kt._read_workspace_attachment(_task(ws), str(outside), 1024)


def test_symlink_escape_rejected(tmp_path):
    ws = _ws(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    (ws / "link.txt").symlink_to(outside)
    with pytest.raises(Exception, match="escapes the task workspace"):
        kt._read_workspace_attachment(_task(ws), "link.txt", 1024)


def test_size_cap_rejected(tmp_path):
    ws = _ws(tmp_path)
    (ws / "big.bin").write_bytes(b"1234567890")
    with pytest.raises(Exception, match="exceeds"):
        kt._read_workspace_attachment(_task(ws), "big.bin", 4)


def test_directory_rejected(tmp_path):
    ws = _ws(tmp_path)
    (ws / "subdir").mkdir()
    with pytest.raises(Exception, match="only regular files"):
        kt._read_workspace_attachment(_task(ws), "subdir", 1024)


def test_hardlink_rejected(tmp_path):
    ws = _ws(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    os.link(outside, ws / "hard.txt")
    with pytest.raises(Exception, match="hard-linked"):
        kt._read_workspace_attachment(_task(ws), "hard.txt", 1024)


@pytest.mark.parametrize("rel", [
    ".GIT/config",
    "Secrets/a.txt",
    ".SSH/id_ed25519",
    ".git/config",
    "auth.json",
    "credentials.yaml",
    "kubeconfig",
    "token.json",
    "tokens.txt",
    "vpn.ovpn",
    "vault.kdbx",
    "server.pem",
    "tls.key",
    ".ENV.local",
])
def test_sensitive_paths_refused_case_insensitive(rel):
    assert kt._attach_path_refused(rel), rel


@pytest.mark.parametrize("rel", [
    "docs/report.md",
    "artifacts/build.log",
    "tokenizer_notes.md",
    "summary.ovpn.txt",
])
def test_ordinary_paths_allowed(rel):
    assert kt._attach_path_refused(rel) is None, rel
