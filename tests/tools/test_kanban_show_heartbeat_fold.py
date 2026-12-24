"""Tests for heartbeat folding in kanban_show (read-side projection)."""

from __future__ import annotations

from types import SimpleNamespace

from tools import kanban_tools as kt


def _ev(kind, created_at, note="__missing__", run_id="run-1"):
    payload = None if note == "__missing__" else {"note": note}
    return SimpleNamespace(kind=kind, payload=payload, created_at=created_at, run_id=run_id)


def test_fold_collapses_heartbeats_and_keeps_transitions_in_order():
    events = [_ev("created", "t0")]
    events += [_ev("heartbeat", f"h{i:02d}", note=None) for i in range(40)]
    events += [_ev("claimed", "t1"), _ev("commented", "t2")]
    rows, summary = kt._fold_heartbeat_events(events)
    assert [r["kind"] for r in rows] == ["created", "claimed", "commented"]
    assert summary["count"] == 40
    assert summary["latest_note"] is None
    assert summary["first_at"] == "h00" and summary["last_at"] == "h39"
    assert summary["run_id"] == "run-1"


def test_fold_latest_note_from_latest_heartbeat():
    events = [_ev("heartbeat", "h1", note="old"), _ev("heartbeat", "h2", note="progress 50%")]
    rows, summary = kt._fold_heartbeat_events(events)
    assert rows == []
    assert summary["latest_note"] == "progress 50%"
    assert summary["count"] == 2


def test_fold_no_heartbeats_returns_original_rows_and_no_summary():
    events = [_ev("created", "t0"), _ev("commented", "t1")]
    rows, summary = kt._fold_heartbeat_events(events)
    assert summary is None
    assert rows == [kt._fields(e, kt._EVENT_FIELDS) for e in events]


def test_fold_keep_boundary_keeps_newest_non_heartbeats():
    events = [_ev("commented", f"c{i}") for i in range(205)]
    rows, summary = kt._fold_heartbeat_events(events, keep=200)
    assert summary is None
    assert len(rows) == 200
    assert rows[0]["created_at"] == "c5" and rows[-1]["created_at"] == "c204"


def test_show_schema_exposes_include_heartbeats():
    from tools.kanban_tools_schemas import KANBAN_SHOW_SCHEMA

    props = KANBAN_SHOW_SCHEMA["parameters"]["properties"]
    assert props["include_heartbeats"]["type"] == "boolean"
    assert props["include_heartbeats"].get("default") is False
