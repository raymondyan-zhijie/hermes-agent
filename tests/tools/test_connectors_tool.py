"""Behavior tests for manage_connections.

DI-callable idiom: a fake client injected through manage_connections'
seams; no module mocks, no network.
"""

import json
from unittest.mock import patch

import pytest

from tools.connectors.mcp_ops import build_mcp_status_rows
from tools.connectors.targets import parse_status_filter
from tools.connectors.tool import MANAGE_CONNECTIONS_SCHEMA, manage_connections


class FakeClient:
    def __init__(self):
        self.calls = []

    def list_connectors(self, **_):
        self.calls.append(("list",))
        return [
            {"connector": "gmail", "enabled": True, "connected": False},
            {"connector": "linear", "enabled": True, "connected": True},
        ]

    def connections(self, connectors, *, reinitiate=False):
        self.calls.append(("connections", tuple(connectors), reinitiate))
        return {
            "results": [
                {
                    "connector": c,
                    "status": "initiated",
                    "connect_url": f"https://connect.example/{c}",
                    "instruction": f"finish authorizing {c} in the browser",
                    "reinitiated": reinitiate,
                }
                for c in connectors
            ],
            "summary": {"total": len(connectors), "initiated": len(connectors)},
        }


def test_status_lists_and_filters_connectors():
    client = FakeClient()
    out = json.loads(
        manage_connections(
            {"action": "status", "connectors": ["GMAIL"]},
            client_factory=lambda: client,
        )
    )
    assert out["connectors"] == [
        {"connector": "gmail", "enabled": True, "connected": False}
    ]


class _SeparatorClient(FakeClient):
    def list_connectors(self, **_):
        return [
            {"connector": slug, "enabled": True, "connected": True}
            for slug in ("googledrive", "one_drive", "microsoft_teams", "business_central", "gmail")
        ]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("google drive", ["googledrive"]),
        ("onedrive", ["one_drive"]),
        ("one-drive", ["one_drive"]),
        ("Microsoft Teams", ["microsoft_teams"]),
        ("business-central", ["business_central"]),
        ("microsoft_teams", ["microsoft_teams"]),
        ("zzz", []),
    ],
)
def test_status_query_ignores_separators_and_case_in_connector_slugs(query, expected):
    out = json.loads(
        manage_connections(
            {"action": "status", "kind": "hosted", "query": query},
            client_factory=lambda: _SeparatorClient(),
        )
    )
    assert [r["connector"] for r in out["connectors"]] == expected


def test_status_query_made_only_of_separators_is_a_literal_match():
    out = json.loads(
        manage_connections(
            {"action": "status", "kind": "hosted", "query": "_"},
            client_factory=lambda: _SeparatorClient(),
        )
    )
    assert [r["connector"] for r in out["connectors"]] == ["one_drive", "microsoft_teams", "business_central"]


def test_mcp_status_query_ignores_separators_and_checks_fields_independently():
    rows = [
        {"name": "business-central", "transport": "http", "connected": True, "tools": 2},
        {"name": "ssh", "transport": "stdio", "connected": True, "tools": 1},
    ]
    with patch("tools.mcp.manager.get_mcp_status", return_value=rows), patch(
        "tools.connectors.mcp_ops._get_mcp_servers", return_value={r["name"]: {} for r in rows}
    ):
        for query, expected in [
            ("business central", ["business-central"]),
            ("business_central", ["business-central"]),
            ("businesscentral", ["business-central"]),
            ("business http", []),
            ("stdio", ["ssh"]),
        ]:
            out = build_mcp_status_rows([], parse_status_filter({"kind": "mcp", "query": query})[0])
            assert [r["name"] for r in out] == expected, query


def test_connect_without_connectors_is_a_usage_error():
    out = json.loads(
        manage_connections({"action": "connect"}, client_factory=FakeClient)
    )
    assert "requires 'connectors'" in out["error"]


def test_disconnect_is_refused_before_any_gateway_call():
    # De-authentication is user-only: the tool rejects it up front and the
    # gateway never hears about it.
    client = FakeClient()
    out = json.loads(
        manage_connections(
            {"action": "disconnect", "connectors": ["gmail"]},
            client_factory=lambda: client,
        )
    )
    assert "error" in out
    assert client.calls == []


def test_gateway_failure_is_a_model_actionable_error():
    def exploding():
        raise RuntimeError("gateway on fire")

    out = json.loads(
        manage_connections({"action": "status", "kind": "hosted"}, client_factory=exploding)
    )
    assert "connector gateway request failed" in out["error"]


def test_mcp_actions_belong_to_mcp_targets_only():
    enum = MANAGE_CONNECTIONS_SCHEMA["parameters"]["properties"]["action"]["enum"]
    assert {"install", "enable", "disable", "remove", "authorize"} <= set(enum)

    out = json.loads(manage_connections({"action": "enable", "connectors": ["linear"]}))
    assert "mcp" in out["error"] and "enable" in out["error"]

    out = json.loads(
        manage_connections({"action": "connect", "connectors": [{"name": "linear", "mcp": True}]})
    )
    assert "hosted-connector action" in out["error"]

    out = json.loads(manage_connections({"action": "uninstall", "connectors": ["gmail"]}))
    assert "action must be one of" in out["error"]


# ---------------------------------------------------------------------------
# blocking operations are never parallelized
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# reachability: a registered tool nobody enables is a tool nobody can call
# ---------------------------------------------------------------------------


def _session_tool_names(enabled_toolsets, *, connectors, disabled_toolsets=None):
    """Tool names a session would actually receive, through the real assembly.

    Skips the tool_search step so the assertion is about NAME resolution and
    check_fn, not about how many MCP servers the developer running the suite
    happens to have configured.
    """
    from tools.schemas import _compute_tool_definitions
    from tools.registry import invalidate_check_fn_cache

    with patch("tools.connectors.gateway.config.connectors_available",
               return_value=connectors):
        invalidate_check_fn_cache()
        try:
            defs = _compute_tool_definitions(
                enabled_toolsets=enabled_toolsets,
                disabled_toolsets=disabled_toolsets,
                quiet_mode=True,
                skip_tool_search_assembly=True,
            )
        finally:
            invalidate_check_fn_cache()
    return {d["function"]["name"] for d in defs}


def test_cli_session_gets_the_tool_outside_a_code_workspace(tmp_path, monkeypatch):
    """The path a plain `hermes` run takes: _get_platform_tools, no git cwd."""
    from tools.toolsets import _get_platform_tools

    monkeypatch.chdir(tmp_path)
    enabled = sorted(_get_platform_tools({}, "cli", include_default_mcp_servers=True))

    assert "connections" in enabled
    assert "manage_connections" in _session_tool_names(enabled, connectors=True)


def test_tui_and_desktop_sessions_get_the_tool(monkeypatch):
    """The path the TUI/desktop gateway takes to build its selection."""
    from tui_gateway.server import _load_enabled_toolsets

    monkeypatch.delenv("HERMES_TUI_TOOLSETS", raising=False)
    for platform in ("tui", "desktop"):
        selection = _load_enabled_toolsets(platform)
        names = _session_tool_names(selection, connectors=True)
        assert "manage_connections" in names, platform


def test_focus_mode_coding_posture_gets_the_tool(monkeypatch):
    """An engineer pinned to the coding posture still sees their accounts."""
    from pathlib import Path

    from agent.coding_context import coding_selection

    repo = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(repo)
    selection = coding_selection(
        platform="cli", cwd=str(repo), config={"agent": {"coding_context": "focus"}}
    )
    assert selection == ["coding"]  # posture collapse still collapses
    assert "manage_connections" in _session_tool_names(selection, connectors=True)


def test_oss_session_without_portal_still_receives_manage_connections_for_mcp(tmp_path, monkeypatch):
    from tools.toolsets import _get_platform_tools
    from tools.registry import registry
    from tui_gateway.server import _load_enabled_toolsets

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HERMES_TUI_TOOLSETS", raising=False)
    selections = [
        sorted(_get_platform_tools({}, "cli", include_default_mcp_servers=True)),
        _load_enabled_toolsets("tui"),
        _load_enabled_toolsets("desktop"),
        ["coding"],
    ]
    for selection in selections:
        assert "manage_connections" in _session_tool_names(selection, connectors=False), selection

    with patch("tools.connectors.gateway.config.connectors_available", return_value=False):
        status = json.loads(registry.dispatch("manage_connections", {"action": "status"}))
        assert status["hosted_available"] is False
        assert isinstance(status["mcp_servers"], list)
        hosted_only = json.loads(registry.dispatch("manage_connections", {"action": "connect", "connectors": ["gmail"]}))
        assert "not available in this session" in hosted_only["error"]


def test_operator_can_still_turn_it_off(tmp_path, monkeypatch):
    """`agent.disabled_toolsets: [connections]` wins; a bundle name does not.

    The name is added before the disabled subtraction, so the toolset behaves
    like any other. Naming a platform composite instead must NOT strip it —
    that branch preserves core tools on purpose (#33924).
    """
    from tools.toolsets import _get_platform_tools

    monkeypatch.chdir(tmp_path)
    enabled = sorted(_get_platform_tools({}, "cli", include_default_mcp_servers=True))

    assert "manage_connections" not in _session_tool_names(
        enabled, connectors=True, disabled_toolsets=["connections"]
    )
    assert "manage_connections" in _session_tool_names(
        enabled, connectors=True, disabled_toolsets=["hermes-cli"]
    )


def test_tool_is_never_deferrable():
    from tools.deferral import is_deferrable_tool_name

    # Core names short-circuit before the toolset check, so listing
    # "connections" in _DIRECT_SURFACE_TOOLSETS would be redundant.
    assert is_deferrable_tool_name("manage_connections") is False


# ─────────────────────────────────────────────────────────────────────────────
# mcp-lazy-status-semantics-20261229: lifecycle_state + B-rec manage_connections
# ─────────────────────────────────────────────────────────────────────────────

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from tools.connectors.targets import STATUS_STATES, StatusFilter
from tools.mcp import manager as mcp_manager
from tools.mcp import models as mcp_models
from tools.mcp.connection import MCPServerTask, _RetryBudget
from tools.mcp.errors import _classify_mcp_failure

FIVE_TOOLS = [f"tool_{i}" for i in range(5)]


@pytest.fixture
def clean_runtime_store(monkeypatch):
    store = mcp_models.get_runtime_store()
    monkeypatch.setattr(store, "servers", {})
    monkeypatch.setattr(store, "connecting", set())
    monkeypatch.setattr(store, "connect_errors", {})
    monkeypatch.setattr(store, "lazy_configs", {})
    monkeypatch.setattr(store, "lazy_tool_names", {})
    monkeypatch.setattr(mcp_manager._models, "_server_visible_in_scope", lambda *a, **k: True)
    monkeypatch.setattr(mcp_manager, "_key_visible_in_scope", lambda *a, **k: True, raising=False)
    return store


def _build_status_rows_for(cfg: dict, names=()):
    with patch("tools.connectors.mcp_ops._get_mcp_servers", return_value={"perplexity": cfg}), patch(
        "tools.connectors.mcp_ops.read_raw_config_readonly", return_value={"mcp_servers": {"perplexity": cfg}}
    ):
        flt = parse_status_filter({"kind": "mcp"})[0]
        return build_mcp_status_rows(list(names), flt)


def test_status_enum_unchanged_and_schema_prompt_pins():
    assert STATUS_STATES == ("connected", "needs_auth", "disabled", "error", "not_connected")
    assert "never connects" in MANAGE_CONNECTIONS_SCHEMA["description"]
    assert "lifecycle_state" in MANAGE_CONNECTIONS_SCHEMA["description"]


def test_idle_lazy_recycled_maps_to_connected_and_preserves_manager_legacy_fields(clean_runtime_store, monkeypatch):
    cfg = {"command": "/bin/true", "lazy": True, "idle_timeout_seconds": 3600}
    task = MCPServerTask("perplexity")
    task._config = cfg
    task._registered_tool_names = list(FIVE_TOOLS)
    task._ever_connected = True
    task.session = object()
    task._mark_lifecycle_started()
    task._mark_stdio_recycled("idle_timeout_seconds")
    assert task.session is None and task._last_recycled_at is not None

    clean_runtime_store.servers["perplexity"] = task
    # Guard against any network/process side effect on the status path.
    monkeypatch.setattr(MCPServerTask, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("connect called")))
    monkeypatch.setattr("tools.mcp.schema.get_cached_entry", lambda *a, **k: {"tools": [{} for _ in FIVE_TOOLS]})

    raw = mcp_manager.get_mcp_status(configured={"perplexity": cfg})
    assert len(raw) == 1
    r0 = raw[0]
    # Legacy keys untouched for banner / picker / mcp_startup:
    assert r0["status"] == "configured" and r0["connected"] is False and r0["tools"] == 0
    assert r0["lifecycle_state"] == "idle_lazy" and r0["live_session"] is False and r0["live_tool_count"] == 0
    assert r0["registered_tool_count"] == 5 and r0["recycle_reason"] == "idle_timeout_seconds"
    assert r0["idle_since"] == r0["last_recycled_at"] and r0["idle_seconds"] is not None

    out = _build_status_rows_for(cfg)
    assert len(out) == 1
    row = out[0]
    assert row["state"] == "connected" and row["tool_count"] == 5
    assert row["lifecycle_state"] == "idle_lazy" and row["live_session"] is False and row["live_tool_count"] == 0
    assert row["cached_tool_count"] == 5 and row["reconnectable"] is True and row["auto_wakes_on_call"] is True
    assert row["lazy"] is True and "call_hint" in row
    assert "lifecycle_hint" not in row

    # Filter behavior: hits state=connected, excluded by state=not_connected.
    flt_conn = parse_status_filter({"kind": "mcp", "state": "connected"})[0]
    flt_nc = parse_status_filter({"kind": "mcp", "state": "not_connected"})[0]
    with patch("tools.connectors.mcp_ops._get_mcp_servers", return_value={"perplexity": cfg}), patch(
        "tools.connectors.mcp_ops.read_raw_config_readonly", return_value={"mcp_servers": {"perplexity": cfg}}
    ):
        assert len(build_mcp_status_rows([], flt_conn)) == 1
        assert build_mcp_status_rows([], flt_nc) == []


def test_three_states_distinction_and_non_lazy_recycled(clean_runtime_store, monkeypatch):
    monkeypatch.setattr("tools.mcp.schema.get_cached_entry", lambda *a, **k: None)
    # lazy_unspawned: server=None, key in lazy_configs + lazy_tool_names
    lazy_cfg = {"command": "/bin/true", "lazy": True}
    clean_runtime_store.lazy_configs["perplexity"] = lazy_cfg
    clean_runtime_store.lazy_tool_names["perplexity"] = list(FIVE_TOOLS)
    out = _build_status_rows_for(lazy_cfg)
    row = out[0]
    assert row["lifecycle_state"] == "lazy_unspawned" and row["state"] == "connected"
    assert row["lazy"] is True and row["reconnectable"] is True and row["auto_wakes_on_call"] is True
    assert row["registered_tool_count"] == 5 and row["live_session"] is False

    # unstarted non-lazy: server=None, lazy absent
    plain_cfg = {"command": "/bin/true"}
    clean_runtime_store.lazy_configs.clear()
    clean_runtime_store.lazy_tool_names.clear()
    out2 = _build_status_rows_for(plain_cfg)
    row2 = out2[0]
    assert row2["lifecycle_state"] == "unstarted" and row2["state"] == "not_connected"
    assert row2["lazy"] is False and row2["auto_wakes_on_call"] is False and row2["reconnectable"] is False
    assert row2["state_reason"] == "configured_not_started"
    assert "lifecycle_hint" not in row2

    # lazy connecting (not yet spawned, in connecting set) gets P0-2 lifecycle_hint
    clean_runtime_store.connecting.add(mcp_manager._server_key("perplexity"))
    out_lazy_conn = _build_status_rows_for(lazy_cfg)
    assert out_lazy_conn[0]["state"] == "not_connected" and "lifecycle_hint" in out_lazy_conn[0]
    clean_runtime_store.connecting.clear()

    # non-lazy idle_timeout recycled -> idle_lazy with lazy=False, reconnectable=True
    nl_task = MCPServerTask("perplexity")
    nl_task._config = plain_cfg
    nl_task._registered_tool_names = list(FIVE_TOOLS)
    nl_task._mark_stdio_recycled("idle_timeout_seconds")
    clean_runtime_store.servers["perplexity"] = nl_task
    out3 = _build_status_rows_for(plain_cfg)
    assert out3[0]["lifecycle_state"] == "idle_lazy" and out3[0]["lazy"] is False
    assert out3[0]["reconnectable"] is True and out3[0]["state"] == "connected"


@pytest.mark.asyncio
async def test_recycled_wake_reconnect_and_permanent_or_transient_failure(clean_runtime_store, monkeypatch):
    monkeypatch.setattr("tools.mcp.schema.get_cached_entry", lambda *a, **k: None)
    cfg = {"command": "/bin/nonexistent-mcp-binary", "lazy": True}
    task = MCPServerTask("perplexity")
    task._config = cfg
    task._registered_tool_names = list(FIVE_TOOLS)
    task._mark_stdio_recycled("idle_timeout_seconds")
    clean_runtime_store.servers["perplexity"] = task

    # Simulate wake attempt in progress over recycled session -> reconnecting/lazy_wake_reconnecting
    task._in_connect_attempt = True
    out_wake = _build_status_rows_for(cfg)
    assert out_wake[0]["lifecycle_state"] == "reconnecting" and out_wake[0]["state_reason"] == "lazy_wake_reconnecting"
    assert out_wake[0]["state"] == "not_connected"
    task._in_connect_attempt = False

    # Simulate real lazy reconnect success -> live
    task.session = SimpleNamespace(_closed=False)
    task._mark_lifecycle_started()
    task._ever_connected = True
    out_live = _build_status_rows_for(cfg)
    assert out_live[0]["lifecycle_state"] == "live" and out_live[0]["live_session"] is True
    assert out_live[0]["recycle_reason"] is None and out_live[0]["recycle_reason"] is None
    assert out_live[0]["state"] == "connected" and out_live[0]["live_tool_count"] == 5

    # Permanent initial failure via real error classifier (FileNotFoundError -> 'permanent')
    clean_runtime_store.servers.clear()
    ptask = MCPServerTask("perplexity")
    ptask._config = cfg
    exc = FileNotFoundError(2, "No such file or directory")
    assert _classify_mcp_failure(exc) == "permanent"
    ptask._publish_error = lambda e: None  # isolate from asyncio state side effects outside loop
    budget = _RetryBudget()
    ptask._wait_for_reconnect_or_shutdown = AsyncMock(return_value="shutdown")
    await ptask._on_initial_connect_error(exc, exc, "permanent", budget)
    assert ptask._park_reason and "permanent" in ptask._park_reason
    clean_runtime_store.servers["perplexity"] = ptask
    # Real get_mcp_status error source for permanent connect_errors:
    clean_runtime_store.connect_errors["perplexity"] = "No such file or directory"
    out_perm = _build_status_rows_for(cfg)
    assert out_perm[0]["lifecycle_state"] == "permanent_error"
    assert out_perm[0]["state"] == "error" and out_perm[0]["error"] and out_perm[0].get("next_action") != "enable"
    assert out_perm[0]["reconnectable"] is False and out_perm[0]["auto_wakes_on_call"] is False

    # Non-lazy session loss with _ever_connected=True, no error/park -> reconnecting backoff
    t2 = MCPServerTask("perplexity")
    t2._config = {"command": "/bin/true"}
    t2._ever_connected = True
    clean_runtime_store.servers["perplexity"] = t2
    clean_runtime_store.connect_errors.clear()
    out_backoff = _build_status_rows_for({"command": "/bin/true"})
    assert out_backoff[0]["lifecycle_state"] == "reconnecting"
    assert out_backoff[0]["state_reason"] == "session_lost_reconnect_backoff" and out_backoff[0]["state"] == "not_connected"

    # Transient park: _park_reason non-permanent, no connect_errors -> failed + state=not_connected
    t2._park_reason = "from parked state"
    out_tpark = _build_status_rows_for({"command": "/bin/true"})
    assert out_tpark[0]["lifecycle_state"] == "failed" and out_tpark[0]["state"] == "not_connected"
    # Transient failed WITH error -> state=error (legacy rule preserved)
    clean_runtime_store.connect_errors["perplexity"] = "connection refused"
    out_tferr = _build_status_rows_for({"command": "/bin/true"})
    assert out_tferr[0]["lifecycle_state"] == "failed" and out_tferr[0]["state"] == "error"


def test_manual_disabled_and_needs_auth_and_permanent_park_without_connect_error(clean_runtime_store, monkeypatch):
    monkeypatch.setattr("tools.mcp.schema.get_cached_entry", lambda *a, **k: None)
    # disabled
    dcfg = {"command": "/bin/true", "enabled": False, "lazy": True}
    task = MCPServerTask("perplexity")
    task._registered_tool_names = list(FIVE_TOOLS)
    task._mark_stdio_recycled("idle_timeout_seconds")
    clean_runtime_store.servers["perplexity"] = task
    row = _build_status_rows_for(dcfg)[0]
    assert row["state"] == "disabled" and row["lifecycle_state"] == "disabled"
    assert row["next_action"] == "enable" and row["reconnectable"] is False and row["tool_count"] == 0

    # needs_auth
    acfg = {"url": "https://example.invalid/mcp", "lazy": True}
    atask = MCPServerTask("perplexity")
    atask._config = acfg
    atask._auth_park = ("store", "stamp")
    clean_runtime_store.servers["perplexity"] = atask
    arow = _build_status_rows_for(acfg)[0]
    assert arow["state"] == "needs_auth" and arow["lifecycle_state"] == "needs_auth" and arow["reconnectable"] is False

    # Permanent park after proven session WITHOUT connect_errors -> error with non-empty summary
    ptask = MCPServerTask("perplexity")
    ptask._config = acfg
    ptask._ever_connected = True
    ptask._park_reason = "from parked state (permanent error)"
    clean_runtime_store.servers["perplexity"] = ptask
    prow = _build_status_rows_for(acfg)[0]
    assert prow["lifecycle_state"] == "permanent_error" and prow["state"] == "error" and prow["error"]
    assert prow["reconnectable"] is False and prow["auto_wakes_on_call"] is False


def test_p0_2_lifecycle_hint_and_legacy_fallback():
    # Legacy rows WITHOUT lifecycle_state keep exact legacy mapping and gain P0-2 hint only for lazy.
    legacy_rows = [
        {"name": "l1", "transport": "stdio", "status": "configured", "connected": False, "tools": 0},
        {"name": "e1", "transport": "stdio", "status": "configured", "connected": False, "tools": 0},
        {"name": "c1", "transport": "stdio", "status": "connected", "connected": True, "tools": 2},
        {"name": "d1", "transport": "stdio", "status": "disabled", "connected": False, "tools": 0, "disabled": True},
    ]
    with patch("tools.mcp.manager.get_mcp_status", return_value=legacy_rows), patch(
        "tools.connectors.mcp_ops._get_mcp_servers",
        return_value={"l1": {"lazy": True}, "e1": {"lazy": False}, "c1": {"lazy": True}, "d1": {"lazy": True}},
    ), patch("tools.connectors.mcp_ops.read_raw_config_readonly", return_value={}):
        out = build_mcp_status_rows([], parse_status_filter({"kind": "mcp"})[0])
    by_name = {r["name"]: r for r in out}
    assert by_name["l1"]["state"] == "not_connected" and "lifecycle_hint" in by_name["l1"]
    assert "lifecycle_hint" not in by_name["e1"]
    assert "lifecycle_hint" not in by_name["c1"] and by_name["c1"]["state"] == "connected"
    assert "lifecycle_hint" not in by_name["d1"] and by_name["d1"]["state"] == "disabled"


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["-32601 Method not found", "-32600 Unsupported protocol version: 2026-07-28"])
async def test_protocol_discover_fallback_initialize_success(message):
    task = MCPServerTask("perplexity")
    task._config = {"command": "/bin/true", "protocol": "auto"}
    sentinel = object()
    session = SimpleNamespace(discover=AsyncMock(side_effect=RuntimeError(message)), initialize=AsyncMock(return_value=sentinel))
    result = await task._negotiate_session(session, 5.0)
    assert result is sentinel and session.discover.await_count == 1 and session.initialize.await_count == 1
    task.session = sentinel
    task._registered_tool_names = list(FIVE_TOOLS)
    lc = mcp_manager._lifecycle_fields_for_row("perplexity", {"lazy": True}, server=task, enabled=True, status="connected", live=True)
    assert lc["lifecycle_state"] == "live" and lc["recycle_reason"] is None

    # TimeoutError must NOT fall back to initialize.
    session2 = SimpleNamespace(discover=AsyncMock(side_effect=asyncio.TimeoutError()), initialize=AsyncMock(return_value=sentinel))
    with pytest.raises(asyncio.TimeoutError):
        await task._negotiate_session(session2, 5.0)
    assert session2.initialize.await_count == 0

    # Fallback initialize ordinary failure propagates as-is.
    boom = RuntimeError("initialize failed hard")
    session3 = SimpleNamespace(discover=AsyncMock(side_effect=RuntimeError("-32601 Method not found")), initialize=AsyncMock(side_effect=boom))
    with pytest.raises(RuntimeError, match="initialize failed hard"):
        await task._negotiate_session(session3, 5.0)


def test_banner_does_not_render_idle_lazy_as_failed(clean_runtime_store, monkeypatch):
    from hermes_cli import banner

    monkeypatch.setattr("tools.mcp.schema.get_cached_entry", lambda *a, **k: None)
    cfg = {"command": "/bin/true", "lazy": True}
    task = MCPServerTask("perplexity")
    task._registered_tool_names = list(FIVE_TOOLS)
    task._mark_stdio_recycled("idle_timeout_seconds")
    clean_runtime_store.servers["perplexity"] = task
    row = mcp_manager.get_mcp_status(configured={"perplexity": cfg})[0]
    line = banner._mcp_server_line(row, dim="dim", text="white")
    assert "could not connect" not in line and "[red]" not in line and "configured" in line
