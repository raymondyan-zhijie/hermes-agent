"""Running-process checkpoint persistence and PID-safe recovery."""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

import hermes_constants
from agent.redact import redact_sensitive_text
from agent.runtime_scope import bind_state, scope_for_profile
from gateway.systemd_scope import _stop_systemd_unit
from hermes_cli.active_sessions import _FileLock
from session_keys import profile_from_session_key
from utils import atomic_json_write

logger = logging.getLogger("terminal_backends.process_registry")


class ProcessCheckpointMixin:
    def _detached_host_fate(self, pid: Optional[int], expected_start: Optional[int]) -> str:
        """Subclass supplies the live PID decision. See ProcessRegistry."""
        raise NotImplementedError

    # ----- Checkpoint (crash recovery) -----

    def _write_checkpoint(self, extra_entries: Optional[list[dict[str, Any]]] = None):
        """Write running process metadata to the checkpoint file atomically."""
        from terminal_backends.process_registry import _checkpoint_path, _CHECKPOINT_FIELDS
        from terminal_backends.hosted_scope import hosted_scope

        # A hosted caller only changes its own agent's records, which are never persisted here, so
        # it has no host change to write: it neither takes the lock nor rewrites this host's file.
        if hosted_scope() is not None:
            return
        from agent.runtime_session_store import is_worker_process
        # Every interpreter on the home writes this file; ``hermes update --force`` sweeps only what
        # the gateway it killed owns (update_cmd_force_stop): a managed worker's jobs are its owner's.
        owner_pid = os.getppid() if is_worker_process() else os.getpid()  # windows-footgun: ok — getppid exists on Windows
        try:
            with self._lock:
                entries = []
                for s in self._running.values():
                    # A hosted agent's process is not this host's to persist: its record (command,
                    # cwd, owner) stays in memory, whoever triggers the write (scoped or not).
                    if s.exited or s.sandbox_key:
                        continue
                    # Backfill the start time so recovery can detect PID recycling
                    # even for sessions spawned before this field existed.
                    if s.host_start_time is None and s.pid_scope == "host" and s.pid:
                        s.host_start_time = self._safe_host_start_time(s.pid)
                    entry = {"session_id": s.id, **{f: getattr(s, f) for f in _CHECKPOINT_FIELDS}}
                    # Redact inline credentials before persisting (~/.hermes/processes.json).
                    # Recovery uses command only for display (adoption re-validates the
                    # PID, never re-runs it), so masking is lossless.
                    # See #77484.
                    entry["command"] = redact_sensitive_text(s.command, code_file=True)
                    entry["owner_task_id"] = s.owner_task_id or s.task_id
                    entry["owner_pid"] = owner_pid
                    entries.append(entry)
                if extra_entries:
                    tracked_ids = {item.get("session_id") for item in entries}
                    entries.extend(item for item in extra_entries if item.get("session_id") not in tracked_ids)
                known = {*self._running, *self._finished}
                # Group by OWNING profile -- never by the ambient HERMES_HOME at write time:
                # each profile's file holds only its own entries (P1-e).
                # Resolve to PATHS before writing: two entries can resolve to the same file
                # (a stale profile name falls back to this scope's own checkpoint), and writing
                # that file twice would let the second group clobber the first.
                # Snapshot -> resolve -> write -> reset all happen under ONE lock on purpose: with
                # the writes (and the [] resets) outside it, a second thread's snapshot taken
                # before a process exited could reset the just-written file to [] and silently
                # drop a live entry.
                by_path: dict[Any, list[dict[str, Any]]] = {}
                for entry in entries:
                    path = checkpoint_path_for_profile(profile_from_entry(entry))
                    by_path.setdefault(path, []).append(entry)
                # This scope's own file is ALWAYS written, even with zero entries: it must mirror
                # the live registry, so "everything exited" has to land as [] rather than leaving
                # the previous snapshot's ghost rows in place forever (the pre-grouping code
                # rewrote the file unconditionally, which is what kept that invariant).
                by_path.setdefault(_checkpoint_path(), [])
                # setdefault keeps the mixin usable standalone (unit tests build it directly)
                written_paths = self.__dict__.setdefault("_ckpt_files_written", set())
                written: set = set()
                for path, items in by_path.items():
                    if self._merge_checkpoint_file(path, items, known):
                        written.add(path)
                        written_paths.add(path)
                # A profile whose last process exited must go back to [] -- otherwise its
                # file keeps ghost rows forever.  Only files this instance wrote are
                # reset, so unrelated profiles are never touched. The reset goes through the
                # merge as well: a bare [] would erase the handoffs the merge just preserved.
                for path in list(written_paths):
                    if path not in written:
                        if self._merge_checkpoint_file(path, [], known):
                            written_paths.discard(path)
        except Exception as e:
            logger.debug("Failed to write checkpoint file: %s", e, exc_info=True)

    def _merge_checkpoint_file(self, path, entries, known) -> bool:
        """Write *path* from *entries*, keeping the handoffs on disk this registry never tracked
        (upstream 92fec1607b0), and report whether the file was written.

        ``_foreign_handoffs`` -> ``adoptable_log`` resolves the output directory from the LIVE
        HERMES_HOME, so a target that is not this scope's own file is merged under ITS home's
        scope -- otherwise every handoff that profile owns is judged foreign to it and deleted
        by the very write meant to preserve it."""
        path = Path(path)
        token = None
        try:
            if path.parent != hermes_constants.get_hermes_home():
                # Bind a scope, never the legacy setter (code-health HX016). This merge needs the
                # target home's PATHS only -- ``adoptable_log`` -> ``output_dir()`` reads the live
                # home -- so it binds less on purpose: no secret scope and no terminal policy for a
                # profile whose files this write never consults (a checkpoint write must not read
                # another profile's ``.env`` or hydrate its secret sources).
                token = bind_state(scope_for_profile(path.parent), secrets={}, terminal=False)
            with _FileLock(path.with_name(path.name + ".lock")):
                merged = [*entries]
                seen = {item.get("session_id") for item in merged}
                merged.extend(item for item in self._foreign_handoffs(path, known)
                              if item.get("session_id") not in seen)
                atomic_json_write(path, merged)
            return True
        except Exception:
            # One unwritable path (a stale profile home, a read-only mount) must not
            # abort the rest: the profiles later in this batch would lose their
            # checkpoint too and come back orphaned after a restart (that is exactly
            # what a single bogus ``profiles/<name>`` path used to do).
            logger.warning(
                "Failed to write checkpoint to %s (%d entries)", path, len(entries),
                exc_info=True)
            return False
        finally:
            if token is not None:
                token.reset()

    def _foreign_handoffs(self, path, known) -> list[dict[str, Any]]:
        """On-disk worker handoffs this registry never tracked whose log still decides an outcome:
        the process is alive (same start time) or its recorded exit is waiting to be read."""
        from pathlib import Path
        from terminal_backends.process_registry_output_log import _exit_path, adoptable_log
        try:
            on_disk = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return []
        return [entry for entry in on_disk if isinstance(entry, dict) and entry.get("session_id") not in known
                and (log := adoptable_log(entry.get("output_log"))) and Path(log).exists()
                and (_exit_path(log).exists() or self._detached_host_fate(
                    entry.get("pid"), entry.get("host_start_time")) == "running")]

    def recover_from_checkpoint(self) -> int:
        """On gateway startup, probe PIDs from the checkpoint file; returns how many
        were recovered as detached sessions."""
        from terminal_backends.process_registry import (
            ProcessSession, _CHECKPOINT_FIELDS, _checkpoint_path,
            _CHECKPOINT_DEFAULTS, _WATCHER_ROUTE_KEYS,
        )
        from terminal_backends.process_registry_output_log import adoptable_log

        # This host adopts what a crashed predecessor left running, so the jobs it starts must
        # survive its own crash for the next one: they stay out of the owner-death supervisor.
        self._jobs_outlive_host = True
        checkpoint_path = _checkpoint_path()
        if not checkpoint_path.exists():
            return 0
        try:
            entries = json.loads(checkpoint_path.read_text(encoding="utf-8-sig"))
        except Exception:
            return 0
        recovered = 0
        unresolved_scope_entries: list[dict[str, Any]] = []
        for entry in entries:
            pid, pid_scope = entry.get("pid"), entry.get("pid_scope", "host")
            if not pid:
                continue
            # The registry is process-global, so every profile's checkpoint carries every live
            # process; a multiplexer recovering several homes must adopt each session once.
            with self._lock:
                already_tracked = entry.get("session_id") in self._running
            if already_tracked:
                continue
            if pid_scope != "host":  # in-sandbox PIDs mean nothing once the env handle is gone
                logger.info(
                    "Skipping recovery for non-host process: %s (pid=%s, scope=%s)",
                    entry.get("command", "unknown")[:60], pid, pid_scope)
                continue
            # Alive and still ours: re-attach. A start-time probe that cannot
            # be read is not proof the PID was reused — dropping it would leave
            # a live child unsupervised, and marking it exited would invent a
            # completion. A positive mismatch means the number was recycled:
            # do not adopt it and do not signal it.
            fate = self._detached_host_fate(pid, entry.get("host_start_time"))
            # A worker spawn's output log and recorded exit outlive both the spawner and the PID,
            # so its reader decides the outcome (a recycled PID is never signalled: fate != running).
            log = adoptable_log(entry.get("output_log"))
            if log:
                fate = "running"
            if fate == "reused":
                logger.info(
                    "Not recovering session %s: pid %d is alive but its "
                    "start time no longer matches — PID was recycled onto "
                    "an unrelated process; refusing to adopt or signal it.",
                    entry.get("session_id", "?"), pid)
                continue
            if fate != "running":
                systemd_unit = entry.get("systemd_unit", "")
                if systemd_unit and not _stop_systemd_unit(systemd_unit):
                    logger.warning(
                        "Could not reap persisted scope %s for dead wrapper pid %s; "
                        "retaining checkpoint entry for the next startup",
                        systemd_unit, pid)
                    unresolved_scope_entries.append(entry)
                continue
            fields = {f: entry.get(f, _CHECKPOINT_DEFAULTS[f]) for f in _CHECKPOINT_FIELDS}
            fields.update(
                command=entry.get("command", "unknown"),
                owner_task_id=entry.get("owner_task_id", "") or entry.get("task_id", ""),
                started_at=entry.get("started_at", time.time()), sandbox_key=entry.get("sandbox_key", ""))
            # detached: no Popen handle, but can report status + kill; a worker spawn's output log
            # (and recorded exit) outlives its spawner, so tail it from the start.
            fields["output_log"] = log
            session = ProcessSession(id=entry["session_id"], detached=True, **fields)
            if session.output_log:
                self._track_started(session, self._log_reader_loop, f"proc-log-reader-{session.id}")
            else:
                with self._lock:
                    self._running[session.id] = session
            recovered += 1
            logger.info("Recovered detached process: %s (pid=%d)", session.command[:60], pid)
            # Re-enqueue watcher so gateway can resume notifications
            if session.watcher_interval > 0:
                self.pending_watchers.append({
                    "session_id": session.id,
                    "check_interval": session.watcher_interval,
                    "session_key": session.session_key,
                    **{key: getattr(session, f"watcher_{key}") for key in _WATCHER_ROUTE_KEYS},
                    "notify_on_complete": session.notify_on_complete,
                    "parent_session_id": session.parent_session_id,
                })
        self._write_checkpoint(extra_entries=unresolved_scope_entries)
        return recovered



def profile_from_entry(entry: dict[str, Any]) -> str:
    """Owning profile of a checkpoint entry: explicit field -> task_id/session_key -> "" (ambient).

    The multiplexed gateway serves every profile from ONE process, so the ambient
    ``HERMES_HOME`` at write time is NOT the owning profile of a tracked process
    (P1-e: a default-profile background process was persisted into
    ``profiles/design/processes.json``).  The spawn-time session profile is the
    truth; the task id is the fallback for entries written before the field existed.
    """
    v = str(entry.get("profile") or "").strip()
    if v:
        return v
    for key in ("owner_task_id", "task_id", "session_key"):
        raw = str(entry.get(key) or "").strip()
        raw = raw.removeprefix("session:")  # task ids may carry the lineage prefix
        # The native parser owns the ``main`` -> ``default`` / ``main~`` -> ``main`` mapping:
        # NEVER return the raw namespace (an invented "main" directory loses the entry).
        profile = profile_from_session_key(raw)
        if profile:
            return profile
    return ""


def _is_install_home(home: Path, root: Path) -> bool:
    """Is *home* the install root itself or one of its named-profile homes?

    Exactly the homes the owner router can name (``get_profile_dir`` -> ``<root>/profiles/<name>``).
    Anything else -- a home override, a patched ``_checkpoint_path``, a sandbox tree, even one that
    happens to sit inside the install -- is a redirected scope that must not write the install
    root. Compared resolved, so a symlinked spelling cannot smuggle a foreign tree past the check.
    """
    try:
        resolved, root_resolved = home.resolve(), root.resolve()
    except OSError:
        return False
    if resolved == root_resolved:
        return True
    return resolved.parent.name == "profiles" and resolved.parent.parent == root_resolved


def checkpoint_path_for_profile(profile: str) -> Path:
    """``processes.json`` owned by *profile*.

    ``""`` -> this scope's authoritative ``_checkpoint_path()`` (the pre-existing behaviour: an
    entry with no owner information belongs to whoever is writing it, and tests/CLI runs may
    redirect ``CHECKPOINT_PATH``).  ``"default"`` -> the ROOT home's file, because the default
    profile IS the launch home even when this process is serving another profile.  A named
    profile -> its own home's file, but ONLY when that home exists:
    ``atomic_json_write`` -> ``mkdir_under_hermes_home`` REFUSES a missing named-profile home
    with ``FileNotFoundError`` (it asserts before mkdir), and that exception aborts the whole
    checkpoint write -- every profile later in the batch silently loses its file.  A stale name
    therefore degrades to this scope's checkpoint instead of aborting.

    Every owner-routed path is relative to the install ROOT, which is only this scope's business
    while this scope's own checkpoint lives in that install (the root itself or one of its
    ``profiles/<name>`` homes): a redirected scope (home override, patched ``_checkpoint_path``,
    sandbox) degrades to its own file instead of writing the real root -- a default-profile entry
    used to land in the real ``~/.hermes/processes.json`` that way, and the last-process reset
    could then empty it.
    """
    from terminal_backends.process_registry import _checkpoint_path  # health: allow PLC0415 -- process_registry imports this module at module top (real cycle), and callers patch that module attribute per scope
    own = _checkpoint_path()
    if not profile:
        return own
    root = hermes_constants.get_default_hermes_root()
    if not _is_install_home(own.parent, root):
        logger.warning(
            "Checkpoint entry claims profile %r but this scope's checkpoint (%s) is not a home of "
            "the install root %s; keeping it in this scope's own checkpoint instead of writing there",
            profile, own, root)
        return own
    if profile == "default":
        return root / "processes.json"
    try:
        from hermes_cli.profiles import get_profile_dir  # health: allow PLC0415 -- an unimportable profiles module must degrade this one entry here, never at import time (it also validates the id; imports no tools)
        home = get_profile_dir(profile)
    except Exception:
        logger.warning(
            "Checkpoint entry claims profile %r that does not resolve; keeping it in this "
            "scope's own checkpoint instead", profile, exc_info=True)
        return own
    # Native liveness (dir + identity + not tombstoned) is stricter than a bare is_dir():
    # a deleted profile never receives processes.json again, matching its never-revive rule.
    if not hermes_constants.named_profile_is_live(home):
        logger.warning(
            "Checkpoint entry claims profile %r whose home is not live (missing or deleted); "
            "keeping it in this scope's own checkpoint instead of creating %s", profile, home)
        return own
    return home / "processes.json"

