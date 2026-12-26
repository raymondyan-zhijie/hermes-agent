"""A whole-document config writer must not invert the config lock order, and must not drop a
key another writer lands between its read and its replace.

``save_config`` and ``patch_keys`` take ``_CONFIG_LOCK`` first and the config file lock second
(``hermes_cli/config.py``: ``# Lock order: _CONFIG_LOCK -> _path_write_lock(config.yaml)``). A
writer that takes the file lock first and then *waits* for ``_CONFIG_LOCK`` inverts that order: a
concurrent ``save_config``-shaped writer blocks on the file lock until its 15s timeout and raises
``TimeoutError``. ``user_config_edit`` is the shape that never waits for ``_CONFIG_LOCK`` with the
file lock held.
"""

import threading

import hermes_yaml as yaml

from hermes_cli.config_backend import path_write_lock, write_config_key


def _seed(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  provider: openrouter\n  default: old-model\n", encoding="utf-8")
    return path


def _assert_a_config_lock_holder_gets_the_file_lock(monkeypatch, writer, cfg):
    """Run *writer* against a thread that holds ``_CONFIG_LOCK`` and then wants the file lock.

    The holder is the ``save_config`` order (``_CONFIG_LOCK`` -> file lock). It waits until the
    writer has started waiting for ``_CONFIG_LOCK`` and then takes the config file lock: a writer
    that parked on ``_CONFIG_LOCK`` while holding that file lock starves the holder into its
    ``path_write_lock`` timeout.
    """
    from hermes_cli import config as config_mod

    real_lock = config_mod._CONFIG_LOCK
    writer_contended = threading.Event()

    class _ObservedLock:
        """``_CONFIG_LOCK`` with one extra signal: the writer thread is now contending for it."""

        def __init__(self, real):
            self._real = real

        def acquire(self, blocking=True, timeout=-1):
            if threading.current_thread().name == "config-writer":
                writer_contended.set()
            return self._real.acquire(blocking, timeout)

        def release(self):
            self._real.release()

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *exc_info):
            self.release()

    monkeypatch.setattr(config_mod, "_CONFIG_LOCK", _ObservedLock(real_lock))

    holder_ready = threading.Event()
    file_lock_acquired = threading.Event()
    holder_errors = []
    writer_errors = []

    def holder():
        try:
            with real_lock:
                holder_ready.set()
                writer_contended.wait(10)
                with path_write_lock(cfg, "config"):
                    file_lock_acquired.set()
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertions below
            holder_errors.append(exc)

    def run_writer():
        try:
            writer()
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertions below
            writer_errors.append(exc)

    holder_thread = threading.Thread(target=holder, name="config-holder", daemon=True)
    holder_thread.start()
    assert holder_ready.wait(10)
    writer_thread = threading.Thread(target=run_writer, name="config-writer", daemon=True)
    writer_thread.start()

    got_the_file_lock = file_lock_acquired.wait(10)
    holder_thread.join(40)
    writer_thread.join(40)

    assert not holder_errors, (
        f"a _CONFIG_LOCK holder was blocked on the config file lock: {holder_errors[0]!r}")
    assert got_the_file_lock, (
        "the writer held the config file lock while waiting for _CONFIG_LOCK: the holder could "
        "not reach it, so the save_config order is inverted")
    assert not writer_errors, f"the writer failed: {writer_errors[0]!r}"
    assert not holder_thread.is_alive() and not writer_thread.is_alive()


def _race_a_keyed_writer(monkeypatch, module, cfg):
    """Land another writer's key between *module*'s read and its whole-document replace."""
    other = threading.Thread(target=write_config_key, args=(cfg, "race.key", "canary"), daemon=True)
    real = module.atomic_config_replace

    def replace_after_the_other_writer(*args, **kwargs):
        other.start()
        other.join(1.5)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "atomic_config_replace", replace_after_the_other_writer)
    return other


def test_persist_model_selection_never_blocks_a_config_lock_holder(tmp_path, monkeypatch):
    from hermes_cli.model_switch import ModelSwitchResult, persist_model_selection

    cfg = _seed(tmp_path, monkeypatch)
    _assert_a_config_lock_holder_gets_the_file_lock(
        monkeypatch,
        lambda: persist_model_selection(
            ModelSwitchResult(success=True, new_model="new-model", target_provider="openrouter"),
            cfg),
        cfg)


def test_update_config_for_provider_never_blocks_a_config_lock_holder(tmp_path, monkeypatch):
    from hermes_cli import auth

    cfg = _seed(tmp_path, monkeypatch)
    _assert_a_config_lock_holder_gets_the_file_lock(
        monkeypatch,
        lambda: auth._update_config_for_provider("openrouter", "https://openrouter.ai/api/v1"),
        cfg)


def test_reset_config_provider_never_blocks_a_config_lock_holder(tmp_path, monkeypatch):
    from hermes_cli import auth

    cfg = _seed(tmp_path, monkeypatch)
    _assert_a_config_lock_holder_gets_the_file_lock(monkeypatch, auth._reset_config_provider, cfg)


def test_persist_model_selection_keeps_a_concurrent_writers_key(tmp_path, monkeypatch):
    from hermes_cli import config as config_mod
    from hermes_cli.model_switch import ModelSwitchResult, persist_model_selection

    cfg = _seed(tmp_path, monkeypatch)
    other = _race_a_keyed_writer(monkeypatch, config_mod, cfg)
    persist_model_selection(
        ModelSwitchResult(success=True, new_model="new-model", target_provider="openrouter"), cfg)
    other.join(30)

    on_disk = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert on_disk["model"]["default"] == "new-model"
    assert on_disk["race"]["key"] == "canary"


def test_update_config_for_provider_keeps_a_concurrent_writers_key(tmp_path, monkeypatch):
    from hermes_cli import auth

    cfg = _seed(tmp_path, monkeypatch)
    other = _race_a_keyed_writer(monkeypatch, auth, cfg)
    auth._update_config_for_provider("openrouter", "https://openrouter.ai/api/v1")
    other.join(30)

    on_disk = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert on_disk["model"]["provider"] == "openrouter"
    assert on_disk["model"]["base_url"] == "https://openrouter.ai/api/v1"
    assert on_disk["race"]["key"] == "canary"


def test_reset_config_provider_keeps_a_concurrent_writers_key(tmp_path, monkeypatch):
    from hermes_cli import auth

    cfg = _seed(tmp_path, monkeypatch)
    other = _race_a_keyed_writer(monkeypatch, auth, cfg)
    auth._reset_config_provider()
    other.join(30)

    on_disk = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert on_disk["model"]["provider"] == "auto"
    assert on_disk["race"]["key"] == "canary"
