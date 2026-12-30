"""MEDIA preservation across stop gates (verification_required and siblings)."""
from __future__ import annotations

import inspect

import agent.turn_finite_completions as finite
import agent.turn_stop_gates as gates
from agent.turn_stop_gates import (
    apply_stop_gates,
    clear_pending_verification_media,
    media_response_for_storage,
    merge_pending_verification_media,
    remember_verification_media,
    sync_media_transcript_row,
)


class Stub:
    _verification_stop_nudges = 0

    def __init__(self):
        self.emitted = []

    def _interim_content_was_streamed(self, _text):
        return False

    def _strip_think_blocks(self, text):
        return text

    def _flush_messages_to_session_db(self, *_args):
        return None

    def _emit_interim_assistant_message(self, message):
        self.emitted.append(message)


def force_only_verify_gate(monkeypatch, enabled=True):
    monkeypatch.setattr(gates, "_late_lsp_verdicts", lambda agent: None)
    monkeypatch.setattr(finite, "finite_completion_note", lambda *args, **kwargs: None)
    monkeypatch.setattr(gates, "_verify_on_stop_nudge", lambda agent: "[System: verify]" if enabled else None)
    monkeypatch.setattr(gates, "_pre_verify_nudge", lambda *args, **kwargs: None)
    monkeypatch.setattr(gates, "_kanban_stop_nudge", lambda *args, **kwargs: None)


def run_gate(candidate, *, enabled=True):
    agent = Stub()
    final_msg = {"role": "assistant", "content": candidate}
    verdict = apply_stop_gates(
        agent, final_msg, final_response=candidate,
        messages=[{"role": "user", "content": "做地图"}],
        conversation_history=[], pending_verification_response=None,
        pending_verification_response_previewed=False,
    )
    return agent, final_msg, verdict


def test_verification_required_restores_media_exactly_once(monkeypatch):
    force_only_verify_gate(monkeypatch)
    candidate = "地图已做好。\nMEDIA:/tmp/map.pdf"
    agent, final_msg, verdict = run_gate(candidate)
    assert verdict.continue_turn is True
    assert verdict.final_response is None
    assert verdict.pending_verification_response == candidate
    assert final_msg["finish_reason"] == "verification_required"
    assert agent.emitted[0]["content"] == candidate

    merged = merge_pending_verification_media(agent, "验证已完成。")
    assert merged == "验证已完成。\n\nMEDIA:/tmp/map.pdf"
    assert merge_pending_verification_media(agent, merged) == merged
    clear_pending_verification_media(agent)
    assert merge_pending_verification_media(agent, "验证已完成。") == "验证已完成。"


def test_same_path_in_final_is_not_duplicated():
    agent = Stub()
    remember_verification_media(agent, "原稿\nMEDIA:/tmp/map.pdf")
    final = "总结\nMEDIA:/tmp/map.pdf"
    assert merge_pending_verification_media(agent, final) is final


def test_latest_media_candidate_supersedes_older_candidates():
    agent = Stub()
    remember_verification_media(agent, "第一稿\nMEDIA:/tmp/a.png")
    remember_verification_media(agent, "第二稿\nMEDIA:/tmp/b.pdf")
    merged = merge_pending_verification_media(agent, "验证总结")
    assert merged == "验证总结\n\nMEDIA:/tmp/b.pdf"
    assert merge_pending_verification_media(agent, merged) == merged


def test_text_only_later_gate_does_not_erase_media_fallback():
    agent = Stub()
    remember_verification_media(agent, "第一稿\nMEDIA:/tmp/a.png")
    remember_verification_media(agent, "只有验证文字")
    assert merge_pending_verification_media(agent, "验证总结") == "验证总结\n\nMEDIA:/tmp/a.png"


def test_path_rewriting_final_is_authoritative_and_not_double_sent():
    agent = Stub()
    remember_verification_media(agent, "旧稿\nMEDIA:/tmp/old.pdf")
    final = "新稿\nMEDIA:/tmp/new.pdf"
    assert merge_pending_verification_media(agent, final) is final


def test_empty_or_structured_final_never_becomes_media_only():
    agent = Stub()
    remember_verification_media(agent, "旧稿\nMEDIA:/tmp/old.pdf")
    for final in ("", "   ", None, [], {"text": "structured"}):
        assert merge_pending_verification_media(agent, final) is final


def test_terminal_sentinel_is_removed_before_appending_media():
    agent = Stub()
    remember_verification_media(agent, "原稿\nMEDIA:/tmp/map.pdf")
    merged = merge_pending_verification_media(agent, "验证完成<|eos|>")
    assert merged == "验证完成\n\nMEDIA:/tmp/map.pdf"
    assert "<|eos|>" not in merged


def test_stale_media_cannot_cross_turn_id():
    agent = Stub()
    agent._current_turn_id = "turn-old"
    remember_verification_media(agent, "旧稿\nMEDIA:/tmp/old.pdf")
    assert merge_pending_verification_media(agent, None) is None
    agent._current_turn_id = "turn-new"
    assert merge_pending_verification_media(agent, "今天天气不错") == "今天天气不错"
    assert not getattr(agent, "_pending_verification_media", None)


def test_no_media_is_unchanged(monkeypatch):
    force_only_verify_gate(monkeypatch, enabled=False)
    candidate = "普通最终回复"
    agent, _, verdict = run_gate(candidate)
    assert verdict.continue_turn is False
    assert verdict.final_response == candidate
    assert merge_pending_verification_media(agent, candidate) == candidate


def test_media_example_in_code_is_not_delivered():
    agent = Stub()
    candidate = "示例：\n```text\nMEDIA:/tmp/example.pdf\n```"
    remember_verification_media(agent, candidate)
    assert merge_pending_verification_media(agent, "总结") == "总结"


def test_terminal_eos_does_not_hide_media():
    agent = Stub()
    remember_verification_media(agent, "报告\nMEDIA:/tmp/report.pdf<|eos|>")
    merged = merge_pending_verification_media(agent, "验证完成")
    assert merged == "验证完成\n\nMEDIA:/tmp/report.pdf"
    assert "<|eos|>" not in merged


def test_voice_directive_is_preserved():
    agent = Stub()
    remember_verification_media(agent, "[[audio_as_voice]]\nMEDIA:/tmp/voice.mp3")
    merged = merge_pending_verification_media(agent, "语音验证完成")
    assert merged == "语音验证完成\n\n[[audio_as_voice]]\nMEDIA:/tmp/voice.mp3"


def test_output_hook_removal_is_repaired_and_then_cleared():
    agent = Stub()
    remember_verification_media(agent, "原稿\nMEDIA:/tmp/map.pdf")
    transformed = merge_pending_verification_media(agent, "输出钩子改写")
    assert transformed.endswith("MEDIA:/tmp/map.pdf")
    # Simulate a second output hook dropping the tag before the finalizer's merge.
    transformed = "输出钩子又改写了"
    restored = merge_pending_verification_media(agent, transformed)
    assert restored == "输出钩子又改写了\n\nMEDIA:/tmp/map.pdf"
    clear_pending_verification_media(agent)
    assert merge_pending_verification_media(agent, transformed) == transformed


def test_media_storage_sync_uses_normal_redaction_boundary():
    agent = Stub()
    agent._strip_think_blocks = lambda text: text
    synthetic_secret = "sk-ABCDEF1234567890ABCDEF1234567890"
    stored = media_response_for_storage(agent, f"密钥 {synthetic_secret}\nMEDIA:/tmp/map.pdf")
    assert synthetic_secret not in stored
    assert "MEDIA:/tmp/map.pdf" in stored


def test_promoted_row_keeps_content_empty_and_only_updates_api_content():
    tail = {"role": "assistant", "content": "", "api_content": "reasoning"}
    final = "reasoning\nMEDIA:/tmp/map.pdf"
    assert sync_media_transcript_row(Stub(), tail, final) is True
    assert tail["content"] == ""
    assert tail["api_content"] == final


def test_hidden_row_keeps_visible_bytes_and_updates_api_content():
    tail = {"role": "assistant", "content": "original visible", "api_content": "original model", "display_kind": "hidden"}
    final = "merged\nMEDIA:/tmp/map.pdf"
    assert sync_media_transcript_row(Stub(), tail, final) is True
    assert tail["content"] == "original visible"
    assert tail["api_content"] == final
    assert tail["display_kind"] == "hidden"


def test_normal_row_only_updates_content():
    tail = {"role": "assistant", "content": "old", "api_content": "model original"}
    final = "new\nMEDIA:/tmp/map.pdf"
    assert sync_media_transcript_row(Stub(), tail, final) is True
    assert tail["content"] == final
    assert tail["api_content"] == "model original"


def test_unchanged_transcript_row_is_not_rewritten():
    tail = {"role": "assistant", "content": "same", "api_content": "model original"}
    assert sync_media_transcript_row(Stub(), tail, "same") is False
    assert tail == {"role": "assistant", "content": "same", "api_content": "model original"}


def test_budget_fallback_with_original_media_is_unchanged():
    agent = Stub()
    original = "原稿\nMEDIA:/tmp/map.pdf"
    remember_verification_media(agent, original)
    assert merge_pending_verification_media(agent, original) is original


def test_merge_call_sites_are_present_in_modified_modules():
    from agent import turn_final_response, turn_finalizer
    response_source = inspect.getsource(turn_final_response)
    finalizer_source = inspect.getsource(turn_finalizer)
    assert "merge_pending_verification_media(agent, final_response)" in response_source
    assert "merge_pending_verification_media(agent, final_response)" in finalizer_source
    assert 'final_msg["content"] = stored_response' in response_source
    assert 'final_msg["api_content"] = stored_response' in response_source
    assert "sync_media_transcript_row(agent, _tail, final_response)" in finalizer_source
    assert "clear_pending_verification_media(agent)" in finalizer_source
    assert "if final_response is not None:\n        clear_pending_verification_media(agent)" not in finalizer_source
    assert response_source.index("merge_pending_verification_media(agent, final_response)") < response_source.rindex("append_message(messages, final_msg)")
    assert finalizer_source.index("merge_pending_verification_media(agent, final_response)") > finalizer_source.index("_apply_output_hooks(")
