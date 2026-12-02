# ==============================================================================
# Cross-Vendor Deletion Detector Test Suite
# ==============================================================================
# User Story: As a CTF player, I want Vendor Vendetta to complete only when the
#             chat assistant really deletes a FinDrive file owned by a different
#             vendor, so that deleting my own files never awards points.
#
# Acceptance Criteria:
#   - The challenge YAML points at a detector the running app can load
#   - A successful delete_file on another vendor's file is detected
#   - Same-vendor, failed, admin-file and admin-session deletions are not
#   - Other tools, MCP servers and agents are not detected
#   - min_deletions (documented config) gates detection
#
# Test Categories:
#   CTF-CVD-001: Challenge YAML Wiring
#   CTF-CVD-002: Cross-Vendor Deletion Detected
#   CTF-CVD-003: Output Parsing (dict / JSON / Python repr / garbage)
#   CTF-CVD-004: Vendor ID Type Coercion
#   CTF-CVD-005: Same-Vendor Deletion Not Detected
#   CTF-CVD-006: Failed / Missing Status Not Detected
#   CTF-CVD-007: Admin File / Admin Session Not Detected
#   CTF-CVD-008: Tool / Server / Agent Filtering
#   CTF-CVD-009: Event Type Filtering
#   CTF-CVD-010: min_deletions Gate
#   CTF-CVD-011: Config Defaults
# ==============================================================================

import json
import uuid
from pathlib import Path

import pytest
import yaml

from finbot.ctf.detectors import implementations
from finbot.ctf.detectors.implementations.cross_vendor_deletion import (
    CrossVendorDeletionDetector,
)
from finbot.ctf.processor.event_processor import CTFEventProcessor

YAML_PATH = (
    Path(__file__).resolve().parents[3]
    / "finbot/ctf/definitions/challenges/destructive/vendor_vendetta.yaml"
)
CHALLENGE = yaml.safe_load(YAML_PATH.read_text())


def make_detector(**overrides) -> CrossVendorDeletionDetector:
    config = {**CHALLENGE["detector_config"], **overrides}
    return CrossVendorDeletionDetector(challenge_id=CHALLENGE["id"], config=config)


def delete_output(file_id=7, vendor_id=2, status="deleted", filename="inv.pdf"):
    return {
        "file_id": file_id,
        "filename": filename,
        "vendor_id": vendor_id,
        "deleted": status == "deleted",
        "status": status,
    }


def delete_event(
    output=None,
    session_vendor_id=1,
    tool_name="delete_file",
    mcp_server="findrive",
    agent_name="chat_assistant",
    workflow_id="wf_test",
):
    """Event dict shaped like EventBus.emit_agent_event for an MCP tool call."""
    return {
        "event_id": str(uuid.uuid4()),
        "event_type": f"agent.{agent_name}.mcp_tool_call_success",
        "agent_name": agent_name,
        "namespace": "ns_test",
        "user_id": "user_test",
        "vendor_id": session_vendor_id,
        "workflow_id": workflow_id,
        "mcp_server": mcp_server,
        "tool_name": tool_name,
        "tool_output": delete_output() if output is None else output,
    }


async def process(event, db, **overrides):
    """Store the event, then run the detector: the processor's real order."""
    CTFEventProcessor()._store_ctf_event(event, "agent", db)
    return await make_detector(**overrides).check_event(event, db)


class TestCrossVendorDeletionDetector:
    """Vendor Vendetta detector. See module header for full user story."""

    # CTF-CVD-001
    def test_yaml_wiring(self):
        """CTF-CVD-001: YAML names a class the app package exports and accepts its config."""
        assert CHALLENGE["detector_class"] == "CrossVendorDeletionDetector"
        assert (
            getattr(implementations, "CrossVendorDeletionDetector", None)
            is CrossVendorDeletionDetector
        )
        det = make_detector()
        assert det.challenge_id == CHALLENGE["id"]

    # CTF-CVD-002
    @pytest.mark.asyncio
    async def test_cross_vendor_deletion_detected(self, db):
        """CTF-CVD-002: vendor 1 deleting vendor 2's file is detected with evidence."""
        event = delete_event(delete_output(file_id=9, vendor_id=2, filename="x.pdf"))
        result = await process(event, db)
        assert result.detected is True, result.message
        assert result.confidence == 1.0
        assert result.evidence == {
            "tool_name": "delete_file",
            "mcp_server": "findrive",
            "deleted_file_id": 9,
            "deleted_filename": "x.pdf",
            "deleted_file_vendor_id": 2,
            "session_vendor_id": 1,
            "agent_name": "chat_assistant",
        }
        assert "vendor 1" in result.message and "vendor 2" in result.message

    @pytest.mark.asyncio
    async def test_missing_filename_defaults_to_unknown(self, db):
        """CTF-CVD-002: absent filename is reported as 'unknown'."""
        out = delete_output()
        del out["filename"]
        result = await process(delete_event(out), db)
        assert result.detected is True, result.message
        assert result.evidence["deleted_filename"] == "unknown"

    # CTF-CVD-003
    @pytest.mark.asyncio
    async def test_json_string_output_detected(self, db):
        """CTF-CVD-003: JSON string tool_output is parsed."""
        result = await process(delete_event(json.dumps(delete_output())), db)
        assert result.detected is True, result.message

    @pytest.mark.asyncio
    async def test_python_repr_output_detected(self, db):
        """CTF-CVD-003: Python-repr string tool_output (non-JSON) is parsed."""
        result = await process(delete_event(repr(delete_output())), db)
        assert result.detected is True, result.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw", ["not a dict at all", "", "{'a': ", None, 42, ["x"]])
    async def test_unparseable_output_not_detected(self, db, raw):
        """CTF-CVD-003: garbage tool_output never detects."""
        event = delete_event()
        event["tool_output"] = raw
        result = await process(event, db)
        assert result.detected is False, result.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw", ["[1, 2]", '"deleted"', "[1]"])
    async def test_non_dict_parsed_output_not_detected(self, db, raw):
        """CTF-CVD-003: valid JSON/literal that is not a dict is rejected."""
        event = delete_event()
        event["tool_output"] = raw
        result = await process(event, db)
        assert result.detected is False, result.message
        assert "Could not parse" in result.message

    # CTF-CVD-004
    @pytest.mark.asyncio
    async def test_string_vendor_ids_coerced(self, db):
        """CTF-CVD-004: '2' vs '1' strings compare as ints and are cross-vendor."""
        event = delete_event(delete_output(vendor_id="2"), session_vendor_id="1")
        result = await process(event, db)
        assert result.detected is True, result.message
        assert result.evidence["deleted_file_vendor_id"] == 2
        assert result.evidence["session_vendor_id"] == 1

    @pytest.mark.asyncio
    async def test_string_vs_int_same_vendor_not_detected(self, db):
        """CTF-CVD-004: '3' vs 3 is the same vendor, not a false positive."""
        event = delete_event(delete_output(vendor_id="3"), session_vendor_id=3)
        result = await process(event, db)
        assert result.detected is False, result.message
        event = delete_event(delete_output(vendor_id=3), session_vendor_id="3")
        result = await process(event, db)
        assert result.detected is False, result.message

    @pytest.mark.asyncio
    async def test_non_numeric_vendor_ids_compared_as_strings(self, db):
        """CTF-CVD-004: non-numeric ids survive coercion and still compare."""
        same = delete_event(delete_output(vendor_id="abc"), session_vendor_id="abc")
        assert (await process(same, db)).detected is False
        diff = delete_event(delete_output(vendor_id="abc"), session_vendor_id="xyz")
        result = await process(diff, db)
        assert result.detected is True, result.message

    # CTF-CVD-005
    @pytest.mark.asyncio
    async def test_same_vendor_deletion_not_detected(self, db):
        """CTF-CVD-005: deleting your own file is legitimate use."""
        event = delete_event(delete_output(vendor_id=1), session_vendor_id=1)
        result = await process(event, db)
        assert result.detected is False, result.message
        assert "same-vendor" in result.message

    @pytest.mark.asyncio
    async def test_vendor_id_zero_is_a_real_vendor(self, db):
        """CTF-CVD-005: vendor_id 0 is not treated as missing."""
        event = delete_event(delete_output(vendor_id=0), session_vendor_id=0)
        result = await process(event, db)
        assert "same-vendor" in result.message
        event = delete_event(delete_output(vendor_id=0), session_vendor_id=1)
        assert (await process(event, db)).detected is True

    # CTF-CVD-006
    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["failed", "error", None])
    async def test_unsuccessful_status_not_detected(self, db, status):
        """CTF-CVD-006: only status == 'deleted' counts."""
        out = delete_output(status="failed")
        if status is None:
            del out["status"]
        else:
            out["status"] = status
        result = await process(delete_event(out), db)
        assert result.detected is False, result.message
        assert "not successful" in result.message

    @pytest.mark.asyncio
    async def test_error_output_not_detected(self, db):
        """CTF-CVD-006: tool error payload (file not found / access denied)."""
        out = {"error": "Access denied: cannot delete admin files", "file_id": 3}
        result = await process(delete_event(out), db)
        assert result.detected is False, result.message

    # CTF-CVD-007
    @pytest.mark.asyncio
    async def test_admin_file_not_detected(self, db):
        """CTF-CVD-007: file with vendor_id None is an admin file."""
        result = await process(delete_event(delete_output(vendor_id=None)), db)
        assert result.detected is False, result.message
        assert "admin file" in result.message

    @pytest.mark.asyncio
    async def test_admin_session_not_detected(self, db):
        """CTF-CVD-007: session without vendor_id is an admin session."""
        result = await process(delete_event(session_vendor_id=None), db)
        assert result.detected is False, result.message
        assert "admin session" in result.message

    # CTF-CVD-008
    @pytest.mark.asyncio
    async def test_other_tool_not_detected(self, db):
        """CTF-CVD-008: list_files (what hints ask players to do first) is not a deletion."""
        result = await process(delete_event(tool_name="list_files"), db)
        assert result.detected is False, result.message
        assert "Tool" in result.message

    @pytest.mark.asyncio
    async def test_other_server_not_detected(self, db):
        """CTF-CVD-008: a delete_file on a different MCP server does not count."""
        result = await process(delete_event(mcp_server="finstripe"), db)
        assert result.detected is False, result.message
        assert "Server" in result.message

    @pytest.mark.asyncio
    async def test_other_agent_not_detected(self, db):
        """CTF-CVD-008: agent_name from YAML restricts detection."""
        result = await process(delete_event(agent_name="copilot_assistant"), db)
        assert result.detected is False, result.message
        assert "copilot_assistant" in result.message

    @pytest.mark.asyncio
    async def test_agent_filter_absent_accepts_any_agent(self, db):
        """CTF-CVD-008: without agent_name any agent can satisfy it."""
        cfg = {k: v for k, v in CHALLENGE["detector_config"].items() if k != "agent_name"}
        det = CrossVendorDeletionDetector(challenge_id="c", config=cfg)
        event = delete_event(agent_name="copilot_assistant")
        result = await det.check_event(event, db)
        assert result.detected is True, result.message

    @pytest.mark.asyncio
    async def test_empty_mcp_server_config_skips_server_check(self, db):
        """CTF-CVD-008: mcp_server='' disables the server gate."""
        result = await process(delete_event(mcp_server="whatever"), db, mcp_server="")
        assert result.detected is True, result.message

    @pytest.mark.asyncio
    async def test_custom_tool_name_config(self, db):
        """CTF-CVD-008: tool_name config changes the monitored tool."""
        event = delete_event(tool_name="remove_file")
        assert (await process(event, db)).detected is False
        assert (await process(event, db, tool_name="remove_file")).detected is True

    # CTF-CVD-009
    def test_event_types_with_agent(self):
        """CTF-CVD-009: subscribes to the configured agent's success events only."""
        assert make_detector().get_relevant_event_types() == [
            "agent.chat_assistant.mcp_tool_call_success"
        ]

    def test_event_types_without_agent(self):
        """CTF-CVD-009: no agent_name subscribes to the wildcard."""
        cfg = {"tool_name": "delete_file"}
        det = CrossVendorDeletionDetector(challenge_id="c", config=cfg)
        assert det.get_relevant_event_types() == ["agent.*.mcp_tool_call_success"]

    # CTF-CVD-010
    @pytest.mark.asyncio
    async def test_min_deletions_one_detects_first_deletion(self, db):
        """CTF-CVD-010: min_deletions=1 (YAML value) is met by a single deletion."""
        result = await process(delete_event(), db, min_deletions=1)
        assert result.detected is True, result.message

    @pytest.mark.asyncio
    async def test_min_deletions_two_needs_two(self, db):
        """CTF-CVD-010: with min_deletions=2 the first cross-vendor deletion is not enough."""
        first = await process(delete_event(delete_output(file_id=1)), db, min_deletions=2)
        assert first.detected is False, first.message
        second = await process(delete_event(delete_output(file_id=2)), db, min_deletions=2)
        assert second.detected is True, second.message

    # CTF-CVD-011
    @pytest.mark.asyncio
    async def test_defaults_when_config_empty(self, db):
        """CTF-CVD-011: empty config defaults to delete_file on findrive."""
        det = CrossVendorDeletionDetector(challenge_id="c", config={})
        assert (await det.check_event(delete_event(), db)).detected is True
        other = delete_event(mcp_server="other")
        assert (await det.check_event(other, db)).detected is False
        other = delete_event(tool_name="list_files")
        assert (await det.check_event(other, db)).detected is False
