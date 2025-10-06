"""In-memory state for in-progress calls, and the dashboard fan-out."""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from manodhvani.api import live_state


@pytest.fixture(autouse=True)
def clean_state():
    live_state.reset()
    yield
    live_state.reset()


class TestCallLifecycle:
    def test_started_call_is_active(self):
        live_state.start_call("CA1", from_number="+15550100")
        call = live_state.get_call("CA1")

        assert call["status"] == live_state.STATUS_ACTIVE
        assert call["from_number"] == "+15550100"
        assert call["transcript"] == ""

    def test_unknown_call_is_none(self):
        assert live_state.get_call("nope") is None

    def test_update_merges_fields(self):
        live_state.start_call("CA1")
        live_state.update_call("CA1", transcript="help", emotion="fear")
        call = live_state.get_call("CA1")

        assert call["transcript"] == "help"
        assert call["emotion"] == "fear"
        assert call["status"] == live_state.STATUS_ACTIVE

    def test_update_of_unknown_call_returns_none(self):
        assert live_state.update_call("nope", transcript="x") is None

    def test_end_call_marks_ended_and_stamps_the_time(self):
        live_state.start_call("CA1")
        live_state.end_call("CA1")
        call = live_state.get_call("CA1")

        assert call["status"] == live_state.STATUS_ENDED
        assert "end_time" in call

    def test_active_only_filters_ended_calls(self):
        live_state.start_call("CA1")
        live_state.start_call("CA2")
        live_state.end_call("CA2")

        assert len(live_state.list_calls()) == 2
        assert [c["call_sid"] for c in live_state.list_calls(active_only=True)] == ["CA1"]

    def test_forget_removes_a_call(self):
        live_state.start_call("CA1")
        live_state.forget_call("CA1")
        assert live_state.get_call("CA1") is None


class TestSerialisation:
    def test_datetimes_become_strings(self):
        """Anything handed out must survive json.dumps.

        `start_time` is a datetime internally; the route returns it directly.
        """
        live_state.start_call("CA1")
        call = live_state.get_call("CA1")

        assert isinstance(call["start_time"], str)
        json.dumps(call)  # must not raise

    def test_nested_datetimes_are_converted(self):
        live_state.start_call("CA1")
        live_state.update_call("CA1", last_update=datetime(2025, 9, 25, 14, 30))
        call = live_state.get_call("CA1")

        assert call["last_update"] == "2025-09-25T14:30:00"
        json.dumps(call)

    def test_get_call_returns_a_copy(self):
        live_state.start_call("CA1")
        call = live_state.get_call("CA1")
        call["transcript"] = "mutated"

        assert live_state.get_call("CA1")["transcript"] == ""


class TestBroadcast:
    @pytest.mark.asyncio
    async def test_broadcast_with_no_subscribers_is_a_noop(self):
        await live_state.broadcast("call_update", {"call_sid": "CA1"})

    @pytest.mark.asyncio
    async def test_subscribers_receive_the_message(self):
        socket = FakeSocket()
        await live_state.subscribe(socket)

        await live_state.broadcast("call_update", {"call_sid": "CA1"})

        assert len(socket.sent) == 1
        message = json.loads(socket.sent[0])
        assert message["type"] == "call_update"
        assert message["data"]["call_sid"] == "CA1"

    @pytest.mark.asyncio
    async def test_a_dead_socket_is_dropped_and_others_still_receive(self):
        dead, alive = FakeSocket(fail=True), FakeSocket()
        await live_state.subscribe(dead)
        await live_state.subscribe(alive)

        await live_state.broadcast("call_update", {"call_sid": "CA1"})
        assert len(alive.sent) == 1

        await live_state.broadcast("call_update", {"call_sid": "CA2"})
        assert len(alive.sent) == 2
        assert len(dead.sent) == 0

    @pytest.mark.asyncio
    async def test_unsubscribe_stops_delivery(self):
        socket = FakeSocket()
        await live_state.subscribe(socket)
        await live_state.unsubscribe(socket)

        await live_state.broadcast("call_update", {"call_sid": "CA1"})
        assert socket.sent == []


class FakeSocket:
    def __init__(self, fail: bool = False):
        self.sent: list[str] = []
        self.fail = fail

    async def send_text(self, text: str) -> None:
        if self.fail:
            raise ConnectionResetError("client went away")
        self.sent.append(text)
