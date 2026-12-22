"""Clients for the viewer's WebSocket and a way to play one served episode."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.viewer_frames import VIEWER_PROTOCOL
from townlet.demo.viewer_sessions import ViewerSession

Message = dict[str, Any]


def play_episode(server: LiveInferenceServer) -> list[Message]:
    """Play one episode in the watched world and return its messages as an operator would read them."""
    messages = [server._begin_served_episode([0])]
    while server._served is not None:
        messages += server._advance_served_episode()
    return messages


class AsgiWebSocket:
    """Drive one ``/ws`` connection through the ASGI app directly (no network, no lifespan).

    ``unread`` is how many messages the server may send before a client that does not read blocks it.
    """

    def __init__(self, app: Any, headers: tuple[tuple[bytes, bytes], ...] = (), *, unread: int = 0) -> None:
        self._inbound: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._outbound: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=unread)
        #: Every message read, exactly as it crossed the socket.
        self.texts: list[str] = []
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "scheme": "ws",
            "path": "/ws",
            "raw_path": b"/ws",
            "root_path": "",
            "query_string": b"",
            "headers": list(headers),
            "server": ("127.0.0.1", 8766),
            "client": ("127.0.0.1", 50000),
            "subprotocols": [],
        }
        self._task = asyncio.create_task(app(scope, self._inbound.get, self._outbound.put))

    async def connect(self) -> None:
        assert (await self.handshake())["type"] == "websocket.accept"

    async def handshake(self) -> dict[str, Any]:
        """Offer the connection and return the server's first answer (accept, or close to refuse it)."""
        self._inbound.put_nowait({"type": "websocket.connect"})
        return await self._next()

    async def _next(self, timeout: float = 20) -> dict[str, Any]:
        return await asyncio.wait_for(self._outbound.get(), timeout=timeout)

    def send_text(self, text: str) -> None:
        self._inbound.put_nowait({"type": "websocket.receive", "text": text})

    def send_json(self, payload: object) -> None:
        self.send_text(json.dumps(payload))

    def command(self, command: str, **fields: Any) -> None:
        self.send_json({"command": command, **fields})

    def send_bytes(self, data: bytes) -> None:
        self._inbound.put_nowait({"type": "websocket.receive", "bytes": data})

    async def receive_json(self, timeout: float = 20) -> Message:
        message = await self._next(timeout)
        assert message["type"] == "websocket.send", f"connection did not answer: {message}"
        self.texts.append(message["text"])
        decoded: Message = json.loads(message["text"])
        assert decoded["protocol"] == VIEWER_PROTOCOL
        return decoded

    async def until(self, wanted: str | Callable[[Message], bool]) -> list[Message]:
        """Read up to and including the first message of a type, or the first that satisfies a condition."""
        messages: list[Message] = []
        while True:
            messages.append(await self.receive_json())
            if messages[-1]["type"] == wanted if isinstance(wanted, str) else wanted(messages[-1]):
                return messages

    async def quiet(self, seconds: float = 0.3) -> None:
        """Require that the server sends nothing more."""
        try:
            message = await self.receive_json(seconds)
        except TimeoutError:
            return
        raise AssertionError(f"unexpected message: {message}")

    async def close(self) -> None:
        self._inbound.put_nowait({"type": "websocket.disconnect", "code": 1000})
        while not self._task.done():
            # A server blocked on this client's queue can finish only when it drains.
            while not self._outbound.empty():
                self._outbound.get_nowait()
            await asyncio.wait({self._task}, timeout=0.05)
        await self._task


class SteppedViewer:
    """One connection whose turns the test takes. It keeps what was sent, after the actual JSON encoding."""

    def __init__(self, server: LiveInferenceServer) -> None:
        self.messages: list[dict[str, Any]] = []
        self.server = server
        self.session = ViewerSession(
            self,  # type: ignore[arg-type]
            describe=server._describe,
            renew=server._renew,
            audience=server._audience,
            refusal=server._refusal,
            delay=0.0,
        )
        server.clients.add(self.session)

    async def send_text(self, text: str) -> None:
        self.messages.append(json.loads(text))

    async def command(self, command: str, **fields: Any) -> list[dict[str, Any]]:
        """Carry out one command and return everything sent until the connection has nothing more to send."""
        before = len(self.messages)
        await self.server._handle_command(self.session, {"command": command, **fields})
        while await self.session._turn() == 0.0:
            pass
        return self.messages[before:]
