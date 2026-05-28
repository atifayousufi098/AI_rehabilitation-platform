import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional


@dataclass(frozen=True)
class BLEServerConfig:
    # Placeholder for a platform-specific server configuration.
    # Real implementation depends on OS-specific BLE stack.
    enabled: bool = False


class BLEServer:
    """BLE server receiver.

    The Python runtime environment for BLE servers is platform dependent.
    To avoid breaking the platform, this server is included as a minimal
    non-intrusive module.

    If you later provide a concrete OS-specific backend (e.g., BlueZ on Linux),
    this class can be extended without changing packet parsing/streaming.
    """

    def __init__(
        self,
        cfg: BLEServerConfig,
        on_packet: Callable[[dict], Awaitable[None]],
    ):
        self.cfg = cfg
        self.on_packet = on_packet

    async def run(self, stop_event: Optional[asyncio.Event] = None) -> None:
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            await asyncio.sleep(1.0)
