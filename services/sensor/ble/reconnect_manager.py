import asyncio
import random
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class ReconnectConfig:
    initial_delay_s: float = 1.0
    max_delay_s: float = 30.0
    backoff_factor: float = 2.0
    jitter_s: float = 0.25


class ReconnectManager:
    """Reusable reconnect wrapper for BLE networking loops."""

    def __init__(self, cfg: Optional[ReconnectConfig] = None):
        self.cfg = cfg or ReconnectConfig()

    async def run_with_reconnect(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        stop_event: Optional[asyncio.Event] = None,
    ) -> None:
        delay = self.cfg.initial_delay_s

        while True:
            if stop_event is not None and stop_event.is_set():
                return

            try:
                await fn()
                delay = self.cfg.initial_delay_s
            except asyncio.CancelledError:
                raise
            except Exception:
                # Retry on transient failures.
                sleep_for = min(self.cfg.max_delay_s, delay)
                sleep_for = max(0.0, sleep_for + random.uniform(-self.cfg.jitter_s, self.cfg.jitter_s))
                await asyncio.sleep(sleep_for)
                delay *= self.cfg.backoff_factor

