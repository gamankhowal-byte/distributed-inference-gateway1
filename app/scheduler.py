from __future__ import annotations

import asyncio
import itertools
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


logger = logging.getLogger(__name__)


class SchedulingPolicy(str, Enum):
    FIFO = "fifo"
    PRIORITY = "priority"


@dataclass(order=True)
class ScheduledRequest:
    sort_key: tuple[int, float, int] = field(init=False, repr=False)
    prompt: str
    max_tokens: int
    priority: int = 5
    created_at: float = field(default_factory=time.perf_counter)
    request_id: int = field(default_factory=lambda: next(ScheduledRequest._ids))
    metadata: dict[str, Any] = field(default_factory=dict)

    _ids = itertools.count(1)

    def __post_init__(self) -> None:
        self.sort_key = (self.priority, self.created_at, self.request_id)


class SmartScheduler:
    def __init__(
        self,
        policy: SchedulingPolicy = SchedulingPolicy.FIFO,
        max_batch_size: int = 4,
        max_wait_ms: int = 50,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        self.policy = SchedulingPolicy(policy)
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self._queue: list[ScheduledRequest] = []
        self._condition = asyncio.Condition()

    async def submit(self, request: ScheduledRequest) -> None:
        async with self._condition:
            self._queue.append(request)
            logger.info(
                "queued request_id=%s policy=%s priority=%s queue_depth=%s",
                request.request_id,
                self.policy.value,
                request.priority,
                len(self._queue),
            )
            self._condition.notify_all()

    async def next_batch(self) -> list[ScheduledRequest]:
        async with self._condition:
            while not self._queue:
                await self._condition.wait()

            first_seen = self._queue[0].created_at
            while len(self._queue) < self.max_batch_size:
                elapsed_ms = (time.perf_counter() - first_seen) * 1000
                remaining = (self.max_wait_ms - elapsed_ms) / 1000
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(self._condition.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    break

            batch = self._select_batch()
            logger.info(
                "scheduled batch policy=%s batch_size=%s request_ids=%s priorities=%s",
                self.policy.value,
                len(batch),
                [r.request_id for r in batch],
                [r.priority for r in batch],
            )
            return batch

    def plan_batch_now(self, requests: list[ScheduledRequest]) -> list[ScheduledRequest]:
        self._queue.extend(requests)
        return self._select_batch()

    def _select_batch(self) -> list[ScheduledRequest]:
        if self.policy == SchedulingPolicy.PRIORITY:
            ordered = sorted(self._queue, key=lambda r: (r.priority, r.created_at, r.request_id))
        else:
            ordered = sorted(self._queue, key=lambda r: (r.created_at, r.request_id))

        selected = ordered[: self.max_batch_size]
        selected_ids = {r.request_id for r in selected}
        self._queue = [r for r in self._queue if r.request_id not in selected_ids]
        return selected

    @property
    def queue_depth(self) -> int:
        return len(self._queue)
