"""First-come admission to the batch slots among eligible requests."""
from __future__ import annotations

import hashlib
import itertools
from collections.abc import Callable, Set

def prompt_hint(text: str, tokens: int):
    """One advisory fingerprint per slot, excluding the assistant opening that a client may rewrite."""
    if tokens < 4096 or len(text) <= 512:
        return None
    end = len(text) - 256
    return end, tokens - 256, hashlib.sha256(text[:end].encode("utf-8")).digest()


def prompt_work(text: str, tokens: int, hints) -> int:
    """Estimate the unread suffix for queue ordering only. Exact reuse always goes through PMATCH."""
    # Hash all eligible prefixes in a single pass, even with many idle slots.
    state, start, best = hashlib.sha256(), 0, 0
    for end, covered, fingerprint in sorted(h for h in hints if h and h[0] <= len(text) and h[1] < tokens):
        state.update(text[start:end].encode("utf-8"))
        start = end
        if covered > best and state.digest() == fingerprint:
            best = covered
    return max(1, tokens - best)


class Waiter:
    __slots__ = ("ticket", "pinned_session", "blocked")

    def __init__(self, ticket: int, pinned_session: str | None, blocked: Callable[[], bool] | None = None):
        self.ticket = ticket
        self.pinned_session = pinned_session
        self.blocked = blocked


class RoomWaiter:
    """A request's place in the line for KV room: `arrival` orders it, `ends` is the slot-end count when it last asked."""
    __slots__ = ("arrival", "ends")

    def __init__(self, arrival: int):
        self.arrival, self.ends = arrival, None


class AdmissionQueue:
    """The oldest eligible request takes the next free slot. All calls are made under the caller's lock."""

    def __init__(self):
        self.waiters, self._tickets = [], itertools.count()
        self.room, self._arrivals = [], itertools.count()

    def join(self, pinned_session: str | None = None, blocked: Callable[[], bool] | None = None) -> Waiter:
        w = Waiter(next(self._tickets), pinned_session, blocked)
        self.waiters.append(w)
        return w

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def may_go(self, w: Waiter, busy_sessions: Set[str] = frozenset()) -> bool:
        """Waiters pinned to a busy session keep their place without blocking free slots, and so do those whose prompt
        waits for a read that gave way. Recheck eligibility as cached prefix lengths change."""
        if not self.waiters:
            return True
        first = next((waiter for waiter in self.waiters if waiter.pinned_session not in busy_sessions and
                      not (waiter.blocked and waiter.blocked())), None)
        return first is w

    def arrive(self) -> RoomWaiter:
        """A request's place for KV room, fixed for its life: older requests are served first."""
        return RoomWaiter(next(self._arrivals))

    def _room_enter(self, w: RoomWaiter) -> None:
        if w not in self.room:
            self.room.append(w)
            self.room.sort(key=lambda x: x.arrival)

    def room_may_ask(self, w: RoomWaiter, ends: int, idle: bool) -> bool:
        """Whether `w` may ask the engine for room now. With nobody waiting for room any request may; once one waits,
        only the oldest asks, and only after a slot ended since its last ask (or when no slot runs)."""
        if not self.room:
            return True
        self._room_enter(w)
        return self.room[0] is w and (w.ends is None or w.ends != ends or idle)

    def room_refused(self, w: RoomWaiter, ends: int) -> None:
        """The engine had no room for `w`: it keeps its place and asks again after the next slot end."""
        self._room_enter(w)
        w.ends = ends

    def room_leave(self, w: RoomWaiter) -> None:
        """`w` was admitted, or gave up; the next oldest asks at once."""
        if w not in self.room:
            return
        head = self.room[0] is w
        self.room.remove(w)
        if head and self.room:
            self.room[0].ends = None

    def __len__(self) -> int:
        return len(self.waiters)
