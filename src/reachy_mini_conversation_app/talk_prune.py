"""The talk prune: keeps a long talk small by deleting the conversation items S or a block covers.

The companion folds a talk's older turns into one running summary, S, which reaches him in his
instructions (instructions_writer). This module only deletes: it creates no item and reads
nothing from the companion's store. It keeps a ledger of the session's items in the order they
arrived, and the instructions writer asks it to delete:

- when S joins his instructions, every item that arrived before the first item S does not
  cover, his replies and tool pairs included;
- after a conversation drop or a trim, the surviving items through the item the companion's
  re-sent block is bounded at.

The trim: the backend compacts a chat on its own once it holds more user items than its
chat_size, and S would then cover turns the backend has already summarised. So once the ledger
holds TRIM_AT user items, `trim_point` names a heard user turn to trim through, which the
handler reports to the companion as a drop; the deletes follow the block that holds that turn.

A tool call goes only with its output: a call whose output is still owed is never deleted, or
the backend refuses the output. Ids and counts only are logged.

See: docs/formal/conversation-d (the companion's repo), ConvoAll.
"""

from __future__ import annotations

import itertools
import logging
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

LEDGER_MAX = 2000  # items and tool pairs remembered; the oldest go first
LAG_SECONDS = 60.0  # the time cut's margin: an item arrives before its transcript is stamped
# The hosted backend's chat_size is not known: speech-to-speech defaults it to 30, and the
# lowest evidence for the hosted value is compactions at about 14 user items. Every user item
# counts toward it, images, notes and the writer's tail included, and the trim's deletes wait
# for the companion's block. The tail is never in this ledger, so TRIM_AT counts it by being one
# lower, and leaves a margin of about two user items under 14.
# Each trim moves the trimmed turns into the front, so the backend reprocesses the whole prompt
# for the next reply (about 2 s against 0.65 s). Trims come every TRIM_AT - TRIM_TO user items;
# a low TRIM_TO spaces them out, and the trimmed turns stay word for word in the front.
TRIM_AT = 12
TRIM_TO = 2

Stamp = tuple[int, float]  # an item's arrival: (its order in the session, wall-clock seconds)


class TalkPrune:
    """The ledger of one session's conversation items, and the deletes it makes.

    Attributes:
        items: Each message item's id, in the order it arrived, with its stamp.
        users: The user-role items among them, notes included.
        heard: The user items whose transcript was heard: the companion holds their turns.
        calls: Each tool call's two halves by call_id: (item id, stamp) of the call and of its
            output, None while not seen.

    """

    def __init__(self) -> None:
        """Start with an empty ledger."""
        self._order = itertools.count()
        self.items: OrderedDict[str, Stamp] = OrderedDict()
        self.users: set[str] = set()
        self.heard: set[str] = set()
        self.calls: OrderedDict[str, list[tuple[str, Stamp] | None]] = OrderedDict()

    def seen(self, item: Any, at: float | None = None) -> None:
        """Record an item the backend created, in the order its events came.

        Args:
            item: The event's item: a message, a function call or a function call's output.
                A system message is never recorded.
            at: When it arrived (wall-clock seconds); now when None.

        """
        stamp = (next(self._order), time.time() if at is None else at)
        item_id = getattr(item, "id", None)
        kind = getattr(item, "type", "message")
        if kind in ("function_call", "function_call_output"):
            self._seen_call_half(item, item_id, kind, stamp)
            return
        if kind != "message" or getattr(item, "role", None) == "system":
            return
        if item_id and item_id not in self.items:
            self.items[item_id] = stamp
            if getattr(item, "role", None) == "user":
                self.users.add(item_id)
            while len(self.items) > LEDGER_MAX:
                self._drop(self.items.popitem(last=False)[0])

    def _seen_call_half(self, item: Any, item_id: str | None, kind: str, stamp: Stamp) -> None:
        """Record one half of a tool call; the pair is deleted only whole."""
        call = getattr(item, "call_id", None)
        if not item_id or not call:
            return
        pair = self.calls.setdefault(call, [None, None])
        pair[0 if kind == "function_call" else 1] = (item_id, stamp)
        while len(self.calls) > LEDGER_MAX:
            self.calls.popitem(last=False)

    def _drop(self, item_id: str) -> None:
        self.items.pop(item_id, None)
        self.users.discard(item_id)
        self.heard.discard(item_id)

    def mark_heard(self, item_id: str | None) -> None:
        """Note a user item whose transcript was heard: the companion holds its turn."""
        if item_id and item_id in self.items:
            self.heard.add(item_id)

    def trim_point(self) -> str | None:
        """Return the heard user item to trim through, once the ledger holds TRIM_AT user items.

        It is the first heard user item at or after the one whose deletion leaves TRIM_TO, and
        never the latest user item. None when the count is under TRIM_AT or no such item is
        heard yet.
        """
        users = [item_id for item_id in self.items if item_id in self.users]
        if len(users) < TRIM_AT:
            return None
        oldest_to_go = len(users) - TRIM_TO
        for item_id in users[oldest_to_go - 1 : -1]:
            if item_id in self.heard:
                return item_id
        return None

    def forget(self, item_id: str) -> None:
        """Drop an item deleted elsewhere (a leaked reply's scrub): it is never deleted here."""
        self._drop(item_id)

    def reset(self) -> None:
        """Start again for a new session: nothing of the last one is in its conversation."""
        self._order = itertools.count()
        self.items.clear()
        self.users.clear()
        self.heard.clear()
        self.calls.clear()

    async def delete_before(
        self, conn: Any, item_id: str | None, *, through: bool = False, up_to: float | None = None
    ) -> int:
        """Delete every item that arrived before `item_id`, and each tool pair whose halves did.

        Args:
            conn: The realtime connection.
            item_id: The cut item.
            through: Whether the cut item goes too.
            up_to: The cut's time (wall-clock seconds), used when the cut item is not in this
                session's ledger: what arrived LAG_SECONDS before it goes.

        Returns:
            The count deleted; 0 when there is neither a cut item in the ledger nor a time.

        """
        is_before = self._cut(item_id, through=through, up_to=up_to)
        if is_before is None:
            logger.info("Talk prune: the cut item is not in this session; nothing deleted")
            return 0
        old = [i for i, stamp in self.items.items() if is_before(stamp, True)]
        for i in old:
            self._drop(i)
            await conn.conversation.item.delete(item_id=i)
        # A call whose output is still owed has no output here, so it stays.
        pairs = [
            call_id
            for call_id, (call, output) in self.calls.items()
            if call and output and is_before(call[1], False) and is_before(output[1], False)
        ]
        for call_id in pairs:
            for half in self.calls.pop(call_id):
                if half is not None:
                    await conn.conversation.item.delete(item_id=half[0])
        logger.info("Talk prune: %d messages and %d tool call pairs deleted", len(old), len(pairs))
        return len(old) + len(pairs)

    def _cut(
        self, item_id: str | None, *, through: bool, up_to: float | None
    ) -> Callable[[Stamp, bool], bool] | None:
        """Return the test of whether a stamp falls before the cut, or None when there is no cut.

        The test's second argument says whether the stamp is a message's own, which `through`
        includes at the cut item itself.
        """
        if item_id and item_id in self.items:
            order = self.items[item_id][0]

            def is_before_item(stamp: Stamp, own: bool) -> bool:
                return stamp[0] < order or (own and through and stamp[0] == order)

            return is_before_item
        if up_to is None:
            return None
        logger.info("Talk prune: the cut item is not in this session; cut by time")
        cut_seconds = up_to - LAG_SECONDS

        def is_before_time(stamp: Stamp, own: bool) -> bool:
            return stamp[1] < cut_seconds

        return is_before_time
