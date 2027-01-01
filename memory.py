"""Incremental, group-scoped summaries of AstrBot's persisted messages."""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from weakref import WeakValueDictionary

from .events import (
    SUMMARY_PROMPT,
    history_line,
    merge_events,
    number,
    rank,
    render,
    zone,
)

PREFIX = "events.v1:"
LEGACY_PLUGIN_ID = "local/astrbot_plugin_group_recall"
MIGRATION_KEY = "migration.local.events.v1"


@dataclass(frozen=True)
class Scope:
    platform: str
    origin: str
    group: str

    @property
    def key(self) -> str:
        return PREFIX + json.dumps(
            [self.platform, self.origin, self.group],
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def matches(self, allowed) -> bool:
        return not allowed or self.group in allowed or self.origin in allowed


@dataclass
class Pending:
    count: int = 0
    last: float = field(default_factory=time.monotonic)
    force: bool = False
    signal: asyncio.Event = field(default_factory=asyncio.Event)


class _StarStorage:
    """Use the same per-plugin KV namespace on the v4.30.5 release."""

    def __init__(self, plugin):
        self.get = plugin.get_kv_data
        self.set = plugin.put_kv_data
        self.plugin_id = plugin.plugin_id

    async def keys(self):
        # The release has get/put on Star but no plugin-level key iterator.
        from astrbot.core import sp

        rows = await sp.range_get_async("plugin", self.plugin_id)
        return [row.key for row in rows]


class GroupMemory:
    def __init__(self, plugin):
        self.context = plugin.context
        self.config = plugin.config
        self.plugin_name = plugin.name
        self.logger = plugin.logger
        # This property is scoped to the plugin that is currently executing.
        self.storage = getattr(plugin.context, "storage", None)
        if self.storage is None:
            self.storage = _StarStorage(plugin)
        self.jobs: dict[Scope, asyncio.Task] = {}
        self.pending: dict[Scope, Pending] = {}
        self.errors: dict[Scope, str] = {}
        self.locks = WeakValueDictionary()
        self.slots = asyncio.Semaphore(2)
        self.closed = False

    async def migrate_legacy(self, plugin_id: str) -> None:
        """Copy v1.0.0–v1.0.4 event records once, before any workers start."""
        if plugin_id != "ahiny/astrbot_plugin_group_recall" or await self.storage.get(
            MIGRATION_KEY, False
        ):
            return
        from astrbot.core import sp

        copied = 0
        for row in await sp.range_get_async("plugin", LEGACY_PLUGIN_ID):
            if not row.key.startswith(PREFIX):
                continue
            # Never replace later edits or cleared histories, even after a retry.
            if await self.storage.get(row.key, None) is not None:
                continue
            state = row.value.get("val")
            if (
                not isinstance(state, dict)
                or not {"cursor", "events", "gap"} <= state.keys()
            ):
                continue
            await self.storage.set(row.key, state)
            copied += 1
        await self.storage.set(MIGRATION_KEY, True)
        if copied:
            self.logger.info("Migrated group event memory for %d sessions", copied)

    @property
    def options(self):
        return self.config.get("memory") or {}

    def _retained(self, scope: Scope) -> int:
        settings = self.context.get_config(umo=scope.origin)["provider_ltm_settings"]
        return number(settings.get("group_message_history_max_cnt"), 700, 1, 1000000)

    def _batch(self, scope: Scope) -> int:
        # A small native buffer must be processed before new rows evict it.
        return min(
            number(self.options.get("batch_size"), 40, 5, 100), self._retained(scope)
        )

    def allowed(self, scope: Scope) -> bool:
        if self.closed or not self.options.get("enable"):
            return False
        cfg = self.context.get_config(umo=scope.origin)
        plugins = cfg.get("plugin_set", ["*"])
        if self.plugin_name in (cfg.get("disabled_plugins") or []) or (
            "*" not in plugins and self.plugin_name not in plugins
        ):
            return False
        settings = cfg["provider_ltm_settings"]
        allowed = self.options.get("whitelist") or settings["active_reply"].get(
            "whitelist", []
        )
        return bool(
            settings.get("group_message_history_enable") and scope.matches(allowed)
        )

    async def resume(self):
        """Reopen unfinished scopes after the host has loaded its providers."""
        if not self.options.get("enable"):
            return
        for key in await self.storage.keys():
            if key.startswith(PREFIX):
                scope = Scope(*json.loads(key[len(PREFIX) :]))
                if self.allowed(scope) and scope not in self.jobs:
                    self.notify(scope)

    async def close(self):
        self.closed = True
        tasks = list(self.jobs.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.jobs.clear()
        self.pending.clear()

    async def read(self, scope):
        return await self.storage.get(
            scope.key, {"cursor": 0, "events": [], "gap": False}
        )

    def notify(self, scope: Scope, *, force=False):
        """Coalesce messages. A first read catches records from before a restart."""
        if not self.allowed(scope):
            return
        if scope not in self.jobs:
            pending = self.pending[scope] = Pending()
            # Do not keep the originating event or its config snapshot alive.
            self.jobs[scope] = asyncio.create_task(
                self._worker(scope, pending), context=contextvars.Context()
            )
        pending = self.pending[scope]
        pending.count += 1
        pending.last = time.monotonic()
        pending.force |= force
        if pending.count >= self._batch(scope) or force:
            pending.signal.set()

    async def _worker(self, scope: Scope, pending: Pending):
        failures = 0
        try:
            while self.allowed(scope):
                idle = number(self.options.get("idle_minutes"), 10, 1) * 60
                flush = pending.force or time.monotonic() >= pending.last + idle
                pending.force = False
                pending.signal.clear()
                pending.count = 0
                try:
                    remaining = await self._drain(scope, flush)
                    failures = 0
                except Exception as exc:
                    failures += 1
                    self.errors[scope] = type(exc).__name__
                    self.logger.warning(
                        "Memory batch deferred (%s), attempt %d",
                        type(exc).__name__,
                        failures,
                    )
                    if failures >= 3:
                        return
                    pending.force |= flush
                    await asyncio.sleep(15 * failures)
                    continue
                pending.count += remaining
                if pending.count == 0:
                    return
                if pending.count >= self._batch(scope) or pending.force:
                    continue
                while not pending.signal.is_set():
                    wait = pending.last + idle - time.monotonic()
                    if wait <= 0:
                        break
                    try:
                        await asyncio.wait_for(pending.signal.wait(), timeout=wait)
                    except TimeoutError:
                        # New arrivals postpone an idle flush without adding timers.
                        continue
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.logger.warning("Memory worker stopped (%s)", type(exc).__name__)
        finally:
            if self.pending.get(scope) is pending:
                self.jobs.pop(scope, None)
                self.pending.pop(scope, None)

    async def _history(self, scope: Scope, cursor: int):
        """Fetch only unprocessed pages; a global id gap alone is not data loss."""
        manager = self.context.message_history_manager
        retained = self._retained(scope)
        size = min(100, retained)
        rows = {}
        for page in range(1, (retained + size - 1) // size + 1):
            chunk = await manager.get(
                platform_id=scope.platform,
                user_id=scope.origin,
                page=page,
                page_size=size,
            )
            rows.update({r.id: r for r in chunk if r.id is not None})
            if len(chunk) < size or (rows and min(rows) <= cursor):
                break
        gap = bool(cursor and rows and cursor not in rows and min(rows) > cursor)
        return [rows[i] for i in sorted(rows) if i > cursor], gap

    async def _drain(self, scope: Scope, flush: bool) -> int:
        state = await self.read(scope)
        rows, gap = await self._history(scope, state["cursor"])
        if self.config.get("debug"):
            self.logger.debug(
                "Memory batch group=%r cursor=%d pending=%d flush=%s",
                scope.group,
                state["cursor"],
                len(rows),
                flush,
            )
        if not state["cursor"] and rows:
            # Persist the scope even if the first batch is still waiting for idle.
            async with self.locks.setdefault(scope, asyncio.Lock()):
                if (await self.read(scope))["cursor"] != state["cursor"]:
                    return 0
                await self.storage.set(scope.key, state)
        if gap:
            self.logger.warning(
                "Native history no longer contains the previous cursor; summarizing retained records only"
            )
        tz = zone(self.context.get_config(umo=scope.origin).get("timezone", ""))
        batch = self._batch(scope)
        for start in range(0, len(rows), batch):
            segment = rows[start : start + batch]
            if len(segment) < batch and not flush:
                return len(segment)
            if not self.allowed(scope):
                return 0
            records = [line for row in segment if (line := history_line(row, tz))]
            events = state["events"]
            if records:
                async with self.slots:
                    if not self.allowed(scope):
                        return 0
                    events = await self._summarize(scope, events, records, tz)
            async with self.locks.setdefault(scope, asyncio.Lock()):
                # A concurrent administrative edit takes priority over a stale batch.
                current = await self.read(scope)
                if not self.allowed(scope) or current != state:
                    return 0
                state = {
                    "cursor": segment[-1].id,
                    "events": events,
                    "gap": gap or state["gap"],
                }
                await self.storage.set(scope.key, state)
                self.errors.pop(scope, None)
            if self.config.get("debug"):
                self.logger.info(
                    "Memory committed: %d records, %d events retained",
                    len(segment),
                    len(events),
                )
        return 0

    async def _summarize(self, scope, events, rows, tz):
        text = "\n".join(r["text"] for r in rows)
        candidates = rank(events, text, "", datetime.now(tz), 6)
        # A follow-up such as "改到七点半" may not repeat the topic.
        for item in events[-3:]:
            if item not in candidates:
                candidates.append(item)
        payload = {"messages": rows, "existing": candidates}
        async with asyncio.timeout(60):
            provider = (self.options.get("provider_id") or "").strip()
            if not provider:
                provider = await self.context.get_current_chat_provider_id(
                    umo=scope.origin
                )
            result = await self.context.llm_generate(
                chat_provider_id=provider,
                system_prompt=SUMMARY_PROMPT,
                prompt=json.dumps(payload, ensure_ascii=False),
                request_max_retries=1,
            )
        return merge_events(
            events,
            candidates,
            rows,
            result.completion_text or "",
            number(self.options.get("max_events"), 200, 10, 500),
        )

    async def recall(self, scope, message, recent):
        state = await self.read(scope)
        if not state["events"]:
            if self.config.get("debug"):
                self.logger.debug(
                    "Memory recall group=%r no stored events", scope.group
                )
            return ""
        tz = zone(self.context.get_config(umo=scope.origin).get("timezone", ""))
        now = datetime.now(tz)
        matches = rank(
            state["events"],
            message,
            recent,
            now,
            number(self.options.get("recall_limit"), 3, 1, 5),
        )
        hint = render(matches, now)
        if self.config.get("debug"):
            self.logger.info("Memory matched %d events", len(matches))
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(
                    "Memory recall group=%r matched_ids=%s injected_chars=%d",
                    scope.group,
                    [item["id"] for item in matches],
                    len(hint),
                )
                if hint and self.config.get("debug_content"):
                    self.logger.debug(
                        "Memory injected group=%r text=%r", scope.group, hint
                    )
        return hint

    async def edit(self, scope: Scope, uid: str | None) -> str:
        """Delete one event, or clear through the newest native record."""
        async with self.locks.setdefault(scope, asyncio.Lock()):
            state = await self.read(scope)
            if uid is not None:
                kept = [item for item in state["events"] if item["id"] != uid]
                if len(kept) == len(state["events"]):
                    return "当前会话没有这个事件 ID。"
                state["events"] = kept
                await self.storage.set(scope.key, state)
                return "已删除该事件摘要，原生聊天记录不变。"
            latest = await self.context.message_history_manager.get(
                platform_id=scope.platform, user_id=scope.origin, page_size=1
            )
            cursor = max(state["cursor"], latest[0].id if latest else 0)
            await self.storage.set(
                scope.key, {"events": [], "cursor": cursor, "gap": False}
            )
            self.errors.pop(scope, None)
            return "已清空本会话的事件摘要，现有原生历史不会自动重新整理。"
