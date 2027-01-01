"""In-process plugin for native AstrBot group replies and event recall."""

import asyncio
import json
import logging
import sys
from itertools import islice
from pathlib import Path

from astrbot.api import AstrBotConfig
from astrbot.api.agents import TextPart
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.platform import MessageType
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star

from .events import MEMORY_PREFIX
from .judge import Judge
from .memory import GroupMemory, Scope

HELP = "管理员指令：/群忆 状态、/群忆 列表 [页码]、/群忆 整理、/群忆 删除 <ID>、/群忆 清空 确认"


def _scope(event: AstrMessageEvent) -> Scope | None:
    if event.get_message_type() != MessageType.GROUP_MESSAGE:
        return None
    platform = event.get_platform_name()
    if platform == "webchat" or (
        platform == "dingtalk" and event.get_extra("_session_isolated", False)
    ):
        return None
    group = str(event.get_group_id() or "")
    if not group or not event.get_platform_id() or not event.unified_msg_origin:
        return None
    return Scope(event.get_platform_id(), event.unified_msg_origin, group)


class Main(Star):
    name = "astrbot_plugin_group_recall"

    def __init__(self, context: Context, config: AstrBotConfig | None = None):
        super().__init__(context)
        if config is None:
            # Reuse the loader's file and schema if it only passes the context.
            from astrbot.core.utils.astrbot_path import get_astrbot_config_path

            directory = Path(__file__).parent
            schema = json.loads(
                (directory / "_conf_schema.json").read_text("utf-8-sig")
            )
            path = Path(get_astrbot_config_path()) / f"{directory.name}_config.json"
            config = AstrBotConfig(config_path=str(path), schema=schema)
        self.config = config
        self.judge = Judge(self)
        self.memory: GroupMemory | None = None

    async def initialize(self):
        self.memory = GroupMemory(self)
        await self.memory.migrate_legacy(self.plugin_id)
        self.judge.attach(self.context.get_registered_star("astrbot"))

    @filter.on_astrbot_loaded()
    async def after_load(self):
        """Also runs on hot installs after core startup."""
        self.judge.attach(self.context.get_registered_star("astrbot"))
        if not self.judge.installed:
            self.logger.warning(
                "Native active reply hook unavailable. Check the built-in astrbot plugin."
            )
        if self.memory:
            await self.memory.resume()

    @filter.on_plugin_loaded()
    async def plugin_loaded(self, metadata):
        if metadata.name == "astrbot":
            self.judge.attach(metadata)

    @filter.on_plugin_unloaded()
    async def plugin_unloaded(self, metadata):
        if metadata.name == "astrbot" and metadata.reserved:
            self.judge.detach()

    async def terminate(self):
        await self.judge.close()
        if self.memory:
            await self.memory.close()

    def _notify(self, event):
        if not self.memory or not self.memory.options.get("enable"):
            return
        try:
            if scope := _scope(event):
                self.memory.notify(scope)
        except Exception as exc:
            self.logger.warning("Memory scheduling skipped (%s)", type(exc).__name__)

    @filter.event_message_type(
        filter.EventMessageType.GROUP_MESSAGE, priority=sys.maxsize - 3
    )
    async def observe(self, event: AstrMessageEvent):
        """Run after AstrBot's own native history handler, including on SKIP."""
        if event.get_extra("_current_platform_message_history_id") is not None:
            self._notify(event)

    @filter.on_llm_response(priority=-100)
    async def observed_reply(self, event: AstrMessageEvent, response: LLMResponse):
        """Check for the native bot history row after the core response hook."""
        if response.completion_text or response.result_chain:
            self.judge.answered(event, response)
            self._notify(event)

    @filter.on_llm_request(priority=100)
    async def recall(self, event: AstrMessageEvent, req: ProviderRequest):
        """Add temporary evidence only to the formal group reply."""
        if event.get_message_type() != MessageType.GROUP_MESSAGE:
            return
        # Other plugins may submit unrelated tasks using the same message event.
        source = getattr(
            event.get_extra("provider_request"), "_plugin_id", None
        ) or getattr(req, "_plugin_id", None)
        native = not source or source == self.judge.builtin_id
        self.judge.requested(event, native=native)
        if not native:
            return
        if not self.memory or not self.memory.options.get("enable"):
            return
        try:
            scope = _scope(event)
            if not scope or not self.memory.allowed(scope):
                return
            if any(
                getattr(p, "text", "").startswith(MEMORY_PREFIX)
                for p in req.extra_user_content_parts
            ):
                return
            # This hook runs before the native history block is consumed.
            recent = ""
            current = event.get_extra("_group_context_record_id")
            if self.judge.installed and current:
                group = self.judge.group
                ids = getattr(group, "_record_ids", {}).get(scope.origin, ())
                if current in ids:
                    # Concurrent messages after this turn must not change its topic.
                    end = ids.index(current)
                    records = group.raw_records.get(scope.origin, ())
                    recent = "\n".join(
                        s.partition("]: ")[-1][:220]
                        for s in islice(records, max(0, end - 4), end)
                    )
            async with asyncio.timeout(1):
                hint = await self.memory.recall(scope, event.get_message_str(), recent)
            if hint:
                req.extra_user_content_parts.append(TextPart(text=hint).mark_as_temp())
        except Exception as exc:
            self.logger.warning("Memory recall skipped (%s)", type(exc).__name__)

    @filter.after_message_sent()
    async def count_sent(self, event: AstrMessageEvent):
        if event.get_message_type() == MessageType.GROUP_MESSAGE:
            self.judge.sent(event)

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("群忆", alias={"grouprecall"})
    async def manage(
        self, event: AstrMessageEvent, action: str = "状态", arg: str = ""
    ):
        """检查接话状态，管理本群的事件摘要（仅限 AstrBot 管理员）。"""
        if not event.is_admin():
            return
        try:
            reply = await self._manage(event, action, arg)
        except Exception as exc:
            self.logger.warning("Memory administration failed (%s)", type(exc).__name__)
            reply = "处理失败，请查看插件日志。"
        yield event.plain_result(reply)
        event.stop_event()

    async def _manage(self, event, action, arg):
        scope = _scope(event)
        memory = self.memory
        if not scope or not memory:
            return "请在支持持久化且能识别群号的群聊中使用。"
        cfg = self.context.get_config(umo=scope.origin)["provider_ltm_settings"]
        active = cfg["active_reply"]
        allowed = memory.allowed(scope)
        state = await memory.read(scope)
        events = state["events"]
        if action == "状态":
            flags = []
            try:
                probability = self.judge.gate_probability
                gate = (
                    "关闭" if probability is None else f"开启 · {probability * 100:g}%"
                )
            except (TypeError, ValueError, OverflowError):
                gate = "配置无效，请填写 0～1"
            level = logging.getLevelName(self.logger.getEffectiveLevel())
            if not self.config.get("debug"):
                logs = "关闭"
            elif not self.logger.isEnabledFor(logging.INFO):
                logs = f"开启 · {level} 会过滤判断结果"
            else:
                logs = f"开启 · {level}"
                if self.judge.verbose and self.config.get("debug_content"):
                    logs += "（包含原文）"
            if not self.judge.installed:
                flags.append("未接管，检查插件冲突及版本")
            if not active["enable"]:
                flags.append("原生主动回复已关闭")
            elif active.get("possibility_reply"):
                flags.append("原生概率非零，停用插件后会恢复随机回复")
            if not scope.matches(active.get("whitelist", [])):
                flags.append("当前群不在主动回复白名单")
            if not cfg.get("group_icl_enable"):
                flags.append("未开启原生群聊上下文")
            if not cfg.get("group_message_history_enable"):
                flags.append("未开启原生持久化")
            if state["gap"]:
                flags.append("曾检测到已裁剪的历史，早期记录可能不完整")
            if allowed and scope in memory.errors:
                flags.append(
                    f"最近整理失败（{memory.errors[scope]}），检查摘要模型后可重新整理"
                )
            if not await self.context.conversation_manager.get_curr_conversation_id(
                scope.origin
            ):
                flags.append("尚无当前会话，请先 /new")
            return "\n".join(
                [
                    f"接话判断：{self.config.get('judge_mode', 'decision')} · {'已接管' if self.judge.installed else '未接管'}",
                    f"判断前概率筛选：{gate}",
                    f"判断日志：{logs}",
                    f"事件记忆：{'开启' if allowed else '未启用或不在范围'} · {len(events)} 件 · 进度 {state['cursor']}",
                    *flags,
                    HELP,
                ]
            )
        if action == "整理":
            if not allowed:
                return "请先检查插件记忆开关、白名单和原生持久化设置。"
            memory.notify(scope, force=True)
            return "已提交后台整理。稍后使用 /群忆 状态 或 /群忆 列表 查看。"
        if action == "删除" and arg:
            return await memory.edit(scope, arg)
        if action == "清空" and arg == "确认":
            return await memory.edit(scope, None)
        if action == "列表":
            if not events:
                return "本会话暂无事件摘要。"
            pages = (len(events) + 4) // 5
            if arg and (
                not arg.isdecimal() or len(arg) > 5 or not 1 <= int(arg) <= pages
            ):
                return f"请输入 1 至 {pages} 的页码。"
            page = int(arg or 1)
            items = events[::-1][(page - 1) * 5 : page * 5]
            return "\n".join(
                [f"本群往事 · {page}/{pages}"]
                + [
                    f"{item['id']} | {item['event_time'] or item['updated_at']} | {item['topic']}（{item['status']}）\n{item['summary']}"
                    for item in items
                ]
            )
        return HELP
