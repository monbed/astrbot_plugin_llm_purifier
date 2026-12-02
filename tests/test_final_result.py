"""回归测试：复杂格式发送决策只依赖当前消息链，不依赖中间代理标记。

使用 AstrBot API 替身，不连接模型、QQ 或渲染服务。
运行：python -m unittest discover -s tests -v
"""

import importlib.util
import sys
import types
import unittest
from enum import Enum
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch


class Plain:
    def __init__(self, text):
        self.text = text


class At:
    def __init__(self, qq, name=""):
        self.qq = qq
        self.name = name


class Image:
    def __init__(self, file):
        self.file = file

    @classmethod
    def fromURL(cls, url):
        return cls(url)

    @classmethod
    def fromFileSystem(cls, path):
        return cls(path)


class MessageChain:
    def __init__(self, chain=None):
        self.chain = [] if chain is None else chain
        self.use_markdown_ = None

    def message(self, text):
        self.chain.append(Plain(text))
        return self

    def use_markdown(self, use=True):
        self.use_markdown_ = use
        return self


class Result(MessageChain):
    def __init__(self, chain=None, llm=True):
        super().__init__(chain)
        self.llm = llm

    def is_llm_result(self):
        return self.llm


class Event:
    def __init__(self, result=None):
        self.result = result
        self.extras = {}

    def get_result(self):
        return self.result

    def get_extra(self, key, default=None):
        return self.extras.get(key, default)

    def set_extra(self, key, value):
        self.extras[key] = value

    def get_group_id(self):
        return "123456789"

    def get_platform_name(self):
        return "aiocqhttp"


class MessageType(Enum):
    GROUP_MESSAGE = "GroupMessage"


class Star:
    def __init__(self, context):
        self.context = context


class Filter:
    class EventMessageType:
        GROUP_MESSAGE = 1

    @staticmethod
    def decorator(*args, **kwargs):
        return lambda func: func

    event_message_type = decorator
    on_llm_response = decorator
    on_decorating_result = decorator
    on_waiting_llm_request = decorator


def load_plugin():
    """仅在导入插件时提供替身，导入后恢复 sys.modules，避免污染其他测试。"""
    modules = {}
    exports = {
        "astrbot": {},
        "astrbot.api": {"logger": MagicMock(), "AstrBotConfig": dict},
        "astrbot.api.event": {
            "filter": Filter,
            "AstrMessageEvent": Event,
            "MessageChain": MessageChain,
        },
        "astrbot.api.star": {"Context": object, "Star": Star},
        "astrbot.api.provider": {"LLMResponse": object},
        "astrbot.api.platform": {"MessageType": MessageType},
        "astrbot.api.message_components": {"At": At, "Image": Image, "Plain": Plain},
    }
    for name, values in exports.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        modules[name] = module
    path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("purifier_test_main", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


plugin_module = load_plugin()
FLAG = plugin_module.T2I_FLAG_KEY
TABLE = "| a | b |\n| --- | --- |\n| 1 | 2 |"
CODE = "```python\n    x = 1\n\n    print(x)\n```"
FORMULA = r"\[ x = \frac{1}{2} \]"
NESTED_LIST = "- parent\n    - child"
IMAGE_URL = "https://example.invalid/rendered.png"


class FinalResultTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.plugin = plugin_module.LLMPurifierPlugin(object(), {})
        self.plugin._render_high_quality = AsyncMock(return_value=IMAGE_URL)
        self.plugin.text_to_image = AsyncMock(return_value=IMAGE_URL)
        self.plugin._relay_to_official = AsyncMock(return_value=False)
        self.plugin._process_at = AsyncMock()
        self.plugin._log_box = MagicMock()
        self.event = Event()

    async def response(self, text):
        response = types.SimpleNamespace(completion_text=text)
        await self.plugin.on_llm_resp(self.event, response)
        return response

    def assert_not_sent(self):
        self.plugin._render_high_quality.assert_not_awaited()
        self.plugin.text_to_image.assert_not_awaited()
        self.plugin._relay_to_official.assert_not_awaited()

    async def test_response_hook_preserves_rich_text_without_marking_or_logging(self):
        for text in (TABLE, CODE, FORMULA):
            with self.subTest(text=text):
                self.event.set_extra(FLAG, True)
                response = await self.response(text)
                self.assertEqual(response.completion_text, text)
                self.assertIs(self.event.get_extra(FLAG), False)
        self.plugin._log_box.assert_not_called()
        self.assert_not_sent()

    async def test_response_hook_clears_flag_on_every_early_return(self):
        for response in (None, types.SimpleNamespace(completion_text="")):
            with self.subTest(response=response):
                self.event.set_extra(FLAG, True)
                await self.plugin.on_llm_resp(self.event, response)
                self.assertIs(self.event.get_extra(FLAG), False)
        self.event.set_extra(plugin_module.ORIGIN_EXTRA_KEY, plugin_module.ORIGIN_PLUGIN)
        self.event.set_extra(FLAG, True)
        response = await self.response(TABLE)
        self.assertEqual(response.completion_text, TABLE)
        self.assertIs(self.event.get_extra(FLAG), False)
        self.assert_not_sent()

    async def test_child_rich_main_plain_with_both_hook_orders(self):
        for order in ((TABLE, "已经查到结果。"), ("已经查到结果。", TABLE)):
            with self.subTest(order=order):
                for text in order:
                    await self.response(text)
                plain = Plain("已经查到结果。")
                result = Result([plain])
                self.event.result = result
                # 模拟其他调用路径留下的旧标记，发送阶段仍必须以 chain 为准。
                self.event.set_extra(FLAG, True)
                await self.plugin.on_decorating(self.event)
                self.assertEqual(result.chain, [plain])
                self.assertIs(self.event.get_extra(FLAG), False)
        self.assert_not_sent()
        self.plugin._log_box.assert_not_called()
        self.assertEqual(self.plugin._process_at.await_count, 2)

    async def test_child_plain_after_main_rich_does_not_disable_rendering(self):
        main_response = await self.response(TABLE)
        await self.response("子代理的普通摘要。")
        self.event.result = Result([Plain(main_response.completion_text)])
        await self.plugin.on_decorating(self.event)
        self.plugin._render_high_quality.assert_awaited_once_with(TABLE)
        self.assertIsInstance(self.event.result.chain[0], Image)
        self.assertIs(self.event.get_extra(FLAG), True)

    async def test_final_plain_without_a_main_response_hook_ignores_stale_flag(self):
        await self.response(CODE)
        self.event.result = Result([Plain("最终只发送文字。")])
        await self.plugin.on_decorating(self.event)
        self.assert_not_sent()
        self.plugin._process_at.assert_awaited_once()

    async def test_final_rich_without_any_response_hook_is_detected(self):
        self.event.result = Result([Plain(FORMULA)])
        self.event.set_extra(FLAG, False)
        await self.plugin.on_decorating(self.event)
        self.plugin._render_high_quality.assert_awaited_once_with(FORMULA)

    async def test_preceding_plugin_changes_are_rechecked(self):
        await self.response(TABLE)
        self.event.result = Result([Plain("其他插件改为普通文字。")])
        await self.plugin.on_decorating(self.event)
        self.assert_not_sent()
        self.plugin._process_at.reset_mock()
        await self.response("最初是普通文字。")
        self.event.result = Result([Plain(CODE)])
        await self.plugin.on_decorating(self.event)
        self.plugin._render_high_quality.assert_awaited_once_with(CODE)

    async def test_decorating_early_returns_clear_stale_flag(self):
        for result in (None, Result([]), Result([Image(IMAGE_URL)]), Result([Plain(TABLE)], llm=False)):
            with self.subTest(result=result):
                self.event.result = result
                self.event.set_extra(FLAG, True)
                await self.plugin.on_decorating(self.event)
                self.assertIs(self.event.get_extra(FLAG), False)
        self.assert_not_sent()

    async def test_scope_chat_and_plugin_options_are_respected(self):
        for scope in (plugin_module.SCOPE_CHAT_ONLY, plugin_module.SCOPE_CHAT_AND_PLUGIN):
            for origin in (plugin_module.ORIGIN_CHAT, plugin_module.ORIGIN_PLUGIN):
                with self.subTest(scope=scope, origin=origin):
                    self.plugin.config["scope"] = scope
                    self.plugin._render_high_quality.reset_mock()
                    self.plugin._relay_to_official.reset_mock()
                    self.plugin._process_at.reset_mock()
                    self.event.set_extra(plugin_module.ORIGIN_EXTRA_KEY, origin)
                    self.event.result = Result([Plain(TABLE)])
                    self.event.set_extra(FLAG, True)
                    await self.plugin.on_decorating(self.event)
                    allowed = scope == plugin_module.SCOPE_CHAT_AND_PLUGIN or origin == plugin_module.ORIGIN_CHAT
                    self.assertEqual(self.plugin._render_high_quality.await_count, int(allowed))
                    self.assertIs(self.event.get_extra(FLAG), allowed)
                    self.plugin._process_at.assert_not_awaited()

    async def test_total_switch_and_each_disabled_category(self):
        cases = (("enable", TABLE), ("formula", FORMULA), ("table", TABLE), ("code_block", CODE), ("nested_list", NESTED_LIST))
        for disabled_key, text in cases:
            with self.subTest(disabled_key=disabled_key):
                self.plugin.config["t2i"] = {"nested_list": True, disabled_key: False}
                self.event.result = Result([Plain(text)])
                self.event.set_extra(FLAG, True)
                await self.plugin.on_decorating(self.event)
                self.assertIs(self.event.get_extra(FLAG), False)
        self.assert_not_sent()

    async def test_split_plain_rich_content_and_whitespace_are_preserved(self):
        cases = (
            ([r"\fr", "ac{1}{2}"], r"\frac{1}{2}"),
            (["$$", "x=1", "$$"], "$$x=1$$"),
            (["```python", "\n", "    x = 1", "\n\n", "    print(x)", "\n```"], CODE),
            (["| a | b |\n| -", "-- | --- |\n| 1 | 2 |"], TABLE),
        )
        for parts, expected in cases:
            with self.subTest(parts=parts):
                self.plugin._render_high_quality.reset_mock()
                self.plugin._relay_to_official.reset_mock()
                self.event.result = Result([Plain(text) for text in parts])
                await self.plugin.on_decorating(self.event)
                self.plugin._render_high_quality.assert_awaited_once_with(expected)
                self.plugin._relay_to_official.assert_awaited_once_with(self.event, expected)

    async def test_split_inline_fence_does_not_invent_a_multiline_code_block(self):
        parts = [Plain("```"), Plain("x```"), Plain(" ")]
        self.event.result = Result(parts)
        self.event.set_extra(FLAG, True)
        await self.plugin.on_decorating(self.event)
        self.assertEqual(self.event.result.chain, parts)
        self.assertIs(self.event.get_extra(FLAG), False)
        self.assert_not_sent()

    async def test_plain_fallback_still_converts_fake_at(self):
        self.plugin._process_at = plugin_module.LLMPurifierPlugin._process_at.__get__(self.plugin)
        self.event.result = Result([Plain("你好 @123456789")])
        self.event.set_extra(FLAG, True)
        await self.plugin.on_decorating(self.event)
        self.assert_not_sent()
        self.assertTrue(any(isinstance(comp, At) and comp.qq == "123456789" for comp in self.event.result.chain))

    async def test_rich_render_preserves_non_plain_components(self):
        extra = [At("123456789"), Image("attachment.png")]
        self.event.result = Result([extra[0], Plain(TABLE), extra[1]])
        await self.plugin.on_decorating(self.event)
        self.assertEqual(self.event.result.chain[1:], extra)
        self.plugin._render_high_quality.assert_awaited_once_with(TABLE)

    async def test_official_success_replaces_only_text(self):
        self.plugin._relay_to_official.return_value = True
        extra = Image("attachment.png")
        self.event.result = Result([Plain(TABLE), extra])
        await self.plugin.on_decorating(self.event)
        self.assertEqual(self.event.result.chain, [extra])
        self.plugin._relay_to_official.assert_awaited_once_with(self.event, TABLE)
        self.plugin._render_high_quality.assert_not_awaited()

    async def test_also_send_image_keeps_both_delivery_paths(self):
        self.plugin.config["official_relay"] = {"also_send_image": True}
        self.plugin._relay_to_official.return_value = True
        self.event.result = Result([Plain(TABLE)])
        await self.plugin.on_decorating(self.event)
        self.plugin._relay_to_official.assert_awaited_once_with(self.event, TABLE)
        self.plugin._render_high_quality.assert_awaited_once_with(TABLE)
        self.assertIsInstance(self.event.result.chain[0], Image)

    async def test_rendering_fallbacks_retain_text_on_total_failure(self):
        self.plugin._render_high_quality.side_effect = RuntimeError("renderer offline")
        self.event.result = Result([Plain(TABLE)])
        await self.plugin.on_decorating(self.event)
        self.plugin.text_to_image.assert_awaited_once_with(TABLE, return_url=True)
        self.assertIsInstance(self.event.result.chain[0], Image)
        self.plugin.text_to_image.side_effect = RuntimeError("fallback offline")
        plain = Plain(TABLE)
        self.event.result = Result([plain])
        await self.plugin.on_decorating(self.event)
        self.assertEqual(self.event.result.chain, [plain])

    async def test_late_child_hook_during_render_cannot_change_local_decision(self):
        async def render(text):
            await self.response("迟到的子代理摘要。")
            return IMAGE_URL

        self.plugin._render_high_quality.side_effect = render
        self.event.result = Result([Plain(CODE)])
        await self.plugin.on_decorating(self.event)
        self.plugin._render_high_quality.assert_awaited_once_with(CODE)
        self.assertIsInstance(self.event.result.chain[0], Image)

    async def test_plain_final_never_relays_even_with_both_delivery_modes_enabled(self):
        self.plugin.config["official_relay"] = {
            "enable": True,
            "group_map": ["123456789:A44E8413A363E09453BD414E320D3494"],
            "also_send_image": True,
        }
        await self.response(TABLE)
        plain = Plain("主代理最终只回复普通文字。")
        self.event.result = Result([plain])
        self.event.set_extra(FLAG, True)
        await self.plugin.on_decorating(self.event)
        self.assertEqual(self.event.result.chain, [plain])
        self.assertIs(self.event.get_extra(FLAG), False)
        self.assert_not_sent()
        self.plugin._process_at.assert_awaited_once()

    async def test_late_child_hook_during_relay_cannot_change_local_decision(self):
        async def relay(event, text):
            self.assertEqual(text, TABLE)
            await self.response(CODE)
            return True

        self.plugin._relay_to_official.side_effect = relay
        extra = Image("attachment.png")
        self.event.result = Result([Plain(TABLE), extra])
        await self.plugin.on_decorating(self.event)
        self.plugin._relay_to_official.assert_awaited_once_with(self.event, TABLE)
        self.plugin._render_high_quality.assert_not_awaited()
        self.assertEqual(self.event.result.chain, [extra])

    async def test_reused_event_does_not_carry_flag_to_a_later_plain_result(self):
        self.event.result = Result([Plain(TABLE)])
        await self.plugin.on_decorating(self.event)
        self.assertIs(self.event.get_extra(FLAG), True)
        self.plugin._render_high_quality.reset_mock()
        self.plugin._relay_to_official.reset_mock()
        self.plugin._log_box.reset_mock()

        plain = Plain("第二条只发文字。")
        self.event.result = Result([plain])
        await self.plugin.on_decorating(self.event)
        self.assertEqual(self.event.result.chain, [plain])
        self.assertIs(self.event.get_extra(FLAG), False)
        self.assert_not_sent()
        self.plugin._log_box.assert_not_called()

    async def test_detection_log_uses_current_sending_text_only(self):
        await self.response(TABLE)
        self.plugin._log_box.assert_not_called()
        self.event.result = Result([Plain(CODE)])
        await self.plugin.on_decorating(self.event)
        self.plugin._log_box.assert_called_once()
        title, lines = self.plugin._log_box.call_args.args
        self.assertIn("待发送回复", title)
        self.assertEqual(lines[0], "类型: 多行代码块")
        self.assertIn(self.plugin._preview(CODE), lines[1])


if __name__ == "__main__":
    unittest.main()
