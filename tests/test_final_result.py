"""回归测试：净化和转图都只在发送前按实际要发送的回复处理。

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

    def message(self, text):
        self.chain.append(Plain(text))
        return self

    def use_markdown(self, use=True):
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


REGISTERED_HOOKS: dict[str, list[str]] = {}


def hook(name):
    """装饰器替身：记录插件用这个钩子注册了哪些方法。"""

    def decorator(*args, **kwargs):
        def register(func):
            REGISTERED_HOOKS.setdefault(name, []).append(func.__name__)
            return func

        return register

    return staticmethod(decorator)


class Filter:
    class EventMessageType:
        GROUP_MESSAGE = 1

    event_message_type = hook("event_message_type")
    on_llm_response = hook("on_llm_response")
    on_decorating_result = hook("on_decorating_result")
    on_waiting_llm_request = hook("on_waiting_llm_request")


def load_plugin():
    """只在导入插件时提供 astrbot 替身，导入后恢复 sys.modules。"""
    exports = {
        "astrbot": {},
        "astrbot.api": {"logger": MagicMock(), "AstrBotConfig": dict},
        "astrbot.api.event": {
            "filter": Filter,
            "AstrMessageEvent": Event,
            "MessageChain": MessageChain,
        },
        "astrbot.api.star": {"Context": object, "Star": Star},
        "astrbot.api.platform": {"MessageType": MessageType},
        "astrbot.api.message_components": {"At": At, "Image": Image, "Plain": Plain},
    }
    modules = {}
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
TABLE = "| a | b |\n| --- | --- |\n| 1 | 2 |"
CODE = "```python\n    x = 1\n    print(x)\n```"
FORMULA = r"\[ x = \frac{1}{2} \]"
NESTED_LIST = "- parent\n    - child"
THINKING = "Let me analyze the request and decide how to answer it."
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

    async def send(self, chain, llm=True):
        """模拟发送前的 on_decorating_result，返回处理后的消息链。"""
        self.event.result = Result(chain, llm=llm)
        await self.plugin.on_decorating(self.event)
        return self.event.result.chain

    @staticmethod
    def texts(chain):
        return [c.text for c in chain if isinstance(c, Plain)]

    def assert_sent_as_text(self):
        self.plugin._render_high_quality.assert_not_awaited()
        self.plugin.text_to_image.assert_not_awaited()
        self.plugin._relay_to_official.assert_not_awaited()

    # ---- 子代理的回复不受影响 ----

    async def test_plugin_does_not_handle_llm_responses(self):
        # 子代理的回复只会经过 on_llm_response；插件不注册它，就不会改写交还主代理的内容。
        self.assertNotIn("on_llm_response", REGISTERED_HOOKS)
        self.assertEqual(REGISTERED_HOOKS["on_decorating_result"], ["on_decorating"])

    async def test_plain_reply_is_sent_as_text_even_when_relay_is_enabled(self):
        self.plugin.config["official_relay"] = {
            "enable": True,
            "group_map": ["123456789:A44E8413A363E09453BD414E320D3494"],
            "also_send_image": True,
        }
        chain = await self.send([Plain("已经查到结果。")])
        self.assertEqual(self.texts(chain), ["已经查到结果。"])
        self.assert_sent_as_text()
        self.plugin._process_at.assert_awaited_once()

    # ---- 净化在发送前进行 ----

    async def test_plain_reply_has_markdown_removed(self):
        chain = await self.send([Plain("**结论**：详见[文档](https://example.invalid/doc)")])
        self.assertEqual(self.texts(chain), ["结论：详见文档"])
        self.assert_sent_as_text()
        self.plugin._log_box.assert_called_once()
        title, lines = self.plugin._log_box.call_args.args
        self.assertIn("移除", title)
        self.assertIn("**结论**", lines[0])
        self.assertIn("结论：详见文档", lines[1])

    async def test_reply_without_markdown_is_untouched_and_not_logged(self):
        plain = Plain("已经查到结果。")
        self.assertEqual(await self.send([plain]), [plain])
        self.plugin._log_box.assert_not_called()

    async def test_markdown_is_kept_when_removal_is_disabled(self):
        self.plugin.config["remove_markdown"] = False
        chain = await self.send([Plain("**结论**")])
        self.assertEqual(self.texts(chain), ["**结论**"])
        self.plugin._log_box.assert_not_called()

    async def test_each_text_segment_is_cleaned_in_place(self):
        attachment = Image("attachment.png")
        chain = await self.send([Plain("**第一段**"), attachment, Plain("  "), Plain("`第二段`")])
        self.assertEqual(self.texts(chain), ["第一段", "  ", "第二段"])
        self.assertIs(chain[1], attachment)

    async def test_original_components_are_not_modified(self):
        # 消息链和其中的组件与 LLM 响应对象共用，改写时必须换成新的列表和组件。
        original = [Plain("**结论**")]
        chain = await self.send(original)
        self.assertEqual(original[0].text, "**结论**")
        self.assertEqual(len(original), 1)
        self.assertIsNot(chain, original)
        self.assertIsNot(chain[0], original[0])

    async def test_thinking_is_removed_only_when_enabled(self):
        text = f"{THINKING}\n\n这是**正式**回复。"
        self.assertEqual(self.texts(await self.send([Plain(text)])), [f"{THINKING}\n\n这是正式回复。"])

        self.plugin.config["remove_thinking"] = True
        self.assertEqual(self.texts(await self.send([Plain(text)])), ["这是正式回复。"])

    async def test_thinking_is_removed_before_rendering_rich_reply(self):
        self.plugin.config["remove_thinking"] = True
        await self.send([Plain(f"{THINKING}\n\n对比如下：\n{TABLE}")])
        self.plugin._render_high_quality.assert_awaited_once_with(f"对比如下：\n{TABLE}")

    # ---- 复杂格式：保留 Markdown 并转图或代发 ----

    async def test_rich_reply_keeps_markdown_and_is_rendered(self):
        for rich in (TABLE, CODE, FORMULA):
            with self.subTest(rich=rich):
                self.plugin._render_high_quality.reset_mock()
                self.plugin._log_box.reset_mock()
                text = f"**结论**\n\n{rich}"
                chain = await self.send([Plain(text)])
                self.plugin._render_high_quality.assert_awaited_once_with(text)
                self.assertEqual(chain[0].file, IMAGE_URL)
                self.plugin._log_box.assert_called_once()
                self.assertIn("转图", self.plugin._log_box.call_args.args[0])
        self.plugin._process_at.assert_not_awaited()

    async def test_text_segments_are_joined_with_newlines(self):
        chain = await self.send([Plain("对比如下："), Plain("  "), Plain(TABLE), Plain("以上。")])
        expected = f"对比如下：\n{TABLE}\n以上。"
        self.plugin._relay_to_official.assert_awaited_once_with(self.event, expected)
        self.plugin._render_high_quality.assert_awaited_once_with(expected)
        self.assertEqual(len(chain), 1)

    async def test_disabled_formats_are_sent_as_text(self):
        self.plugin.config["remove_markdown"] = False
        cases = (
            ("enable", TABLE),
            ("formula", FORMULA),
            ("table", TABLE),
            ("code_block", CODE),
            ("nested_list", NESTED_LIST),
        )
        for disabled, text in cases:
            with self.subTest(disabled=disabled):
                self.plugin.config["t2i"] = {"nested_list": True, disabled: False}
                self.assertEqual(self.texts(await self.send([Plain(text)])), [text])
        self.assert_sent_as_text()

    async def test_disabled_format_is_cleaned_like_plain_text(self):
        self.plugin.config["t2i"] = {"code_block": False}
        chain = await self.send([Plain("```python\nprint(1)\n```")])
        self.assertEqual(self.texts(chain), ["print(1)\n"])
        self.assert_sent_as_text()

    async def test_rendering_keeps_non_text_components(self):
        at, attachment = At("123456789"), Image("attachment.png")
        chain = await self.send([at, Plain(TABLE), attachment])
        self.assertEqual(chain[0].file, IMAGE_URL)
        self.assertEqual(chain[1:], [at, attachment])

    async def test_relay_success_removes_text_unless_also_sending_image(self):
        self.plugin._relay_to_official.return_value = True
        attachment = Image("attachment.png")
        self.assertEqual(await self.send([Plain(TABLE), attachment]), [attachment])
        self.plugin._render_high_quality.assert_not_awaited()

        self.plugin.config["official_relay"] = {"also_send_image": True}
        chain = await self.send([Plain(TABLE)])
        self.plugin._render_high_quality.assert_awaited_once_with(TABLE)
        self.assertEqual(chain[0].file, IMAGE_URL)

    async def test_render_failure_falls_back_to_default_renderer_then_text(self):
        self.plugin._render_high_quality.side_effect = RuntimeError("renderer offline")
        chain = await self.send([Plain(TABLE)])
        self.plugin.text_to_image.assert_awaited_once_with(TABLE, return_url=True)
        self.assertEqual(chain[0].file, IMAGE_URL)

        self.plugin.text_to_image.side_effect = RuntimeError("fallback offline")
        plain = Plain(TABLE)
        self.assertEqual(await self.send([plain]), [plain])

    # ---- 处理范围与假 @ ----

    async def test_results_outside_scope_are_left_alone(self):
        for text in ("**固定文本**", TABLE):
            with self.subTest(text=text):
                plain = Plain(text)
                self.assertEqual(await self.send([plain], llm=False), [plain])
                self.assertEqual(plain.text, text)

        self.event.set_extra(plugin_module.ORIGIN_EXTRA_KEY, plugin_module.ORIGIN_PLUGIN)
        plain = Plain("**插件触发的回复**")
        self.assertEqual(await self.send([plain]), [plain])
        self.event.result = None
        await self.plugin.on_decorating(self.event)
        self.assert_sent_as_text()
        self.plugin._process_at.assert_not_awaited()
        self.plugin._log_box.assert_not_called()

        self.plugin.config["scope"] = plugin_module.SCOPE_CHAT_AND_PLUGIN
        self.assertEqual(self.texts(await self.send([Plain("**插件触发的回复**")])), ["插件触发的回复"])
        await self.send([Plain(TABLE)])
        self.plugin._render_high_quality.assert_awaited_once_with(TABLE)

    async def test_plain_reply_still_gets_fake_at_converted(self):
        self.plugin._process_at = plugin_module.LLMPurifierPlugin._process_at.__get__(self.plugin)
        chain = await self.send([Plain("**你好** @123456789")])
        self.assertTrue(any(isinstance(c, At) and c.qq == "123456789" for c in chain))
        self.assertEqual(self.texts(chain)[0], "你好")
        self.assert_sent_as_text()


if __name__ == "__main__":
    unittest.main()
