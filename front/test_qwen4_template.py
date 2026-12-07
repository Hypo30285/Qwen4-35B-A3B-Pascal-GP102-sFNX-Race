import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "front/vendor") not in sys.path:
    sys.path.insert(0, str(ROOT / "front/vendor"))

from front.frontend import ChatTemplate, openai_to_messages
from front.server import Service
from front.test_server import ByteTokenizer, CTX, MockEngine
import strata_tokenizer as ST


def _load_qwen4_tokenizer():
    tpath = ROOT / "data/tokenizer_qwen4"
    vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tpath / "token_type.json").read_text())
    meta = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
    model_meta = meta.get("model")
    ignore_merges = bool(
        meta["ignore_merges"]
        if "ignore_merges" in meta
        else (model_meta.get("ignore_merges", False) if isinstance(model_meta, dict) else False)
    )
    return ST.Tokenizer(tokens, merges, types, ignore_merges=ignore_merges)


class Qwen4ChatTemplateTests(unittest.TestCase):
    def setUp(self):
        self.qwen4_tpl = ChatTemplate(ROOT / "data/tokenizer_qwen4/chat_template.jinja")
        self.qwen38_tpl = ChatTemplate(ROOT / "front/chat_template.jinja")

    def test_qwen4_effort_levels_and_generation_extension(self):
        self.assertEqual(self.qwen4_tpl._effort_remap, {"medium": "high"})
        self.assertEqual(self.qwen38_tpl._effort_remap, {})

        msgs = [{"role": "user", "content": "Hello"}]
        low = self.qwen4_tpl.render(msgs, reasoning_effort="low")
        med = self.qwen4_tpl.render(msgs, reasoning_effort="medium")
        high = self.qwen4_tpl.render(msgs, reasoning_effort="xhigh")
        off = self.qwen4_tpl.render(msgs, enable_thinking=False)

        self.assertIn("Reasoning effort is set to low.", low)
        self.assertIn("Reasoning effort is set to high.", med)
        self.assertIn("Reasoning effort is set to xhigh.", high)
        self.assertIn("Reasoning effort is set to off.", off)

        # History turn with assistant response exercises the {% generation %} tag block.
        hist = [
            {"role": "user", "content": "1+1?"},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "2+2?"},
        ]
        rendered_hist = self.qwen4_tpl.render(hist, reasoning_effort="medium")
        self.assertIn("<|im_start|>assistant\n<think></think>2<|im_end|>", rendered_hist)

        # Qwen3.8 remains untouched (reasoning_effort=medium rendered directly).
        q38_med = self.qwen38_tpl.render(msgs, reasoning_effort="medium")
        self.assertIn("<|im_start|>assistant\n", q38_med)
        self.assertNotIn("Reasoning effort is set to high.", q38_med)

    def test_service_auto_effort_renders_qwen4_template(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=CTX), tok, self.qwen4_tpl)
        svc.config_effort = "auto"
        svc.reasoning_budget_tokens = 24576

        for prompt, expected_str in (
            ("Hi", "Reasoning effort is set to low."),
            (
                "Explain the architectural trade-offs between B-trees and LSM-trees for write-heavy local storage engines with lots of concurrent compactions and range scans across drives.",
                "Reasoning effort is set to high.",
            ),
            ("Prove the theorem and put the answer in \\boxed{}.", "Reasoning effort is set to xhigh."),
        ):
            req = svc.with_shared({"messages": [{"role": "user", "content": prompt}]}, "openai")
            msgs, tools, kw = openai_to_messages(req)
            rendered = self.qwen4_tpl.render(msgs, tools, **kw)
            self.assertIn(expected_str, rendered)

    def test_qwen4_tokenizer_anti_injection(self):
        tok = _load_qwen4_tokenizer()
        special_ids = tok.encode("<think></think>", parse_special=True)
        self.assertEqual(special_ids, [248068, 248069])
        literal_ids = tok.encode("<think></think>", parse_special=False)
        self.assertNotIn(248068, literal_ids)
        self.assertNotIn(248069, literal_ids)


if __name__ == "__main__":
    unittest.main()
