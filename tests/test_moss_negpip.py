import sys
import unittest
from unittest.mock import Mock, patch

import torch
from moss_support import (
    Clip,
    HFTokenizer,
    MOSSImage,
    Patcher,
    Tokenizer,
    applied,
    comfy_boundary,
)

from src import negpip_moss as moss
from src.moss_prompt import compile_moss_prompt, parse_moss_prompt, token_scales


class MossEncodingTests(unittest.TestCase):
    def test_one_contextual_encoding_and_native_empty_branch(self):
        clip = Clip()
        encoder = clip.patcher.model.qwen35_9b
        encoder.encode = Mock(wraps=encoder.encode)
        pos, neg, compiled = moss.encode_moss_prompt(clip, "a (red:1.5) mug", "(blur:0.4), (text:0.7)")
        self.assertEqual(compiled, "a (red:1.5) mug, (blur:-0.4), (text:-0.7)")
        self.assertEqual(clip.tokenizer.seen, ["a red mug, blur, text", ""])
        self.assertEqual(encoder.encode.call_count, 2)
        embeddings, meta = pos[0]
        self.assertEqual(embeddings.shape[:2], meta["attention_mask"].shape)
        # Native header, 'a ', 'red', ' mug, ', 'blur', ', ', 'text', native suffix.
        expected = [1.0] * 5 + [1.5] * 3 + [1.0] * 6 + [-0.4] * 4 + [1.0] * 2 + [-0.7] * 4 + [1.0] * 4
        torch.testing.assert_close(meta[moss.STRENGTH_KEY], torch.tensor([expected]))
        self.assertNotIn(moss.STRENGTH_KEY, neg[0][1])
        native = clip.encode_from_tokens_scheduled(clip.tokenize("a red mug, blur, text"))
        torch.testing.assert_close(embeddings, native[0][0], rtol=0, atol=0)

    def test_plain_text_and_layout_are_preserved_exactly(self):
        for text in [
            "a cat\non a table, 16:9 (wide)",
            "€2,50",
            "(a sign)  with  spaces",
            '{"summary":{"caption":"(blue:2)"},"items":[{"text":"€2,50","bbox":[-1,2,3,4]}]}',
        ]:
            with self.subTest(text=text):
                clip = Clip()
                pos, _, compiled = moss.encode_moss_prompt(clip, text, "")
                self.assertEqual(compiled, text)
                self.assertEqual(clip.tokenizer.seen, [text, ""])
                self.assertNotIn(moss.STRENGTH_KEY, pos[0][1])

    def test_only_text_after_layout_receives_weights(self):
        layout = '{"summary":{"caption":"(red:-1)"},"items":[{"text":"€2,50","bbox":[1,2,3,4]}]}'
        compiled = compile_moss_prompt(layout + "\n(logo:1.5)", "blur")
        text, scales = parse_moss_prompt(compiled)
        self.assertEqual(text, layout + "\nlogo, blur")
        self.assertEqual(scales, [1.0] * (len(layout) + 1) + [1.5] * 4 + [1.0] * 2 + [-1.0] * 4)
        self.assertEqual(parse_moss_prompt(compile_moss_prompt(layout, "blur"))[0], layout + "\nblur")

    def test_zero_inline_and_negative_removal(self):
        for pos, neg, expected in [
            ("portrait", "(blur:0)", "portrait"),
            ("portrait, (blur:0), realistic", "", "portrait, realistic"),
            ("portrait", "(blur:0), (text:0.7)", "portrait, text"),
            ("(blur:0) portrait", "", "portrait"),
        ]:
            text, _ = parse_moss_prompt(compile_moss_prompt(pos, neg))
            self.assertEqual(text, expected)

    def test_nested_decimal_and_exponent_weights_and_escaped_groups(self):
        text, scales = parse_moss_prompt(r"  ((red:1.2):1.5) (mug:-2.5e-1) \(literal:2\)  ")
        self.assertEqual(text, "red mug (literal:2)")
        self.assertAlmostEqual(scales[0], 1.8)
        self.assertEqual(scales[4:7], [-0.25] * 3)
        self.assertEqual(scales[7:], [1.0] * len(" (literal:2)"))
        with self.assertRaisesRegex(ValueError, "finite"):
            parse_moss_prompt("portrait, (blur:-1e999)")

    def test_fast_offsets_cover_leading_spaces_and_split_unicode(self):
        tok = Mock(is_fast=True)
        tok.encode = HFTokenizer().encode
        tok.return_value = {"input_ids": [11, 12, 13, 14], "offset_mapping": [(0, 1), (1, 5), (5, 7), (6, 7)]}
        rows = [[(i, 1.0) for i in [1, 2, 3, 11, 12, 13, 14, 4, 5, 6, 7]]]
        text, scales = parse_moss_prompt("a (red:1.5) (🥇:-.4)")
        weights = token_scales(tok, rows, text, scales)
        self.assertEqual(weights, [1.0] * 4 + [1.5, -0.4, -0.4] + [1.0] * 4)
        tok.return_value["input_ids"][0] = 123
        with self.assertRaisesRegex(ValueError, "align"):
            token_scales(tok, rows, text, scales)

    def test_slow_tokenizer_tracks_utf8_bytes(self):
        tok = HFTokenizer()
        tok.is_fast = False
        tok.byte_decoder = {"A": 0xC3, "B": 0xA9, "C": 32, "D": ord("x")}
        tok.convert_ids_to_tokens = lambda ids: ["A", "B", "CD"]
        rows = [[(i, 1.0) for i in [1, 2, 3, 11, 12, 13, 4, 5, 6, 7]]]
        text, scales = parse_moss_prompt("(é:-1) (x:2)")
        self.assertEqual(token_scales(tok, rows, text, scales), [1.0] * 3 + [-1.0, -1.0, 2.0] + [1.0] * 4)

    def test_template_mismatch_and_changed_sequence_length_fail_clearly(self):
        rows = Tokenizer().tokenize_with_weights("cat")[moss.ENCODER]
        rows[0][-1] = (999, 1.0)
        with self.assertRaisesRegex(ValueError, "chat template"):
            token_scales(HFTokenizer(), rows, "cat", [-1.0] * 3)
        clip = Clip()
        clip.encode_from_tokens_scheduled = Mock(return_value=[[torch.zeros(1, 2, 4), {}]])
        with self.assertRaisesRegex(ValueError, "sequence length"):
            moss.encode_moss_prompt(clip, "cat", "blur")

    def test_all_scheduled_entries_keep_their_metadata(self):
        clip = Clip()
        original = clip.encode_from_tokens_scheduled

        def scheduled(tokens):
            embeddings, meta = original(tokens)[0]
            return [[embeddings, dict(meta, clip_start_percent=start)] for start in (0.0, 0.5)]

        clip.encode_from_tokens_scheduled = scheduled
        pos, neg, _ = moss.encode_moss_prompt(clip, "(cat:1.5)", "blur")
        for i, (_, meta) in enumerate(pos):
            self.assertEqual(meta["clip_start_percent"], i / 2)
            self.assertIn("attention_mask", meta)
            self.assertIn(moss.STRENGTH_KEY, meta)
            self.assertNotIn(moss.STRENGTH_KEY, neg[i][1])


class MossProjectionTests(unittest.TestCase):
    def test_only_negative_text_values_change_for_fused_and_unfused(self):
        text_scales = torch.tensor([[1.0, -0.4, 1.0], [1.0, -0.7, 1.0]])
        token = moss._RUNTIME.set(moss._Runtime(text_scales, image_tokens=2))
        try:
            for fused in (False, True):
                for text_only in (False, True):
                    sequence = 3 if text_only else 5
                    width = 12 if fused else 4
                    data = torch.arange(2 * sequence * width, dtype=torch.float32).reshape(2, sequence, width)
                    original_data = data.clone()
                    # A pre-existing projection/LoRA result must be used intact.
                    original = Mock(return_value=data)
                    out = moss.make_projection_forward(original, fused=fused, text_only=text_only)("input")
                    original.assert_called_once_with("input")
                    expected = data.clone()
                    start = 0 if text_only else 2
                    expected[:, start + 1, 8 if fused else 0 :] *= torch.tensor([-0.4, -0.7])[:, None]
                    torch.testing.assert_close(out, expected)
                    torch.testing.assert_close(data, original_data)
        finally:
            moss._RUNTIME.reset(token)

    def test_no_active_call_returns_original_projection_object(self):
        output = torch.randn(1, 3, 12)
        fn = moss.make_projection_forward(lambda: output, fused=True, text_only=True)
        self.assertIs(fn(), output)

    def test_projection_patch_is_not_applied_twice_on_shared_model(self):
        original = Mock(return_value=torch.ones(1, 3, 12))
        first = moss.make_projection_forward(original, fused=True, text_only=True)
        second = moss.make_projection_forward(first, fused=True, text_only=True)
        token = moss._RUNTIME.set(moss._Runtime(torch.tensor([[1.0, -0.4, 1.0]]), 0))
        try:
            out = second()
            torch.testing.assert_close(out[0, 1, 8:], torch.full((4,), -0.4))
            original.assert_called_once()
        finally:
            moss._RUNTIME.reset(token)


class MossRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.ones(2, 4, 2, 3)
        self.context = torch.arange(2 * 6 * 4, dtype=torch.float32).reshape(2, 6, 4)
        self.extra = {moss.STRENGTH_KEY: torch.tensor([[1.0, 1.0, -0.25, -0.5, 1.25, 1.0]])}

    def test_batch_repeat_preserves_native_context_and_attention_bias(self):
        bias = torch.randn(1, 6)
        options = {"cond_or_uncond": [0], "custom": object()}

        def execute(x, timestep, context, transformer_options, **kwargs):
            self.assertIs(transformer_options, options)
            self.assertNotIn(moss.STRENGTH_KEY, kwargs)
            self.assertIs(context, self.context)
            self.assertIs(kwargs["context_attention_bias"], bias)
            state = moss._RUNTIME.get()
            self.assertEqual(state.image_tokens, 6)
            torch.testing.assert_close(state.text_scales, self.extra[moss.STRENGTH_KEY].repeat(2, 1))
            return context

        moss.moss_diffusion_wrapper(
            execute, self.x, torch.ones(2), self.context, options, context_attention_bias=bias, **self.extra
        )
        self.assertIsNone(moss._RUNTIME.get())

    def test_prompt_mean_uses_only_neutral_text_values_per_batch(self):
        for mean in (0.0, 0.5, 1.0):
            for fused in (False, True):
                data = torch.randn(2, 12, 12 if fused else 4)

                def project(*args, data=data, fused=fused, **kwargs):
                    return moss._scale_values(data, fused, False)

                result = moss.moss_diffusion_wrapper(
                    project, self.x, 1, self.context, prompt_mean=mean, **self.extra
                )
                expected = data.clone()
                text_values = expected[:, 6:, -4:]
                anchor = text_values[:, [0, 1, 5]].mean(1, keepdim=True) * mean
                text_values[:, 2:5] = (
                    anchor + (text_values[:, 2:5] - anchor) * torch.tensor([-0.25, -0.5, 1.25])[None, :, None]
                )
                torch.testing.assert_close(result, expected)
                self.assertTrue(torch.equal(result[:, :6], data[:, :6]))

    def test_keyword_arguments_and_state_restoration_on_failure(self):
        outer = moss._Runtime(torch.ones(1, 1), 1)
        token = moss._RUNTIME.set(outer)
        try:

            def fail(**kwargs):
                self.assertIsNot(moss._RUNTIME.get(), outer)
                raise RuntimeError("failure")

            with self.assertRaisesRegex(RuntimeError, "failure"):
                moss.moss_diffusion_wrapper(
                    fail, x=self.x, timestep=torch.ones(2), context=self.context, **self.extra
                )
            self.assertIs(moss._RUNTIME.get(), outer)
        finally:
            moss._RUNTIME.reset(token)

    def test_unconditional_and_positive_only_calls_do_not_inject(self):
        executor = Mock(return_value="unchanged")
        options = {"cond_or_uncond": [1]}
        self.assertEqual(
            moss.moss_diffusion_wrapper(executor, self.x, 1, self.context, options, **self.extra), "unchanged"
        )
        self.assertIs(executor.call_args.args[2], self.context)
        executor.reset_mock()
        moss.moss_diffusion_wrapper(executor, self.x, 1, self.context)
        self.assertIs(executor.call_args.args[2], self.context)

    def test_bad_metadata_and_reference_editing_fail_without_state_leaks(self):
        cases = [
            ({moss.STRENGTH_KEY: torch.ones(1, 3)}, "shape"),
            ({moss.STRENGTH_KEY: torch.full((1, 6), float("nan"))}, "finite"),
            ({"ref_latents": [self.x]}, "reference-image"),
            ({"ref_kv": self.x}, "reference-image"),
            ({"transformer_options": {"cond_or_uncond": [0, 1]}}, "separate"),
        ]
        for updates, message in cases:
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError, message):
                moss.moss_diffusion_wrapper(Mock(), self.x, 1, self.context, **{**self.extra, **updates})
            self.assertIsNone(moss._RUNTIME.get())


class MossNodeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.boundary = self.enterContext(comfy_boundary())

    def test_only_the_dedicated_node_exposes_moss_widgets(self):
        multi, dedicated = [node.define_schema() for node in self.boundary.nodes.NODES]
        self.assertEqual(multi.node_id, "ZImageNegPipPrompt")
        self.assertEqual(multi.display_name, "NegPiP Prompt (Multi-Model)")
        self.assertEqual(dedicated.node_id, "MOSSNegPipPrompt")
        self.assertEqual(dedicated.display_name, "NegPiP Prompt (MOSS)")
        self.assertTrue(multi.accept_all_inputs)
        sockets = ["model", "clip", "positive", "negative"]
        self.assertEqual([x.id for x in multi.inputs], sockets)
        self.assertEqual([x.id for x in dedicated.inputs[:4]], sockets)
        settings = {x.id: x.default for x in dedicated.inputs[4:] if x.optional}
        self.assertEqual(settings, {"moss_text_refiners": False, "moss_prompt_mean": 1.0})
        for node in (multi, dedicated):
            self.assertEqual(
                [x.display_name for x in node.outputs],
                ["patched_model", "positive", "negative", "compiled_prompt"],
            )

    def test_moss_node_rejects_other_families_and_older_comfyui(self):
        node = self.boundary.nodes.MossNegPipPrompt
        for family in ("Krea2", "Lumina2", "Anima", "SDXL", "Flux"):
            model = Patcher(getattr(self.boundary.model_base, family)())
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "Multi-Model"):
                node.execute(model=model, clip=Clip(), positive="cat", negative="")
        del self.boundary.model_base.MOSSImage
        with self.assertRaisesRegex(ValueError, "native MOSS"):
            node.execute(model=Patcher(MOSSImage()), clip=Clip(), positive="cat", negative="")

    def test_multi_model_krea_ignores_legacy_moss_settings(self):
        model, clip = Patcher(self.boundary.model_base.Krea2()), Clip()
        clip.patcher.model.qwen3vl_4b = object()
        krea = Mock()
        krea.patch_krea2_negpip.return_value = (model, clip)
        with patch.dict(sys.modules, {"src.negpip_krea2": krea}):
            output = self.boundary.nodes.NegPipPrompt.execute(
                model=model, clip=clip, positive="portrait", negative="blur",
                moss_text_refiners=True, moss_prompt_mean=0.0,
            )
        krea.patch_krea2_negpip.assert_called_once_with(model, clip)
        krea.validate_krea2_negpip_conditioning.assert_called_once_with(output[1])
        self.assertEqual(output[3], "portrait, (blur:-1)")
        self.assertNotIn(moss.PATCH_KEY, output[0].model_options)

    def test_legacy_moss_api_prompts_match_new_node(self):
        nodes = self.boundary.nodes
        model, clip = Patcher(MOSSImage()), Clip()
        for settings in ({}, {"moss_text_refiners": True, "moss_prompt_mean": 0.0}):
            args = dict(model=model, clip=clip, positive="(cat:1.2)", negative="blur", **settings)
            old, old_pos, _, old_text = nodes.NegPipPrompt.execute(**args)
            new, new_pos, _, new_text = nodes.MossNegPipPrompt.execute(**args)
            self.assertEqual(old_text, new_text)
            self.assertEqual(old.model_options, new.model_options)
            self.assertEqual(old.object_patches.keys(), new.object_patches.keys())
            torch.testing.assert_close(old_pos[0][0], new_pos[0][0])
            torch.testing.assert_close(old_pos[0][1][moss.STRENGTH_KEY], new_pos[0][1][moss.STRENGTH_KEY])

    def test_family_detection_includes_native_subclasses_and_retains_old_routes(self):
        family = self.boundary.nodes.NegPipPrompt._model_family
        self.assertEqual(family(Patcher(MOSSImage())), "moss")
        subclass = type("MossWrapper", (MOSSImage,), {})
        self.assertEqual(family(Patcher(subclass())), "moss")
        for name, expected in (("Krea2", "krea2"), ("Lumina2", "zimage"), ("Anima", "anima"), ("SDXL", "sd")):
            self.assertEqual(family(Patcher(getattr(self.boundary.model_base, name)())), expected)

    def test_node_encodes_and_changes_cfg_one_prediction_with_fused_or_split_qkv(self):
        for fused in (False, True):
            with self.subTest(fused=fused):
                model, clip = Patcher(MOSSImage(fused)), Clip()
                output = self.boundary.nodes.MossNegPipPrompt.execute(
                    model=model, clip=clip, positive="portrait", negative="(blur:0.4)"
                )
                m, positive, negative, compiled = output
                self.assertEqual(compiled, "portrait, (blur:-0.4)")
                self.assertNotIn(moss.STRENGTH_KEY, negative[0][1])
                self.assertNotIn(moss.PATCH_KEY, model.model_options)
                self.assertIsNot(m, model)
                self.assertEqual(m.model_options["user_patch"], "preserved")
                self.assertEqual(len(m.object_patches), 3)  # two main, extra_conds
                x = torch.randn(1, 4, 2, 2)
                context, metadata = positive[0]
                with applied(m):
                    conds = m.model.extra_conds(**metadata)
                    self.assertEqual(conds["original"], "preserved")
                    self.assertIn(moss.STRENGTH_KEY, conds)
                    wrapper = m.wrappers[("diffusion", moss.PATCH_KEY)]
                    baseline = wrapper(m.model.diffusion_model, x, 1, context, {})
                    modified = wrapper(m.model.diffusion_model, x, 1, context, {}, **metadata)
                    self.assertTrue(torch.isfinite(modified).all())
                    self.assertFalse(torch.allclose(baseline, modified))
                    self.assertIsNone(moss._RUNTIME.get())
                self.assertNotIn(
                    "forward", vars(m.model.diffusion_model.layers[0].proj["qkv" if fused else "v"])
                )

    def test_empty_or_zero_negative_has_native_prediction_and_no_tokenizer_leak(self):
        for negative in ("", "(blur:0)"):
            model, clip = Patcher(MOSSImage()), Clip()
            original_tokenizer_method = clip.tokenizer.tokenize_with_weights
            m, positive, _, _ = self.boundary.nodes.NegPipPrompt.execute(
                model=model, clip=clip, positive="portrait", negative=negative
            )
            self.assertNotIn(moss.STRENGTH_KEY, positive[0][1])
            self.assertEqual(clip.tokenizer.tokenize_with_weights, original_tokenizer_method)
            x = torch.randn(1, 4, 2, 2)
            context = positive[0][0]
            native = model.model.diffusion_model(x, 1, context)
            with applied(m):
                patched = moss.moss_diffusion_wrapper(m.model.diffusion_model, x, 1, context, {})
            torch.testing.assert_close(native, patched, rtol=0, atol=0)

    def test_clip_validation_and_patch_pairing(self):
        model, clip = Patcher(MOSSImage()), Clip()
        m, c = moss.patch_moss_negpip(model, clip)
        m2, _ = moss.patch_moss_negpip(m, c)
        self.assertEqual(len(m2.object_patches), len(m.object_patches))
        with self.assertRaisesRegex(ValueError, "settings"):
            moss.patch_moss_negpip(m, c, text_refiners=True)
        with self.assertRaisesRegex(ValueError, "matching MOSS"):
            moss.patch_moss_negpip(m, clip)
        del clip.patcher.model.qwen35_9b
        with self.assertRaisesRegex(ValueError, "moss_image"):
            self.boundary.nodes.NegPipPrompt.execute(model=model, clip=clip, positive="cat", negative="blur")

    def test_new_prompt_preparation_unwraps_previous_shared_object_patches(self):
        model, clip = Patcher(MOSSImage()), Clip()
        first_model, first_clip = moss.patch_moss_negpip(model, clip)
        with applied(first_model), applied(first_clip.patcher):
            m, c = moss.patch_moss_negpip(model, clip)
            self.assertFalse(c.patcher.object_patches)
            for fn in m.object_patches.values():
                self.assertFalse(hasattr(getattr(fn, moss._ORIGINAL), moss._ORIGINAL))
        result, _, _ = moss.encode_moss_prompt(c, "portrait", "(blur:0.4)")
        self.assertEqual((result[0][1][moss.STRENGTH_KEY] < 0).sum().item(), 4)

    def test_refiners_opt_in_and_mean_is_per_model(self):
        model, clip = Patcher(MOSSImage()), Clip()
        node = self.boundary.nodes.MossNegPipPrompt
        default, p, _, _ = node.execute(model=model, clip=clip, positive="(cat:1.5)", negative="")
        custom, _, _, _ = node.execute(
            model=model,
            clip=clip,
            positive="(cat:1.5)",
            negative="",
            moss_text_refiners=True,
            moss_prompt_mean=0.0,
        )
        self.assertEqual(len(custom.object_patches), 5)
        self.assertEqual(len(default.object_patches), 3)
        self.assertEqual((p[0][1][moss.STRENGTH_KEY] > 1).sum().item(), 3)
        for m, has_mean in [(custom, False), (default, True)]:
            wrapper = m.wrappers[("diffusion", moss.PATCH_KEY)]
            runtime = wrapper(
                lambda *a, **kw: moss._RUNTIME.get(), torch.randn(1, 4, 2, 2), 1, p[0][0], **p[0][1]
            )
            self.assertEqual(runtime.mean_weights is not None, has_mean)
        with self.assertRaisesRegex(ValueError, "between"):
            moss.patch_moss_negpip(model, clip, prompt_mean=1.1)


if __name__ == "__main__":
    unittest.main()
