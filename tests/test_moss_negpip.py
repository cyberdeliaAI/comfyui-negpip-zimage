import unittest
from unittest.mock import Mock

import torch

from src import negpip_moss as moss
from src.prompt_merge import merge_prompts
from moss_support import Clip, Diffusion, Encoder, HFTokenizer, MOSSImage, Patcher, Tokenizer, applied, comfy_boundary


class MossEncodingTests(unittest.TestCase):
    def encode(self, positive="portrait", negative="(blur:0.4), (text:0.7)"):
        tokenizer = Tokenizer()
        pairs = moss.make_moss_tokenizer(tokenizer.tokenize_with_weights)(merge_prompts(positive, negative))[moss.ENCODER]
        encoder = Encoder()
        return moss.moss_encode_token_weights(encoder.encode_token_weights, encoder, HFTokenizer(), pairs), pairs, tokenizer

    def test_negative_spans_are_separate_and_keep_signed_magnitudes(self):
        result, pairs, tokenizer = self.encode()
        extra = result[2]
        self.assertNotIn("blur", tokenizer.seen[0])
        self.assertNotIn("text", tokenizer.seen[0])
        self.assertEqual(tokenizer.seen[1:], ["blur", "text"])
        expected = torch.tensor([[-.4] * 4 + [-.7] * 4])
        torch.testing.assert_close(extra[moss.STRENGTH_KEY], expected)
        self.assertEqual(extra[moss.TOKENS_KEY].shape, (1, 8, 4))
        self.assertEqual(extra[moss.SUFFIX_KEY], 4)
        # The normal encoder's mask and embedding sequence remain paired.
        self.assertEqual(result[0].shape[1], extra["attention_mask"].shape[1])
        torch.testing.assert_close(extra[moss.TOKENS_KEY][:, :4], Encoder().encode([[100+ord(c) for c in 'blur']])[0])
        moss.validate_moss_conditioning([[result[0], extra]])

    def test_no_negative_keeps_native_encoding_exactly(self):
        result, pairs, _ = self.encode(negative="")
        native = Encoder().encode_token_weights(pairs)
        for actual, expected in zip(result[:2], native[:2]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertNotIn(moss.TOKENS_KEY, result[2])

    def test_zero_negative_is_removed_and_does_not_inject_tokens(self):
        result, pairs, tokenizer = self.encode(negative="(blur:0)")
        self.assertNotIn("blur", tokenizer.seen[0])
        self.assertNotIn(moss.TOKENS_KEY, result[2])

    def test_inline_negative_removal_does_not_leave_empty_positive_tags(self):
        tokenizer = Tokenizer()
        moss.make_moss_tokenizer(tokenizer.tokenize_with_weights)("portrait, (blur:-0.4), realistic")
        self.assertEqual(tokenizer.seen[0], "portrait, realistic")

    def test_decimal_and_exponent_magnitudes_and_inline_negatives(self):
        tokenize = moss.make_moss_tokenizer(Tokenizer().tokenize_with_weights)
        for text in ("portrait, (blur:-.25)", "portrait, (blur:-2.5e-1)"):
            pairs = tokenize(text)[moss.ENCODER]
            self.assertEqual(pairs.negative_spans[0][1], -.25)
            self.assertTrue(moss.has_negative_weights(text))
        with self.assertRaisesRegex(ValueError, "finite"):
            tokenize("portrait, (blur:-1e999)")

    def test_template_mismatch_and_lost_metadata_fail_clearly(self):
        _, pairs, _ = self.encode()
        pairs.negative_spans[0][0][0][-1] = (999, 1.0)
        encoder = Encoder()
        with self.assertRaisesRegex(ValueError, "chat template"):
            moss.moss_encode_token_weights(encoder.encode_token_weights, encoder, HFTokenizer(), pairs)
        with self.assertRaisesRegex(RuntimeError, "metadata was lost"):
            moss.validate_moss_conditioning([[torch.zeros(1, 2, 4), {}]])


class MossProjectionTests(unittest.TestCase):
    def test_only_negative_text_values_change_for_fused_and_unfused(self):
        text_scales = torch.tensor([[1., -.4, 1.], [1., -.7, 1.]])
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
                    expected[:, start+1, 8 if fused else 0:] *= torch.tensor([-.4, -.7])[:, None]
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
        token = moss._RUNTIME.set(moss._Runtime(torch.tensor([[1., -.4, 1.]]), 0))
        try:
            out = second()
            torch.testing.assert_close(out[0, 1, 8:], torch.full((4,), -.4))
            original.assert_called_once()
        finally:
            moss._RUNTIME.reset(token)


class MossRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.ones(2, 4, 2, 3)
        self.context = torch.arange(2 * 6 * 4, dtype=torch.float32).reshape(2, 6, 4)
        self.extra = {moss.TOKENS_KEY: torch.ones(1, 2, 4) * 99,
                      moss.STRENGTH_KEY: torch.tensor([[-.25, -.5]]), moss.SUFFIX_KEY: 2}

    def test_injection_batch_repeat_bias_and_call_state(self):
        bias = torch.zeros(1, 6)
        options = {"cond_or_uncond": [0], "custom": object()}
        def execute(x, timestep, context, transformer_options, **kwargs):
            self.assertIs(transformer_options, options)
            self.assertFalse(any(k in kwargs for k in self.extra))
            torch.testing.assert_close(context[:, :4], self.context[:, :4])
            torch.testing.assert_close(context[:, 4:6], torch.full((2, 2, 4), 99.))
            torch.testing.assert_close(context[:, 6:], self.context[:, 4:])
            self.assertEqual(kwargs["context_attention_bias"].shape, (1, 8))
            state = moss._RUNTIME.get()
            self.assertEqual(state.image_tokens, 6)
            torch.testing.assert_close(state.text_scales[:, 4:6], torch.tensor([[-.25, -.5]]).repeat(2, 1))
            return context
        moss.moss_diffusion_wrapper(execute, self.x, torch.ones(2), self.context, options,
                                     context_attention_bias=bias, **self.extra)
        self.assertEqual(bias.shape, (1, 6))
        self.assertIsNone(moss._RUNTIME.get())

    def test_keyword_arguments_and_state_restoration_on_failure(self):
        outer = moss._Runtime(torch.ones(1, 1), 1)
        token = moss._RUNTIME.set(outer)
        try:
            def fail(**kwargs):
                self.assertIsNot(moss._RUNTIME.get(), outer)
                raise RuntimeError("failure")
            with self.assertRaisesRegex(RuntimeError, "failure"):
                moss.moss_diffusion_wrapper(fail, x=self.x, timestep=torch.ones(2),
                                             context=self.context, **self.extra)
            self.assertIs(moss._RUNTIME.get(), outer)
        finally:
            moss._RUNTIME.reset(token)

    def test_unconditional_and_positive_only_calls_do_not_inject(self):
        executor = Mock(return_value="unchanged")
        options = {"cond_or_uncond": [1]}
        self.assertEqual(moss.moss_diffusion_wrapper(executor, self.x, 1, self.context,
                                                    options, **self.extra), "unchanged")
        self.assertIs(executor.call_args.args[2], self.context)
        executor.reset_mock()
        moss.moss_diffusion_wrapper(executor, self.x, 1, self.context)
        self.assertIs(executor.call_args.args[2], self.context)

    def test_bad_metadata_and_reference_editing_fail_without_state_leaks(self):
        cases = [({moss.STRENGTH_KEY: torch.tensor([[1., 1.]])}, "negative"),
                 ({moss.TOKENS_KEY: torch.ones(1, 2, 9)}, "shapes"),
                 ({moss.SUFFIX_KEY: 0}, "suffix"),
                 ({"ref_latents": [self.x]}, "reference-image")]
        for updates, message in cases:
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError, message):
                moss.moss_diffusion_wrapper(Mock(), self.x, 1, self.context, **{**self.extra, **updates})
            self.assertIsNone(moss._RUNTIME.get())


class MossNodeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.boundary = self.enterContext(comfy_boundary())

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
                output = self.boundary.nodes.NegPipPrompt.execute(
                    model=model, clip=clip, positive="portrait", negative="(blur:0.4)")
                m, positive, negative, compiled = output
                self.assertEqual(compiled, "portrait, (blur:-0.4)")
                self.assertNotIn(moss.TOKENS_KEY, negative[0][1])
                self.assertNotIn(moss.PATCH_KEY, model.model_options)
                self.assertIsNot(m, model)
                self.assertEqual(m.model_options["user_patch"], "preserved")
                self.assertEqual(len(m.object_patches), 5)  # two main, two refiners, extra_conds
                x = torch.randn(1, 4, 2, 2)
                context, metadata = positive[0]
                with applied(m):
                    conds = m.model.extra_conds(**metadata)
                    self.assertEqual(conds["original"], "preserved")
                    self.assertIn(moss.TOKENS_KEY, conds)
                    wrapper = m.wrappers[("diffusion", moss.PATCH_KEY)]
                    baseline = wrapper(m.model.diffusion_model, x, 1, context, {})
                    modified = wrapper(m.model.diffusion_model, x, 1, context, {}, **metadata)
                    self.assertTrue(torch.isfinite(modified).all())
                    self.assertFalse(torch.allclose(baseline, modified))
                    self.assertIsNone(moss._RUNTIME.get())
                self.assertNotIn("forward", vars(m.model.diffusion_model.layers[0].proj["qkv" if fused else "v"]))

    def test_empty_or_zero_negative_has_native_prediction_and_no_tokenizer_leak(self):
        for negative in ("", "(blur:0)"):
            model, clip = Patcher(MOSSImage()), Clip()
            original_tokenizer_method = clip.tokenizer.tokenize_with_weights
            m, positive, _, _ = self.boundary.nodes.NegPipPrompt.execute(
                model=model, clip=clip, positive="portrait", negative=negative)
            self.assertNotIn(moss.TOKENS_KEY, positive[0][1])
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
        m2, c2 = moss.patch_moss_negpip(m, c)
        self.assertEqual(len(m2.object_patches), len(m.object_patches))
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
            encode = c.patcher.object_patches[moss.ENCODER + ".encode_token_weights"]
            self.assertFalse(hasattr(getattr(encode, moss._ORIGINAL), moss._ORIGINAL))
            for name, fn in m.object_patches.items():
                self.assertFalse(hasattr(getattr(fn, moss._ORIGINAL), moss._ORIGINAL))
        with applied(c.patcher):
            result = c.encode_from_tokens_scheduled(c.tokenize("portrait, (blur:-0.4)"))
        self.assertEqual(result[0][1][moss.TOKENS_KEY].shape[1], 4)


if __name__ == "__main__":
    unittest.main()
