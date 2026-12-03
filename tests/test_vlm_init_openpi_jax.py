"""`policy.init: vlm` for the OpenPI JAX trainer: the Hugging Face PaliGemma to big_vision mapping and loader choice."""
import json
import sys
import types

import numpy as np
import pytest

from robot_policy_suite.methods.pi.openpi_jax import paligemma as pj

# A small PaliGemma. N * H != D on purpose, so a transposed attention output layout cannot pass by symmetry.
V = dict(width=8, heads=2, mlp=12, depth=2, patch=2, channels=3, positions=4)
T = dict(width=6, heads=2, head_dim=4, mlp=10, depth=3, vocab=10, extra_rows=2)


def hf_state(seed=0, kv_heads=1, layout="old"):
    """Return random PaliGemma tensors with Hugging Face names, in the `old` or the nested `new` key layout."""
    rng = np.random.default_rng(seed)
    r = lambda *shape: rng.normal(size=shape)  # noqa: E731
    w, f = V["width"], V["mlp"]
    s = {"vision_tower.vision_model.embeddings.patch_embedding.weight": r(w, V["channels"], V["patch"], V["patch"]),
         "vision_tower.vision_model.embeddings.patch_embedding.bias": r(w),
         "vision_tower.vision_model.embeddings.position_embedding.weight": r(V["positions"], w),
         "vision_tower.vision_model.post_layernorm.weight": r(w),
         "vision_tower.vision_model.post_layernorm.bias": r(w),
         "multi_modal_projector.linear.weight": r(T["width"], w),
         "multi_modal_projector.linear.bias": r(T["width"])}
    for i in range(V["depth"]):
        p = f"vision_tower.vision_model.encoder.layers.{i}."
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            s[f"{p}self_attn.{name}.weight"], s[f"{p}self_attn.{name}.bias"] = r(w, w), r(w)
        s[f"{p}mlp.fc1.weight"], s[f"{p}mlp.fc1.bias"] = r(f, w), r(f)
        s[f"{p}mlp.fc2.weight"], s[f"{p}mlp.fc2.bias"] = r(w, f), r(w)
        for name in ("layer_norm1", "layer_norm2"):
            s[f"{p}{name}.weight"], s[f"{p}{name}.bias"] = r(w), r(w)
    d, n, h, m = T["width"], T["heads"], T["head_dim"], T["mlp"]
    s["language_model.model.embed_tokens.weight"] = r(T["vocab"] + T["extra_rows"], d)
    s["language_model.model.norm.weight"] = r(d)
    for i in range(T["depth"]):
        p = f"language_model.model.layers.{i}."
        s[f"{p}self_attn.q_proj.weight"] = r(n * h, d)
        s[f"{p}self_attn.k_proj.weight"] = r(kv_heads * h, d)
        s[f"{p}self_attn.v_proj.weight"] = r(kv_heads * h, d)
        s[f"{p}self_attn.o_proj.weight"] = r(d, n * h)
        s[f"{p}mlp.gate_proj.weight"], s[f"{p}mlp.up_proj.weight"] = r(m, d), r(m, d)
        s[f"{p}mlp.down_proj.weight"] = r(d, m)
        s[f"{p}input_layernorm.weight"], s[f"{p}post_attention_layernorm.weight"] = r(d), r(d)
    if layout == "new":  # Transformers >= 4.52 nests the towers under `model.`.
        s = {("model." + k.replace("language_model.model.", "language_model.") if not k.startswith("lm_head") else k): v
             for k, v in s.items()}
    return s


def convert(state, kv_heads=1):
    """Convert a Hugging Face state dict to the big_vision tree for the small model above."""
    return pj.hf_to_big_vision(state, vision_heads=V["heads"], text_heads=T["heads"], text_kv_heads=kv_heads,
                               vocab_size=T["vocab"])


def expected_shapes(kv_heads=1):
    """Return the big_vision parameter paths and shapes expected for the small model above."""
    w, f, L = V["width"], V["mlp"], V["depth"]
    hd = w // V["heads"]
    d, n, h, m, M = T["width"], T["heads"], T["head_dim"], T["mlp"], T["depth"]
    b = "img/Transformer/encoderblock/"
    a = b + "MultiHeadDotProductAttention_0/"
    shapes = {
        "img/embedding/kernel": (V["patch"], V["patch"], V["channels"], w), "img/embedding/bias": (w,),
        "img/pos_embedding": (1, V["positions"], w),
        b + "LayerNorm_0/scale": (L, w), b + "LayerNorm_0/bias": (L, w),
        b + "LayerNorm_1/scale": (L, w), b + "LayerNorm_1/bias": (L, w),
        b + "MlpBlock_0/Dense_0/kernel": (L, w, f), b + "MlpBlock_0/Dense_0/bias": (L, f),
        b + "MlpBlock_0/Dense_1/kernel": (L, f, w), b + "MlpBlock_0/Dense_1/bias": (L, w),
        **{f"{a}{x}/kernel": (L, w, V["heads"], hd) for x in ("query", "key", "value")},
        **{f"{a}{x}/bias": (L, V["heads"], hd) for x in ("query", "key", "value")},
        a + "out/kernel": (L, V["heads"], hd, w), a + "out/bias": (L, w),
        "img/Transformer/encoder_norm/scale": (w,), "img/Transformer/encoder_norm/bias": (w,),
        "img/head/kernel": (w, d), "img/head/bias": (d,),
        "llm/embedder/input_embedding": (T["vocab"], d),
        "llm/layers/attn/q_einsum/w": (M, n, d, h), "llm/layers/attn/kv_einsum/w": (M, 2, kv_heads, d, h),
        "llm/layers/attn/attn_vec_einsum/w": (M, n, h, d),
        "llm/layers/mlp/gating_einsum": (M, 2, d, m), "llm/layers/mlp/linear": (M, m, d),
        "llm/layers/pre_attention_norm/scale": (M, d), "llm/layers/pre_ffw_norm/scale": (M, d),
        "llm/final_norm/scale": (d,),
    }
    return {f"params/{k}": v for k, v in shapes.items()}


def test_tree_has_the_big_vision_paths_and_shapes():
    flat = convert(hf_state())
    assert {k: v.shape for k, v in flat.items()} == expected_shapes()
    assert all(v.flags.c_contiguous for v in flat.values())


def test_vision_tower_computes_what_the_hf_modules_compute():
    s, flat = hf_state(), convert(hf_state())
    rng = np.random.default_rng(1)
    w, heads = V["width"], V["heads"]
    hd = w // heads
    x = rng.normal(size=(5, w))
    for layer in range(V["depth"]):
        p = f"vision_tower.vision_model.encoder.layers.{layer}."
        a = "params/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/"
        for flax_name, hf_name in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            # Flax DenseGeneral(features=(heads, head_dim)) vs torch Linear, then split into heads.
            ours = np.einsum("td,dnh->tnh", x, flat[a + flax_name + "/kernel"][layer]) + flat[a + flax_name + "/bias"][layer]
            ref = (x @ s[f"{p}self_attn.{hf_name}.weight"].T + s[f"{p}self_attn.{hf_name}.bias"]).reshape(5, heads, hd)
            np.testing.assert_allclose(ours, ref, atol=1e-12)
        heads_out = rng.normal(size=(5, heads, hd))
        ours = np.einsum("tnh,nhd->td", heads_out, flat[a + "out/kernel"][layer]) + flat[a + "out/bias"][layer]
        ref = heads_out.reshape(5, w) @ s[f"{p}self_attn.out_proj.weight"].T + s[f"{p}self_attn.out_proj.bias"]
        np.testing.assert_allclose(ours, ref, atol=1e-12)
        m = "params/img/Transformer/encoderblock/MlpBlock_0/"
        hidden = x @ flat[m + "Dense_0/kernel"][layer] + flat[m + "Dense_0/bias"][layer]
        np.testing.assert_allclose(hidden, x @ s[f"{p}mlp.fc1.weight"].T + s[f"{p}mlp.fc1.bias"], atol=1e-12)
        np.testing.assert_allclose(hidden @ flat[m + "Dense_1/kernel"][layer] + flat[m + "Dense_1/bias"][layer],
                                   hidden @ s[f"{p}mlp.fc2.weight"].T + s[f"{p}mlp.fc2.bias"], atol=1e-12)
        for flax_name, hf_name in (("LayerNorm_0", "layer_norm1"), ("LayerNorm_1", "layer_norm2")):
            ln = f"params/img/Transformer/encoderblock/{flax_name}/"
            np.testing.assert_array_equal(flat[ln + "scale"][layer], s[f"{p}{hf_name}.weight"])
            np.testing.assert_array_equal(flat[ln + "bias"][layer], s[f"{p}{hf_name}.bias"])
    # Patch embedding: Flax NHWC conv kernel [kh, kw, in, out] vs torch NCHW Conv2d weight [out, in, kh, kw].
    k = V["patch"]
    image = rng.normal(size=(2 * k, 2 * k, V["channels"]))
    patches = image.reshape(2, k, 2, k, -1).transpose(0, 2, 1, 3, 4).reshape(4, k, k, -1)  # Patches in row-major order.
    ours = np.einsum("pijc,ijco->po", patches, flat["params/img/embedding/kernel"]) + flat["params/img/embedding/bias"]
    chw = patches.transpose(0, 3, 1, 2)
    ref = np.einsum("pcij,ocij->po", chw, s["vision_tower.vision_model.embeddings.patch_embedding.weight"])
    np.testing.assert_allclose(ours, ref + s["vision_tower.vision_model.embeddings.patch_embedding.bias"], atol=1e-12)
    np.testing.assert_array_equal(flat["params/img/pos_embedding"][0],
                                  s["vision_tower.vision_model.embeddings.position_embedding.weight"])
    np.testing.assert_array_equal(flat["params/img/head/kernel"], s["multi_modal_projector.linear.weight"].T)
    np.testing.assert_array_equal(flat["params/img/Transformer/encoder_norm/scale"],
                                  s["vision_tower.vision_model.post_layernorm.weight"])


@pytest.mark.parametrize("kv_heads", [1, 2])
def test_gemma_einsums_compute_what_the_hf_projections_compute(kv_heads):
    s = hf_state(kv_heads=kv_heads)
    flat = convert(s, kv_heads)
    d, n, h = T["width"], T["heads"], T["head_dim"]
    x = np.random.default_rng(2).normal(size=(5, d))
    for layer in range(T["depth"]):
        p, a = f"language_model.model.layers.{layer}.", "params/llm/layers/attn/"
        # OpenPI gemma.Attention: q "BTD,NDH->BTNH", kv "BSD,2KDH->2BSKH", out "BTNH,NHD->BTD".
        q = np.einsum("td,ndh->tnh", x, flat[a + "q_einsum/w"][layer])
        np.testing.assert_allclose(q, (x @ s[p + "self_attn.q_proj.weight"].T).reshape(5, n, h), atol=1e-12)
        k, v = np.einsum("sd,ckdh->cskh", x, flat[a + "kv_einsum/w"][layer])
        np.testing.assert_allclose(k, (x @ s[p + "self_attn.k_proj.weight"].T).reshape(5, kv_heads, h), atol=1e-12)
        np.testing.assert_allclose(v, (x @ s[p + "self_attn.v_proj.weight"].T).reshape(5, kv_heads, h), atol=1e-12)
        np.testing.assert_allclose(np.einsum("tnh,nhd->td", q, flat[a + "attn_vec_einsum/w"][layer]),
                                   q.reshape(5, n * h) @ s[p + "self_attn.o_proj.weight"].T, atol=1e-12)
        gating, linear = flat["params/llm/layers/mlp/gating_einsum"][layer], flat["params/llm/layers/mlp/linear"][layer]
        np.testing.assert_allclose(x @ gating[0], x @ s[p + "mlp.gate_proj.weight"].T, atol=1e-12)
        np.testing.assert_allclose(x @ gating[1], x @ s[p + "mlp.up_proj.weight"].T, atol=1e-12)
        y = np.random.default_rng(layer).normal(size=(5, T["mlp"]))
        np.testing.assert_allclose(y @ linear, y @ s[p + "mlp.down_proj.weight"].T, atol=1e-12)
        np.testing.assert_array_equal(flat["params/llm/layers/pre_attention_norm/scale"][layer], s[p + "input_layernorm.weight"])
        np.testing.assert_array_equal(flat["params/llm/layers/pre_ffw_norm/scale"][layer], s[p + "post_attention_layernorm.weight"])
    # The HF release appends random embeddings for its extra tokens; OpenPI's table stops at the PaliGemma
    # vocabulary.
    np.testing.assert_array_equal(flat["params/llm/embedder/input_embedding"],
                                  s["language_model.model.embed_tokens.weight"][:T["vocab"]])
    np.testing.assert_array_equal(flat["params/llm/final_norm/scale"], s["language_model.model.norm.weight"])


def test_new_transformers_layout_and_tied_head_convert_identically():
    old = convert(hf_state())
    new_state = hf_state(layout="new")
    new_state["lm_head.weight"] = new_state["model.language_model.embed_tokens.weight"]
    new = convert(new_state)
    assert old.keys() == new.keys()
    for key in old:
        np.testing.assert_array_equal(old[key], new[key])


def test_unmapped_missing_or_short_tensors_fail():
    s = hf_state()
    with pytest.raises(ValueError, match="Unmapped"):
        convert({**s, "vision_tower.vision_model.head.probe": np.zeros(3)})
    gap = {k: v for k, v in s.items() if ".layers.1." not in k or "vision" in k}
    with pytest.raises(ValueError, match="contiguous"):
        convert(gap)
    with pytest.raises(KeyError):
        convert({k: v for k, v in s.items() if k != "vision_tower.vision_model.encoder.layers.1.mlp.fc1.bias"})
    with pytest.raises(ValueError, match="rows"):
        pj.hf_to_big_vision(s, vision_heads=V["heads"], text_heads=T["heads"], vocab_size=T["vocab"] + 3)
    with pytest.raises(ValueError):  # 8 query rows cannot split into 3 heads of 4.
        pj.hf_to_big_vision(s, vision_heads=V["heads"], text_heads=3, vocab_size=T["vocab"])


def snapshot(tmp_path):
    """Write the small model as a two-shard Hugging Face snapshot; return its folder and tensors."""
    safetensors_numpy = pytest.importorskip("safetensors.numpy")
    root = tmp_path / "hf"
    root.mkdir()
    s = {k: v.astype(np.float32) for k, v in hf_state().items()}
    keys = sorted(s)
    safetensors_numpy.save_file({k: s[k] for k in keys[::2]}, str(root / "model-00001-of-00002.safetensors"))
    safetensors_numpy.save_file({k: s[k] for k in keys[1::2]}, str(root / "model-00002-of-00002.safetensors"))
    (root / "config.json").write_text(json.dumps(dict(
        model_type="paligemma", vision_config=dict(num_attention_heads=V["heads"]),
        text_config=dict(num_attention_heads=T["heads"], num_key_value_heads=1))))
    return root, s


def test_hf_snapshot_and_saved_npz_read_back_identically(tmp_path, monkeypatch):
    root, s = snapshot(tmp_path)
    monkeypatch.setattr(pj, "VOCAB_SIZE", T["vocab"])
    expected = convert(s)
    from_snapshot = pj.read(root)
    assert pj.resolve(root) == root
    output = pj.save(from_snapshot, tmp_path / "jax" / pj.NPZ_NAME)
    assert not list(output.parent.glob("*.partial"))
    for path in (output, output.parent):
        assert pj.resolve(path) == output
        back = pj.read(path)
        assert back.keys() == expected.keys()
        for key, value in expected.items():
            assert back[key].dtype == np.float32
            np.testing.assert_array_equal(back[key], value)
    with pytest.raises(FileNotFoundError):
        pj.resolve(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        pj.resolve(tmp_path)


def model_reference():
    """Return a flat Pi0-like tree and its VLM part.

    The tree holds PaliGemma (VLM leaves plus action-expert `_1` leaves) and the action modules.
    """
    vlm = {"PaliGemma/" + k.removeprefix("params/"): np.empty(shape, np.float32)
           for k, shape in expected_shapes().items()}
    M = T["depth"]
    fresh = {"PaliGemma/llm/layers/attn/q_einsum_1/w": (M, T["heads"], 4, T["head_dim"]),
             "PaliGemma/llm/layers/pre_attention_norm_1/Dense_0/kernel": (M, 4, 12),
             "PaliGemma/llm/layers/mlp_1/linear": (M, 8, 4), "PaliGemma/llm/final_norm_1/scale": (4,),
             "action_in_proj/kernel": (32, 4), "time_mlp_in/bias": (4,)}
    return {**vlm, **{k: np.empty(shape, np.float32) for k, shape in fresh.items()}}, vlm


def test_coverage_accepts_only_a_complete_vlm():
    ref, vlm = model_reference()
    # The action-expert leaves (4) and action modules (2) keep their fresh initialization.
    assert pj.check_coverage(vlm, ref) == dict(loaded=len(vlm), fresh_paligemma=4, fresh_other=2)
    with pytest.raises(ValueError, match="not in the model"):
        pj.check_coverage({**vlm, "PaliGemma/llm/layers/attn/q_proj/w": np.empty(1)}, ref)
    with pytest.raises(ValueError, match="shapes differ"):
        pj.check_coverage({**vlm, "PaliGemma/img/head/bias": np.empty(T["width"] + 1)}, ref)
    for dropped in ("PaliGemma/img/Transformer/encoderblock/LayerNorm_1/scale", "PaliGemma/llm/layers/attn/kv_einsum/w"):
        with pytest.raises(ValueError, match="does not provide"):
            pj.check_coverage({k: v for k, v in vlm.items() if k != dropped}, ref)


@pytest.fixture
def fake_openpi(monkeypatch):
    """Install a stand-in for openpi.training.weight_loaders, so the loader choice is testable without JAX."""
    import dataclasses
    loaders = types.ModuleType("openpi.training.weight_loaders")

    @dataclasses.dataclass(frozen=True)
    class NoOpWeightLoader:
        pass

    @dataclasses.dataclass(frozen=True)
    class CheckpointWeightLoader:
        params_path: str

    loaders.NoOpWeightLoader, loaders.CheckpointWeightLoader = NoOpWeightLoader, CheckpointWeightLoader
    training = types.ModuleType("openpi.training")
    training.weight_loaders = loaders
    openpi = types.ModuleType("openpi")
    openpi.training = training
    for name, module in (("openpi", openpi), ("openpi.training", training), ("openpi.training.weight_loaders", loaders)):
        monkeypatch.setitem(sys.modules, name, module)
    return loaders


def test_trainer_picks_the_loader_for_each_init_mode(tmp_path, fake_openpi):
    from robot_policy_suite.methods.pi.openpi_jax.upstream_entry import weight_loader
    base = tmp_path / "pi0_base"
    vlm = tmp_path / "paligemma_jax"
    vlm.mkdir()
    (vlm / pj.NPZ_NAME).write_bytes(b"")
    policy = dict(name="pi0", pretrained=str(base))
    assert weight_loader(policy) == fake_openpi.CheckpointWeightLoader(str(base / "params"))
    assert weight_loader({**policy, "init": "pretrained"}) == fake_openpi.CheckpointWeightLoader(str(base / "params"))
    assert weight_loader({**policy, "init": "scratch"}) == fake_openpi.NoOpWeightLoader()
    for path in (vlm, vlm / pj.NPZ_NAME):
        assert weight_loader({**policy, "init": "vlm", "vlm": str(path)}) == pj.PaliGemmaWeightLoader(str(vlm / pj.NPZ_NAME))
    with pytest.raises(FileNotFoundError):
        weight_loader({**policy, "init": "vlm", "vlm": str(tmp_path / "missing")})
    with pytest.raises(ValueError, match="policy.init"):
        weight_loader({**policy, "init": "imagenet"})


def test_loader_merges_like_openpi_paligemma_loader(tmp_path):
    """Needs the OpenPI environment (JAX, Flax, openpi); skipped elsewhere."""
    jax = pytest.importorskip("jax")
    pytest.importorskip("openpi.training.weight_loaders")
    import flax.traverse_util
    ref, vlm = model_reference()
    rng = np.random.default_rng(3)
    values = {k: rng.normal(size=v.shape).astype(np.float32) for k, v in vlm.items()}
    path = pj.save({"params/" + k.removeprefix("PaliGemma/"): v for k, v in values.items()}, tmp_path / pj.NPZ_NAME)
    shapes = flax.traverse_util.unflatten_dict(
        {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in ref.items()}, sep="/")
    merged = flax.traverse_util.flatten_dict(pj.PaliGemmaWeightLoader(str(path)).load(shapes), sep="/")
    assert merged.keys() == ref.keys()
    for key, value in merged.items():
        if key in values:
            np.testing.assert_array_equal(value, values[key])
        else:  # Action expert and action modules stay as model placeholders and get OpenPI's fresh init.
            assert isinstance(value, jax.ShapeDtypeStruct)
    bad = dict(values)
    bad.pop("PaliGemma/img/head/kernel")
    pj.save({"params/" + k.removeprefix("PaliGemma/"): v for k, v in bad.items()}, tmp_path / "bad.npz")
    with pytest.raises(ValueError, match="does not provide"):
        pj.PaliGemmaWeightLoader(str(tmp_path / "bad.npz")).load(shapes)
