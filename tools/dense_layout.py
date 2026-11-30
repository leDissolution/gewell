"""Discover a sequence of the supported Gemma dense local/global blocks."""

import re
from pathlib import Path

from tools import bf16_artifact as bf16


def validate_config(config, kinds):
    text = config.get("text_config", config)
    expected = {
        "model_type": "gemma4_text", "hidden_size": 5376, "intermediate_size": 21504,
        "num_attention_heads": 32, "num_key_value_heads": 16, "num_global_key_value_heads": 4,
        "head_dim": 256, "global_head_dim": 512, "vocab_size": 262144,
        "sliding_window": 1024, "rms_norm_eps": 1e-6, "final_logit_softcapping": 30.0,
        "hidden_activation": "gelu_pytorch_tanh", "attention_bias": False,
        "attention_k_eq_v": True, "enable_moe_block": False, "num_kv_shared_layers": 0,
        "hidden_size_per_layer_input": 0, "use_double_wide_mlp": False,
        "tie_word_embeddings": True, "num_hidden_layers": len(kinds), "layer_types": kinds,
    }
    for key, value in expected.items():
        if key in text:
            bf16._require(text[key] == value, f"unsupported dense Gemma config: {key}={text[key]!r}")
    if "tie_word_embeddings" in config:
        bf16._require(config["tie_word_embeddings"] is True, "dense Gemma requires tied embeddings")
    if "max_position_embeddings" in text:
        bf16._require(text["max_position_embeddings"] == 262144, "unsupported maximum context")
    if "rope_parameters" in text:
        rope = text["rope_parameters"]
        for kind, required in {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0,
                               "partial_rotary_factor": 0.25},
        }.items():
            bf16._require(kind in rope and all(rope[kind].get(k) == v for k, v in required.items()),
                          f"unsupported {kind} RoPE")


def snapshot_specs(path: Path):
    from tools.safetensors_source import SourceFiles
    source = SourceFiles(path)
    pattern = re.compile(re.escape(bf16.TEXT_PREFIX) + r"layers\.(\d+)\.")
    layers = {int(match.group(1)) for name in source.records if (match := pattern.match(name))}
    bf16._require(layers and layers == set(range(len(layers))), "text layers must be contiguous from zero")
    kinds = []
    for layer in range(len(layers)):
        name = f"{bf16.TEXT_PREFIX}layers.{layer}.self_attn.q_proj.weight"
        bf16._require(name in source.records, f"missing source tensor: {name}")
        shape = source.records[name][1].shape
        bf16._require(len(shape) == 2 and shape[0] in (8192, 16384), f"unsupported query shape: {name}")
        kinds.append("full_attention" if shape[0] == 16384 else "sliding_attention")
    config = source.directory / "config.json"
    if config.exists():
        validate_config(bf16.load_json_object(config), kinds)
    specs = bf16.expected_tensor_specs(kinds)
    required = {spec.source_name for spec in specs}
    # Quantization metadata is allowed; an additional decoder tensor is not.
    extras = {name for name in source.records if pattern.match(name) and name not in required
              and not name.endswith((".weight_scale", ".weight_scale_2", ".input_scale"))}
    bf16._require(not extras, f"unsupported text layer tensors: {sorted(extras)}")
    return specs


def artifact_specs(path: Path):
    with path.open("rb") as stream:
        header, _ = bf16.decode_header(bf16._read_exact(stream, bf16.HEADER_BYTES, "artifact header"))
        bf16._require(15 <= header.physical_tensor_count <= 65130, "invalid dense tensor count")
        table = bf16._read_exact(stream, header.physical_tensor_count * bf16.ENTRY_BYTES, "tensor table")
    kinds, cursor = [], 1
    while cursor + 1 < header.physical_tensor_count:
        fields = bf16.ENTRY_STRUCT.unpack_from(table, (cursor + 1) * bf16.ENTRY_BYTES)
        rows = fields[5]
        bf16._require(rows in (8192, 16384), "unsupported dense query shape")
        global_layer = rows == 16384
        kinds.append("full_attention" if global_layer else "sliding_attention")
        cursor += 13 if global_layer else 14
    bf16._require(cursor + 1 == header.physical_tensor_count, "incomplete dense layer")
    return bf16.expected_tensor_specs(kinds)


def source_specs(path: Path):
    return snapshot_specs(path) if path.is_dir() or path.suffix == ".safetensors" else artifact_specs(path)
