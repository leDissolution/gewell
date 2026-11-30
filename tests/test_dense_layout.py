"""Structural layer discovery and native loading without allocating model weights."""
import hashlib
import json
import struct
import subprocess

import pytest

from tools import bf16_artifact as bf16
from tools import dense_layout, convert
from tools import nvfp4_artifact as native
from tools.safetensors_source import read_snapshot
from tests.test_native_artifact_identity import artifact_loader, write_sparse_metadata, replace_header

LOCAL = "sliding_attention"
GLOBAL = "full_attention"
LAYOUTS = [[LOCAL], [GLOBAL], [GLOBAL, LOCAL, GLOBAL, GLOBAL, LOCAL],
           [GLOBAL if i % 6 == 5 else LOCAL for i in range(72)]]


def snapshot(path, kinds, *, config=None):
    path.mkdir()
    specs = bf16.expected_tensor_specs(kinds)
    records, cursor = {}, 0
    for spec in specs:
        records[spec.source_name] = {"dtype": "BF16", "shape": list(spec.shape),
                                    "data_offsets": [cursor, cursor + spec.byte_length]}
        cursor += spec.byte_length
    raw = json.dumps(records).encode()
    with (path / "model.safetensors").open("wb") as stream:
        stream.write(struct.pack("<Q", len(raw)))
        stream.write(raw)
        stream.truncate(8 + len(raw) + cursor)
    config = {"text_config": {"num_hidden_layers": len(kinds), "layer_types": kinds}} if config is None else config
    (path / "config.json").write_text(json.dumps(config))
    return specs


@pytest.mark.parametrize("kinds", LAYOUTS)
def test_discovers_every_source_layer(tmp_path, kinds):
    path = tmp_path / "source"
    specs = snapshot(path, kinds)
    actual = dense_layout.source_specs(path)
    assert actual == specs
    assert len(read_snapshot(path, actual).weights) == 2 + sum(13 if k == GLOBAL else 14 for k in kinds)
    assert actual[-1].role == bf16.Role.FINAL_NORM


@pytest.mark.parametrize("changes", [
    {"num_hidden_layers": 60}, {"layer_types": [LOCAL, GLOBAL]},
    {"hidden_size": 4096}, {"num_kv_shared_layers": 1}, {"attention_k_eq_v": False},
    {"tie_word_embeddings": False}, {"enable_moe_block": True},
    {"rope_parameters": {"full_attention": {"rope_theta": 10000}}},
])
def test_rejects_incompatible_config(tmp_path, changes):
    path = tmp_path / "source"
    snapshot(path, [GLOBAL, LOCAL], config={"text_config": changes})
    with pytest.raises(bf16.ArtifactError):
        dense_layout.snapshot_specs(path)


@pytest.mark.parametrize("kinds", LAYOUTS)
@pytest.mark.parametrize("storage", ["bf16", "fp8_w8a8", "nvfp4_w4a4"])
def test_native_loader_accepts_variable_layout(artifact_loader, tmp_path, kinds, storage):
    specs = bf16.expected_tensor_specs(kinds)
    mask = "".join(f"* {bf16.ROLE_NAMES[role]} {storage}\n" for role in native.TARGET_ROLES if any(spec.role == role for spec in specs))
    selection = native.parse_mask(mask, specs)
    path = tmp_path / "weights.gwt"
    write_sparse_metadata(path, "variable", selection=selection, specs=specs)
    assert dense_layout.artifact_specs(path) == specs
    native.read_metadata(path, specs)
    result = subprocess.run([str(artifact_loader), str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_native_loader_rejects_wrong_layer_number(artifact_loader, tmp_path):
    specs = bf16.expected_tensor_specs([GLOBAL, LOCAL, GLOBAL])
    path = tmp_path / "weights.gwt"
    write_sparse_metadata(path, "variable", packed=False, specs=specs)
    with path.open("r+b") as stream:
        raw = bytearray(stream.read(bf16.HEADER_BYTES))
        table = bytearray(stream.read(len(specs) * bf16.ENTRY_BYTES))
        struct.pack_into("<h", table, bf16.ENTRY_BYTES + 2, 7)
        raw[232:264] = hashlib.sha256(table).digest()
        raw[296:328] = bytes(32)
        raw[296:328] = hashlib.sha256(raw).digest()
        stream.seek(0)
        stream.write(raw)
        stream.write(table)
    result = subprocess.run([str(artifact_loader), str(path)], capture_output=True, text=True)
    assert result.returncode == 1 and "layer" in result.stderr


def test_existing_sixty_layer_inventory_unchanged():
    assert bf16.expected_tensor_specs() == bf16.all_tensor_specs()[:832]


def test_plan_and_mask_include_layers_after_sixty(tmp_path, capsys):
    source = tmp_path / "source"
    specs = snapshot(source, LAYOUTS[-1])
    (source / "tokenizer.json").write_text("{}")
    assert convert.main(["--snapshot", str(source), "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["layers"] == 72 and plan["physical_tensor_count"] == 998
    selected = native.parse_mask("* q_proj fp8_w8a8\n71 k_proj nvfp4_w4a4", specs)
    assert sum(x == native.StorageType.FP8_W8A8 for x in selected) == 72
    assert sum(x == native.StorageType.NVFP4_W4A4 for x in selected) == 1


def test_bf16_profile_accepts_variable_layout(artifact_loader, tmp_path):
    path = tmp_path / "weights.gwt"
    specs = bf16.expected_tensor_specs(LAYOUTS[-1])
    raw = bytearray(write_sparse_metadata(path, "spectre", packed=False, specs=specs))
    raw[:8] = bf16.MAGIC
    struct.pack_into("<I", raw, 8, bf16.FORMAT_VERSION)
    replace_header(path, raw)
    native.read_metadata(path, specs, native=False)
    result = subprocess.run([str(artifact_loader), str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
