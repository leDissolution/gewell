#!/usr/bin/env python3
"""Pack a verified experimental G32 u8 artifact + H256 W4 G32 u8 head into a
self-contained single-file Gewell serving directory (`gemma4-31b-g32-v1`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
from enum import IntEnum
from pathlib import Path

from tools import bf16_artifact as bf16
from tools import manifest_v7

G32_MAGIC = b"GEWG32\0\0"
G32_FORMAT_VERSION = 1
G32_FORMAT_NAME = "gemma4-31b-g32-v1"
TARGET_SM86_OR_SM120 = 2
ROLE_LM_HEAD = 49
ARTIFACT_FILENAME = "weights.gwt"


class StorageType(IntEnum):
    BF16 = 0
    NVFP4_W4A4 = 1
    FP8_W8A8 = 2
    INT4_G32_U8 = 3
    INT8_ROW_FP32 = 4


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def pack_g32_serving_directory(
    artifact_dir: Path,
    head_dir: Path,
    tokenizer_path: Path,
    output_dir: Path,
    repository: str = "google/gemma-4-31B-it",
) -> Path:
    require(not output_dir.exists(), f"output directory already exists: {output_dir}")
    manifest = json.loads((artifact_dir / "manifest.json").read_text())
    head_manifest = json.loads((head_dir / "manifest.json").read_text())

    require(manifest.get("complete") is True, "source G32 artifact is incomplete")
    require(manifest.get("weight_group") == 32, f"expected weight_group=32, got {manifest.get('weight_group')}")
    require(manifest.get("scale_format") == "u8-row-fp32", f"expected scale_format=u8-row-fp32, got {manifest.get('scale_format')}")
    require(len(manifest["tensors"]) == 832, f"expected 832 tensors, got {len(manifest['tensors'])}")

    require(head_manifest.get("complete") is True, "source head artifact is incomplete")
    require(head_manifest.get("recipe") == "gemma4-31b-head-h256-w4a16-g32-gptq256-v1", "unsupported head recipe")
    require(head_manifest.get("scale_format") == "u8-row-fp32", "head must use u8-row-fp32 scale format")
    require(head_manifest.get("group_size") == 32 and head_manifest.get("bits") == 4, "head must be W4 G32")
    require(head_manifest.get("shape") == [262144, 5376], "unexpected head shape")
    require(head_manifest.get("embedding_sha256") == manifest["tensors"][0]["sha256"],
            "head embedding_sha256 does not match artifact embedding")

    require(tokenizer_path.is_file(), f"tokenizer.json not found: {tokenizer_path}")

    specs = bf16.expected_tensor_specs()
    require(len(specs) == 832, "unexpected standard 31B spec count")

    physical_count = 833  # 832 standard text tensors + physical tensor 832 = lm_head
    data_offset = bf16.align_up(bf16.HEADER_BYTES + physical_count * bf16.ENTRY_BYTES)

    output_dir.mkdir(parents=True, exist_ok=False)
    tok_dst = output_dir / "tokenizer.json"
    shutil.copyfile(tokenizer_path, tok_dst)
    tok_sha, tok_bytes = sha256_file(tok_dst)

    artifact_path = output_dir / ARTIFACT_FILENAME
    entries_encoded = bytearray()
    manifest_tensors = []
    payload_digest = hashlib.sha256()
    logical_bytes = 0
    cursor = data_offset

    with artifact_path.open("wb") as out:
        out.write(b"\0" * data_offset)

        for idx in range(physical_count):
            if idx < 832:
                src_entry = manifest["tensors"][idx]
                spec = specs[idx]
                bits = int(src_entry["bits"])
                if bits == 16:
                    storage = StorageType.BF16
                elif bits == 4:
                    storage = StorageType.INT4_G32_U8
                elif bits == 8:
                    storage = StorageType.INT8_ROW_FP32
                else:
                    raise RuntimeError(f"unsupported bits={bits} for tensor {idx}")
                src_path = Path(src_entry["file"])
                if not src_path.is_absolute():
                    src_path = artifact_dir / src_path
                expected_bytes = int(src_entry["bytes"])
                expected_sha = src_entry["sha256"]
                layer = spec.layer
                role = int(spec.role)
                shape = list(spec.shape)
                name = spec.name
            else:
                storage = StorageType.INT4_G32_U8
                src_path = Path(head_manifest["file"])
                if not src_path.is_absolute():
                    src_path = head_dir / src_path
                expected_bytes = int(head_manifest["bytes"])
                expected_sha = head_manifest["sha256"]
                layer = -1
                role = ROLE_LM_HEAD
                shape = [262144, 5376]
                name = "lm_head"

            require(src_path.is_file(), f"missing source tensor file: {src_path}")
            require(src_path.stat().st_size == expected_bytes, f"size mismatch for {src_path}")

            tensor_digest = hashlib.sha256()
            copied = 0
            with src_path.open("rb") as src:
                while chunk := src.read(8 * 1024 * 1024):
                    out.write(chunk)
                    tensor_digest.update(chunk)
                    payload_digest.update(chunk)
                    copied += len(chunk)
            require(copied == expected_bytes, f"short read for {src_path}")
            actual_sha_bytes = tensor_digest.digest()
            require(actual_sha_bytes.hex() == expected_sha, f"SHA-256 mismatch for tensor {idx} ({src_path})")

            aligned_bytes = bf16.align_up(expected_bytes)
            pad_bytes = aligned_bytes - expected_bytes
            if pad_bytes:
                pad = b"\0" * pad_bytes
                out.write(pad)
                payload_digest.update(pad)

            dims = shape + [0] * (3 - len(shape))
            entries_encoded.extend(bf16.ENTRY_STRUCT.pack(
                idx, layer, role, len(shape), int(storage),
                dims[0], dims[1], dims[2], cursor, expected_bytes, actual_sha_bytes,
            ))
            manifest_tensors.append({
                "physical_id": idx,
                "name": name,
                "layer": layer,
                "role": role,
                "storage_type": int(storage),
                "shape": shape,
                "file_offset": cursor,
                "byte_length": expected_bytes,
                "sha256": expected_sha,
            })

            cursor += aligned_bytes
            logical_bytes += expected_bytes
            if idx % 100 == 0 or idx == physical_count - 1:
                print(f"packed tensor {idx + 1}/{physical_count} ({cursor / (1024 ** 3):.2f} GiB)", flush=True)

        payload_bytes = cursor - data_offset
        file_bytes = cursor
        table_sha_bytes = hashlib.sha256(entries_encoded).digest()
        payload_sha_bytes = payload_digest.digest()
        config_sha_bytes = bytes.fromhex(manifest["config_sha256"])
        index_sha_bytes = bytes.fromhex(manifest["index_sha256"])

        header = bytearray(bf16.HEADER_STRUCT.pack(
            G32_MAGIC,
            G32_FORMAT_VERSION,
            bf16.HEADER_BYTES,
            bf16.ENTRY_BYTES,
            physical_count,
            physical_count,  # logical_tensor_count (no alias)
            0,               # alias_count
            bf16.ALIGNMENT,
            bf16.SCALAR_TYPE_BF16_LE,
            bf16.LAYOUT_C_ORDER,
            TARGET_SM86_OR_SM120,
            bf16.HEADER_BYTES,
            data_offset,
            logical_bytes,
            payload_bytes,
            file_bytes,
            physical_count - 1,  # lm_head_logical_id
            physical_count - 1,  # lm_head_target_id
            bytes(32),
            bytes(40),
            config_sha_bytes,
            index_sha_bytes,
            table_sha_bytes,
            payload_sha_bytes,
            b"\0" * 32,
        ))
        header.extend(b"\0" * (bf16.HEADER_BYTES - len(header)))
        header_sha_bytes = hashlib.sha256(header).digest()
        header[bf16.HEADER_HASH_OFFSET:bf16.HEADER_HASH_OFFSET + 32] = header_sha_bytes

        out.seek(0)
        out.write(header)
        out.write(entries_encoded)
        index_pad = data_offset - bf16.HEADER_BYTES - len(entries_encoded)
        if index_pad:
            out.write(b"\0" * index_pad)

    precision = manifest_v7.build_precision_summary(
        (t["name"], t["layer"], t["storage_type"], t["shape"]) for t in manifest_tensors
    )
    serving_manifest = manifest_v7.build_v7_manifest(
        architecture="gemma4_31b",
        format_name=G32_FORMAT_NAME,
        weights_file=ARTIFACT_FILENAME,
        weights_bytes=file_bytes,
        header_sha256=header_sha_bytes.hex(),
        tokenizer_bytes=tok_bytes,
        tokenizer_sha256=tok_sha,
        precision=precision,
    )
    (output_dir / "manifest.json").write_text(json.dumps(serving_manifest, indent=2) + "\n")
    print(f"wrote {output_dir} ({file_bytes / (1024 ** 3):.2f} GiB total, "
          f"{(file_bytes - 2818572288) / (1024 ** 3):.2f} GiB device-resident)")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True, help="Experimental G32 u8 artifact directory")
    parser.add_argument("--head", type=Path, required=True, help="Experimental H256 W4 G32 u8 head directory")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help="New serving directory to create")
    parser.add_argument("--repository", default="google/gemma-4-31B-it")
    args = parser.parse_args()
    pack_g32_serving_directory(args.artifact, args.head, args.tokenizer, args.output, args.repository)


if __name__ == "__main__":
    main()
