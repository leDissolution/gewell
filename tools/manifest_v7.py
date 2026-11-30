"""Compact schema_version 7 manifest builder with grouped precision inventory."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

MANIFEST_V7_SCHEMA_VERSION = 7

STORAGE_NAMES = {
    0: "bf16",
    1: "nvfp4_w4a4",
    2: "fp8_w8a8",
    3: "int4_g32_u8",
    4: "int8_row_fp32",
}


def compress_layer_ranges(layers: Iterable[int]) -> str:
    """Compress sorted unique layer indices into compact ranges like '0-4,6-10'."""
    ordered = sorted(set(layers))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for idx in ordered[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = idx
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def _group_label(name: str, layer: int) -> str:
    if name in ("embed_tokens.weight", "model.embed_tokens.weight"):
        return "embed_tokens"
    if name == "lm_head":
        return "lm_head"
    if name.endswith("_norm.weight") or name.endswith("layernorm.weight") or name.endswith("layer_scalar") or name == "norm.weight":
        return "norms_and_scalars"
    if layer >= 0 and "." in name:
        parts = name.split(".")
        if parts[-1] == "weight" and len(parts) >= 2:
            if "experts" in parts:
                return f"experts.{parts[-2]}"
            return parts[-2]
        return parts[-1]
    return name


def build_precision_summary(
    tensors: Iterable[tuple[str, int, int | str, list[int] | tuple[int, ...]]],
) -> dict[str, dict[str, dict]]:
    """Build a compact human-readable precision inventory grouped by storage type and module role.

    Each tensor tuple is `(name, layer, storage_type_or_name, shape)`.
    """
    grouped: dict[str, dict[str, list[tuple[int, tuple[int, ...]]]]] = defaultdict(lambda: defaultdict(list))
    for name, layer, storage, shape in tensors:
        dtype_name = STORAGE_NAMES[int(storage)] if isinstance(storage, int) else str(storage)
        label = _group_label(name, int(layer))
        grouped[dtype_name][label].append((int(layer), tuple(int(d) for d in shape)))

    precision: dict[str, dict[str, dict]] = {}
    for dtype_name, roles in grouped.items():
        role_summary: dict[str, dict] = {}
        for label, items in roles.items():
            entry: dict = {}
            layers = [lyr for lyr, _ in items if lyr >= 0]
            if label == "norms_and_scalars":
                entry["count"] = len(items)
            else:
                if layers:
                    entry["layers"] = compress_layer_ranges(layers)
                if len(items) > 1:
                    entry["count"] = len(items)
                unique_shapes = [list(s) for s in dict.fromkeys(s for _, s in items)]
                if len(unique_shapes) == 1:
                    entry["shape"] = unique_shapes[0]
                elif len(unique_shapes) > 1:
                    entry["shapes"] = unique_shapes
            role_summary[label] = entry
        precision[dtype_name] = role_summary
    return precision


def build_v7_manifest(
    *,
    architecture: str,
    format_name: str,
    weights_file: str,
    weights_bytes: int,
    header_sha256: str,
    tokenizer_bytes: int,
    tokenizer_sha256: str,
    precision: dict[str, dict[str, dict]] | None = None,
) -> dict:
    manifest: dict = {
        "schema_version": MANIFEST_V7_SCHEMA_VERSION,
        "architecture": architecture,
        "format": format_name,
        "weights": {
            "file": weights_file,
            "bytes": int(weights_bytes),
            "header_sha256": header_sha256,
        },
        "tokenizer": {
            "file": "tokenizer.json",
            "bytes": int(tokenizer_bytes),
            "sha256": tokenizer_sha256,
        },
    }
    if precision is not None:
        manifest["precision"] = precision
    return manifest
