# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend layout adaptation for vLLM's native offloading connector."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    MambaSpec,
    group_kernel_blocks,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
)

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import get_kv_cache_tensor_layers


def _make_int8_block_view(tensor: torch.Tensor) -> torch.Tensor:
    """Expose the contiguous bytes of each physical block of a split component."""
    if not tensor[:1].is_contiguous():
        raise ValueError(
            "Cannot offload an Ascend KV cache whose block payload is "
            f"non-contiguous: shape={tuple(tensor.shape)}, stride={tensor.stride()}"
        )
    elem_size = tensor.element_size()
    page_size_bytes = tensor[0].nbytes
    byte_offset = tensor.storage_offset() * elem_size
    block_stride_bytes = tensor.stride(0) * elem_size
    if block_stride_bytes < page_size_bytes:
        raise ValueError(
            f"Ascend KV cache blocks overlap in storage: stride_bytes={block_stride_bytes}, "
            f"physical_block_bytes={page_size_bytes}"
        )
    return torch.empty(0, dtype=torch.int8, device=tensor.device).set_(
        tensor.untyped_storage(), byte_offset, (tensor.shape[0], page_size_bytes), (block_stride_bytes, 1)
    )


def _same_storage(left: torch.Tensor, right: torch.Tensor) -> bool:
    return left.device == right.device and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()


def _find_full_row(parts: Sequence[torch.Tensor], num_blocks: int, page_bytes: int) -> torch.Tensor | None:
    """Find a dense producer view that already contains every component."""
    # Only the widest dense row can contain all the others.
    dense = (part for part in parts if part[:1].is_contiguous())
    full = max(dense, key=lambda part: part[0].nbytes, default=None)
    if full is None:
        return None

    width = full[0].nbytes
    rows_per_page, remainder = divmod(page_bytes, width)
    if remainder or min(part.shape[0] for part in parts) < num_blocks * rows_per_page:
        return None

    row_stride = full.stride(0) * full.element_size()
    for part in parts:
        if not _same_storage(part, full):
            return None
        if part.stride(0) * part.element_size() != row_stride:
            return None
        # Equal strides make the first row representative of every row.
        # Include holes in a strided alias when locating its last byte.
        row = part[0]
        last_element = sum((size - 1) * stride for size, stride in zip(row.shape, row.stride()))
        start = row.data_ptr() - full.data_ptr()
        end = start + (last_element + 1) * row.element_size()
        if start < 0 or end > width:
            return None
    return full


def _coalesce_interleaved_parts(parts: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    """Combine components that are adjacent in each physical block."""
    num_blocks = parts[0].shape[0]
    views: list[torch.Tensor] = []
    for i, row in enumerate(parts):
        start, stride, width = row.data_ptr(), row.stride(0), row.shape[1]
        for other in parts[:i]:
            if not _same_storage(row, other):
                continue
            other_start, other_stride, other_width = other.data_ptr(), other.stride(0), other.shape[1]
            if start >= other_start + (num_blocks - 1) * other_stride + other_width:
                continue
            if other_start >= start + (num_blocks - 1) * stride + width:
                continue
            # In a shared repeating slab, disjoint offsets modulo the common
            # stride prove that no pair of rows overlaps, including later pages.
            offset = (start - other_start) % stride
            if stride != other_stride or offset < other_width or offset + width > stride:
                raise ValueError("Cannot establish disjoint Ascend KV cache component rows")

        if views:
            prev = views[-1]
            if (
                _same_storage(prev, row)
                and prev.stride(0) == stride
                and prev.data_ptr() + prev.shape[1] == start
                and prev.shape[1] + width <= stride
            ):
                views[-1] = prev.as_strided((num_blocks, prev.shape[1] + width), (stride, 1))
                continue
        views.append(row)

    return views


def _canonicalize_split_cache(
    cache_parts: Sequence[torch.Tensor],
    num_blocks: int,
    unpadded_page_size_bytes: int,
) -> tuple[tuple[torch.Tensor, int], ...]:
    """Canonicalize separate K/V, scale, or recurrent-state tensors."""
    parts = tuple(cache_parts)
    if not parts or any(not isinstance(part, torch.Tensor) for part in parts):
        raise TypeError("An Ascend KV cache must contain one or more tensors")

    if any(part.ndim == 0 or part.numel() == 0 for part in parts) or unpadded_page_size_bytes <= 0:
        raise ValueError("Ascend KV cache pages and components must be non-empty and have a block dimension")

    if len(parts) > 1:
        full = _find_full_row(parts, num_blocks, unpadded_page_size_bytes)
        if full is not None:
            parts = (full,)

    part_block_bytes = tuple(part[0].nbytes for part in parts)
    factor, remainder = divmod(unpadded_page_size_bytes, sum(part_block_bytes))
    if remainder:
        raise ValueError(
            "Ascend KV cache components do not cover one logical page: "
            f"component_bytes={part_block_bytes}, page_size_bytes={unpadded_page_size_bytes}"
        )
    required_blocks = num_blocks * factor
    if any(part.shape[0] < required_blocks for part in parts):
        raise ValueError(f"KV cache tensor has too few physical blocks: expected at least {required_blocks}")

    # group_kernel_blocks groups all input rows. Extra physical capacity is
    # not part of a manager page, so bound the input before grouping.
    block_views = tuple(_make_int8_block_view(part)[:required_blocks] for part in parts)
    if factor > 1 and any(tensor.stride(0) > tensor.shape[1] for tensor in block_views):
        block_views = tuple(_coalesce_interleaved_parts(block_views))

    views = []
    for tensor in block_views:
        ref = group_kernel_blocks(tensor, num_blocks)
        page_size_bytes = factor * tensor.shape[1]
        if factor == 1 or tensor.stride(0) == tensor.shape[1]:
            views.append((ref.view(num_blocks, page_size_bytes), page_size_bytes))
        else:
            # Each kernel block position is a contiguous transfer region.
            views.extend((view, view.shape[1]) for view in ref.unbind(1))
    return tuple(views)


class AscendOffloadingConnectorWorker(OffloadingConnectorWorker):
    """Offloading worker boundary supporting Ascend's split KV layouts."""

    def register_kv_caches(
        self,
        kv_caches: dict[
            str,
            torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        ],
    ) -> None:
        kv_cache_config = self.kv_cache_config
        # Only the groups the scheduler actually offloads, i.e. the same
        # selection as vLLM's native offloading worker. Hybrid models expose
        # extra non-prefix-cacheable groups (e.g. DeepSeek-V4.1 Engram and
        # sparse attention); registering those here would make the group count
        # diverge from GPULoadStoreSpec.group_sizes and misalign block ids.
        selected_group_ids = get_offloading_group_ids(kv_cache_config)
        selected_groups = tuple(kv_cache_config.kv_cache_groups[group_id] for group_id in selected_group_ids)
        if all(isinstance(kv_caches[name], torch.Tensor) for group in selected_groups for name in group.layer_names):
            super().register_kv_caches(kv_caches)  # type: ignore[arg-type]
            return

        num_blocks = kv_cache_config.num_blocks
        mappings = derive_canonical_mappings(
            self.vllm_config,
            kv_cache_config,
            kv_caches,  # type: ignore[arg-type]
        )
        layer_is_packed = {
            layer_name: bool(kv_tensor.block_stride)
            for kv_tensor in kv_cache_config.kv_cache_tensors
            for layer_name in get_kv_cache_tensor_layers(kv_tensor)
        }

        block_tensors: list[CanonicalKVCacheTensor] = []
        tensor_indices: dict[tuple[int, int, int], int] = {}
        block_data_refs: dict[str, list[CanonicalKVCacheRef]] = {}

        def add_view(
            layer_name: str,
            tensor: torch.Tensor,
            copy_size_bytes: int,
            mapping: CanonicalPageMapping | None = None,
        ) -> None:
            key = (tensor.data_ptr(), tensor.stride(0), tensor.shape[1])
            tensor_idx = tensor_indices.get(key)
            if tensor_idx is None:
                tensor_idx = len(block_tensors)
                tensor_indices[key] = tensor_idx
                block_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=tensor,
                        page_size_bytes=tensor.shape[1],
                    )
                )
            if mapping is not None:
                assert mapping.local_page_size_bytes == copy_size_bytes
            block_data_refs.setdefault(layer_name, []).append(
                CanonicalKVCacheRef(
                    tensor_idx=tensor_idx,
                    page_size_bytes=copy_size_bytes,
                    mapping=mapping,
                )
            )

        for kv_cache_group in selected_groups:
            per_layer_specs = get_group_layer_layouts(kv_cache_group)
            for layer_name, layer_kv_cache_spec in per_layer_specs.items():
                if layer_name in block_data_refs:
                    continue
                layer_cache = kv_caches[layer_name]

                if isinstance(layer_kv_cache_spec, AttentionSpec):
                    if isinstance(layer_cache, torch.Tensor):
                        page_size_bytes = layer_kv_cache_spec.page_size_bytes
                        element_size = layer_cache.element_size()
                        block_stride_bytes = (
                            layer_cache.stride(0) * element_size
                            if layer_is_packed.get(layer_name, False)
                            else page_size_bytes
                        )
                        raw = torch.empty(0, dtype=torch.int8, device=layer_cache.device).set_(
                            layer_cache.untyped_storage()
                        )
                        view = torch.as_strided(
                            raw,
                            (num_blocks, page_size_bytes),
                            (block_stride_bytes, 1),
                            layer_cache.storage_offset() * element_size,
                        )
                        add_view(
                            layer_name,
                            view,
                            layer_kv_cache_spec.unpadded_page_size_bytes,
                            mappings.get(layer_name),
                        )
                    elif isinstance(layer_cache, (tuple, list)):
                        if kv_cache_group.role is KVCacheGroupRole.HISPARSE_INDEXER and isinstance(
                            layer_kv_cache_spec, AscendSFAIndexerCacheSpec
                        ):
                            from vllm_ascend.hisparse.binding import hisparse_indexer_transfer_views

                            layer = self.vllm_config.compilation_config.static_forward_context[layer_name]
                            layer_cache = hisparse_indexer_transfer_views(layer_cache, layer)
                        views = _canonicalize_split_cache(
                            layer_cache,
                            num_blocks,
                            layer_kv_cache_spec.unpadded_page_size_bytes,
                        )
                        # Keep an existing layer mapping only if a producer component
                        # itself covers the whole view. Joining K/V in physical order
                        # proves local DMA is safe, not a canonical cross-rank order.
                        mapping = None
                        if len(views) == 1 and layer_name in mappings:
                            page, size = views[0]
                            if any(
                                part.data_ptr() == page.data_ptr()
                                and (part[0].nbytes == size or part[0].nbytes == part.stride(0) * part.element_size())
                                for part in layer_cache
                            ):
                                mapping = mappings[layer_name]
                        for view, copy_size_bytes in views:
                            add_view(
                                layer_name,
                                view,
                                copy_size_bytes,
                                mapping,
                            )
                    else:
                        raise TypeError(f"Unsupported KV cache type for {layer_name}: {type(layer_cache).__name__}")
                elif isinstance(layer_kv_cache_spec, MambaSpec):
                    if not isinstance(layer_cache, list) or not layer_cache:
                        raise TypeError(f"Mamba KV cache for {layer_name} must be a non-empty list")
                    unpadded_page_size_bytes = sum(
                        math.prod(state.shape[1:]) * state.element_size() for state in layer_cache
                    )
                    expected_page_size_bytes = replace(layer_kv_cache_spec, page_size_padded=None).page_size_bytes
                    if unpadded_page_size_bytes != expected_page_size_bytes:
                        raise ValueError(
                            f"Mamba KV cache page size mismatch for {layer_name}: "
                            f"tensors={unpadded_page_size_bytes}, "
                            f"spec={expected_page_size_bytes}"
                        )
                    for view, copy_size_bytes in _canonicalize_split_cache(
                        layer_cache,
                        num_blocks,
                        unpadded_page_size_bytes,
                    ):
                        add_view(layer_name, view, copy_size_bytes)
                else:
                    raise NotImplementedError(f"Unsupported KV cache spec: {type(layer_kv_cache_spec).__name__}")

        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        for group in selected_groups:
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in group.layer_names:
                group_refs.extend(block_data_refs[layer_name])
            group_data_refs.append(group_refs)

        if not block_tensors:
            raise ValueError("No KV cache tensors were registered for native offloading")
        self._init_worker(
            CanonicalKVCaches(
                tensors=block_tensors,
                group_data_refs=group_data_refs,
            )
        )


class AscendOffloadingConnector(OffloadingConnector):
    """vLLM OffloadingConnector with an Ascend layout adapter."""

    connector_worker: OffloadingConnectorWorker | None

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        connector_worker = self.connector_worker
        if connector_worker is not None:
            self.connector_worker = AscendOffloadingConnectorWorker(
                connector_worker.spec,
                vllm_config,
                kv_cache_config,
            )
