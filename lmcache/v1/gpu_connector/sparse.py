# SPDX-License-Identifier: Apache-2.0
"""Prepared source state for layerwise sparse cache retrieval."""

# Standard
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

# Third Party
import torch

# First Party
from lmcache.v1.memory_management import MemoryObj, TensorMemoryObj

if TYPE_CHECKING:
    from lmcache.v1.shared_cpu_cache import LocalLeaseHandle


@dataclass(frozen=True, slots=True)
class PreparedSparseSourceLayer:
    """Stable CPU source and pointer table for one sparse cache layer."""

    tensors: tuple[torch.Tensor, ...]
    chunk_ptrs_npu: torch.Tensor
    memory_objs: tuple[MemoryObj, ...] = ()


@dataclass(frozen=True, slots=True)
class PreparedSparseSource:
    """Request-owned sparse source resolved once after cache bootstrap."""

    layers: tuple[PreparedSparseSourceLayer, ...]
    total_tokens: int
    chunk_token_counts: tuple[int, ...] = field(default_factory=tuple)
    pointer_device: Optional[torch.device] = None
    # Only the validating builder sets this. dataclasses.replace resets it.
    validated_chunk_size: Optional[int] = field(default=None, init=False)
    # Table history may retain this token without retaining source allocations.
    binding_token: object = field(
        default_factory=object, init=False, repr=False, compare=False
    )
    # Optional accelerator-prepared K/PE tables, owned by this exact source.
    # Replacing source geometry must rebuild them (dataclasses.replace resets it).
    graph_pointer_pairs: Optional[tuple[int, torch.Tensor]] = field(
        default=None, init=False, repr=False, compare=False
    )
    # Structural proof only; consumers must acquire their own live references.
    graph_owners: Optional[tuple[TensorMemoryObj, ...]] = field(
        default=None, init=False, repr=False, compare=False
    )
    # Compact service sources use an explicit local hold, never fake MemoryObjs.
    owner_lease: Optional["LocalLeaseHandle"] = field(
        default=None, repr=False, compare=False
    )
    # Complete CPU packet capacities, distinct from logical consumed coverage.
    # Only compact imports need this; legacy sources retain their existing ABI.
    physical_chunk_token_counts: tuple[tuple[int, ...], ...] = field(
        default_factory=tuple
    )
    compact_transfer_metadata: Optional[dict] = field(
        default=None, init=False, repr=False, compare=False
    )
    # CPU virtual addresses for compact imports and source-owned pinned-copy
    # descriptors. Their lifetime follows the existing graph source lease.
    host_dma_pointer_loader: Optional[Callable[[], torch.Tensor]] = field(
        default=None, init=False, repr=False, compare=False
    )
    host_dma_descriptors: Optional[dict] = field(
        default=None, init=False, repr=False, compare=False
    )


def build_prepared_sparse_source(
    cached_tensors: Sequence[Sequence[torch.Tensor]],
    cached_chunk_ptrs_npu: Sequence[Optional[torch.Tensor]],
    *,
    num_layers: int,
    total_tokens: int,
    chunk_token_counts: Optional[Sequence[int]] = None,
    expected_pointer_device: Optional[torch.device] = None,
    cached_memory_objs: Optional[Sequence[Sequence[MemoryObj]]] = None,
    chunk_size: Optional[int] = None,
    prepare_graph_owners: bool = False,
    owner_lease: Optional["LocalLeaseHandle"] = None,
) -> Optional[PreparedSparseSource]:
    """Seal a complete layer cache into immutable hot-path source metadata.

    Args:
        cached_tensors: CPU chunk tensors in layer-major order.
        cached_chunk_ptrs_npu: NPU pointer tables in layer-major order.
        num_layers: Exact layer count required for a complete binding.
        total_tokens: Number of valid source tokens represented by the cache.
        chunk_token_counts: Request-owned token coverage for each CPU chunk.
        expected_pointer_device: Accelerator device that owns pointer tables.
        cached_memory_objs: Optional pointer-first CPU chunk owners. Complete
            owner layers can replace ``cached_tensors`` without constructing
            per-chunk typed views.
        chunk_size: Optional configured chunk size to validate once at sealing.
        prepare_graph_owners: Cache complete allocator ownership for graph leases.
        owner_lease: Validated compact source's explicit local ownership hold.

    Returns:
        A prepared source, or ``None`` while bootstrap data is incomplete.

    Raises:
        TypeError: A completed cache contains an object of the wrong type.
        ValueError: Pointer metadata is malformed or has partial coverage.

    Incomplete caches are expected while the bootstrap generator is running and
    return ``None``. Once a layer has a pointer tensor, malformed pointer
    coverage is an invariant violation and is reported immediately.
    """
    if num_layers <= 0 or total_tokens <= 0:
        return None
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError("Prepared sparse chunk size must be positive.")
    if owner_lease is not None and not owner_lease.is_valid():
        raise ValueError("Prepared sparse source lease has already been released.")
    tensors_complete = len(cached_tensors) == num_layers
    owners_complete = (
        cached_memory_objs is not None and len(cached_memory_objs) == num_layers
    )
    if not tensors_complete and not owners_complete and owner_lease is None:
        return None
    if len(cached_chunk_ptrs_npu) != num_layers:
        return None

    normalized_chunk_counts: tuple[int, ...] = ()
    if chunk_token_counts is not None:
        normalized_chunk_counts = tuple(int(count) for count in chunk_token_counts)
        if any(count <= 0 for count in normalized_chunk_counts):
            raise ValueError("Prepared sparse chunk token counts must be positive.")
        covered_tokens = sum(normalized_chunk_counts)
        if covered_tokens < total_tokens:
            return None
        if covered_tokens != total_tokens:
            raise ValueError(
                "Prepared sparse chunk coverage must match total_tokens exactly: "
                f"coverage={covered_tokens}, total_tokens={total_tokens}."
            )
        if len(normalized_chunk_counts) > 1 and (
            any(
                count != normalized_chunk_counts[0]
                for count in normalized_chunk_counts[:-1]
            )
            or normalized_chunk_counts[-1] > normalized_chunk_counts[0]
        ):
            raise ValueError(
                "Prepared sparse chunks require full non-tail chunks and one "
                "optional final partial chunk."
            )
        # Uniformity was checked above; only the full-chunk and tail bounds
        # remain. The immutable result can reuse this validation during decode.
        if (
            normalized_chunk_counts
            and chunk_size is not None
            and (
                (
                    len(normalized_chunk_counts) > 1
                    and normalized_chunk_counts[0] != chunk_size
                )
                or normalized_chunk_counts[-1] > chunk_size
            )
        ):
            raise ValueError(
                "Prepared sparse chunk coverage exceeds the configured chunk layout."
            )
    if owner_lease is not None and not normalized_chunk_counts:
        raise ValueError("Compact sparse sources require exact chunk token coverage.")

    layers: list[PreparedSparseSourceLayer] = []
    pointer_device: Optional[torch.device] = None
    for layer_id in range(num_layers):
        layer_tensors = cached_tensors[layer_id] if tensors_complete else ()
        if isinstance(layer_tensors, torch.Tensor):
            raise TypeError(
                "Prepared sparse source layers must contain tensor sequences: "
                f"layer_id={layer_id}"
            )
        tensors = tuple(layer_tensors)
        memory_objs = (
            tuple(cached_memory_objs[layer_id])
            if cached_memory_objs is not None and owners_complete
            else ()
        )
        chunk_counts = {len(chunks) for chunks in (tensors, memory_objs) if chunks}
        if owner_lease is not None:
            chunk_counts.add(len(normalized_chunk_counts))
        if not chunk_counts:
            return None
        if len(chunk_counts) != 1:
            raise ValueError(
                "Prepared sparse tensor and MemoryObj caches disagree: "
                f"layer_id={layer_id}, tensors={len(tensors)}, "
                f"memory_objs={len(memory_objs)}"
            )
        chunk_count = chunk_counts.pop()
        chunk_ptrs_npu = cached_chunk_ptrs_npu[layer_id]
        if chunk_ptrs_npu is None:
            return None
        if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
            raise TypeError(
                "Prepared sparse source contains a non-tensor entry: "
                f"layer_id={layer_id}"
            )
        if not isinstance(chunk_ptrs_npu, torch.Tensor):
            raise TypeError(
                "Prepared sparse pointer cache must contain tensors: "
                f"layer_id={layer_id}, type={type(chunk_ptrs_npu).__name__}"
            )
        if chunk_ptrs_npu.ndim != 1 or chunk_ptrs_npu.dtype != torch.int64:
            raise ValueError(
                "Prepared sparse pointer cache must be a 1D int64 tensor: "
                f"layer_id={layer_id}, shape={tuple(chunk_ptrs_npu.shape)}, "
                f"dtype={chunk_ptrs_npu.dtype}"
            )
        if not chunk_ptrs_npu.is_contiguous():
            raise ValueError(
                "Prepared sparse pointer cache must be contiguous: "
                f"layer_id={layer_id}, stride={chunk_ptrs_npu.stride()}"
            )
        if int(chunk_ptrs_npu.numel()) != chunk_count:
            raise ValueError(
                "Prepared sparse pointer coverage does not match CPU chunks: "
                f"layer_id={layer_id}, pointers={chunk_ptrs_npu.numel()}, "
                f"chunks={chunk_count}"
            )
        if normalized_chunk_counts and len(normalized_chunk_counts) != chunk_count:
            raise ValueError(
                "Prepared sparse chunk coverage does not match CPU chunks: "
                f"layer_id={layer_id}, coverage={len(normalized_chunk_counts)}, "
                f"chunks={chunk_count}"
            )
        if pointer_device is None:
            pointer_device = chunk_ptrs_npu.device
        elif chunk_ptrs_npu.device != pointer_device:
            raise ValueError(
                "Prepared sparse pointer tables must share one device: "
                f"layer_id={layer_id}, device={chunk_ptrs_npu.device}, "
                f"expected={pointer_device}"
            )
        if expected_pointer_device is not None and (
            chunk_ptrs_npu.device.type != expected_pointer_device.type
            or (
                expected_pointer_device.index is not None
                and chunk_ptrs_npu.device.index != expected_pointer_device.index
            )
        ):
            raise ValueError(
                "Prepared sparse pointer table is on the wrong device: "
                f"layer_id={layer_id}, device={chunk_ptrs_npu.device}, "
                f"expected={expected_pointer_device}"
            )

        layers.append(
            PreparedSparseSourceLayer(
                tensors=tensors,
                chunk_ptrs_npu=chunk_ptrs_npu,
                memory_objs=memory_objs,
            )
        )

    layer_tuple = tuple(layers)
    source = PreparedSparseSource(
        layers=layer_tuple,
        total_tokens=int(total_tokens),
        chunk_token_counts=normalized_chunk_counts,
        pointer_device=pointer_device,
        owner_lease=owner_lease,
    )
    object.__setattr__(source, "validated_chunk_size", chunk_size)
    if prepare_graph_owners and all(
        len(layer.memory_objs) == len(normalized_chunk_counts) and layer.memory_objs
        for layer in layer_tuple
    ):
        owners = {
            id(owner): owner for layer in layer_tuple for owner in layer.memory_objs
        }
        if all(isinstance(owner, TensorMemoryObj) for owner in owners.values()):
            object.__setattr__(source, "graph_owners", tuple(owners.values()))
    return source


def build_compact_prepared_sparse_source(
    chunk_ptrs_npu: Sequence[torch.Tensor],
    *,
    num_layers: int,
    total_tokens: int,
    chunk_token_counts: Sequence[int],
    owner_lease: "LocalLeaseHandle",
    chunk_size: int,
    expected_pointer_device: Optional[torch.device] = None,
    physical_chunk_token_counts: Optional[Sequence[Sequence[int]]] = None,
) -> PreparedSparseSource:
    """Seal pointer rows after compact manifest extent/identity validation.

    The importer validates actual physical geometry and constructs these rows
    from its own mapped device base. This builder validates row/device and token
    coverage using the ordinary prepared path. It borrows the caller's explicit
    lease hold; consumers acquire separate holds for asynchronous device access.
    No tensor views or allocator proxies are created for individual CPU chunks.
    """
    source = build_prepared_sparse_source(
        (),
        chunk_ptrs_npu,
        num_layers=num_layers,
        total_tokens=total_tokens,
        chunk_token_counts=chunk_token_counts,
        expected_pointer_device=expected_pointer_device,
        chunk_size=chunk_size,
        owner_lease=owner_lease,
    )
    if source is None:
        raise ValueError(
            "Compact sparse source requires complete layers and token coverage."
        )
    if physical_chunk_token_counts is not None:
        physical = tuple(tuple(row) for row in physical_chunk_token_counts)
        if len(physical) != num_layers:
            raise ValueError(
                "Compact source physical capacities disagree with coverage."
            )
        previous = None
        for row in physical:
            # Only skip an identical immutable row already checked in this call.
            if row is previous:
                continue
            if len(row) != len(source.chunk_token_counts) or any(
                type(capacity) is not int or not valid <= capacity <= chunk_size
                for capacity, valid in zip(row, source.chunk_token_counts, strict=True)
            ):
                raise ValueError(
                    "Compact source physical capacities disagree with coverage."
                )
            previous = row
        object.__setattr__(source, "physical_chunk_token_counts", physical)
        if any(row[-1] != source.chunk_token_counts[-1] for row in physical):
            object.__setattr__(source, "compact_transfer_metadata", {})
    return source
