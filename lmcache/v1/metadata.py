# SPDX-License-Identifier: Apache-2.0
# Standard
from dataclasses import dataclass, field
from typing import Optional

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1.indexer_c8 import IndexerC8Layout, ResidentIndexerAddressing
from lmcache.v1.kv_layer_groups import KVLayerGroupsManager

logger = init_logger(__name__)


@dataclass
class LMCacheMetadata:
    """
    LMCacheMetadata should be extracted from the northbound
    serving engine configuration and wrap the extraction of
    attributes (e.g. model name, tp rank, etc.)
    """

    """name of the LLM model"""
    model_name: str
    """ global world size when running under a distributed setting 
    (total number of workers)"""
    world_size: int
    """ host world size (workers on active localhost)
    This information can be useful for multi-node
    deployment. Will be the same as world_size 
    in single-node deployments.
    """
    local_world_size: int
    """ worker id when running under a distributed setting """
    worker_id: int
    """ host worker id (a gpu bound worker id on active localhost)
    This information can be useful for multi-node deployment. 
    Will be the same as worker_id in single-node deployments.
    """
    local_worker_id: int
    """ the data type of kv tensors """
    # (Deprecated) Will be replaced by kv_layer_groups_manager in the future
    kv_dtype: torch.dtype
    """ the shape of kv tensors """
    # (Deprecated) Will be replaced by kv_layer_groups_manager in the future
    """ (num_layer, 2, chunk_size, num_kv_head, head_size) """
    kv_shape: tuple[int, int, int, int, int]
    """ whether use MLA"""
    use_mla: bool = False
    """ the role of the current instance (e.g., 'scheduler', 'worker') """
    role: Optional[str] = None
    """ the first rank of the distributed setting """
    # TODO(baoloongmao): first_rank should be configurable
    first_rank = 0
    served_model_name: Optional[str] = None
    """chunk size"""
    chunk_size: int = 256
    """ Manager for groups of layers with identical KV cache structure """
    kv_layer_groups_manager: KVLayerGroupsManager = field(
        default_factory=KVLayerGroupsManager
    )
    """ engine_id for RPC path (used by lookup client/server) """
    engine_id: Optional[str] = None
    """ extra config from kv_connector (e.g., lmcache_rpc_port) """
    kv_connector_extra_config: Optional[dict] = None
    """ vLLM max_model_len; used to cap layerwise GPU staging in two-group DSA """
    max_model_len: Optional[int] = None
    """Immutable per-group layer counts resolved by the serving engine."""
    runtime_kv_group_layer_counts: Optional[tuple[int, ...]] = None
    runtime_kv_group_layer_names: Optional[tuple[tuple[str, ...], ...]] = None
    indexer_c8_layout: Optional[IndexerC8Layout] = None
    # Worker-local HBM addressing, deliberately excluded from payload identity.
    indexer_hbm_block_map: Optional[tuple[int, ...]] = field(default=None, repr=False)
    # Derived from native serving topology, never from a deployment override.
    # Payload format/ownership must still be qualified by the cache integration.
    mla_cache_tp_replicated: bool = False
    # The DCP receiver reads one global CPU source with rank-local HBM destinations.
    mla_cache_cpu_source_tp_shared: bool = False
    resident_indexer_addressing: Optional[ResidentIndexerAddressing] = field(default=None, repr=False)

    def is_first_rank(self) -> bool:
        """Check if the current worker is the first rank"""
        return self.worker_id == self.first_rank

    # TODO(chunxiaozheng): some uts do not `build_kv_layer_groups`
    def get_dtypes(self) -> list[torch.dtype]:
        if self.indexer_c8_layout is not None:
            groups = self.kv_layer_groups_manager.kv_layer_groups
            return [groups[0].dtype if groups else self.kv_dtype, torch.uint8]
        if self.kv_layer_groups_manager.kv_layer_groups:
            return [
                group.dtype for group in self.kv_layer_groups_manager.kv_layer_groups
            ]
        return [self.kv_dtype]

    def get_shapes(self, num_tokens: Optional[int] = None) -> list[torch.Size]:
        """Get the shapes of the KV cache in LMCache"""
        if num_tokens is None:
            num_tokens = self.chunk_size
        if self.indexer_c8_layout is not None:
            counts = self.runtime_kv_group_layer_counts
            if counts is None or len(counts) != 2:
                raise ValueError("Indexer C8 requires two resolved physical KV groups")
            if self.indexer_c8_layout.c8_layers and len(self.indexer_c8_layout.c8_layers) != counts[1]:
                raise ValueError("Indexer precision policy disagrees with physical layer count")
            groups = self.kv_layer_groups_manager.kv_layer_groups
            latent_width = (
                groups[0].hidden_dim_size
                if groups
                else self.kv_shape[3] * self.kv_shape[4]
            )
            index_shape = (
                torch.Size([1, 1, num_tokens, sum(self.indexer_c8_layout.token_bytes_for(i) for i in range(counts[1]))])
                if self.indexer_c8_layout.mixed
                else torch.Size([1, counts[1], num_tokens, self.indexer_c8_layout.token_bytes])
            )
            return [
                torch.Size([1, counts[0], num_tokens, latent_width]),
                index_shape,
            ]
        if self.kv_layer_groups_manager.kv_layer_groups:
            shapes = []
            kv_size = 1 if self.use_mla else 2
            for group in self.kv_layer_groups_manager.kv_layer_groups:
                shapes.append(
                    torch.Size(
                        [
                            kv_size,
                            group.num_layers,
                            num_tokens,
                            group.hidden_dim_size,
                        ]
                    )
                )
            return shapes
        else:
            return [
                torch.Size(
                    [
                        self.kv_shape[1],
                        self.kv_shape[0],
                        num_tokens,
                        self.kv_shape[3] * self.kv_shape[4],
                    ]
                )
            ]

    def indexer_layer_shapes(self, num_tokens: int) -> list[torch.Size]:
        """Exact byte shapes of the physical owners in the indexer group."""
        if self.indexer_c8_layout is None or self.runtime_kv_group_layer_counts is None:
            raise ValueError("Indexer byte layout is unavailable")
        count = self.runtime_kv_group_layer_counts[1]
        return [torch.Size([self.indexer_c8_layout.layer_bytes(num_tokens, i)]) for i in range(count)]

    def get_num_groups(self) -> int:
        if self.indexer_c8_layout is not None:
            return 2
        if self.kv_layer_groups_manager.kv_layer_groups:
            return self.kv_layer_groups_manager.num_groups
        return 1
