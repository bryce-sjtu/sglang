"""Whole-page SDMA for packed MLA with a pinned, page-first host pool."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from sglang.srt.mem_cache.pool_host.npu_host_memory import host_memory_backend
from sglang.srt.utils import is_npu

if TYPE_CHECKING:
    from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

if is_npu():
    from sgl_kernel_npu.operators.data_move import transfer_kv_dim_exchange


def _scale_view(scales):
    # MX scales have two trailing byte dimensions. Preserve the full page
    # payload while presenting the five dimensions expected by the SDMA op.
    if scales is not None and scales.ndim == 6:
        return scales.view(*scales.shape[:4], -1)
    return scales


def transfer_pages(
    pool: MLATokenToKVPoolHost,
    host_indices,
    device_indices,
    direction,
    component: Literal["full", "index", "main"] = "full",
):
    native = pool._native_buffers
    if (
        host_memory_backend() != "none"
        or pool.layout != "page_first_kv_split"
        or not pool.pin_memory
        or native.v.numel()
        or native.index_k.shape[2] != pool.page_size
        or host_indices.device.type != "cpu"
        or device_indices.device.type != "cpu"
    ):
        raise ValueError("Packed MLA SDMA requires pinned full pages and CPU indices")

    # Index-only copies use the K argument with the compact index layer count.
    index_only = component == "index"
    full = component == "full"
    transfer_kv_dim_exchange(
        device_indices=device_indices,
        host_indices=host_indices,
        device_k=native.index_k if index_only else native.k,
        host_k=pool.index_k_buffer if index_only else pool.k_buffer,
        device_v=native.v,
        host_v=pool.v_buffer,
        device_index_k=native.index_k if full else None,
        host_index_k=pool.index_k_buffer if full else None,
        device_index_k_scale=_scale_view(native.index_scales)
        if component != "main"
        else None,
        host_index_k_scale=_scale_view(pool.index_k_scale_buffer)
        if component != "main"
        else None,
        page_size=pool.page_size,
        direction=direction,
        impl="aclrt",  # Legacy runtime memcpy2d, no mapped host addresses.
    )
