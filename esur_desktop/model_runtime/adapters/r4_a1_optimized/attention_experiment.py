"""Benchmark-only TabPFN backend with bounded workspace on Turing."""

from contextlib import contextmanager


@contextmanager
def bounded_turing_attention(enabled: bool):
    if not enabled:
        yield
        return

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from tabpfn.architectures.shared.attention_backends import (
        register_attention_backend,
        unregister_attention_backend,
    )

    # A dense FP32 attention matrix can occupy several GiB on the full K2 context.
    # Leave room for softmax, inputs, the model and the Windows desktop.
    workspace_elements = 128 * (2**20) // 4

    class BoundedAttention:
        name = "esur-r4-benchmark-bounded-attention"

        def is_preferred(self, spec):
            return (
                spec.device.type == "cuda"
                and not spec.is_grad_enabled
                and spec.quantized_kv_dtype is None
                and spec.seq_len_q is not None
                and spec.seq_len_kv is not None
                and spec.batch_size is not None
                and spec.batch_size * spec.num_heads * spec.seq_len_q * spec.seq_len_kv
                > workspace_elements
                and torch.cuda.get_device_capability(spec.device) == (7, 5)
            )

        def run(self, query, key, value, **_kwargs):
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            repeat = query.shape[1] // key.shape[1]
            if repeat != 1:
                key = key.repeat_interleave(repeat, dim=1)
                value = value.repeat_interleave(repeat, dim=1)
            params = torch.backends.cuda.SDPAParams(query, key, value, None, 0.0, False, False)
            if torch.backends.cuda.can_use_efficient_attention(params):
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    return torch.nn.functional.scaled_dot_product_attention(query, key, value).transpose(1, 2)

            # Every query attends over the complete key sequence. Restrict the query
            # and batch axes only, preserving the original inputs and float dtype.
            output = torch.empty_like(query)
            elements_per_query = query.shape[1] * key.shape[-2]
            batch_size = max(1, min(query.shape[0], workspace_elements // elements_per_query))
            query_size = max(1, workspace_elements // (batch_size * elements_per_query))
            with sdpa_kernel(SDPBackend.MATH):
                for start in range(0, query.shape[0], batch_size):
                    members = slice(start, start + batch_size)
                    for offset in range(0, query.shape[-2], query_size):
                        rows = slice(offset, offset + query_size)
                        output[members, :, rows] = torch.nn.functional.scaled_dot_product_attention(
                            query[members, :, rows], key[members], value[members],
                        )
            return output.transpose(1, 2)

    backend = BoundedAttention()
    register_attention_backend(backend)
    try:
        yield
    finally:
        unregister_attention_backend(backend.name)
