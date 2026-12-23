"""Independent single-row cache states for the temporal ShadowKV methods."""


class TemporalBatchCache:
    def __init__(self, requests):
        self.requests = requests

    @property
    def _is_prefill(self):
        return self.requests[0]._is_prefill

    @_is_prefill.setter
    def _is_prefill(self, value):
        for cache in self.requests:
            cache._is_prefill = value

    @property
    def cache_mode(self):
        return self.requests[0].cache_mode

    def clear(self):
        for cache in self.requests:
            cache.clear()

    def prepare_prompt(self, prompt_tokens, max_new_tokens=None):
        for cache in self.requests:
            cache.prepare_prompt(prompt_tokens, max_new_tokens)

    def H2D(self):
        for cache in self.requests:
            cache.H2D()

    def get_kv_len(self):
        length = self.requests[0].get_kv_len()
        if any(cache.get_kv_len() != length for cache in self.requests[1:]):
            raise RuntimeError("batch request cache lengths differ")
        return length

    def selection_identity(self):
        return {
            "batch_execution": "fixed_shape_projections_batched_decode_attention",
            "requests": [cache.selection_identity() for cache in self.requests],
        }

    def print_stats(self):
        for cache in self.requests:
            cache.print_stats()
