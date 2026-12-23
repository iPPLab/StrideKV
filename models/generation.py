"""Dependency-free generation boundaries and ShadowKV prompt layout.

These rules are shared by the CUDA runtime and small CPU-only boundary tests.
"""


def validate_generation_capacity(prompt_tokens, max_new_tokens, max_length, past_tokens=0):
    if not all(isinstance(value, int) for value in (prompt_tokens, max_new_tokens, max_length, past_tokens)):
        raise ValueError("generation lengths must be integers")
    if prompt_tokens < 1 or past_tokens < 0:
        raise ValueError("generation requires a nonempty prompt and nonnegative past length")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    required = past_tokens + prompt_tokens + max_new_tokens
    if required > max_length:
        raise ValueError(f"prompt + generation requires {required} tokens, max_length={max_length}")
    return required


def collect_generated_tokens(first_token, next_token, is_stop, max_new_tokens):
    """Consume at most N predictions, never evaluating after EOS or the limit.

    ``next_token(previous)`` is the only operation that consumes generated KV.
    Thus N returned predictions require at most N-1 decode model forwards.
    The final prediction remains pending for an explicitly requested continuation.
    """
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if max_new_tokens == 0:
        return [], "length"
    tokens = [int(first_token)]
    while True:
        if is_stop(tokens[-1]):
            return tokens, "eos"
        if len(tokens) == max_new_tokens:
            return tokens, "length"
        tokens.append(int(next_token(tokens[-1])))


def shadow_prompt_layout(prompt_tokens, sparse_budget, chunk_size, outlier_chunks,
                         local_chunks=4, rank=160):
    """Use the original chunk layout when it can select the complete budget.

    A shorter history is kept exactly, without SVD or padded/fictitious chunks.
    Generated KV remains resident for both branches; the original prompt does
    not become longer merely because the answer grows.
    """
    if prompt_tokens < 1 or chunk_size < 1 or sparse_budget < 1:
        raise ValueError("prompt, chunk size and sparse budget must be positive")
    if sparse_budget % chunk_size:
        raise ValueError("sparse budget must be divisible by chunk size")
    chunks = max(0, prompt_tokens // chunk_size - local_chunks)
    chunks -= chunks % 8
    selected = sparse_budget // chunk_size
    dense = chunks - outlier_chunks < selected or prompt_tokens < rank
    local = prompt_tokens - chunks * chunk_size
    sparse_end = prompt_tokens if dense else local + outlier_chunks * chunk_size + sparse_budget
    return {"dense_fallback": dense, "history_chunks": chunks,
            "prefill_local": local, "sparse_end": sparse_end}
