"""Token feedback protocols shared by the QA2 free-running fidelity runner and tests."""

BATCH_SIZE = 4
CONTEXT_LENGTH = 15360
SOURCE_LENGTH = 15104
STEPS = 58
POPULATION = 32
BUDGET = 2048
RANK = 160
CHUNK_SIZE = 8
SEED = 42
METHODS = ("ShadowKV_CPU", "StrideKV")


def batch_tokens(values, batch_size=BATCH_SIZE):
    tokens = list(values)
    if len(tokens) != batch_size or any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError(f"Expected {batch_size} nonnegative integer token IDs")
    return tokens


def teacher_prefix(seed, predict, steps=STEPS):
    """Run the reference backend for all decode steps to collect its greedy prefix."""
    tokens = batch_tokens(seed, len(seed) if isinstance(seed, list) and len(seed) == BATCH_SIZE else BATCH_SIZE)
    rows = [[token] for token in tokens]
    for tick in range(steps):
        tokens = batch_tokens(predict(tokens, tick))
        for row, token in zip(rows, tokens):
            row.append(token)
    return rows


def shared_prefix(reference, predict, eos_ids, steps=STEPS):
    """Collect candidate top-1 predictions and the EOS mask under reference inputs."""
    if len(reference) != BATCH_SIZE or any(len(row) != steps + 1 for row in reference):
        raise ValueError("Teacher must cover t0 and all measured decode steps")
    active = [True] * BATCH_SIZE
    rows = [{"reference_tokens": list(row), "stride_top1": [], "valid": []} for row in reference]
    for tick in range(steps):
        inputs = batch_tokens(row[tick] for row in reference)
        predictions = batch_tokens(predict(inputs, tick))
        for lane, (row, token, prediction) in enumerate(zip(rows, inputs, predictions)):
            active[lane] = active[lane] and token not in eos_ids
            row["valid"].append(active[lane])
            row["stride_top1"].append(prediction)
    return rows


def free_running(seed, predict, eos_ids, dead_token, steps=STEPS):
    """Run each lane autoregressively with per-method EOS on a fixed physical batch."""
    seed = batch_tokens(seed)
    if dead_token not in eos_ids:
        raise ValueError("Retired-lane filler input must be an EOS token")
    rows = [{"tokens": [token], "decode_inputs": []} for token in seed]
    active = [token not in eos_ids for token in seed]
    for tick in range(steps):
        if not any(active):
            break
        inputs = [row["tokens"][-1] if live else dead_token for row, live in zip(rows, active)]
        predictions = batch_tokens(predict(inputs, tick))
        for lane, (row, token, prediction) in enumerate(zip(rows, inputs, predictions)):
            if active[lane]:
                row["decode_inputs"].append(token)
                row["tokens"].append(prediction)
                active[lane] = prediction not in eos_ids
    for row in rows:
        row["stop_reason"] = "eos" if row["tokens"][-1] in eos_ids else "length"
    return rows
