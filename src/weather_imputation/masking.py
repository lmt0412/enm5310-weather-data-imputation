"""Temperature-only hidden masks: True means hidden (opposite of availability)."""
import random


def hidden_mask(length, fraction, seed, block_hours=None):
    """Return a reproducible mask with exact random count or separated full blocks.

    Block count is rounded to the nearest integer (ties upward). Blocks may
    touch window edges but have at least one visible hour between them.
    """
    if not isinstance(length, int) or length < 2:
        raise ValueError("length must be an integer >= 2")
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between zero and one")
    rng = random.Random(seed)
    mask = [False] * length
    if block_hours is None:
        count = max(1, min(length - 1, int(length * fraction + 0.5)))
        for i in rng.sample(range(length), count):
            mask[i] = True
        return mask
    if not isinstance(block_hours, int) or not 1 <= block_hours < length:
        raise ValueError("block_hours must be a positive integer below length")
    count = max(1, int(length * fraction / block_hours + 0.5))
    # Choose starts in compressed coordinates, then insert each preceding block.
    slots = length - count * block_hours + 1
    if slots < count or count * block_hours >= length:
        raise ValueError("requested separated blocks do not fit")
    for j, slot in enumerate(sorted(rng.sample(range(slots), count))):
        start = slot + j * block_hours
        mask[start:start + block_hours] = [True] * block_hours
    return mask
