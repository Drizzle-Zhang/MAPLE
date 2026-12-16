"""Reproduce R's MT19937 and sample.int(..., replace=TRUE) for these test sets."""
import numpy as np


def bootstrap_indices(size, iterations, seed=123):
    """Yield zero-based bootstrap indices using R's rejection sampler."""
    # R seeds its 624-word MT19937 state after 51 linear congruential steps.
    state = np.empty(624, dtype=np.uint32)
    for i in range(51 + len(state)):
        seed = (69069 * seed + 1) & 0xffffffff
        if i >= 51:
            state[i - 51] = seed
    rng = np.random.RandomState()
    rng.set_state(("MT19937", state, 624, 0, 0))

    mask = (1 << (size - 1).bit_length()) - 1
    for _ in range(iterations):
        rows = np.empty(size, dtype=np.int32)
        filled = 0
        while filled < size:
            bits = rng.randint(0, 2**32, size - filled, dtype=np.uint32)
            candidates = (bits >> 16) & mask
            selected = candidates[candidates < size]
            rows[filled:filled + len(selected)] = selected
            filled += len(selected)
        yield rows
