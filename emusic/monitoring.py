"""Small, framework-independent helpers for validation-based early stopping."""

import math


def update_early_stopping(best, bad_epochs, value, min_delta=0.0):
    """Update the best validation value and consecutive non-improvement count.

    A value must improve by more than ``min_delta`` to reset patience.  The
    returned ``improved`` flag is also the criterion for saving ``best.pt``.
    """
    if not math.isfinite(value):
        raise ValueError("Validation value for early stopping must be finite")
    if bad_epochs < 0 or min_delta < 0:
        raise ValueError("bad_epochs and min_delta must be non-negative")
    if value < best - min_delta:
        return value, 0, True
    return best, bad_epochs + 1, False


def should_early_stop(bad_epochs, patience):
    """Return whether a positive patience budget has been exhausted."""
    if bad_epochs < 0 or patience < 0:
        raise ValueError("bad_epochs and patience must be non-negative")
    return patience > 0 and bad_epochs >= patience
