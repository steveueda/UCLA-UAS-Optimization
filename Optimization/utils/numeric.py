"""Numeric utilities for complex-to-real conversion."""


def ensure_real(value, default=0.0):
    """Convert value to real float. Handles complex by taking real part."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if hasattr(value, "real"):
        return float(value.real)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def sanitize_to_real(obj):
    """Recursively convert complex numbers to real floats in dicts and lists. Modifies in place."""
    if obj is None:
        return
    if isinstance(obj, dict):
        for key, val in list(obj.items()):
            if isinstance(val, (dict, list)):
                sanitize_to_real(val)
            elif isinstance(val, complex) or (
                hasattr(val, "real") and not isinstance(val, (str, bool))
            ):
                try:
                    obj[key] = float(val.real)
                except (TypeError, ValueError, AttributeError):
                    pass
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            if isinstance(val, (dict, list)):
                sanitize_to_real(val)
            elif isinstance(val, complex) or (
                hasattr(val, "real") and not isinstance(val, (str, bool))
            ):
                try:
                    obj[idx] = float(val.real)
                except (TypeError, ValueError, AttributeError):
                    pass
