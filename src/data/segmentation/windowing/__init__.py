
__all__ = [
    "WINDOW_REGISTRY",
    "register_windower",
    "build_windower",
]


WINDOW_REGISTRY = {}


def register_windower(name: str):
    def decorator(cls):
        WINDOW_REGISTRY[name] = cls
        return cls

    return decorator


def build_windower(cfg: dict):
    name = cfg["method"]

    if name not in WINDOW_REGISTRY:
        available = list(WINDOW_REGISTRY.keys())
        raise ValueError(
            f"Unknown windowing method: {name}. "
            f"Available: {available}"
        )

    return WINDOW_REGISTRY[name](**cfg.get("params", {}))


# Import built-in windowers so their ``@register_windower`` decorators run.
from . import fixed  # noqa: E402,F401
from . import adaptive_rr  # noqa: E402,F401

