
from .arrays import flatten_metrics

__all__ = ["METRIC_REGISTRY", "register_metric", "build_metric", "list_metrics", "flatten_metrics"]

METRIC_REGISTRY: dict = {}


def register_metric(name: str):
    def decorator(cls):
        if name in METRIC_REGISTRY and METRIC_REGISTRY[name] is not cls:
            raise ValueError(f"Metric '{name}' already registered")
        METRIC_REGISTRY[name] = cls
        cls.registry_name = name
        return cls

    return decorator


def build_metric(cfg: dict):
    name = cfg["method"]
    if name not in METRIC_REGISTRY:
        raise ValueError(f"Unknown metric: {name}. Available: {sorted(METRIC_REGISTRY)}")
    return METRIC_REGISTRY[name](**cfg.get("params", {}))


def list_metrics(prefix: str = "") -> list:
    return sorted(k for k in METRIC_REGISTRY if k.startswith(prefix))


# Import metric modules so their ``@register_metric`` decorators populate the registry.
from . import clinical, diversity, fidelity, utility  # noqa: E402,F401





