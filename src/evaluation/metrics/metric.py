"""Abstract base class shared by all evaluation metrics.

Every concrete metric subclasses :class:`BaseMetric`, implements
:meth:`BaseMetric.compute`, and stores a stable ``name`` so that evaluation
reports can log metrics without importing each class explicitly.

References
----------
Thambawita, V. (2024). *ECGEN-Eval: Evaluation metrics and interactive
    reports for synthetic ECG quality assessment*.
    https://github.com/vlbthambawita/ECGEN-Eval
"""

from __future__ import annotations

from typing import Any


class BaseMetric:
    """Base interface for a callable evaluation metric.

    Args:
        name: Short metric name used as a key in evaluation reports.
        **kwargs: Optional metric-specific configuration stored on the
            instance for introspection.
    """

    def __init__(self, name: str, **kwargs: Any) -> None:
        """Store the metric name and configuration.

        Args:
            name: Short metric name used as a key in evaluation reports.
            **kwargs: Optional metric-specific configuration.
        """
        self.name = str(name)
        self.kwargs = dict(kwargs)

    def compute(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the metric.

        Args:
            *args: Positional metric inputs.
            **kwargs: Keyword metric inputs.

        Returns:
            The metric value.  Most metrics return ``float``; distribution
            metrics may return a dictionary of named values.

        Raises:
            NotImplementedError: Always, unless a subclass overrides it.
        """
        raise NotImplementedError("Subclasses must implement the compute method.")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call :meth:`compute` so metric instances behave like functions.

        Args:
            *args: Positional metric inputs.
            **kwargs: Keyword metric inputs.

        Returns:
            The value returned by :meth:`compute`.
        """
        return self.compute(*args, **kwargs)

    def _check_inputs(self, *args: Any, **kwargs: Any) -> None:
        """Optional hook for validating metric inputs before computation.

        Args:
            *args: Positional metric inputs.
            **kwargs: Keyword metric inputs.
        """
        return None

    def __repr__(self) -> str:
        """Return a compact representation used in logs.

        Returns:
            String of the form ``ClassName(name='...')``.
        """
        return f"{type(self).__name__}(name={self.name!r})"
