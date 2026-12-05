from __future__ import annotations

import logging

_LOGGER = logging.getLogger("ecg_pipeline")


def log(source: str, message: str, level: int = logging.INFO) -> None:
    if not _LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s"))
        _LOGGER.addHandler(handler)
        _LOGGER.setLevel(logging.INFO)
    _LOGGER.log(level, "[%s] %s", source, message)

# """Centralized logging helpers for the whole project.
#
# All runtime messages go through :func:`log` (or a logger returned by
# :func:`get_logger`) so that every line has the same shape::
#
#     2026-11-21 10:15:32 | INFO    | blitzkrieg.pipeline | Stage 'train' finished.
#
# A line contains each piece of information exactly once: timestamp, level,
# scope and message. Do not repeat the scope or the level inside ``message``,
# and do not print the same event both before and after a subprocess call.
#
# Note (Vietnamese): mọi thông báo runtime dùng chung format này; không tự ghép
# thêm prefix trong message để tránh trùng thông tin khi trace log.
# """
#
# from __future__ import annotations
#
# import logging
# import sys
# from typing import TextIO
#
# DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
# DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
# DEFAULT_LEVEL = logging.INFO
#
# _handlers: dict[str, logging.Handler] = {}
#
#
# def configure_logging(
#     level: int = DEFAULT_LEVEL,
#     stream: TextIO | None = None,
#     fmt: str = DEFAULT_FORMAT,
#     datefmt: str = DEFAULT_DATE_FORMAT,
# ) -> None:
#     """Configure the single stream handler shared by all project loggers.
#
#     Args:
#         level: Minimum severity to emit (``logging.DEBUG``, ``logging.INFO``, ...).
#         stream: Output stream; defaults to :data:`sys.stdout`.
#         fmt: Format string applied to every record.
#         datefmt: Timestamp format used by the formatter.
#
#     Note:
#         Repeating this call replaces the handler on the shared stream instead
#         of stacking duplicate handlers.
#     """
#     handler = logging.StreamHandler(stream or sys.stdout)
#     handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
#     _handlers["default"] = handler
#
#     root = logging.getLogger("adaptive_ecg_transfusion")
#     for existing in list(root.handlers):
#         root.removeHandler(existing)
#     root.addHandler(handler)
#     root.setLevel(level)
#     root.propagate = False
#
#
# def get_logger(scope: str, level: int | None = None) -> logging.Logger:
#     """Return the logger for one logical scope (stage, module or component).
#
#     Args:
#         scope: Short, stable name such as ``"pipeline"``, ``"train"`` or
#             ``"checkpoint"``. Keep it short: it is printed on every line.
#         level: Optional per-scope override; the project default is used when
#             omitted.
#
#     Returns:
#         A configured :class:`logging.Logger` that propagates to the single
#         project handler.
#
#     Example:
#         >>> logger = get_logger("segment")
#         >>> logger.info("Start segmentation")
#     """
#     if "default" not in _handlers:
#         configure_logging()
#
#     logger = logging.getLogger(f"blitzkrieg.{scope}")
#     if level is not None:
#         logger.setLevel(level)
#     logger.propagate = True
#     return logger
#
#
# def log(scope: str, message: str, level: int = logging.INFO) -> None:
#     """Emit one message under ``scope`` using the project-wide format.
#
#     Args:
#         scope: Short logical scope, see :func:`get_logger`.
#         message: Message without a repeated scope, level or timestamp.
#         level: Severity from :mod:`logging` (default: ``logging.INFO``).
#
#     Example:
#         >>> log("pipeline", "Stage 'train' finished.")
#         >>> log("pipeline", "Checkpoint not found.", logging.ERROR)
#     """
#     get_logger(scope).log(level, message)
