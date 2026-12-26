"""Compatibility imports for callers of the original inspection API."""

from .data.inspection import save_reports, summarize

__all__ = ["save_reports", "summarize"]
