# SPDX-License-Identifier: LGPL-3.0-or-later
from importlib import (
    metadata,
)


def group_entry_points(entries: object, group: str) -> tuple:
    """Return the entry points of one ``group`` from an ``entry_points()`` result.

    ``importlib.metadata`` hands back either a selectable collection (Python
    3.10+) or a legacy mapping keyed by group, so both shapes funnel through
    this one adapter instead of repeating the version switch at every call site.

    Parameters
    ----------
    entries : object
        The raw result of ``importlib.metadata.entry_points()``.
    group : str
        The entry point group to select.

    Returns
    -------
    tuple
        The matching entry points, in discovery order.
    """
    if hasattr(entries, "select"):
        return tuple(entries.select(group=group))
    return tuple(entries.get(group, ()))  # pragma: no cover - legacy mapping


def load_entry_point(group: str) -> list:
    """Load entry points from a group.

    Parameters
    ----------
    group : str
        The group name.

    Returns
    -------
    list
        A list of loaded entry points.
    """
    # https://setuptools.readthedocs.io/en/latest/userguide/entry_point.html
    try:
        eps = metadata.entry_points(group=group)
    except TypeError:
        eps = metadata.entry_points().get(group, [])
    return [ep.load() for ep in eps]
