# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared contract for the opt-in ``training.acceleration`` provider selection.

The training schema (``deepmd/utils/argcheck.py``) and the runtime registry
(``deepmd/pt_expt/accelerator.py``) must agree on the three acceleration
policies and on the shape of a training-engine entry-point name. Both import
that syntax from here so it has a single definition instead of one copy per
call site.
"""

from __future__ import annotations

import re

# Supported acceleration policies, in documented order.
POLICIES = ("off", "auto", "required")
# A training engine is named after the entry point that registers it, so its
# name is a lowercase, dash/underscore-separated identifier.
ENGINE_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")


def is_policy(policy: object) -> bool:
    """Return whether ``policy`` is a supported acceleration policy."""
    return policy in POLICIES


def is_engine_name(name: object) -> bool:
    """Return whether ``name`` is a well-formed training-engine entry-point name."""
    return isinstance(name, str) and bool(ENGINE_NAME.fullmatch(name))
