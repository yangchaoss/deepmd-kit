# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.utils.entry_point import (
    load_entry_point,
)

# Imported for its side effect: it binds the standard ``deepmd::`` dispatch
# operators, whose native reference kernels are what a stock installation runs.
from deepmd.pt_expt import (
    dispatch as _dispatch,  # noqa: F401
)
from deepmd.pt_expt.device_plugins import (
    load_device_plugins,
)

load_entry_point("deepmd.pt_expt")

# Bind every installed device plugin once, before the first operator runs. The
# default ``auto`` policy warns and keeps the native path; a deployment that
# insists on its plugin sets ``DP_DEVICE_PLUGIN_POLICY=required`` instead.
load_device_plugins()
