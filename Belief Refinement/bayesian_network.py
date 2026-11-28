"""
bayesian_network.py  —  compatibility shim.

`belief_state.py` and `belief_driven_planner.py` import `bayesian_network`, but
the implementation file is named `bayesian_network_impl.py`. This shim re-exports
everything so those imports resolve without renaming the implementation file
(which the simulation chapters reference by its current name).

If you prefer, you can instead rename `bayesian_network_impl.py` to
`bayesian_network.py` and delete this shim.
"""
from bayesian_network_impl import *          # noqa: F401,F403
from bayesian_network_impl import (          # explicit re-export of names used by callers
    BayesianNetwork,
    DOMAINS,
    OBSERVABLE,
    LATENT,
    ALL_VARS,
    PARENTS,
    get_cpt_value,
)
