"""Scaffolds, R-groups, and matched series.

Submodules:
    scaffold:      scaffold trees and networks, BRICS and rigid fragments (`breakup()`,
                   `scaffold_tree()`, `rigid_fragment_indices()`, ...); re-exported here
    rgroup:        R-group enumeration (`expand_rgroup()`, `connect_core_and_chains()`, ...)
    matchedseries: matched molecular series (`MatchedSeries`, also `rdworks.MatchedSeries`)

`rgroup` and `matchedseries` build on `rdworks.mol.Mol` and `rdworks.mollibr.MolLibr`, while
`rdworks.mol` uses `scaffold`. To avoid a circular import, only `scaffold` is imported here;
import the others from their modules, e.g. `from rdworks.scaffold.rgroup import expand_rgroup`.
"""

from rdworks.scaffold.scaffold import (
    BRICS_fragment_indices,
    BRICS_fragmented,
    breakup,
    connected_components,
    get_attached_linkers,
    remove_exocyclic,
    rigid_fragment_indices,
    scaffold_network,
    scaffold_tree,
)

__all__ = [
    "BRICS_fragment_indices",
    "BRICS_fragmented",
    "breakup",
    "connected_components",
    "get_attached_linkers",
    "remove_exocyclic",
    "rigid_fragment_indices",
    "scaffold_network",
    "scaffold_tree",
]
