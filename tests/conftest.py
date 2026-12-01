"""Fixtures shared by several test modules.

Only core rdworks is imported here, so the fixtures work without the optional extras.
Module-scoped fixtures are built once per test module; tests must copy them
(e.g. `conf.copy()`) before changing them.
"""

import pytest

from rdworks import Mol


@pytest.fixture
def stereoisomer():
    """Mol with defined stereocenters and no conformers (used for conformer workflows)."""
    return Mol("N=C1O[C@@H](CN1)CN2C[C@H](O[C@H](C2)C)C", "stereoisomer")


@pytest.fixture(scope="module")
def biphenyl():
    """(conformer, torsion atom indices) of biphenyl, which has one rotatable torsion."""
    conf = Mol(molecule="c1ccccc1-c1ccccc1", name="biphenyl").make_confs(n=1).confs[0]
    ta = conf.get_torsion_angle_atoms()
    assert len(ta) == 1
    return conf, ta[0]


@pytest.fixture(scope="module")
def twisted_biphenyl(biphenyl):
    """`biphenyl` rotated to 60 degrees.

    The embedded conformer can be exactly planar, a saddle point that an unconstrained
    optimizer may not leave; starting at 60 degrees avoids it.
    """
    conf, ijkl = biphenyl
    return conf.copy().set_torsion_angle(*ijkl, 60.0), ijkl
