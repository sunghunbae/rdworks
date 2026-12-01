import os

from rdworks import Mol, MolLibr
from rdworks.torsion import create_torsion_fragment
from rdworks.xtb.wrapper import GFN2xTB


def _xtb_ready() -> bool:
    # GFN2xTB() sets OMP_NUM_THREADS='<n>,1' and other variables in os.environ; restore the
    # environment so this collection-time check does not leak into other tests' subprocesses
    saved = dict(os.environ)
    try:
        return GFN2xTB().is_ready()
    finally:
        os.environ.clear()
        os.environ.update(saved)


# create_torsion_fragment() filters fragments by xTB Wiberg bond orders only when the
# external `xtb` program is available; otherwise it skips the filter and returns
# wbo_filtered=False. The fragment itself does not depend on it.
XTB_READY = _xtb_ready()


# Lahey, S.-L. J., Thien Phuc, T. N. & Rowley, C. N.
# Benchmarking Force Field and the ANI Neural Network Potentials for the
# Torsional Potential Energy Surface of Biaryl Drug Fragments.
# J. Chem. Inf. Model. 60, 6258–6268 (2020)

torsion_dataset_smiles = [
    "C1(C2=CC=CN2)=CC=CC=C1",
    "C1(C2=NC=CN2)=CC=CC=C1",
    "C1(N2C=CC=C2)=NC=CC=N1",
    "C1(C2=NC=NC=N2)=CC=CC=C1",
    "C1(N2C=CC=C2)=CC=CC=C1",
    "O=C(N1)C=CC=C1C2=COC=C2",
    "C1(C2=NC=CC=N2)=NC=CC=N1",
    "O=C(N1)C=CC=C1C2=NC=CN2",
]

torsion_dataset_names = ["07", "09", "20", "39", "10", "23", "12", "29"]


def test_torsion_fragment():
    mol = Mol(
        molecule="CC(C)C1=C(C(=C(N1CC[C@H](C[C@H](CC(=O)O)O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4",
        name="atorvastatin",
    ).make_confs(n=1)
    ta = mol.get_torsion_angle_atoms()
    assert len(ta) == 12
    # {0: (0, 1, 3, 7),  1: (3, 4, 32, 33),  2: (4, 5, 26, 27),  3: (7, 6, 19, 20),
    # 4: (3, 7, 8, 9),  5: (7, 8, 9, 10),   6: (8, 9, 10, 18),   7: (18, 10, 11, 12),
    # 8: (10, 11, 12, 17),  9: (17, 12, 13, 14),   10: (12, 13, 14, 15),   11: (36, 35, 34, 32)}
    (frag, frag_ijkl, frag_created, wbo_filtered) = create_torsion_fragment(
        mol.confs[0].rdmol, ta[6]
    )
    assert frag_ijkl == (5, 6, 7, 12)
    assert frag_created == True
    assert wbo_filtered == XTB_READY

    mol2 = Mol(molecule="CC(=O)Nc1ccc(O)cc1", name="acetaminophen.3").make_confs(n=1)
    ta2 = mol2.get_torsion_angle_atoms()
    # {0: (5, 4, 3, 1)}
    assert len(ta2) == 1

    (frag, frag_ijkl, frag_created, wbo_filtered) = create_torsion_fragment(
        mol2.confs[0].rdmol, ta2[0]
    )
    # expects no fragmentation
    assert frag == mol2.confs[0].rdmol
    assert frag_ijkl == ta2[0]
    assert frag_created == False
    assert wbo_filtered == False


def test_torsion_scan_from_conf():
    mol = Mol(
        molecule="CC(C)C1=C(C(=C(N1CC[C@H](C[C@H](CC(=O)O)O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4",
        name="atorvastatin",
    ).make_confs(n=1)
    ref_conf = mol.confs[0]
    ta = ref_conf.get_torsion_angle_atoms()
    assert len(ta) == 12
    # {0: (0, 1, 3, 7),  1: (3, 4, 32, 33),  2: (4, 5, 26, 27),  3: (7, 6, 19, 20),
    # 4: (3, 7, 8, 9),  5: (7, 8, 9, 10),   6: (8, 9, 10, 18),   7: (18, 10, 11, 12),
    # 8: (10, 11, 12, 17),  9: (17, 12, 13, 14),   10: (12, 13, 14, 15),   11: (36, 35, 34, 32)}
    frag, frag_ijkl, frag_created, wbo_filtered = create_torsion_fragment(
        ref_conf.rdmol, ta[6]
    )
    assert frag_ijkl == (5, 6, 7, 12)
    assert frag_created == True
    assert wbo_filtered == XTB_READY

    ref_conf = ref_conf.torsion_scan(
        calculator="MMFF94", torsion_angle_idx=6, interval=15)

    mol2 = Mol(molecule="CC(=O)Nc1ccc(O)cc1", name="acetaminophen.3").make_confs(n=1)
    ref_conf2 = mol2.confs[0]
    ta2 = ref_conf2.get_torsion_angle_atoms()
    # {0: (5, 4, 3, 1)}
    assert len(ta2) == 1
    frag, frag_ijkl, frag_created, wbo_filtered = create_torsion_fragment(
        ref_conf2.rdmol, ta2[0]
    )
    # expects no fragmentation
    assert frag == ref_conf2.rdmol
    assert frag_ijkl == ta2[0]
    assert frag_created == False
    assert wbo_filtered == False

    ref_conf2 = ref_conf2.torsion_scan(
        calculator="MMFF94", torsion_angle_idx=0, interval=15)
    
    # ref_conf_ = ref_conf2.torsion_scan(
    #     calculator="UFF", torsion_angle_idx=0, interval=15)
    
    # ref_conf_ = ref_conf2.torsion_scan(
    #     calculator="xTB", torsion_angle_idx=0, interval=15)

    # ref_conf_ = ref_conf2.torsion_scan(
    #     calculator="MMFF94", torsion_angle_idx=6, interval=15)

    ref_conf_ = ref_conf2.torsion_scan(
        calculator="UFF", torsion_angle_idx=6, interval=15)

    # ref_conf_ = ref_conf2.torsion_scan(
    #     calculator="xTB", torsion_angle_idx=6, interval=15)


def test_torsion_scan_from_mol():
    libr = MolLibr(torsion_dataset_smiles, torsion_dataset_names)
    for mol in libr[:1]:
        mol = (
            mol.make_confs()
            .drop_confs(similar=True, similar_rmsd=0.3)
            .sort_confs()
            .rename()
        )
        mol = mol.optimize_confs(calculator="MMFF94")
        mol = mol.torsion_scan(calculator="MMFF94", interval=15)
        plot_data = mol.to_plot_data_torsion_angle_vs_energy()
        print(mol.dumps("torsion", decimals=2))