import math

import pytest

from importlib.resources import files, as_file
from rdkit import Chem

from rdworks.data.test.example import drugs
from rdworks import MolLibr
from rdworks.io import merge_csv, read_csv, read_sdf, read_smi, read_mae


drug_names = list(drugs.keys())
drug_smiles = list(drugs.values())


@pytest.fixture
def drug_libr():
    """Library of the example drugs (fresh per test: some MolLibr methods modify it)."""
    return MolLibr(drug_smiles, drug_names, progress=False)


def test_read_sdf():
    with (
        as_file(files("rdworks.data.test") / "cdk2.sdf") as path1,
        as_file(files("rdworks.data.test") / "cdk2.sdf.gz") as path2,
    ):
        libr1 = read_sdf(path1, progress=False)
        assert libr1.count() == 47, "failed to read .sdf file"
        libr2 = read_sdf(path2, progress=False)
        assert libr2.count() == 47, "failed to read .sdf.gz file"
        assert libr1 == libr2


def test_read_smi():
    with (
        as_file(files("rdworks.data.test") / "cdk2.smi") as path1,
        as_file(files("rdworks.data.test") / "cdk2.smi.gz") as path2,
    ):
        libr1 = read_smi(path1, progress=False)
        assert libr1.count() == 47, "failed to read .smi file"
        libr2 = read_smi(path2, progress=False)
        assert libr2.count() == 47, "failed to read .smi.gz file"
        assert libr1 == libr2


def test_read_mae():
    with as_file(files("rdworks.data.test") / "sj506.mae") as path:
        libr = read_mae(path)
        print(libr.count())


def test_merge_csv(drug_libr, tmp_path):
    with as_file(files("rdworks.data.test") / "drugs_20.csv") as path:
        # drugs_20.csv is a subset of drugs dictionary
        libr = drug_libr
        assert libr.count() == 22
        libr = merge_csv(libr, path, on="name")
        assert libr.count() == 22
        libr.to_csv(tmp_path / "test_merge_csv.csv")
        assert libr.count() == 22


def test_to_csv(drug_libr, tmp_path):
    libr1 = drug_libr
    libr1.qed(progress=False).to_csv(tmp_path / "test_to_csv.csv")
    libr2 = read_csv(tmp_path / "test_to_csv.csv", smiles="smiles", name="name", progress=False)
    assert libr1 == libr2


def test_to_png(drug_libr, tmp_path):
    drug_libr.to_png(tmp_path / "test_to_png.png")
    drug_libr.to_png(tmp_path / "test_to_png_with_index.png", atom_index=True)


def test_to_svg(drug_libr, tmp_path):
    (tmp_path / "test_to_svg.svg").write_text(drug_libr.to_svg())
    head = drug_libr.to_svg()[:100]
    assert head.startswith("<?xml") and ("<svg" in head)


def test_to_smi(drug_libr, tmp_path):
    drug_libr.to_smi(tmp_path / "test_to_smi.smi.gz")
    drug_libr.to_smi(tmp_path / "test_to_smi.smi")


def test_to_sdf(drug_libr, tmp_path):
    libr = drug_libr
    libr.to_sdf(tmp_path / "test_to_sdf.sdf.gz")
    libr.to_sdf(tmp_path / "test_to_sdf.sdf")
    libr.qed().to_sdf(
        tmp_path / "test_to_sdf_with_qed.sdf"
    )  # QED and other properties should be here
    supp = Chem.SDMolSupplier((tmp_path / "test_to_sdf_with_qed.sdf").as_posix())
    for m, mol in zip(supp, libr):
        assert math.isclose(
            float(m.GetProp("MolWt")),
            mol.props["MolWt"],
            rel_tol=1e-6,
            abs_tol=1e-3,
        )
        assert math.isclose(
            float(m.GetProp("QED")), mol.props["QED"], rel_tol=1e-6, abs_tol=1e-3
        )
