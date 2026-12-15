"""PDF report of protonation microstates and the macrostate (rdworks.proton).

For each molecule the report has

* microstates: every enumerated microstate (M1, M2, ... by population at the
  target pH) with its 2D drawing, SMILES, and net charge; a table of the
  populations at pH 1.2, 6.5, and 7.4; and the population of each microstate
  vs pH, one color per microstate;
* ionizable sites: the atoms whose formal charge differs between microstates,
  drawn on a reference microstate; the charge of each site vs pH, a table of the
  site charges at the same pH values, and the site pKa values (where a site
  charge crosses a half-integer). Symmetry-equivalent atoms (e.g. the two
  carboxylate oxygens, the two piperazine nitrogens) form one site;
* macrostate: the average net charge vs pH and the population of each net
  charge (the macrostates) at the same pH values.

Populations at every pH follow from the microstate free energies
(`rdworks.proton.model.populations`). The report needs matplotlib, which is
installed with rdworks' `ase` dependency.
"""

from __future__ import annotations

import io
import math
import textwrap
from collections.abc import Sequence
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from rdworks.proton.model import Microstate, populations

REPORT_PH = (1.2, 6.5, 7.4)
PH_RANGE = (0.0, 14.0)
CARDS_PER_PAGE = 16  # 4 x 4 microstate drawings per page
_A4 = (8.27, 11.69)  # inches


def ph_grid(lo: float = PH_RANGE[0], hi: float = PH_RANGE[1], step: float = 0.05) -> list[float]:
    """Evenly spaced pH values from `lo` to `hi` (inclusive)."""
    n = round((hi - lo) / step)
    return [lo + i * (hi - lo) / n for i in range(n + 1)]


def population_curves(
    states: Sequence[Microstate], pH_values: Sequence[float], T: float = 298.15
) -> list[list[float]]:
    """Populations of the states (columns) at each pH (rows)."""
    return [populations(states, pH, T)[0] for pH in pH_values]


def average_charge(
    states: Sequence[Microstate], pH_values: Sequence[float], T: float = 298.15
) -> list[float]:
    """Population-weighted average net charge at each pH."""
    return [
        sum(p * s.charge for p, s in zip(pops, states))
        for pops in population_curves(states, pH_values, T)
    ]


def macrostate_populations(
    states: Sequence[Microstate], pH: float, T: float = 298.15
) -> dict[int, float]:
    """Population of each net charge (macrostate) at `pH`, by increasing charge."""
    out: dict[int, float] = {}
    for p, s in zip(populations(states, pH, T)[0], states):
        out[s.charge] = out.get(s.charge, 0.0) + p
    return dict(sorted(out.items()))


def _skeleton(mol: Chem.Mol) -> Chem.Mol:
    """Heavy-atom graph without bond orders, aromaticity, charges, or hydrogens.

    Protonation states and tautomers of one molecule have the same skeleton, which
    maps their atoms onto each other.
    """
    skel = Chem.RWMol(Chem.RemoveHs(mol, sanitize=False))
    for bond in skel.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    for atom in skel.GetAtoms():
        atom.SetIsAromatic(False)
        atom.SetFormalCharge(0)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(True)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    skel.UpdatePropertyCache(strict=False)
    return skel.GetMol()


def ionizable_sites(
    states: Sequence[Microstate], reference: int = 0
) -> tuple[list[tuple[int, ...]], list[list[int] | None]]:
    """Ionizable sites and their formal charge in each microstate.

    Atoms of every state are mapped onto `states[reference]` through the heavy-atom
    skeleton; symmetry-equivalent atoms of the skeleton form one site, whose charge is
    the sum of their formal charges (so the choice among equivalent atom mappings does
    not matter). A site is ionizable if its charge differs between the states.

    Args:
        states (Sequence[Microstate]): microstates of one molecule.
        reference (int): index of the state whose atom indices label the sites.

    Returns:
        tuple: the sites (tuples of atom indices in the reference state, by first atom)
        and, per state, the charge of each site (None if the state could not be mapped).
    """
    ref = Chem.MolFromSmiles(states[reference].smiles)
    if ref is None:
        return [], [None] * len(states)
    ref_skel = _skeleton(ref)
    n = ref_skel.GetNumAtoms()
    ranks = list(Chem.CanonicalRankAtoms(ref_skel, breakTies=False))
    classes: dict[int, list[int]] = {}
    for i, r in enumerate(ranks):
        classes.setdefault(r, []).append(i)
    groups = sorted(tuple(g) for g in classes.values())

    per_state: list[list[int] | None] = []
    for s in states:
        mol = Chem.MolFromSmiles(s.smiles)
        mol = Chem.RemoveHs(mol) if mol is not None else None
        if mol is None or mol.GetNumAtoms() != n:
            per_state.append(None)
            continue
        match = _skeleton(mol).GetSubstructMatch(ref_skel)
        if len(match) != n:
            per_state.append(None)
            continue
        q = [mol.GetAtomWithIdx(match[i]).GetFormalCharge() for i in range(n)]
        per_state.append([sum(q[i] for i in g) for g in groups])

    mapped = [c for c in per_state if c is not None]
    keep = [k for k in range(len(groups)) if len({c[k] for c in mapped}) > 1]
    sites = [groups[k] for k in keep]
    return sites, [None if c is None else [c[k] for k in keep] for c in per_state]


def site_charge_curves(
    states: Sequence[Microstate],
    site_charges: Sequence[Sequence[int] | None],
    pH_values: Sequence[float],
    T: float = 298.15,
) -> list[list[float]]:
    """Population-weighted charge of each site (columns) at each pH (rows).

    States that could not be mapped (None) are left out and the remaining
    populations renormalized.
    """
    idx = [i for i, c in enumerate(site_charges) if c is not None]
    if not idx:
        return [[] for _ in pH_values]
    sub = [states[i] for i in idx]
    n_sites = len(site_charges[idx[0]])
    out = []
    for pops in population_curves(sub, pH_values, T):
        out.append([sum(p * site_charges[i][k] for p, i in zip(pops, idx))
                    for k in range(n_sites)])  # fmt: skip
    return out


def half_crossings(pH_values: Sequence[float], curve: Sequence[float]) -> list[float]:
    """pH values where a charge curve crosses a half-integer (the site pKa values)."""
    out = []
    for (x0, y0), (x1, y1) in zip(zip(pH_values, curve), zip(pH_values[1:], curve[1:])):
        lo, hi = sorted((y0, y1))
        h = math.floor(lo - 0.5) + 0.5
        while h <= hi:
            if lo < h < hi or (h == y1 and y0 != y1):
                out.append(x0 + (h - y0) * (x1 - x0) / (y1 - y0))
            h += 1.0
    return sorted(out)


def _colors(n: int) -> list:
    import matplotlib

    if n <= 10:
        cmap = matplotlib.colormaps["tab10"]
        return [cmap(i) for i in range(n)]
    if n <= 20:
        cmap = matplotlib.colormaps["tab20"]
        return [cmap(i) for i in range(n)]
    cmap = matplotlib.colormaps["turbo"]
    return [cmap(i / (n - 1)) for i in range(n)]


def _drawing(smiles: str, size: int = 300):
    """2D drawing of a SMILES as an image array (None if it cannot be parsed)."""
    import matplotlib.image as mpimg

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    d = rdMolDraw2D.MolDraw2DCairo(size, size)
    d.drawOptions().clearBackground = True
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    return mpimg.imread(io.BytesIO(d.GetDrawingText()), format="png")


def _charge(q: int) -> str:
    return f"{q:+d}" if q else "0"


def _header(fig, name: str, input_smiles: str, title: str) -> None:
    fig.text(0.05, 0.975, f"{name} - {title}", fontsize=13, weight="bold", va="top")
    fig.text(0.05, 0.952, "\n".join(textwrap.wrap(f"input: {input_smiles}", 110)),
             fontsize=7, va="top", family="monospace")  # fmt: skip


def _microstate_pages(pdf, name, input_smiles, states, labels, colors) -> None:
    import matplotlib.pyplot as plt

    for start in range(0, len(states), CARDS_PER_PAGE):
        fig = plt.figure(figsize=_A4)
        page = start // CARDS_PER_PAGE + 1
        n_pages = (len(states) - 1) // CARDS_PER_PAGE + 1
        suffix = f" ({page}/{n_pages})" if n_pages > 1 else ""
        _header(fig, name, input_smiles, f"microstates{suffix}")
        for k, i in enumerate(range(start, min(start + CARDS_PER_PAGE, len(states)))):
            row, col = divmod(k, 4)
            x0, y0 = 0.04 + col * 0.24, 0.70 - row * 0.225
            ax = fig.add_axes((x0, y0 + 0.05, 0.22, 0.165))
            img = _drawing(states[i].smiles)
            if img is not None:
                ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(colors[i])
                spine.set_linewidth(1.5)
            ax.set_title(f"{labels[i]}  (charge {_charge(states[i].charge)})",
                         fontsize=8, color=colors[i], weight="bold")  # fmt: skip
            smi = "\n".join(textwrap.wrap(states[i].smiles, 34)[:4])
            fig.text(x0 + 0.11, y0 + 0.045, smi, fontsize=5.5, family="monospace",
                     ha="center", va="top")  # fmt: skip
        pdf.savefig(fig)
        plt.close(fig)


def _population_page(pdf, name, input_smiles, states, labels, colors, report_pH, grid, T, note):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=_A4)
    _header(fig, name, input_smiles, "microstate populations")
    ax = fig.add_axes((0.10, 0.60, 0.62, 0.32))
    curves = population_curves(states, grid, T)
    for i, label in enumerate(labels):
        ax.plot(grid, [c[i] for c in curves], color=colors[i], lw=1.5, label=label)
    for pH in report_pH:
        ax.axvline(pH, color="0.6", lw=0.8, ls="--")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("pH")
    ax.set_ylabel("population")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False,
              ncol=1 if len(labels) <= 20 else 2)  # fmt: skip

    table_pops = population_curves(states, report_pH, T)
    cells = [
        [label, _charge(s.charge), *(f"{table_pops[j][i]:.3f}" for j in range(len(report_pH)))]
        for i, (label, s) in enumerate(zip(labels, states))
    ]
    tax = fig.add_axes((0.10, 0.05, 0.80, 0.47))
    tax.axis("off")
    cols = ["microstate", "charge", *(f"pH {pH:g}" for pH in report_pH)]
    table = tax.table(cellText=cells, colLabels=cols, loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7 if len(cells) <= 25 else 5)
    table.scale(1.0, 1.1 if len(cells) <= 25 else 0.8)
    for i in range(len(cells)):
        table[i + 1, 0].get_text().set_color(colors[i])
        table[i + 1, 0].get_text().set_weight("bold")
    if note:
        fig.text(0.05, 0.02, note, fontsize=6, color="0.4")
    pdf.savefig(fig)
    plt.close(fig)


def _site_drawing(mol: Chem.Mol, sites, colors, size=(520, 380)):
    import matplotlib.image as mpimg

    mol = Chem.Mol(mol)
    atoms, atom_colors = [], {}
    for k, site in enumerate(sites):
        for i in site:
            mol.GetAtomWithIdx(i).SetProp("atomNote", f"S{k + 1}")
            atoms.append(i)
            atom_colors[i] = tuple(float(c) for c in colors[k][:3])
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    d.drawOptions().annotationFontScale = 0.8
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=atoms,
                                       highlightAtomColors=atom_colors)  # fmt: skip
    d.FinishDrawing()
    return mpimg.imread(io.BytesIO(d.GetDrawingText()), format="png")


def _site_label(mol: Chem.Mol, site) -> str:
    return ", ".join(f"{mol.GetAtomWithIdx(i).GetSymbol()}{i + 1}" for i in site)


def _sites_page(pdf, name, input_smiles, states, report_pH, grid, T) -> bool:
    """Ionizable-site page; False (no page) if no site changes charge."""
    import matplotlib.pyplot as plt

    # reference: the most populated state with the smallest |charge| (states are ordered)
    reference = min(range(len(states)), key=lambda i: abs(states[i].charge))
    sites, site_q = ionizable_sites(states, reference)
    if not sites:
        return False
    ref = Chem.MolFromSmiles(states[reference].smiles)
    colors = _colors(len(sites))
    labels = [f"S{k + 1}" for k in range(len(sites))]

    fig = plt.figure(figsize=_A4)
    _header(fig, name, input_smiles, "ionizable sites")
    ax = fig.add_axes((0.05, 0.70, 0.40, 0.23))
    ax.imshow(_site_drawing(ref, sites, colors))
    ax.axis("off")
    fig.text(0.25, 0.695, f"atoms numbered on M{reference + 1}", fontsize=7, ha="center",
             va="top", color="0.4")  # fmt: skip

    pax = fig.add_axes((0.55, 0.72, 0.40, 0.20))
    curves = site_charge_curves(states, site_q, grid, T)
    for k, label in enumerate(labels):
        pax.plot(grid, [c[k] for c in curves], color=colors[k], lw=1.5, label=label)
    for pH in report_pH:
        pax.axvline(pH, color="0.6", lw=0.8, ls="--")
    pax.axhline(0.0, color="0.8", lw=0.8)
    pax.set_xlim(grid[0], grid[-1])
    pax.set_xlabel("pH")
    pax.set_ylabel("site charge")
    pax.legend(loc="best", fontsize=7, frameon=False)

    at_pH = site_charge_curves(states, site_q, report_pH, T)
    cells = []
    for k, (label, site) in enumerate(zip(labels, sites)):
        pkas = half_crossings(grid, [c[k] for c in curves])
        cells.append([label, _site_label(ref, site),
                      *(f"{at_pH[j][k]:+.3f}" for j in range(len(report_pH))),
                      ", ".join(f"{x:.2f}" for x in pkas) or "-"])  # fmt: skip
    tax = fig.add_axes((0.05, 0.10, 0.90, 0.52))
    tax.axis("off")
    cols = ["site", "atoms", *(f"pH {pH:g}" for pH in report_pH), "pKa"]
    table = tax.table(cellText=cells, colLabels=cols, loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8 if len(cells) <= 20 else 6)
    table.scale(1.0, 1.2)
    for k in range(len(cells)):
        table[k + 1, 0].get_text().set_color(colors[k])
        table[k + 1, 0].get_text().set_weight("bold")
    n_unmapped = sum(c is None for c in site_q)
    foot = ("site charge: sum of the formal charges of the site atoms (symmetry-equivalent "
            "atoms form one site), population-weighted over the microstates; pKa: pH where "
            "the site charge crosses a half-integer")  # fmt: skip
    if n_unmapped:
        foot += f"; {n_unmapped} microstate(s) could not be mapped and are left out"
    fig.text(0.05, 0.03, "\n".join(textwrap.wrap(foot, 150)), fontsize=6, color="0.4")
    pdf.savefig(fig)
    plt.close(fig)
    return True


def _macrostate_page(pdf, name, input_smiles, states, report_pH, grid, T) -> None:
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=_A4)
    _header(fig, name, input_smiles, "macrostate")
    ax = fig.add_axes((0.12, 0.58, 0.78, 0.34))
    ax.plot(grid, average_charge(states, grid, T), color="k", lw=1.8)
    for pH in report_pH:
        ax.axvline(pH, color="0.6", lw=0.8, ls="--")
    ax.axhline(0.0, color="0.8", lw=0.8)
    charges = [s.charge for s in states]
    ax.set_ylim(min(charges) - 0.25, max(charges) + 0.25)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xlabel("pH")
    ax.set_ylabel("average charge")

    macro = [macrostate_populations(states, pH, T) for pH in report_pH]
    qs = sorted(set(charges))
    cells = [[f"charge {_charge(q)}", *(f"{m.get(q, 0.0):.3f}" for m in macro)] for q in qs]
    cells.append(["average charge", *(f"{q:+.3f}" for q in average_charge(states, report_pH, T))])
    tax = fig.add_axes((0.12, 0.10, 0.78, 0.40))
    tax.axis("off")
    table = tax.table(cellText=cells, colLabels=["macrostate", *(f"pH {pH:g}" for pH in report_pH)],
                      loc="upper center", cellLoc="center")  # fmt: skip
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.2)
    pdf.savefig(fig)
    plt.close(fig)


def write_report(
    ensembles: Sequence[tuple[str, str, Sequence[Microstate]]],
    path: str | Path,
    pH: float = 7.4,
    T: float = 298.15,
    report_pH: Sequence[float] = REPORT_PH,
    note: str = "",
) -> int:
    """Write the microstate and macrostate report of molecules to a PDF file.

    Args:
        ensembles (Sequence[tuple[str, str, Sequence[Microstate]]]): (name, input SMILES,
            microstates) per molecule, e.g. from `prepare_states(..., ensembles=[])`.
        path (str | Path): output PDF file.
        pH (float): target pH; microstates are numbered by their population at it.
        T (float): temperature (K).
        report_pH (Sequence[float]): pH values of the population tables.
        note (str): footnote on the population pages (e.g. the pKa model).

    Returns:
        int: number of pages written.
    """
    import matplotlib

    matplotlib.use("Agg")  # no display needed; a no-op if pyplot already uses Agg
    from matplotlib.backends.backend_pdf import PdfPages

    grid = ph_grid()
    with PdfPages(str(path)) as pdf:
        for name, input_smiles, states in ensembles:
            if not states:
                continue
            pops = populations(states, pH, T)[0]
            order = sorted(range(len(states)), key=lambda i: -pops[i])
            ordered = [states[i] for i in order]
            labels = [f"M{k + 1}" for k in range(len(ordered))]
            colors = _colors(len(ordered))
            _microstate_pages(pdf, name, input_smiles, ordered, labels, colors)
            _population_page(pdf, name, input_smiles, ordered, labels, colors,
                             report_pH, grid, T, note)  # fmt: skip
            _sites_page(pdf, name, input_smiles, ordered, report_pH, grid, T)
            _macrostate_page(pdf, name, input_smiles, ordered, report_pH, grid, T)
        n_pages = pdf.get_pagecount()
    return n_pages
