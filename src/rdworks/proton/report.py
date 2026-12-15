"""PDF report of protonation microstates and the macrostate (rdworks.proton).

For each molecule the report has

* microstates: every enumerated microstate (M1, M2, ... by population at the
  target pH) with its 2D drawing, SMILES, and net charge; a table of the
  populations at pH 1.2, 6.5, and 7.4; and the population of each microstate
  vs pH, one color per microstate;
* macrostate: the average net charge vs pH and the population of each net
  charge (the macrostates) at the same pH values.

Populations at every pH follow from the microstate free energies
(`rdworks.proton.model.populations`). The report needs matplotlib, which is
installed with rdworks' `ase` dependency.
"""

from __future__ import annotations

import io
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
            _macrostate_page(pdf, name, input_smiles, ordered, report_pH, grid, T)
        n_pages = pdf.get_pagecount()
    return n_pages
