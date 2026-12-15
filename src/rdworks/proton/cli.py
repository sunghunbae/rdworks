"""The `rdworks` command line.

    $ rdworks microstates input.smi [options]

reads 'SMILES [name]' lines from a .smi file, enumerates protonation microstates,
scores them with a pKa model, and writes the most likely microstate(s) at the
target pH as a comma-separated (CSV) table (stdout by default); `--report out.pdf` also
writes a PDF report of all microstates and the macrostate. Models (`--backend`):

    pkasso  pKasso with MolGpKa (default; `pip install rdworks[pkasso]`);
            MIT-licensed code and weights.
    unipka  Uni-pKa (`pip install rdworks[unipka]`). Its weights are
            CC BY-NC 4.0: commercial use needs permission from the rights holders.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from rdkit import RDLogger

from rdworks.proton import backends, pipeline

logger = logging.getLogger(__name__)

OUTPUT_COLUMNS = [
    "id", "state", "smiles", "charge", "population", "pop_renorm",
    "coverage", "flags", "input_smiles",
]  # fmt: skip

# microstates are always enumerated over at least this net-charge range, so the
# populations of the selected states account for the states outside the window
_ENUMERATION_CHARGE_RANGE = (-2, 2)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _fraction(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Parser of the `rdworks` command and its subcommands."""
    ap = argparse.ArgumentParser(prog="rdworks", description="rdworks command-line tools")
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")

    m = sub.add_parser(
        "microstates",
        help="most likely protonation microstates at a pH (Uni-pKa or pKasso)",
        description=(
            "Enumerate protonation microstates of each SMILES in a .smi file, score them "
            "with a pKa model (--backend), and report the most likely ones at the target pH. "
            "The most populated state is always reported (flagged "
            "'dominant_state_overcharged' if outside the charge window); further states "
            "need a population of at least --min-pop and a charge within "
            "--min-charge..--max-charge."
        ),
    )
    m.add_argument("input", help=".smi file with 'SMILES [name]' per line")
    m.add_argument("-n", "--max-states", type=_positive_int, default=4,
                   help="maximum number of microstates per molecule (default: 4)")
    m.add_argument("-p", "--min-pop", type=_fraction, default=0.3,
                   help="minimum population of a microstate, 0-1 (default: 0.3)")
    m.add_argument("--pH", type=float, default=7.4, help="pH (default: 7.4)")
    m.add_argument("--max-charge", type=int, default=1,
                   help="maximum allowed net charge (default: +1)")
    m.add_argument("--min-charge", type=int, default=-1,
                   help="minimum allowed net charge (default: -1)")
    m.add_argument("-o", "--output", default=None,
                   help="output CSV file (comma-separated); default: stdout")
    m.add_argument("--report", default=None, metavar="PDF",
                   help="also write a PDF report: every microstate (2D drawing, SMILES, "
                        "populations at pH 1.2/6.5/7.4, population vs pH) and the "
                        "macrostate (average charge vs pH)")
    m.add_argument("--backend", choices=["pkasso", "unipka"], default="pkasso",
                   help="pKa model: pkasso (pKasso with MolGpKa, MIT) or unipka "
                        "(Uni-pKa, CC BY-NC weights) (default: pkasso)")
    m.add_argument("--model-dir", default=None, help="Uni-pKa checkpoint cache directory")
    m.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto",
                   help="device for the Uni-pKa model (default: auto)")
    m.add_argument("--threads", type=int, default=0,
                   help="pKasso CPU threads (0: all cores; default: 0)")
    m.add_argument("--batch-size", type=_positive_int, default=64,
                   help="molecules per model call (default: 64)")
    m.add_argument("-v", "--verbose", action="store_true", help="log progress to stderr")
    m.set_defaults(func=microstates, parser=m)  # fmt: skip
    return ap


def _write_rows(rows: Sequence[dict], fh) -> None:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(OUTPUT_COLUMNS)
    for r in rows:
        w.writerow([
            r["id"], r["state"], r["smiles"], r["charge"], f"{r['pop_raw']:.4f}",
            f"{r['pop_renorm']:.4f}", f"{r['coverage']:.4f}", r["flags"], r["input_smiles"],
        ])  # fmt: skip


def microstates(args: argparse.Namespace) -> int:
    """`rdworks microstates`: most likely microstates of the molecules in a .smi file."""
    parser = args.parser
    if args.min_charge > args.max_charge:
        parser.error(f"--min-charge ({args.min_charge}) > --max-charge ({args.max_charge})")
    if not Path(args.input).is_file():
        parser.error(f"input file not found: {args.input}")
    try:
        if args.backend == "pkasso":
            # pKasso enumerates its own microstates (no charge window) at the target pH
            backend = backends.get_backend("pkasso", pH=args.pH, nthreads=args.threads)
        else:
            backend = backends.get_backend(
                "unipka",
                model_dir=args.model_dir,
                gpu={"auto": None, "cpu": False, "gpu": True}[args.device],
                min_formal_charge=min(_ENUMERATION_CHARGE_RANGE[0], args.min_charge),
                max_formal_charge=max(_ENUMERATION_CHARGE_RANGE[1], args.max_charge),
            )
    except ModuleNotFoundError as exc:
        parser.exit(2, f"rdworks microstates: {exc}\n")

    ensembles = [] if args.report else None
    rows, failed = pipeline.prepare_states(
        pipeline.read_input(args.input),
        backend,
        pH=args.pH,
        min_pop=args.min_pop,
        cum_pop=1.0,  # only --max-states and --min-pop limit the selection
        max_states=args.max_states,
        batch_size=args.batch_size,
        min_charge=args.min_charge,
        max_charge=args.max_charge,
        ensembles=ensembles,
    )
    for name, smi, reason in failed:
        logger.warning("%s (%s) failed: %s", name, smi, reason)

    if args.output:
        with open(args.output, "w", newline="") as fh:
            _write_rows(rows, fh)
    else:
        _write_rows(rows, sys.stdout)
    if args.report:
        from rdworks.proton.report import write_report  # matplotlib only when needed

        note = f"pKa model: {args.backend}; T = 298.15 K"
        if args.backend == "pkasso":
            note += (f"; pKasso states evaluated at pH {args.pH:g}, populations at other pH "
                     "from their free energies")  # fmt: skip
        n_pages = write_report(ensembles, args.report, pH=args.pH, note=note)
        logger.info("%d-page report written to %s", n_pages, args.report)
    logger.info(
        "%d microstates for %d molecules; %d failed",
        len(rows), len({r["id"] for r in rows}), len(failed),
    )  # fmt: skip
    return 1 if failed and not rows else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the `rdworks` console script."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if getattr(args, "verbose", False) else logging.WARNING,
        format="%(levelname)s %(message)s",
        stream=sys.stderr,
    )
    RDLogger.DisableLog("rdApp.*")  # application-level choice, not done on import
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
