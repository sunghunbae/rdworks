"""Reading, writing, and drawing molecules.

Submodules:
    io:      public entry point; re-exports the readers and writers below
    readers: read_sdf(), read_smi(), read_csv(), read_mae(), merge_csv(), ...
    writers: to_sdf(), to_xyz(), to_svg(), to_png(), to_df(), ... shared by Conf/Mol/MolLibr
    xml:     predefined and user XML filters (`parse_xml()`, `get_predefined_xml()`, ...)
    view:    SVG/PNG rendering (`render_svg()`, `render_png()`, ...)

`from rdworks.io import read_sdf, to_sdf` works as before: the names in `__all__` are
loaded lazily from `rdworks.io.io` on first access (PEP 562). This package imports nothing
up front because `Conf`, `Mol`, and `MolLibr` import `rdworks.io.writers` and
`rdworks.io.xml`, while `rdworks.io.readers` imports those classes; an eager import here
would be circular. Inside rdworks, import the submodules directly.
"""

import importlib

# same names as rdworks.io.io.__all__ (checked by tests/test_io_writers.py)
__all__ = [
    "conf_name_convention",
    "validate_path",
    "guess_molecular_id",
    "read_csv",
    "merge_csv",
    "read_dataframe",
    "read_smi",
    "read_sdf",
    "read_mae",
    "to_geometry",
    "to_xyz",
    "to_turbomole",
    "to_sdf",
    "to_png",
    "to_svg",
    "to_df",
    "to_csv",
]


def __getattr__(name: str):
    """Lazily provides the readers and writers re-exported by `rdworks.io.io`."""
    if name in __all__:
        return getattr(importlib.import_module("rdworks.io.io"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
