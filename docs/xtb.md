## xTB and g-xTB

`rdworks.xtb` runs the external `xtb` program for semiempirical tight-binding single
points and geometry optimizations of a 3D conformer:

| `calculator` | Class | Method | Water models (`water=`) | Program |
| --- | --- | --- | --- | --- |
| `'xTB'` (= `'GFN2-xTB'`) | `rdworks.xtb.wrapper.GFN2xTB` | GFN2-xTB | `'gbsa'`, `'alpb'`, `'cpcmx'` (single points) | `xtb` on `PATH` |
| `'g-xTB'` (= `'gxTB'`) | `rdworks.xtb.gxtb.GxTB` | g-xTB | `'gbe'`, `'cosmo'` (electrostatic only); `'gbsa'`/`'alpb'` use `'gbe'`, `'cpcmx'` uses `'cosmo'` | g-xtb build of `xtb`: `$GXTB_EXEC`, else `xtb` on `PATH` |

`GxTB` is a subclass of `GFN2xTB` with the same `singlepoint()` and `optimize()` results
(`PE` and `Gsolv` in kcal/mol, `charges`, Wiberg bond orders `wbo`, and the optimized
`geometry`), so it can replace it. With g-xTB, `Gsolv` is the solvated minus the gas-phase
energy, and the electrostatic potential methods are not available.

### Installing g-xTB

Download the g-xtb release archive for your platform from
https://github.com/grimme-lab/g-xtb/releases (Linux x86-64, macOS Apple silicon and Intel,
Windows), check it, unpack it, and point `GXTB_EXEC` at its `xtb`:

```sh
$ V=v2.0.1
$ F=xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz
$ curl -fsSLO https://github.com/grimme-lab/g-xtb/releases/download/$V/$F
$ curl -fsSLO https://github.com/grimme-lab/g-xtb/releases/download/$V/$F.sha256
$ sha256sum -c $F.sha256
$ tar -xf $F
$ export GXTB_EXEC=$PWD/xtb-6.7.1/bin/xtb
$ python -c "from rdworks.xtb.gxtb import GxTB; print(GxTB().is_ready())"   # True
```

Alternatively, put `xtb-6.7.1/bin` first on `PATH`: its `xtb` and `cpx` also run GFN2-xTB
(including CPCM-X). See [Installing g-xTB](index.md#installing-g-xtb) for macOS, Windows, and
pixi.

### Usage

```py
from rdworks import Mol
from rdworks.xtb.gxtb import GxTB

mol = Mol("CC(=O)Nc1ccc(O)cc1", "acetaminophen").make_confs(n=4).optimize_confs()
conf = mol.confs[0]
conf.singlepoint("g-xTB").props["E_tot(kcal/mol)"]
conf.optimize("g-xTB")                               # updates the coordinates
results = GxTB(conf.rdmol).singlepoint(water="gbe")  # PE, Gsolv, charges, wbo
```

## API

::: rdworks.xtb.gxtb
    handler: python
