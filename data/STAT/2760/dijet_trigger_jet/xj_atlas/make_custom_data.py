"""Write custom_data.yaml for xj_atlas from the ATLAS ROOT files (supplied by Laura/Dennis, R = 0.4).

Objects per centrality index c and leading-jet pT index p:
  h<c>_pt<p>          TH1, the distribution with statistical errors
  h<c>_pt<p>_sys_err  TGraphAsymmErrors, the same values with systematic errors
pp is h0_pt<p> in pp.R04.Aug19.root; Pb-Pb is in AA.R04.July18.root (all four centralities for p = 0, 0-10% only
otherwise). Points with zero value at low xJ are dropped (as print_tgraph.py did).

Written per entry:
  y          pp distribution, or Pb-Pb/pp ratio
  y_err      statistical error (ratio: pp and Pb-Pb added in quadrature, relative)
  y_sys_low, y_sys_high
             systematic error, sqrt((low^2 + high^2)/2) of the graph (ROOT's GetErrorY; ratio: pp and Pb-Pb
             added in quadrature, relative, i.e. treated as uncorrelated)
The plotter adds y_err and y_sys in quadrature. Before 9 Dec 2026 the file held the systematic errors only.

Usage: python3 make_custom_data.py   (in this directory; needs uproot)
"""

from pathlib import Path

import numpy as np
import uproot

N_PT, N_CENT = 4, 4
pp = uproot.open("pp.R04.Aug19.root")
aa = uproot.open("AA.R04.July18.root")


def read(f, name):
    g = f[f"{name}_sys_err"]
    y = g.values(axis="y")
    sys = np.sqrt(0.5 * (g.errors("low", axis="y") ** 2 + g.errors("high", axis="y") ** 2))
    h = f[name]
    assert np.allclose(h.values(), y), name
    first = int(np.argmax(y > 0))
    return y[first:], h.errors()[first:], sys[first:]


def fmt(a):
    return "[" + ", ".join(repr(float(x)) for x in a) + "]"


out = [("# " + l).rstrip() for l in __doc__.strip().splitlines()] + [""]
pp_data = {}
out.append("# pp distributions")
for p in range(N_PT):
    y, stat, sys = read(pp, f"h0_pt{p}")
    pp_data[p] = (y, stat, sys)
    out += [
        f"data_pp_R0.4_pt{p}:",
        f"  y: {fmt(y)}",
        f"  y_err: {fmt(stat)}",
        f"  y_sys_low: {fmt(sys)}",
        f"  y_sys_high: {fmt(sys)}",
        "",
    ]
out.append("# PbPb/pp ratios -- pt-dependence 0-10%, and pt=[100,126] for other centralities")
for p in range(N_PT):
    ys, ss, ys_sys = pp_data[p]
    rows = {"y": [], "y_err": [], "y_sys_low": [], "y_sys_high": []}
    for c in range(N_CENT if p == 0 else 1):
        ya, sa, sysa = read(aa, f"h{c}_pt{p}")
        assert len(ya) == len(ys), (p, c)
        r = ya / ys
        rows["y"].append(r)
        rows["y_err"].append(r * np.hypot(ss / ys, sa / ya))
        s = r * np.hypot(ys_sys / ys, sysa / ya)
        rows["y_sys_low"].append(s)
        rows["y_sys_high"].append(s)
    out.append(f"data_AA_R0.4_pt{p}:")
    for k, v in rows.items():
        out.append(f"  {k}:")
        out += [f"    - {fmt(a)}" for a in v]
    out.append("")
Path("custom_data.yaml").write_text("\n".join(out))
