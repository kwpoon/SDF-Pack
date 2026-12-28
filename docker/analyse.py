"""Tables from the per-case CSV files of run_cases.py: means, standard errors, paired differences to SDF-Pack.

Usage: python analyse.py <folder with csv files> [number of cases]
"""
import csv
import glob
import math
import os
import sys

# (volume cm3, compactness, objects) of Tables I, II, III and V
PAPER = {
    ("fixed", "random", "1234"): (8786.31, 0.35, 23.05), ("fixed", "first", "1234"): (12435.91, 0.43, 32.34),
    ("fixed", "dblf", "1234"): (13971.31, 0.47, 34.85), ("fixed", "mta", "1234"): (14002.52, 0.47, 35.30),
    ("fixed", "hm", "1234"): (14482.61, 0.49, 36.34), ("fixed", "sdf", "1234"): (15054.56, 0.51, 37.38),
    ("fixed", "sdf", "13"): (14624.83, None, None), ("fixed", "sdf", "1"): (14440.32, None, None),
    ("voldec", "sdf", "1234"): (15395.61, 0.52, 37.90),
    ("reorder", "dblf", "1234"): (14914.44, 0.50, 35.60), ("reorder", "mta", "1234"): (12463.57, 0.44, 27.81),
    ("reorder", "hm", "1234"): (13910.88, 0.49, 37.86), ("reorder", "sdf", "1234"): (16363.34, 0.55, 39.36),
}


def mean_se(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1) / len(v))


def main():
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
    runs, other = {}, 0
    for path in glob.glob(os.path.join(sys.argv[1], "*.csv")):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if int(r["case"]) >= limit:
                    continue
                if r["status"] != "ok":
                    other += 1
                    continue
                key = (r["setting"], r["method"], r["terms"])
                runs.setdefault(key, {})[int(r["case"])] = {k: float(r[k]) for k in r if k not in
                                                          ("setting", "method", "terms", "status")}
    print(f"rows that did not finish: {other}")
    for key in sorted(runs, key=lambda k: (k[0], -PAPER.get(k, (0,))[0])):
        d = runs[key]
        v, c, n = (mean_se([r[k] for r in d.values()]) for k in ("volume", "compactness", "n"))
        # Compactness with the final height instead of the height before the last object
        c2 = mean_se([r["volume"] / (r["max_h_final"] * 1024 / 5) for r in d.values()])
        ns, vs = (mean_se([r[k] for r in d.values()]) for k in ("n_strict", "volume_strict"))
        out, sec, wall = (mean_se([r[k] for r in d.values()])[0] for k in ("n_origin_out", "algo_s_per_obj", "wall_s"))
        plain = (key[0].split("+")[0],) + key[1:]
        ref = PAPER.get(plain)
        print(f"{'/'.join(key)}: cases {len(d)} | volume {v[0]:.0f} +- {v[1]:.0f}"
              + (f" (paper {ref[0]:.0f}, {100 * (v[0] / ref[0] - 1):+.1f} %)" if ref else "")
              + f" | compactness {c[0]:.3f} +- {c[1]:.3f} (paper {ref[1] if ref else None}; final height {c2[0]:.3f})"
              + f" | objects {n[0]:.2f} +- {n[1]:.2f} (paper {ref[2] if ref else None})"
              + f" | strictly inside {ns[0]:.2f}, {vs[0]:.0f} cm3 | not counted {out:.2f} | {sec:.2f} s/object, {wall:.0f} s/case")
        base = (key[0], "sdf", "1234")
        if key != plain and plain in runs:
            both = sorted(set(d) & set(runs[plain]))
            dv = mean_se([d[i]["volume"] - runs[plain][i]["volume"] for i in both])
            dn = mean_se([d[i]["n"] - runs[plain][i]["n"] for i in both])
            print(f"    this minus {'/'.join(plain)}, paired over {len(both)}: {dv[0]:+.0f} +- {dv[1]:.0f} cm3; "
                  f"objects {dn[0]:+.2f} +- {dn[1]:.2f}")
        if key != base and base in runs:
            both = sorted(set(d) & set(runs[base]))
            dv = mean_se([runs[base][i]["volume"] - d[i]["volume"] for i in both])
            dn = mean_se([runs[base][i]["n"] - d[i]["n"] for i in both])
            wins = sum(runs[base][i]["n"] > d[i]["n"] for i in both)
            same = [i for i in both if runs[base][i]["n"] == d[i]["n"]]
            gap = mean_se([runs[base][i]["volume"] - d[i]["volume"] for i in same])[0] if same else 0.0
            pap = f", paper {PAPER[base][0] - ref[0]:+.0f}" if ref else ""
            print(f"    SDF-Pack minus this, paired over {len(both)}: {dv[0]:+.0f} +- {dv[1]:.0f} cm3{pap}; "
                  f"objects {dn[0]:+.2f} +- {dn[1]:.2f}, more in {wins}, equal in {len(same)}, fewer in "
                  f"{len(both) - wins - len(same)}; volume difference where the number is equal {gap:+.0f} cm3")


if __name__ == "__main__":
    main()
