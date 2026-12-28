"""Run packing cases with the authors' SDF-Pack code and write one CSV row per case (resumable).

The loop is that of demos.py, with these differences (demos.py itself cannot pack anything as published):
 - model.add_object(obj) is called; demos.py never adds the objects, so its packing list is empty.
 - 'fixed' calls the authors' function with a buffer of 1 and Eq. 2 (fix_sequence_length=1, vol_dec=True);
   in demos.py --contr_seq only changes the name of the CSV file. 'reorder' (Table III) and 'voldec' (Table II) use
   the published buffer of 5.
 - The baselines use get_objective_value() of the authors' PPN-Pack in the same search. MTA is negated because the
   search minimises. 'first' is a constant objective, 'random' a uniform draw over all feasible placements (ours).
 - The random generator is seeded with the case number, so a case does not depend on the cases run before it.
 - The three unused observation images of env.step() are not rendered.
 - construct_sdf() is replaced by a faster equivalent; --check compares both at every step, on a third of the grid.

Options to compare the released settings with the text of the paper (all off by default):
 --stable   the authors' stability test (Algorithm 2), which demos.py leaves off
 --skip     fixed order, but an object that does not fit is left out and the run stops when five are left out
 --fresh    the SDF is computed from a new scan, so that it contains the object placed just before
"""
import argparse
import contextlib
import csv
import os
import signal
import time

import numpy as np
import pybullet as p
import trimesh

import ppn_objectives
import v11_heuristic_packing as v11
from ravens import Environment, tasks

FIELDS = ["case", "setting", "method", "terms", "n", "volume", "compactness", "pyramidality", "n_placed",
          "max_h_code", "max_h_final", "n_strict", "volume_strict", "n_origin_out", "algo_s_per_obj", "wall_s", "status"]
AUTHORS_SDF = v11.construct_sdf
DATA = os.path.join("dataset", "our_oriented_dataset")
OCCS = os.path.join("dataset", "our_oriented_occs")


def box_count(c, d):
    """Occupied cells within d (x, y) and 5d (z) of each cell of the unpadded grid; c is a padded 3D prefix sum."""
    lo, hi, zlo, zhi = 5 - d, 5 + d + 1, 25 - 5 * d, 25 + 5 * d + 1
    nx, ny, nz = c.shape[0] - 11, c.shape[1] - 11, c.shape[2] - 51

    def corner(a, b, e):
        return c[a:a + nx, b:b + ny, e:e + nz]
    return (corner(hi, hi, zhi) - corner(lo, hi, zhi) - corner(hi, lo, zhi) - corner(hi, hi, zlo)
            + corner(lo, lo, zhi) + corner(lo, hi, zlo) + corner(hi, lo, zlo) - corner(lo, lo, zlo))


def fast_sdf(scene_occ, kernal, use_cuda):
    """Same values as construct_sdf(): distance (1..5) to the nearest other occupied cell, 5 if there is none."""
    del kernal, use_cuda
    occ = np.pad(scene_occ, ((5, 5), (5, 5), (25, 25)), "constant", constant_values=((1, 1), (1, 1), (1, 0)))
    c = np.pad(occ.astype(np.int32), ((1, 0), (1, 0), (1, 0)), "constant").cumsum(0).cumsum(1).cumsum(2)
    out = np.full(scene_occ.shape, 5.0, dtype=np.float32)
    for d in (4, 3, 2, 1):
        out[box_count(c, d) - scene_occ > 0] = d
    return out


class FreshSdf:
    """SDF of the scene after a new scan; the authors' code passes the scene scanned before the last placement."""
    model = None
    late = []

    def __call__(self, scene_occ, kernal, use_cuda):
        height = v11.get_current_scene_state(self.model)
        occ = scene_occ | (np.arange(scene_occ.shape[2])[None, None, :] < height[:, :, None])
        self.late.append(int(occ.sum()) - int(scene_occ.sum()))
        return fast_sdf(occ, kernal, use_cuda)


class Checker:
    """Runs both SDF versions on thirds of each grid (the authors' CPU code needs over 6 GB for a whole one)."""
    calls = 0
    bad = 0

    def __call__(self, scene_occ, kernal, use_cuda):
        z = 50 * (self.calls % 3)
        part = scene_occ[:, :, z:z + 50]
        self.calls += 1
        self.bad += int((AUTHORS_SDF(part, kernal, use_cuda) != fast_sdf(part, kernal, use_cuda)).sum())
        return fast_sdf(scene_occ, kernal, use_cuda)


def make_objective(method, terms, case):
    """Objective with the signature that the authors' search calls."""
    rng = np.random.RandomState(100000 + case)
    source = ppn_objectives.get_objective_value

    def objective(scene_occ, obj_occ, i, j, k, scene_td, obj_td, scene_sdf, _c="sdf", sdf_remain_terms="1234",
                  reorder=False):
        del _c, sdf_remain_terms
        if method == "first":
            return 0.0
        if method == "random":
            return rng.rand()
        value = source(scene_occ, obj_occ, i, j, k, scene_td, obj_td, scene_sdf, method, sdf_remain_terms=terms,
                       reorder=reorder)
        if method == "sdf":
            return value[0]
        return -value if method == "mta" else value
    return objective


def on_alarm(_signum, _frame):
    raise TimeoutError("case time limit")


def run_case(env, task, kernal, case, codes, args, fresh):
    t0 = time.time()
    np.random.seed(case)
    model = v11.GeoBin(x_max=32, y_max=32, z_max=30, thickness=2)
    env.reset_packing(task)
    names = np.sort(os.listdir(DATA))
    occ = {}
    for i, code in enumerate(codes):
        model.add_object(trimesh.load_mesh(os.path.join(DATA, names[code]), file_type="ply", process=False))
        grids = np.load(os.path.join(OCCS, names[code][:-4] + "_objocc.npy"), allow_pickle=True).item()
        for r in range(4):
            occ[f"{i}_r{r}"] = grids[f"r{r}"]
    p.setGravity(0, 0, -9.80665)
    buffer, dec = {"fixed": (1, True), "reorder": (5, False), "voldec": (5, True)}[args.setting]
    if args.skip:
        # Equal sizes keep the arrival order in the authors' sort: the first object of five that fits is packed.
        buffer, model.obj_bbox_volume_list = 5, [1.0] * len(codes)
    fresh.model = model
    if args.method != "sdf" or args.terms != "1234":
        v11.get_objective_value = make_objective(args.method, args.terms, case)
    _, _, placed, algo, vols, td = v11.sdf_placement_couple_reorder_concave_with_simulation(
        model, kernal, codes, env, occ, require_stability=args.stable, choose_objective="sdf",
        fix_sequence_length=buffer, vol_dec=dec)

    # Same count as demos.py: origin of the object within 33 x 33 x 30 cm.
    n, vol, strict, vol_strict = 0, 0.0, 0, 0.0
    for body, v, info in zip(env.obj_ids["rigid"], vols, placed):
        (x, y, z), quat = p.getBasePositionAndOrientation(body)
        if abs(x - 0.5) <= 0.165 and abs(y) <= 0.165 and 0 <= z <= 0.30:
            n, vol = n + 1, vol + v
            # Ours: every mesh vertex inside the walls (34 cm) and below the rim (30 cm), 5 mm tolerance.
            rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
            pts = model.obj_list[info["obj_idx"]].vertices @ rot.T / 100 + np.array([x - 0.5, y, z])
            if np.abs(pts[:, :2]).max() < 0.175 and pts[:, 2].max() < 0.305:
                strict, vol_strict = strict + 1, vol_strict + v
    return {"n": n, "volume": vol, "compactness": vol / (td.max() * 32 * 32 / 5), "pyramidality": vol / (td.sum() / 5),
            "n_placed": len(vols), "max_h_code": td.max(), "max_h_final": v11.get_current_scene_state(model).max(),
            "n_strict": strict, "volume_strict": vol_strict, "n_origin_out": len(vols) - n,
            "algo_s_per_obj": round(algo / max(n, 1), 4), "wall_s": round(time.time() - t0, 1), "status": "ok"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["fixed", "reorder", "voldec"], default="fixed")
    ap.add_argument("--method", choices=["sdf", "dblf", "hm", "mta", "first", "random"], default="sdf")
    ap.add_argument("--terms", default="1234", help="terms of the SDF objective: 1 height, 2 TSDF, 3 regularity, 4 size")
    ap.add_argument("--stable", action="store_true", help="use the stability test of the paper")
    ap.add_argument("--skip", action="store_true", help="fixed order: leave out objects that do not fit, stop at five")
    ap.add_argument("--fresh", action="store_true", help="compute the SDF after the new scan")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=2)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "/out"))
    ap.add_argument("--case_limit", type=int, default=900, help="seconds")
    ap.add_argument("--check", action="store_true", help="compare the fast SDF with the authors' at every step")
    args = ap.parse_args()

    if args.skip and args.setting != "fixed":
        ap.error("--skip is for the fixed order")
    setting = "+".join([args.setting] + [o for o in ("stable", "skip", "fresh") if getattr(args, o)])
    tag = f"{setting}_{args.method}" + ("" if args.terms == "1234" else f"_t{args.terms}")
    path = os.path.join(args.out, f"{tag}_{args.start}_{args.end}_{args.step}.csv")
    done = set()
    if os.path.isfile(path):
        with open(path, newline="") as f:
            done = {int(r["case"]) for r in csv.DictReader(f)}
    else:
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()

    checker = Checker()
    fresh = FreshSdf()
    v11.construct_sdf = checker if args.check else fresh if args.fresh else fast_sdf
    signal.signal(signal.SIGALRM, on_alarm)
    env = Environment(False, hz=480)
    env.agent_cams = []
    task = tasks.names["simulate-irregular"]()
    kernal = v11.compute_sdf_kernal(False)
    seqs = np.load("ppn_sequences.npy")
    for case in range(args.start, args.end, args.step):
        if case in done:
            continue
        signal.alarm(args.case_limit)
        try:
            with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
                row = run_case(env, task, kernal, case, seqs[case], args, fresh)
        except TimeoutError:
            row = {"status": "timeout"}
        signal.alarm(0)
        row.update(case=case, setting=setting, method=args.method, terms=args.terms)
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, FIELDS).writerow(row)
        print(tag, case, {k: row.get(k) for k in ("n", "volume", "compactness", "n_strict", "wall_s", "status")})
    if args.fresh:
        print(f"SDF: {sum(n > 0 for n in fresh.late)} of {len(fresh.late)} scans add occupied cells, "
              f"mean {np.mean(fresh.late):.0f}")
    if args.check:
        print(f"SDF check: {checker.calls} grids, {checker.bad} differing cells")


if __name__ == "__main__":
    main()
