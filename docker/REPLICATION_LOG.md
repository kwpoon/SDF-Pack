---
venue: IROS
year: 2023
repo: kwpoon__SDF-Pack
url: https://github.com/kwpoon/SDF-Pack
commit: 2b306d1
paper: "SDF-Pack: Towards Compact Bin Packing with Signed-Distance-Field Minimization"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (run_cases.py, analyse.py, prepare.py, run_demo.sh, criterion.txt)
base_image: python:3.7-slim-bookworm
gpu_required: optional
data: "downloaded: authors' 96 objects (Google Drive, 2.7 MB); 2000 test sequences, ravens and geo_model from the authors' PPN-Pack (19 MB)"
demo: 2 fixed-order packing cases in PyBullet with SDF-Pack, DBL and random placement, checking the fast SDF against the authors'
run_command: docker build -t osrr/kwpoon__sdf-pack:demo . && docker run --rm --init osrr/kwpoon__sdf-pack:demo
result: partial
result_detail: "SDF-Pack beats DBL as in the paper (fixed order, paired: +1042 +- 191 cm3, paper +1083) and HM (+756 +- 237, paper +572); absolute values differ: fixed 14075 +- 176 cm3 / 0.521 / 32.0 objects (paper 15055 / 0.51 / 37.4, 200 cases), controllable 18374 +- 174 / 0.611 / 45.9 (paper 16363 / 0.55 / 39.4, 40 cases); the paper's sequences are not public"
fixes: "missing ravens and geo_model_v10 taken from PPN-Pack; missing sequences replaced by those of PPN-Pack; objects never added to the bin in demos.py; .ply visuals converted to .obj; fixed order run with a buffer of 1; baselines taken from PPN-Pack; faster equivalent SDF"
image_size: 1.95 GB
build_minutes: 8
work_minutes: 322
date: "2026-12-28"
---

## Summary
The published method file runs unmodified once the missing parts are supplied. SDF-Pack is better than DBL and HM on the
same cases, by margins that agree with the paper. The absolute numbers do not agree: volume is 6.5 % low with a fixed
order and 12.3 % high with the controllable order. By the criterion written before the runs this is `partial`.

## Repository
`v11_heuristic_packing.py` (method) and `demos.py` (evaluation), plus one URDF. What is missing or broken:
- `ravens` (only a URDF is there), `geo_model_v10.py` and `1000_packing_sequences_of_80_objects.npy`. Issues #2 and #3 on
  GitHub ask for them. The sequences are not in the Drive archive (384 files: 96 objects x 4) nor in PPN-Pack.
- `demos.py` never calls `model.add_object()`: with the files supplied it packs 0 objects and stops with ZeroDivisionError.
- The object URDF names `.ply` visual meshes, which PyBullet 3.2.5 refuses ("invalid mesh filename extension '.ply'").
- Only the `sdf` objective is present; `dblf`, `hm`, `mta`, `first`, `random` are accepted as options but not implemented.
  `--contr_seq` only changes the CSV name (the buffer is always 5) and `--sdf_remain_terms` has no effect.
- From reading the code: the SDF is rebuilt before the heightmap is taken again, so the SDF used for an object does not
  yet contain the object placed just before it. Left as it is.

## Steps
1. From PPN-Pack (commit e482cb1, same authors, fetched at build time, not stored here because it has no licence):
   `ravens/`, `geo_model.py` (as `geo_model_v10.py`), `box_models/`, the test sequences, and the text of
   `get_objective_value()` for the baselines. The interfaces fit without changes. Its object files are identical to
   those of the SDF-Pack archive (384 of 384).
2. `docker/run_cases.py` repeats the loop of `demos.py` with `add_object`. Fixed order is the authors' function with a
   buffer of 1 and Eq. 2. The generator is seeded with the case number (`demos.py` seeds once per process); it covers
   the random masses.
3. The three observation images of `env.step()`, which nothing reads, are not rendered. The authors' CPU version of the SDF
   was killed at 6 GB, so an equivalent one is used: 0 differing cells on 101 grids, each compared on a third of its
   height. No GPU was used.
4. debian bullseye packages were gone (404), so the base is bookworm.
5. Physics takes most of the time (88 of 100 s in a profiled case), so 1000 cases did not fit. The criterion was amended
   twice, for time only: at 03:16 after 2 scored cases, and at 04:07 after 98 SDF-Pack cases, before any baseline had run.
   DBL and HM went from 200 to 100 cases and the controllable runs from 60 to 40. The time limit stopped controllable
   DBL at 25 of 40.

## Result
Mean +- standard error; paper values (1000 other sequences) in brackets.

| Order | Method | Cases | Volume cm3 | Compactness | Objects |
|---|---|---|---|---|---|
| fixed | SDF-Pack | 200 | 14075 +- 176 (15055, -6.5 %) | 0.521 +- 0.005 (0.51) | 32.0 +- 0.5 (37.4) |
| fixed | HM | 100 | 13459 +- 269 (14483, -7.1 %) | 0.494 +- 0.007 (0.49) | 31.0 +- 0.8 (36.3) |
| fixed | DBL | 100 | 13174 +- 214 (13971, -5.7 %) | 0.472 +- 0.006 (0.47) | 29.9 +- 0.8 (34.9) |
| controllable | SDF-Pack | 40 | 18374 +- 174 (16363, +12.3 %) | 0.611 +- 0.006 (0.55) | 45.9 +- 1.1 (39.4) |
| controllable | DBL | 25 | 16711 +- 235 (14914, +12.0 %) | 0.548 +- 0.008 (0.50) | 42.7 +- 1.2 (35.6) |

Paired differences, SDF-Pack minus the other method on the same cases:

| Order | Against | Volume cm3 | Paper | Objects | More / equal / fewer objects |
|---|---|---|---|---|---|
| fixed | DBL (100) | +1042 +- 191 | +1083 | +2.78 +- 0.43 | 53 / 44 / 3 |
| fixed | HM (100) | +756 +- 237 | +572 | +1.69 +- 0.54 | 41 / 49 / 10 |
| controllable | DBL (25) | +1846 +- 259 | +1449 | +4.60 +- 0.63 | 22 / 2 / 1 |

Criterion: points 1 (volume and objects), 2 and the paper-value part of 4 fail; point 3 and the ordering in 4 hold.
No case hit the time limit. Cases 0-3 run twice gave identical rows.
The default demo (17 minutes, mostly the authors' slow SDF used for the check) ends with:
```
SDF check: 80 grids, 0 differing cells
[demo] RESULT: PASS
```
After that run only its time limit was raised from 900 to 1800 s, because the check took 813 s.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/kwpoon__SDF-Pack.git
cd kwpoon__SDF-Pack
docker build -t osrr/kwpoon__sdf-pack:demo .
docker run --rm --init osrr/kwpoon__sdf-pack:demo
mkdir -p out
docker run --rm --init -u "$(id -u)" -v "$PWD/out:/out" osrr/kwpoon__sdf-pack:demo \
    python docker/run_cases.py --setting fixed --method sdf --start 0 --end 200 --out /out   # also dblf, hm; --setting reorder
python3 docker/analyse.py out
```
About 2 minutes per fixed case and 4 to 5 per controllable case and process, on a busy laptop CPU.

## Limitations / notes
- The cause of the absolute gaps was not found. The sequences differ, but the sampling error (about 1 %) is much smaller
  than the gaps, and they have opposite signs in the two settings. The unpublished simulation files may also differ:
  the ravens used here comes from the later PPN-Pack. Its visual meshes differ from the ones named by the SDF-Pack URDF.
- MTA, first-fit, random (only in the demo), Table II, the ablation of Table V and the genetic method were not scored.
- "Packed volume" is the voxel count of the chosen rotation, not the mesh volume: the median object counts 1.55 times its
  mesh volume, and the count changes with the rotation (median 5 % between the four). With the same number
  of objects, DBL scores 177 cm3 more than SDF-Pack on average, so the number of objects is the cleaner comparison.
- "Compactness" uses the container area times the largest height, close to the paper's bounding box. `demos.py` takes the
  height before the last object is placed; with the final height SDF-Pack has 0.510 instead of 0.521.
- `demos.py` counts an object if its origin is inside. With all mesh vertices inside the walls and below the rim (5 mm
  tolerance), 31.95 of 32.02 objects remain (45.42 of 45.90 with the controllable order).
- Times: 0.35 s (fixed) and 1.17 s (controllable) per object for the search, with the faster SDF and a machine load of 6;
  not comparable with the paper's 0.54 and 1.45 s.

## Reviewer note (2026-12-28)

All means, standard errors and paired differences were recomputed from the per-case files with separate code and agree. SDF-Pack packs more volume than DBL in only 55 of the 100 fixed-order cases (HM: 85 of 100), so its mean gain over DBL comes from the size of the wins, not from their number. It was confirmed that `demos.py` never calls `add_object`. After the demo passed, the image was rebuilt with only a changed time limit; the demo was not run again.

## Test of this branch (2026-12-28)

Repeated on a second computer: CPU only, 3 cores and 24 GB of memory for the container, on a busy machine. The upstream
files are the same (2b306d1). The image was built again from nothing, with new downloads.

**Changes to the first version**: `docker/run_cases.py` has three options (`--stable`, `--skip`, `--fresh`), all off by
default; `docker/analyse.py` compares them with the released settings; `docker/run_demo.sh` prints each criterion (the
criteria are the same). The Dockerfile is unchanged.

**Demo**: PASS in 14 minutes, 80 grids with 0 differing cells, 6 of 6 runs finished.

**Repeated subset**, released settings. The cases were chosen before the first run: 0-39 with a fixed order, 0-9 with the
controllable order. The first replication kept only means in this log, so single cases could not be compared. Limit,
also set before: the mean of the subset within 2 combined standard errors of the mean above.

| Order | Method | Cases | Volume cm3 | Table above | Difference | Within the limit |
|---|---|---|---|---|---|---|
| fixed | SDF-Pack | 40 | 14418 +- 348 | 14075 +- 176 | +343 | yes (780) |
| fixed | DBL | 40 | 13036 +- 379 | 13174 +- 214 | -138 | yes (870) |
| controllable | SDF-Pack | 10 | 19167 +- 347 | 18374 +- 174 | +793 | **no** (777) |
| controllable | DBL | 10 | 17170 +- 320 | 16711 +- 235 | +459 | yes (794) |

The first ten controllable cases are above the average for both methods. SDF-Pack minus DBL on the same cases:

| Order | Cases | Volume cm3 | Paper | Objects | More / equal / fewer objects | More volume |
|---|---|---|---|---|---|---|
| fixed | 40 | +1381 +- 319 | +1083 | +3.20 +- 0.65 | 24 / 16 / 0 | 24 |
| controllable | 10 | +1996 +- 354 | +1449 | +5.50 +- 0.95 | 9 / 0 / 1 | 10 |

**Can a setting explain the absolute gaps?** Buffer, bin, voxel size, weights and mass rule are the same in the paper and in
the code. Three points differ, and were tried on a few cases with SDF-Pack. The plan was written before the runs; a
setting "explains" a gap if the mean is within 5 % of the paper.
- `--stable`: the paper accepts a placement only if it passes the stability test (Algorithm 2). `demos.py` leaves it off.
- `--skip`: the paper stops "if in total K objects cannot find a feasible placement" (K = 5). With a buffer of 1 the code
  stops at the first one. Here objects that do not fit wait, in the order of arrival, until five of them do not fit.
- `--fresh`: the SDF is computed after the new scan (see "Repository"). In the released order, all 1170 scans of these
  runs contained occupied cells that were not yet in the SDF, 2400 to 3100 on average.

| Order | Setting | Cases | Volume cm3 (paper) | Objects (paper) | Minus released, same cases |
|---|---|---|---|---|---|
| fixed | released | 0-19 | 15352 +- 383 (15055) | 35.8 (37.4) | |
| fixed | `--stable` | 0-19 | 9023 +- 1187 | 20.8 | -6329 +- 1148 |
| fixed | `--skip` | 0-19 | 17685 +- 236 | 46.1 | +2332 +- 303 |
| fixed | `--stable --skip` | 0-19 | 15995 +- 323 (+6.2 %) | 41.9 | +643 +- 478 |
| fixed | `--fresh` | 0-19 | 14632 +- 444 | 34.4 | -720 +- 482 |
| controllable | released | 0-9 | 19167 +- 347 (16363, +17.1 %) | 50.4 (39.4) | |
| controllable | `--stable` | 0-9 | 17562 +- 447 (+7.3 %) | 46.3 | -1605 +- 388 |
| controllable | `--fresh` | 0-9 | 18247 +- 327 (+11.5 %) | 48.2 | -920 +- 545 |

No setting meets the limit in a useful way. `--fresh` is within 5 % with the fixed order, but so are the released settings on these
20 cases, which are easier than the average of the 200. The stability test more than halves the controllable gap on these
ten cases. With a fixed order it only makes sense together with the later stop, because some objects find no stable
place even in an almost empty bin. So these two rules move the results a lot, and the gaps may come from them, but
this is not shown.

**Confirmed again in the current upstream files**
- `demos.py` with the missing files supplied packs 0 objects and stops with ZeroDivisionError at line 146. PPN-Pack has
  the call `model.add_object(obj)` in the same loop (`demos_network.py`, line 142).
- With this line added to a copy, the missing files and the `.obj` meshes, `demos.py` runs to the end on the CPU with the
  authors' own `construct_sdf()`: case 0, buffer of 5, 45 objects, 21150.6 cm3, compactness 0.7122, 11 minutes.
  `docker/run_cases.py` gives the same three values for this case.
- PyBullet 3.2.5 refuses the URDF with the `.ply` mesh.
- The Drive archive has 384 files and no sequences. The two open issues (#2, #3) have no answer.

**Final test**: image built from a fresh clone of this branch, default demo: PASS, with the same six rows as in the first test.
