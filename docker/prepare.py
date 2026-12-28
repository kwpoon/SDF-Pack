"""Build-time step: baseline objectives and visual meshes.

1. The published object URDF names .ply visual meshes, which PyBullet cannot load ("invalid mesh filename extension").
   The same meshes are written as .obj and the URDF copy inside the image points to them.
2. The objective functions of the baselines come from the authors' PPN-Pack source.

PPN-Pack's module cannot be imported without its network weights and CUDA, so only the source text of
get_objective_value() is written to ppn_objectives.py. Nothing of it is stored in this repository.
"""
import ast
import glob
import os
import sys

import trimesh

URDF = "ravens/assets/packOBJ/pack_obj_template.urdf"


def convert_visuals():
    os.makedirs("visual_obj", exist_ok=True)
    for path in glob.glob("dataset/our_oriented_dataset/*.ply"):
        name = os.path.basename(path)[:-4] + ".obj"
        trimesh.load_mesh(path, process=False).export(os.path.join("visual_obj", name))
    with open(URDF, encoding="utf-8") as f:
        text = f.read()
    new = text.replace("dataset/our_oriented_dataset/FILENAME.ply", "visual_obj/FILENAME.obj")
    if new == text:
        raise SystemExit("URDF template not as expected")
    with open(URDF, "w", encoding="utf-8") as f:
        f.write(new)


def main():
    convert_visuals()
    with open(sys.argv[1], encoding="utf-8") as f:
        src = f.read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_objective_value":
            lines = src.splitlines()
            later = [n.lineno for n in ast.parse(src).body if n.lineno > node.lineno]
            body = "\n".join(lines[node.lineno - 1:min(later) - 1])
            with open("ppn_objectives.py", "w", encoding="utf-8") as out:
                out.write("import numpy as np\n\n\n" + body + "\n")
            return
    raise SystemExit("get_objective_value not found")


if __name__ == "__main__":
    main()
