"""Extract only definitions from the two approved notebooks; never run their cells."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROAD = ("_band_weights", "pick_x", "find_box", "BoxHold")
PICK = ("set_tilt", "set_pan", "set_drive_pose", "wait_camera_pose", "color_mask",
        "pixel_ray", "pixel_azimuth", "ground_dist", "reach_of", "cube_roi",
        "_solidity", "find_cubes", "draw_cubes", "pan_limits", "move_camera",
        "_pick_track", "aim_at", "read_raw", "arm_safe", "arm_cmd", "grip_deg",
        "Gripper", "_pan_off", "reach_from_info", "grasp_target", "reachable", "_approach",
        "_vote", "_reaim",
        "_reach_fit", "_reach_cad", "reach_raw", "CAD_GEOM")   # 11/16: STEP distance model (ver9_step)


def extract(name, wanted, target):
    path = ROOT / "vendor" / name
    raw = path.read_bytes()
    notebook = json.loads(raw.decode("utf-8-sig"))
    found = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        lines = code.splitlines(keepends=True)
        tree = ast.parse(code)
        # Function/class nodes extend to the next top-level statement on Python 3.6.
        for index,node in enumerate(tree.body):
            key = node.name if isinstance(node,(ast.FunctionDef,ast.ClassDef)) else None
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                key = node.targets[0].id      # module constants such as CAD_GEOM
            if key in wanted:
                start = node.lineno-1
                end = tree.body[index+1].lineno-1 if index+1<len(tree.body) else len(lines)
                found[key] = "".join(lines[start:end]).rstrip()
    if set(found) != set(wanted):
        raise RuntimeError("Missing source definitions: "+str(set(wanted)-set(found)))
    output = "# Extracted definitions from " + name + "\n\n" + "\n\n".join(found[key] for key in wanted) + "\n"
    compile(output,target,"exec")
    (ROOT / "vendor" / target).write_text(output,encoding="utf-8")
    return {"file":name,"sha256":hashlib.sha256(raw).hexdigest(),"definitions":list(wanted)}


if __name__ == "__main__":
    report = [extract("road.source.ipynb",ROAD,"road_core.py"),
              extract("pick.source.ipynb",PICK,"pick_core.py")]
    (ROOT / "vendor/source_manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Extracted {} reviewed definitions".format(len(ROAD)+len(PICK)))
