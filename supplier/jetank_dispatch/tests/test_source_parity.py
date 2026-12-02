"""Replay the approved notebooks without opening cameras, serial ports or motors."""
import ast
import copy
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from source_settings import apply_pick_settings
from hardware import JetankRobot


def notebook_code(name):
    nb=json.loads((ROOT/"vendor"/name).read_text(encoding="utf-8-sig"))
    return "\n".join("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"]=="code")


def definitions(code,names,namespace):
    for node in ast.parse(code).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:
            exec(compile(ast.Module(body=[node]),"<original notebook>","exec"),namespace)


class SourceParity(unittest.TestCase):
    def test_effective_pick_settings_match_notebook_setup(self):
        code=notebook_code("pick.source.ipynb")
        scan_start=code.index("CFG.setdefault('scan'")
        scan_end=code.index("_frame_seq =",scan_start)
        defaults_start=code.index("for k, v in {'aim_tol_px'")
        defaults_end=code.index("OBJECT_COLORS =",defaults_start)
        pick_start=code.index("PICK = CFG.setdefault")
        pick_end=code.index("DEMO_DIR =",pick_start)
        setup=code[scan_start:scan_end]+code[defaults_start:defaults_end]+code[pick_start:pick_end]
        for node in ast.parse(code).body:
            if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call):
                func=node.value.func
                if isinstance(func,ast.Attribute) and isinstance(func.value,ast.Name) and func.value.id in ("SCAN","PICK") and func.attr=="setdefault":
                    setup+="\n"+code.splitlines()[node.lineno-1]
        original=json.loads((ROOT/"config/pick.json").read_text(encoding="utf-8-sig"))
        for raw in (original,{},{"pick":{"grip_open_deg":-44,"grip_close_deg":-80,"x_max":170},
                                 "scan":{"cube_mm":20,"aim_iters":2,"reach_min_mm":50}}):
            expected={"CFG":copy.deepcopy(raw)}
            exec(setup,expected)
            actual=copy.deepcopy(raw)
            scan,pick=apply_pick_settings(actual)
            self.assertEqual(scan,expected["SCAN"])
            self.assertEqual(pick,expected["PICK"])

    def test_detector_and_vote_match_on_same_images(self):
        cfg=json.loads((ROOT/"config/pick.json").read_text(encoding="utf-8-sig"))
        scan,pick=apply_pick_settings(cfg)
        base=dict(CFG=cfg,SCAN=scan,PICK=pick,cv2=cv2,np=np,math=math,
                  OBJECT_COLORS={"red":((0,10),(170,179)),"blue":((100,118),),"green":((40,85),)})
        original=dict(base)
        names=("color_mask","pixel_ray","ground_dist","cube_roi","_solidity","find_cubes","_vote")
        definitions(notebook_code("pick.source.ipynb"),names,original)
        integrated=dict(base)
        exec((ROOT/"vendor/pick_core.py").read_text(encoding="utf-8-sig"),integrated)
        results=[]
        for hue in (108,4,62):
            hsv=np.zeros((240,320,3),dtype=np.uint8)
            hsv[:,:,2]=230
            hsv[170:220,135:180]=[hue,210,190]
            image=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
            expected=original["find_cubes"](image,scan["tilt"])
            actual=integrated["find_cubes"](image,scan["tilt"])
            self.assertEqual(actual,expected)
            self.assertTrue(any(c["ok"] for c in actual))
            results.append(actual)
        voted=[results[0],[],results[0]]
        self.assertEqual(integrated["_vote"](voted),original["_vote"](voted))
        self.assertEqual(integrated["_vote"]([results[0],[],[]]),[])

    def test_road_motor_outputs_match_original_loop(self):
        frames=[]
        for xs in ((-.2,-.15,-.1),(.1,.2,.3),(None,.25,.5),(.12,.18,.22)):
            frames.append(dict(map_ratio=1.,bands=[{"blobs":[] if x is None else [{"x":x}]} for x in xs],
                               leak=0.,line_found=[True,True,True],max_blobs=1))
        def analyzer():
            index=[0]
            def analyze(image,vision):
                value=frames[min(index[0],len(frames)-1)]
                index[0]+=1
                return value
            return analyze
        reference=[]
        flag={"on":True}
        class Motors:
            def set_motors(self,left,right):
                reference.append((left,right))
                if len(reference)==len(frames):
                    flag["on"]=False
            def stop(self):
                pass
        namespace=dict(os=os,time=time,csv=csv,np=np,cv2=types.SimpleNamespace(imwrite=lambda *a:True),
                       camera=types.SimpleNamespace(value=np.zeros((3,3,3),np.uint8)),
                       robot=Motors(),_run=flag,V={"bands":[.9,.7,.5]},S={},_ev_say=lambda msg:None,
                       lv=types.SimpleNamespace(analyze=analyzer(),judge=lambda result:(True,None)))
        definitions(notebook_code("road.source.ipynb"),("_band_weights","pick_x","auto_lap"),namespace)
        with tempfile.TemporaryDirectory() as directory:
            namespace["DRIVE_DIR"]=directory
            namespace["auto_lap"]("reference",show=False,log=lambda msg:None)
            robot=JetankRobot(directory)
            robot.drive_ready=True
            robot.previous=[None]*3
            robot.last_error=0.
            robot.last_seen=time.monotonic()
            robot.frame_time=time.monotonic()
            robot.camera=namespace["camera"]
            robot.cancel=__import__("threading").Event()
            actual=[]
            robot.robot=types.SimpleNamespace(set_motors=lambda left,right:actual.append((left,right)))
            counter=[0]
            def step(result,now):
                counter[0]+=1
                return ("stop","red") if counter[0]>len(frames) else (None,None)
            robot.holder=types.SimpleNamespace(step=step,speed=lambda base:base,finish=lambda *args:None)
            robot.wait=lambda duration:None
            robot.ns=dict(V=namespace["V"],lv=types.SimpleNamespace(analyze=analyzer()),
                          pick_x=namespace["pick_x"],_band_weights=namespace["_band_weights"])
            robot.road_control=dict(base=.30,kp=.5,kd=.05,hz=20,lost_s=.5)
            self.assertEqual(robot.next_station(),"red")
            self.assertEqual(actual,reference)


if __name__=="__main__":
    unittest.main()
