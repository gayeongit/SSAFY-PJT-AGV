import sys
from pathlib import Path
import unittest
import cv2
import numpy as np
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from marker_target import estimate_target


class EstimatedMarker(unittest.TestCase):
    def setUp(self):
        self.spec={"lower":[78,12,100],"upper":[115,100,235]}
        self.pose={"pan":-60,"tilt":50}
        hsv=np.zeros((240,320,3),dtype=np.uint8)
        hsv[40:200,50:270]=[95,45,180]
        self.frame=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        self.ns=dict(lv=SimpleNamespace(color_mask=lambda image,spec:cv2.inRange(image,np.array(spec["lower"]),np.array(spec["upper"]))),
                     OBJECT_COLORS={"red":True},color_mask=lambda hsv,c:cv2.inRange(hsv,np.array([0,150,80]),np.array([10,255,255])),
                     PICK={"grasp_y_default":-125,"grasp_c_default":0,"reach_max_mm":200},
                     SCAN={"cube_mm":40,"cube_px_150":61},
                     pan_limits=lambda:(-90,95),reach_of=lambda *args:190,
                     pixel_azimuth=lambda *args:0,reachable=lambda x,y:True,arm_safe=lambda x,y:(x,y))

    def test_uses_existing_model_without_measured_points(self):
        x,y,pan,pixel=estimate_target(self.ns,[self.frame]*3,self.pose,self.spec)
        self.assertEqual((x,y,pan),(170.,-105,-60))   # 11/18: released 20mm above the floor
        self.assertTrue(50<pixel[0]<270 and 40<pixel[1]<200)

    def test_packs_from_far_row_and_pan_limit_side(self):
        # farther rows are higher in the image; pan grows to the right
        self.ns["reach_of"]=lambda u,v,*args:340-v
        self.ns["pixel_azimuth"]=lambda u,v,tilt:(u-160)*.2
        self.ns["reachable"]=lambda x,y:x<=230
        debug={}
        x,y,pan,(u,v)=estimate_target(self.ns,[self.frame]*3,self.pose,self.spec,debug=debug)
        far=max(c["reach"] for c in debug["candidates"])
        self.assertGreaterEqual(x,far-10)
        self.assertEqual(pan,min(c["pan"] for c in debug["row"]))   # pose pan<0 -> start at the left
        self.pose["pan"]=60
        x2,y2,pan2,_=estimate_target(self.ns,[self.frame]*3,self.pose,self.spec,debug=debug)
        self.assertEqual(pan2,max(c["pan"] for c in debug["row"]))  # pose pan>0 -> start at the right

    def _slot_ns(self):
        self.ns["reach_of"]=lambda u,v,*args:340-v
        self.ns["pixel_azimuth"]=lambda u,v,tilt:(u-160)*.2
        self.ns["reachable"]=lambda x,y:True
        self.ns["PICK"]["place"]={"slots":4}

    def test_slots_fill_far_start_side_first_and_skip_taken(self):
        from marker_target import estimate_slot_target
        self._slot_ns()
        border=np.zeros((240,320,3),np.uint8); border[:]=255
        cv2.rectangle(border,(40,30),(280,210),(0,0,0),12)
        debug={}
        x,y,pan,(u,v)=estimate_slot_target(self.ns,[border]*3,self.pose,debug=debug)
        slots=debug["slots"]
        self.assertEqual(len(slots),4)
        self.assertEqual(debug["best"]["index"],0)
        self.assertGreater(slots[0]["reach"],slots[2]["reach"])      # far row first
        self.assertLess(slots[0]["pan"],slots[1]["pan"])             # left first (pose pan < 0)
        taken=border.copy()
        hsv=cv2.cvtColor(taken,cv2.COLOR_BGR2HSV)
        hsv[v-10:v+10,u-10:u+10]=[0,200,200]
        taken=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        debug={}
        estimate_slot_target(self.ns,[taken]*3,self.pose,debug=debug)
        self.assertTrue(debug["slots"][0]["occupied"])
        self.assertEqual(debug["best"]["index"],1)

    def test_slots_full_is_reported(self):
        from marker_target import estimate_slot_target
        self._slot_ns()
        self.ns["PICK"]["place"]={"slots":2}
        border=np.zeros((240,320,3),np.uint8); border[:]=255
        cv2.rectangle(border,(40,30),(280,210),(0,0,0),12)
        debug={}
        estimate_slot_target(self.ns,[border]*3,self.pose,debug=debug)
        hsv=cv2.cvtColor(border,cv2.COLOR_BGR2HSV)
        for s in debug["slots"]:
            hsv[s["v"]-10:s["v"]+10,s["u"]-10:s["u"]+10]=[0,200,200]
        full=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        with self.assertRaisesRegex(RuntimeError,"가득"):
            estimate_slot_target(self.ns,[full]*3,self.pose)

    def test_offsets_follow_the_placing_side(self):
        from marker_target import estimate_slot_target
        self._slot_ns()
        side="left" if self.pose["pan"]<0 else "right"
        other="right" if side=="left" else "left"
        self.ns["PICK"]["place"]={"slots":1,"center_offset":{"pan":9},
            "offsets_by_side":{side:{"center_offset":{"pan":3}},other:{"center_offset":{"pan":-3}}}}
        border=np.zeros((240,320,3),np.uint8); border[:]=255
        cv2.rectangle(border,(40,30),(280,210),(0,0,0),12)
        debug={}
        estimate_slot_target(self.ns,[border]*3,self.pose,debug=debug)
        self.assertAlmostEqual(debug["best"]["arm_pan"]-debug["best"]["pan"],3)
        self.assertEqual(debug["stats"]["side"],side)

    def test_one_centre_slot(self):
        from marker_target import estimate_slot_target
        self._slot_ns()
        self.ns["PICK"]["place"]={"slots":1}
        border=np.zeros((240,320,3),np.uint8); border[:]=255
        cv2.rectangle(border,(40,30),(280,210),(0,0,0),12)
        debug={}
        estimate_slot_target(self.ns,[border]*3,self.pose,debug=debug)
        self.assertEqual(debug["best"]["index"],0)                 # the centre itself
        self.assertFalse(debug["best"]["fallback"])
        hsv=cv2.cvtColor(border,cv2.COLOR_BGR2HSV)
        s=debug["slots"][0]
        hsv[s["v"]-10:s["v"]+10,s["u"]-10:s["u"]+10]=[0,200,200]
        taken=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        with self.assertRaisesRegex(RuntimeError,"이미 물건"):
            estimate_slot_target(self.ns,[taken]*3,self.pose)
        xs=[d["x"] for d in debug["slots"]]
        self.ns["reachable"]=lambda x,y:x<=min(xs)+1                # centre out of reach
        debug={}
        estimate_slot_target(self.ns,[border]*3,self.pose,debug=debug)
        self.assertTrue(debug["best"]["fallback"])

    def test_does_not_select_uncolored_or_unreachable_area(self):
        self.ns["reachable"]=lambda x,y:False
        with self.assertRaises(RuntimeError):
            estimate_target(self.ns,[self.frame]*3,self.pose,self.spec)
        with self.assertRaises(RuntimeError):
            estimate_target(self.ns,[np.zeros_like(self.frame)]*3,self.pose,self.spec)


if __name__ == "__main__":
    unittest.main()
