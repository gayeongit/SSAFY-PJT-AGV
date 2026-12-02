import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from hardware import JetankRobot
from scan_diagnostics import ScanDiagnostics


def namespace():
    return dict(cv2=cv2,np=np,CFG={'camera':{'width':320,'height':240}},
                SCAN=dict(min_area=60,min_solidity=.8,left_deg=-60,right_deg=60,
                          tilt=40,settle_s=0,frames=3),PICK={},OBJECT_COLORS={'blue':((100,118),)},
                cube_roi=lambda height:(0,height),
                color_mask=lambda hsv,color:cv2.inRange(hsv,(100,60,60),(118,255,255)))


class DiagnosticsTests(unittest.TestCase):
    def test_lossless_image_runtime_snapshot_and_nonmutation(self):
        with tempfile.TemporaryDirectory() as directory:
            n=namespace();messages=[]
            d=ScanDiagnostics(directory,n,'yellow',['blue'],'clockwise',['left_deg'],messages.append)
            image=np.random.RandomState(31).randint(0,256,(240,320,3)).astype(np.uint8)
            original=image.copy()
            before=[dict(color='blue',x=10,y=10,w=30,h=40,cx=25,cy=30,
                         area=900,solid=.7999,fill=.75,dist=180,why='ragged',ok=False)]
            after=copy.deepcopy(before)
            expected=copy.deepcopy(before)
            d.frame('left_deg',0,image,before,after,-60,40)
            self.assertFalse(d.failed)
            self.assertTrue(np.array_equal(cv2.imread(str(d.path/'left_deg_00.png')),original))
            self.assertTrue(np.array_equal(image,original))
            self.assertEqual(before,expected);self.assertEqual(after,expected)
            n['SCAN']['min_solidity']=.99
            settings=json.loads((d.path/'runtime_settings.json').read_text(encoding='utf-8'))
            self.assertEqual(settings['SCAN']['min_solidity'],.8)
            event=json.loads((d.path/'events.jsonl').read_text(encoding='utf-8').splitlines()[-1])
            self.assertEqual(event['raw_candidates'][0]['why'],'ragged')
            self.assertEqual(event['final_candidates'][0]['solid'],.7999)

    def test_actual_vote_output_and_rejection_counts_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            d=ScanDiagnostics(directory,namespace(),'yellow',['blue'],'clockwise',[],lambda *a:None)
            frames=[[dict(color='blue',ok=False,why='ragged')],
                    [dict(color='blue',ok=True,why='')],[]]
            original=copy.deepcopy(frames)
            d.vote('left_deg',frames,[],[])
            event=json.loads((d.path/'events.jsonl').read_text(encoding='utf-8').splitlines()[-1])
            self.assertEqual(event['details']['blue']['passed_counts'],[0,1,0])
            self.assertEqual(event['details']['blue']['rejected'],{'ragged':1})
            self.assertEqual(event['voted'],[])
            self.assertEqual(frames,original)

    def test_failed_image_write_warns_without_raising(self):
        with tempfile.TemporaryDirectory() as directory:
            messages=[];n=namespace()
            d=ScanDiagnostics(directory,n,'yellow',['blue'],'clockwise',[],messages.append)
            with patch.object(cv2,'imwrite',return_value=False):
                d.frame('left_deg',0,np.zeros((240,320,3),np.uint8),[],[],-60,40)
            self.assertTrue(d.failed)
            self.assertIn('저장 실패',messages[-1])

    def test_pick_uses_same_candidates_and_records_exact_vote_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=JetankRobot(directory);n=namespace();received=[]
            candidate=dict(color='blue',x=90,y=100,w=40,h=40,cx=110,cy=120,
                           area=1200,solid=.9,fill=.75,dist=80,why='',ok=True)
            n['find_cubes']=lambda *a:[copy.deepcopy(candidate)]
            def vote(frames):received.append(copy.deepcopy(frames));return [dict(candidate,votes=3)]
            n['_vote']=vote
            n['move_camera']=lambda pan,tilt:pan
            n['aim_at']=lambda *a:dict(result='aimed',pan=-60,cx=160,bottom_y=180)
            robot.ns=n;robot.cv2=cv2;robot.np=np;robot.settings={'physical_heading':'clockwise'}
            robot.fresh_frame=lambda:np.zeros((240,320,3),np.uint8)
            robot.preview_pose=lambda:dict(pan=-60,tilt=40,width=320,height=240)
            robot.wait=lambda seconds:None;robot.log=lambda *a:None
            robot._pick_once=lambda info:'picked'
            self.assertEqual(robot.pick_any(['blue'],'yellow'),('picked','blue'))
            self.assertEqual(received,[[[candidate],[candidate],[candidate]]])
            events=next(Path(directory).glob('data/scans/*/diagnostics/*/events.jsonl'))
            records=[json.loads(line) for line in events.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len([r for r in records if r['event']=='frame']),3)
            self.assertEqual(records[-1]['event'],'result')
