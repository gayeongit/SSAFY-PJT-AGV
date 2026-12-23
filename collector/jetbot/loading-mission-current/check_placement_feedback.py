"""Replay elbow stalls offline with a virtual clock and no motor connection."""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from cube_transfer import PROFILE, TransferRobot
from loading_mission import Slot, Stop
from loading_motion import tip


class PlacementFeedbackTests(unittest.TestCase):
    def test_placement_elbow_maximum_including_run_on(self):
        from loading_motion import placement_elbow_goal,placement_shoulder_lead
        for seating,cap in ((False,13),(True,10)):
            for room in range(16):
                with self.subTest(seating=seating,room=room):
                    allowed=lambda a,g:g[1]+2<=393+room+2
                    step=min(room,cap)
                    result=placement_elbow_goal((650,393),(722,410),allowed,seating=seating)
                    self.assertEqual(result,(650,393+step) if step>=3 else None)
                    for repeat in (False,True):
                        lead=placement_shoulder_lead((650,393),(722,410),allowed,lambda a:True,
                                                     seating=seating,repeat=repeat)
                        self.assertEqual(lead is not None,step>=3)
        self.assertEqual(placement_elbow_goal((650,393),(722,397),lambda a,g:True),(650,397))

    def test_placement_elbow_path_811bf76a0e9c(self):
        for zone in (1,2,3):
            for case in ('run_on','short','paired'):
                with self.subTest(zone=zone,case=case):
                    self.replay_second_hover_stall(Slot(zone,2),case)

    def test_second_hover_stall_a4845b6262ee_restarts_from_measured_pose(self):
        for zone in (1,2,3):
            for case in ('recover','jam','blocked'):
                with self.subTest(zone=zone,case=case):
                    self.replay_second_hover_stall(Slot(zone,2),case)

    def test_placement_timeout_649c0571588d_rejoins_descent(self):
        for zone in (1,2,3):
            for level in (1,2,3):
                with self.subTest(zone=zone,level=level):
                    self.replay_second_hover_stall(Slot(zone,level),'timeout')

    def replay_second_hover_stall(self,slot,case):
        now=[0.]
        events=[]
        commands=[]
        bot=TransferRobot(PROFILE,types.SimpleNamespace(wait=lambda dt:now.__setitem__(0,now[0]+dt)),
                          lambda name,**data:events.append((name,data)),Path('unused'),color='green',slot=slot)
        bot.region=slot
        bot.held=dict(lift_proven=True,tick=399)
        bot.bounds={j:(20,1003) for j in (2,3)}
        at_edge=case in ('run_on','short','paired')
        actual=[642,391] if at_edge else [616,358]
        if case=='timeout':
            actual=[688,404]
        goal=actual.copy()
        def read():
            return (67,*actual,399,635)
        bot._aligned_hover=(slot,(67,608,349,399,635))
        def guard(**kw):
            if case=='timeout':
                if any(n=='placement_descent_resumed' for n,_ in events):
                    actual[:]=goal
                else:
                    actual[:]=goal[0],403
                return read()
            if at_edge:
                if goal==[652,391]:
                    actual[:]=650,393
                elif actual[0]>=650:
                    actual[:]=goal
                return read()
            # First shoulder lead settles one tick short. The elbow then
            # moves five ticks but sticks at 364 until the shoulder moves again.
            if goal[0]>actual[0]:
                actual[0]=625 if goal[0]==626 else goal[0]
            if actual[0]==625:
                actual[1]=min(364,max(359,goal[1]))
            elif actual[0]>625 and case=='recover':
                actual[1]=goal[1]
            return read()
        def command(req):
            goal[:]=req[2],req[3]
            commands.append((tuple(actual),tuple(goal)))
            for s in (actual[0],goal[0]+4 if goal[0]>actual[0] else actual[0]+1):
                for e in (actual[1]-2,goal[1]+2 if goal[1]>actual[1] else actual[1]+1):
                    x,z=tip(bot.model,(s,e))
                    self.assertTrue(105.<=x<=147.8585 and 80.<=z<=133.)
        bot.guard=guard
        bot.q=bot.check_hold=read
        bot.ensure_visible=bot.freeze=Mock()
        bot.bus=types.SimpleNamespace(read2=lambda j,r:392 if (j,r)==(4,42) else 0,write2=Mock())
        bot.executor=types.SimpleNamespace(grouped_arm_goal=command)
        def clip(j,a,g,peer,*_):
            if case=='blocked' and j==2 and g>626:
                return (a,)
            if j==3 and peer==650 and a==393 and case in ('short','paired'):
                return (min(g,398 if case=='short' else 393),)
            return (g,)
        limits=types.SimpleNamespace(clip_arm_goal=clip)
        with patch.dict(sys.modules,{'arm_limits':limits}),patch('loading_motion.time.monotonic',lambda:now[0]):
            def descend():
                return bot.arm_descent(read(),(722,410),(105.,147.8585),(80.,133.),True,False)
            if case in ('recover','timeout') or at_edge:
                descend()
                self.assertIn('arm_descent_verified',[n for n,_ in events])
            else:
                with self.assertRaises(Stop) as stopped:
                    descend()
                self.assertEqual(stopped.exception.code,'ARM_STALLED')
        leads=[d for n,d in events if n=='arm_descent_rebalance_shoulder']
        if case=='timeout':
            recovery=dict(events)['placement_descent_resumed']
            self.assertEqual(recovery['cause'],'feedback_timeout')
            self.assertEqual(recovery['actual'],(698,403))
            self.assertEqual(recovery['discarded_goal'],(698,410))
            self.assertGreater(recovery['goal'][0],698)
            self.assertGreater(recovery['goal'][1],403)
            self.assertIn((recovery['actual'],recovery['goal']),commands)
            return
        if at_edge:
            self.assertNotIn('arm_descent_rebalance_failed',[n for n,_ in events])
            first=next(goal for actual,goal in commands if actual==(650,393))
            if case=='paired':
                self.assertGreater(first[0],650)
                self.assertEqual(first[1],393)
            else:
                self.assertEqual(first,(650,404 if case=='run_on' else 398))
            return
        self.assertEqual(len(leads),1 if case=='blocked' else 2)
        if case=='blocked':
            self.assertLessEqual(max(g[0] for _,g in commands),626)
            return
        self.assertEqual(leads[1]['actual'],(625,364))
        self.assertEqual(leads[1]['previous_command'],(625,372))
        self.assertEqual(leads[1]['goal'],(631,364))
        self.assertIn(((631,364),(631,377)),commands)
        self.assertNotIn('arm_descent_refresh',[n for n,_ in events])
