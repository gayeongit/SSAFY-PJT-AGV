"""Warehouse pickup must not depend on a visible cube during rise or redrive."""
from pathlib import Path
from threading import Event
from unittest import TestCase
from unittest.mock import Mock
from cube_transfer import TransferRobot, PROFILE
from loading_mission import Slot, Stop


class EncoderLiftTests(TestCase):
    def make_robot(self, color='green', zone=2, level=2):
        r=TransferRobot(PROFILE,Event(),Mock(),Path('unused'),color=color,slot=Slot(zone,level))
        r.region='warehouse'
        r.continuous_warehouse_transfer=True
        r.pose=(939,860,562,398,626)
        r.held=dict(tick=398,source='warehouse',close_confirmed=True,warehouse_lift_pending=True,
                    continuous_transfer_route=True,contact=(164.15,48.29))
        r.q=lambda:r.pose
        r.guard=lambda **kw:r.pose
        r.bus=Mock()
        r.bus.read2=lambda j,a:{(4,42):392,(4,60):92,(2,42):844,(3,42):562}[j,a]
        for name in ('transport_cube_edge','measured_view','fresh','reacquire_warehouse_carry_view'):
            setattr(r,name,Mock(side_effect=AssertionError(name)))
        r.restore_loaded_clearance=lambda q,phase:q
        r.axis=lambda j,v,*args:setattr(r,'pose',r.pose[:4]+(v,))
        return r

    def test_rise_redrive_and_camera_handoff(self):
        for color in ('red','green','blue'):
            for zone in (1,2,3):
                for level in (1,2,3):
                    with self.subTest(color=color,zone=zone,level=level):
                        r=self.make_robot(color,zone,level)
                        calls=[]
                        def arm(target,*args,**kw):
                            calls.append(target)
                            if len(calls)==1:
                                self.assertEqual(r.stationary_transport_feedback(
                                    (860,562),(844,562),(939,398,626),measure_edge=True),((860,562),None))
                                self.assertIsNone(r.ensure_visible(False))
                                raise Stop('ARM_STALLED','simulated stalled shoulder')
                            r.pose=(939,*target,398,626)
                        r.arm=arm
                        r.raise_for_transport(r.held)
                        self.assertFalse(r._encoder_lift)
                        self.assertTrue(r.held['lift_proven'])
                        self.assertEqual(tuple(r.p['high']),r.held['carry_arm'])
                        self.assertTrue(any(c.args[0]=='lift_verified' and c.kwargs['cargo_visual_checked'] is False
                                            for c in r.emit.call_args_list))

    def test_abort_restores_checks(self):
        r=self.make_robot()
        r.guard=Mock(side_effect=Stop('CANCELLED','test'))
        with self.assertRaises(Stop) as result:
            r.raise_for_transport(r.held)
        self.assertEqual(result.exception.code,'CANCELLED')
        self.assertFalse(r._encoder_lift)
        self.assertFalse(r.held.get('lift_proven'))
        with self.assertRaisesRegex(AssertionError,'transport_cube_edge'):
            r.stationary_transport_feedback((860,562),(844,562),(939,398,626),measure_edge=True)
