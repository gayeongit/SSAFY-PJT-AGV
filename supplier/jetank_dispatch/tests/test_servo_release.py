from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from hardware import JetankRobot
from server import App


class ServoReleaseTests(unittest.TestCase):
    def setUp(self):
        self.r=JetankRobot('.')
        self.r.cancel=threading.Event()
        self.r.robot=Mock()
        self.r.ns={'_run':{'on':True}}
        self.values={sid:1 for sid in range(1,6)}
        self.calls=[]
        def write(port,sid,address,value):
            self.calls.append((sid,address,value))
            self.values[sid]=value
            return 0,0
        self.packet=SimpleNamespace(
            write1ByteTxRx=Mock(side_effect=write),
            read1ByteTxRx=Mock(side_effect=lambda port,sid,address:(self.values[sid],0,0)),
            read2ByteTxRx=Mock(return_value=(512,0,0)),
            write2ByteTxRx=Mock(return_value=(0,0)))
        self.r.ttl=SimpleNamespace(packetHandler=self.packet,portHandler=object(),COMM_SUCCESS=0,
            ADDR_SCS_TORQUE_ENABLE=40,ADDR_SCS_PRESENT_POSITION=56,ADDR_STS_GOAL_POSITION=42)

    def test_releases_all_five_channels_even_with_cancel_set(self):
        self.r.cancel.set()
        self.r.release_servos()
        self.assertEqual(self.calls,[(sid,40,0) for sid in range(1,6)])
        self.assertTrue(self.r.servos_released)
        self.r.robot.stop.assert_called_once()
        self.assertFalse(self.r.ns['_run']['on'])

    def test_partial_failure_attempts_other_channels_and_reports_failure(self):
        def write(port,sid,address,value):
            self.calls.append(sid)
            if sid==2: return -1,0
            self.values[sid]=value
            return 0,0
        self.packet.write1ByteTxRx.side_effect=write
        with self.assertRaisesRegex(RuntimeError,'2번'):
            self.r.release_servos()
        self.assertEqual(self.calls,[1,2,3,4,5])
        self.assertFalse(self.r.servos_released)

    def test_readback_must_confirm_off(self):
        self.packet.read1ByteTxRx.side_effect=None
        self.packet.read1ByteTxRx.return_value=(1,0,0)
        with self.assertRaisesRegex(RuntimeError,'확인 실패'):
            self.r.release_servos()
        self.assertFalse(self.r.servos_released)

    def test_reenable_holds_actual_position_before_enabling(self):
        self.r.release_servos()
        order=Mock()
        order.attach_mock(self.packet.write2ByteTxRx,'goal')
        order.attach_mock(self.packet.write1ByteTxRx,'torque')
        self.r._servo_torque(True)
        self.assertFalse(self.r.servos_released)
        self.assertEqual(len(order.mock_calls),10)
        for index in range(0,10,2):
            self.assertEqual(order.mock_calls[index][0],'goal')
            self.assertEqual(order.mock_calls[index][1][2:],(42,512))
            self.assertEqual(order.mock_calls[index+1][0],'torque')

    def test_invalid_feedback_never_enables_disabled_servo(self):
        self.values={sid:0 for sid in range(1,6)}
        self.packet.read2ByteTxRx.return_value=(2048,0,0)
        with self.assertRaises(RuntimeError):self.r._servo_torque(True)
        self.packet.write1ByteTxRx.assert_not_called()


class ReleaseControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.app=App(Path(self.temp.name))
        self.c=self.app.controller
        self.c.robot.release_servos=Mock()

    def tearDown(self):
        self.app.store.db.close()
        self.temp.cleanup()

    def test_busy_blocks_release(self):
        self.c.worker=SimpleNamespace(is_alive=lambda:True)
        with self.assertRaises(ValueError):self.c.release_servos()
        self.c.robot.release_servos.assert_not_called()

    def test_carrying_and_inventory_preserved_and_initialization_required(self):
        carrying={'color':'blue','source':'green'}
        self.app.store.change(lambda s:s.update(carrying=carrying))
        before=self.app.store.snapshot()['stations']
        self.c.initialized=self.c.start_confirmed=True
        self.c.release_servos()
        self.assertFalse(self.c.initialized)
        self.assertFalse(self.c.start_confirmed)
        self.assertTrue(self.c.robot.uncertain)
        self.assertEqual(self.app.store.snapshot()['carrying'],carrying)
        self.assertEqual(self.app.store.snapshot()['stations'],before)
