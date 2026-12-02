import copy
from pathlib import Path
import tempfile
import unittest
from server import App
from hardware import JetankRobot
from simulation import CCW


class StartStationTests(unittest.TestCase):
    def test_position_reset_preserves_stock_and_persists(self):
        with tempfile.TemporaryDirectory() as folder:
            app=App(Path(folder))
            before=app.store.snapshot()
            app.controller.set_start_station('yellow')
            state=app.store.snapshot()
            self.assertEqual(state['stations'],before['stations'])
            self.assertEqual(state['mission'],before['mission'])
            self.assertEqual(state['current_station'],'yellow')
            self.assertEqual(state['location_source'],'manual')
            other=App(Path(folder))
            self.assertEqual(other.controller.robot.station,'yellow')

    def test_invalid_busy_or_carrying_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            app=App(Path(folder))
            with self.assertRaises(ValueError):app.controller.set_start_station('bad')
            class Worker:
                def is_alive(self):return True
            app.controller.worker=Worker()
            with self.assertRaises(ValueError):app.controller.set_start_station('blue')
            app.controller.worker=None
            app.store.change(lambda s:s.update(carrying={'color':'green','source':'green'}))
            with self.assertRaises(ValueError):app.controller.set_start_station('blue')

    def test_simulation_next_station_uses_new_origin_in_both_directions(self):
        with tempfile.TemporaryDirectory() as folder:
            app=App(Path(folder))
            robot=app.controller.robot
            robot.wait=lambda seconds:None
            for direction,order in [('counterclockwise',CCW),('clockwise',tuple(reversed(CCW)))]:
                app.controller.set_start_station('green')
                robot.prepare(direction)
                self.assertEqual(robot.next_station(),order[(order.index('green')+1)%6])

    def test_hardware_reset_does_not_move_motors(self):
        with tempfile.TemporaryDirectory() as folder:
            robot=JetankRobot(folder)
            robot.set_start_station('red')
            self.assertEqual(robot.departing,'red')
            self.assertIsNone(robot.robot)
