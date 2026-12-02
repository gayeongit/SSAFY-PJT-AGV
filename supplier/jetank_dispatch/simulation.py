import time

from store import COLORS

# Counterclockwise screen order from the supplied map, starting at red.
CCW = ("red", "yellow", "orange", "green", "purple", "blue")


class SimRobot:
    mode = "simulation"

    def __init__(self):
        self.cancel = None
        self.index = -1
        self.direction = "counterclockwise"
        self.missing = set()
        self.segment = None
        self.station = None

    def location(self):
        segment = self.segment
        if segment:
            if not segment["moving"]:
                return dict(segment)
            return dict(segment, progress=min(1,max(0,(time.monotonic()-segment["started"])/segment["duration"])))
        return dict(station=self.station, moving=False)

    def bind(self, cancel, log):
        self.cancel, self.log = cancel, log

    def preflight(self, settings, destination, direction):
        pass

    def wait(self, seconds):
        if self.cancel.wait(seconds):
            raise InterruptedError("정지")

    def set_start_station(self,station):
        self.station=station
        self.segment=None
        order=CCW if self.direction=="counterclockwise" else tuple(reversed(CCW))
        self.index=order.index(station)

    def prepare(self, direction):
        self.direction = direction
        order = CCW if direction == "counterclockwise" else tuple(reversed(CCW))
        self.index = order.index(self.station) if self.station in order else -1
        self.log("모의 장비 준비")

    def initialize(self, direction):
        self.servos_released = False
        self.prepare(direction)

    def next_station(self):
        order = CCW if self.direction == "counterclockwise" else tuple(reversed(CCW))
        target = order[(self.index + 1) % len(order)]
        self.segment = dict(origin=self.station, target=target, started=time.monotonic(),
                            duration=2.5, moving=True)
        self.wait(2.5)
        self.index = (self.index + 1) % len(order)
        self.station = order[self.index]
        self.segment = None
        return order[self.index]

    def stop_at_station(self):
        pass

    def confirm_road_line(self):
        if self.cancel.is_set():
            raise InterruptedError("정지")

    def finish_pose(self):
        self.confirm_road_line()

    def prepare_loaded_transport(self,settings,direction,carrying,station):
        self.prepare(direction)
        self.confirm_road_line()
        self.uncertain=False

    def pick(self, color, station):
        self.wait(.2)
        return "not_found" if station in self.missing else "picked"

    def pick_any(self, colors, station):
        color = colors[0]
        return self.pick(color, station), color

    def place(self, destination):
        self.wait(.2)
        return True

    def emergency_stop(self):
        if self.segment and self.segment["moving"]:
            self.segment = dict(self.location(),moving=False)

    def clear_load(self):
        self.uncertain = False

    def release_servos(self):
        self.emergency_stop()
        self.servos_released = True


    def camera_jpeg(self):
        return None
