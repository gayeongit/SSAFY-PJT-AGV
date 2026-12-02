# -*- coding: utf-8 -*-
"""가짜 jetbot 모듈: 바퀴 명령과 카메라를 가상 세계(simworld)에 연결."""
import cv2
import simworld


def bgr8_to_jpeg(value, quality=75):
    return bytes(cv2.imencode('.jpg', value, [int(cv2.IMWRITE_JPEG_QUALITY), quality])[1])


class Robot(object):
    def __init__(self, *args, **kwargs):
        self.world = simworld.get_world()

    def set_motors(self, left_speed, right_speed):
        w = self.world
        with w.lock:
            w.left = max(-1.0, min(1.0, float(left_speed)))
            w.right = max(-1.0, min(1.0, float(right_speed)))

    def stop(self):
        self.set_motors(0, 0)

    def forward(self, speed=1.0, duration=None):
        self.set_motors(speed, speed)

    def backward(self, speed=1.0):
        self.set_motors(-speed, -speed)

    def left(self, speed=1.0):
        self.set_motors(-speed, speed)

    def right(self, speed=1.0):
        self.set_motors(speed, -speed)


class Camera(object):
    _instance = None

    @classmethod
    def instance(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = cls(*args, **kwargs)
        return cls._instance

    def __init__(self, width=320, height=240, **kwargs):
        self.world = simworld.get_world()
        self.width, self.height = width, height

    @property
    def value(self):
        return self.world.frame

    def observe(self, callback, names='value'):
        self.world.observers.append(callback)

    def unobserve(self, callback, names='value'):
        try:
            self.world.observers.remove(callback)
        except ValueError:
            pass

    def unobserve_all(self):
        self.world.observers[:] = []

    def stop(self):
        pass

    def start(self):
        pass
