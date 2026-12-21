# -*- coding: utf-8 -*-
"""가짜 SCSCtrl.TTLServo: 실제 JETANK 라이브러리와 같은 함수 이름·반환 형식.
역기구학(planeLinkageReverse/limitCheck)은 JETANK servoInt.py 와 같은 계산을 쓴다."""
import numpy as np
import simworld

linkageLenA = 90
linkageLenB = 160
servoNumCtrl = [0, 1]
servoDirection = [1, -1]
servoInputRange = 850
servoAngleRange = 180
servoInit = [None, 512, 512, 512, 512, 512]

ADDR_SCS_TORQUE_ENABLE = 40
ADDR_STS_GOAL_ACC = 41
ADDR_STS_GOAL_POSITION = 42
ADDR_STS_GOAL_SPEED = 46
ADDR_SCS_PRESENT_POSITION = 56
COMM_SUCCESS = 0
COMM_TX_FAIL = -1001


def SCS_LOWORD(value):
    return value & 0xFFFF


def SCS_HIWORD(value):
    return (value >> 16) & 0xFFFF


def _w():
    return simworld.get_world()


class _Port(object):
    def openPort(self):
        return True

    def setBaudRate(self, rate):
        return True

    def closePort(self):
        pass


class _Packet(object):
    def _servo(self, sid):
        return _w().servos[sid]

    def read4ByteTxRx(self, port, sid, addr):
        w = _w()
        with w.lock:
            return int(round(self._servo(sid).raw)) & 0xFFFF, COMM_SUCCESS, 0

    def read2ByteTxRx(self, port, sid, addr):
        w = _w()
        with w.lock:
            s = self._servo(sid)
            if addr == ADDR_STS_GOAL_POSITION:
                return int(round(s.goal)), COMM_SUCCESS, 0
            return int(round(s.raw)), COMM_SUCCESS, 0

    def read1ByteTxRx(self, port, sid, addr):
        w = _w()
        with w.lock:
            if addr == ADDR_SCS_TORQUE_ENABLE:
                return int(self._servo(sid).torque), COMM_SUCCESS, 0
            return 0, COMM_SUCCESS, 0

    def write1ByteTxRx(self, port, sid, addr, value):
        w = _w()
        with w.lock:
            if addr == ADDR_SCS_TORQUE_ENABLE:
                self._servo(sid).torque = int(value)
        return COMM_SUCCESS, 0

    def write2ByteTxRx(self, port, sid, addr, value):
        w = _w()
        if addr == ADDR_STS_GOAL_POSITION:
            _goal(sid, value)
        return COMM_SUCCESS, 0

    def getTxRxResult(self, comm):
        return 'ok' if comm == COMM_SUCCESS else 'fail'

    def getRxPacketError(self, err):
        return ''


portHandler = _Port()
packetHandler = _Packet()


def _goal(sid, raw):
    w = _w()
    raw = max(0, min(1023, int(raw)))
    if sid == 4:
        w.gripper_goal(raw)
        return
    with w.lock:
        s = w.servos[sid]
        s.start = s.raw
        s.goal = float(raw)


def syncCtrl(ID_List, Speed_List, Goal_List):
    for sid, goal in zip(ID_List, Goal_List):
        _goal(sid, goal)


def returnOffset(ServoNum, AngleInput, DirectionDebug):
    return servoInit[ServoNum] + int((servoInputRange / servoAngleRange) * AngleInput * DirectionDebug)


def servoAngleCtrl(ServoNum, AngleInput, DirectionDebug, SpeedInput):
    offset = returnOffset(ServoNum, AngleInput, DirectionDebug)
    _goal(ServoNum, offset)
    return offset


def infoSingleGet(SCID):
    return int(round(_w().servos[SCID].raw))


def servoStop(servoNum):
    w = _w()
    with w.lock:
        s = w.servos[servoNum]
        if servoNum in (2, 3):
            # 팔은 지금 위치에서 멈춘 것으로 본다
            w.arm_from = w.arm_to = w.arm_now()
        s.goal = s.raw


def stopServo(servoNumInput):
    servoStop(servoNumInput)


def limitCheck(posInput, circlePos, circleLen, outline):
    circleRx = posInput[0] - circlePos[0]
    circleRy = posInput[1] - circlePos[1]
    realPosSquare = circleRx * circleRx + circleRy * circleRy
    shortRadiusSquare = np.square(circleLen[1] - circleLen[0])
    longRadiusSquare = np.square(circleLen[1] + circleLen[0])
    if shortRadiusSquare <= realPosSquare <= longRadiusSquare:
        return posInput[0], posInput[1]
    # 범위 밖이면 원 위로 끌어당김 (원본과 같은 방향)
    r = np.sqrt(realPosSquare) or 1e-6
    target = np.sqrt(shortRadiusSquare) + outline if realPosSquare < shortRadiusSquare else np.sqrt(longRadiusSquare) - outline
    return circlePos[0] + circleRx / r * target, circlePos[1] + circleRy / r * target


def planeLinkageReverse(linkageLen, linkageEnDe, servoNum, debugPos, goalPos):
    goalPos[0] = goalPos[0] + debugPos[0]
    goalPos[1] = goalPos[1] + debugPos[1]
    AngleEnD = np.arctan(linkageEnDe / linkageLen[1]) * 180 / np.pi
    linkageLenREAL = np.sqrt(((linkageLen[1] * linkageLen[1]) + (linkageEnDe * linkageEnDe)))
    goalPos[0], goalPos[1] = limitCheck(goalPos, debugPos, [linkageLen[0], linkageLenREAL], 0.00001)
    if goalPos[0] < 0:
        goalPos[0] = -goalPos[0]
        mGenOut = linkageLenREAL * linkageLenREAL - linkageLen[0] * linkageLen[0] - goalPos[0] * goalPos[0] - goalPos[1] * goalPos[1]
        nGenOut = mGenOut / (2 * linkageLen[0])
        angleGenA = np.arctan(goalPos[1] / goalPos[0]) + np.arcsin(nGenOut / np.sqrt(goalPos[0] * goalPos[0] + goalPos[1] * goalPos[1]))
        angleGenB = np.arcsin((goalPos[1] - linkageLen[0] * np.cos(angleGenA)) / linkageLenREAL) - angleGenA
        angleGenA = 90 - angleGenA * 180 / np.pi
        angleGenB = angleGenB * 180 / np.pi
        return [angleGenA * servoDirection[servoNumCtrl[0]], (angleGenB + AngleEnD) * servoDirection[servoNumCtrl[1]], 0, 0, 0]
    elif goalPos[0] == 0:
        angleGenA = np.arccos((linkageLen[0] * linkageLen[0] + goalPos[1] * goalPos[1] - linkageLenREAL * linkageLenREAL) / (2 * linkageLen[0] * goalPos[1]))
        cGenOut = np.tan(angleGenA) * linkageLen[0]
        dGenOut = goalPos[1] - (linkageLen[0] / np.cos(angleGenA))
        angleGenB = np.arccos((cGenOut * cGenOut + linkageLenREAL * linkageLenREAL - dGenOut * dGenOut) / (2 * cGenOut * linkageLenREAL))
        angleGenA = -angleGenA * 180 / np.pi + 90
        angleGenB = -angleGenB * 180 / np.pi
        return [angleGenA * servoDirection[servoNumCtrl[0]], (angleGenB + AngleEnD) * servoDirection[servoNumCtrl[1]], 0, 0, 0]
    else:
        sqrtGenOut = np.sqrt(goalPos[0] * goalPos[0] + goalPos[1] * goalPos[1])
        nGenOut = (linkageLen[0] * linkageLen[0] + goalPos[0] * goalPos[0] + goalPos[1] * goalPos[1] - linkageLenREAL * linkageLenREAL) / (2 * linkageLen[0] * sqrtGenOut)
        angleA = np.arccos(nGenOut) * 180 / np.pi
        angleB = np.arctan(goalPos[1] / goalPos[0]) * 180 / np.pi
        angleGenA = angleB - angleA
        mGenOut = (linkageLen[0] * linkageLen[0] + linkageLenREAL * linkageLenREAL - goalPos[0] * goalPos[0] - goalPos[1] * goalPos[1]) / (2 * linkageLen[0] * linkageLenREAL)
        angleGenB = np.arccos(mGenOut) * 180 / np.pi - 90
        return [angleGenA * servoDirection[servoNumCtrl[0]], (angleGenB + AngleEnD) * servoDirection[servoNumCtrl[1]], 0, 0, 0]


def xyInput(xInput, yInput):
    ang = planeLinkageReverse([linkageLenA, linkageLenB], 0, servoNumCtrl, [0, 0], [xInput, -yInput])
    raw2 = returnOffset(2, ang[0] + 90, 1)
    raw3 = returnOffset(3, ang[1], -1)
    _w().arm_command(xInput, yInput, raw2, raw3)
    return [ang[0], ang[1]]


def xyInputSmooth(xInput, yInput, dt):
    return xyInput(xInput, yInput)


def portClose():
    pass
