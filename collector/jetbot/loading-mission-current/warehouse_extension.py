"""Checked open-jaw approach for the rear pocket of the right warehouse."""
from dataclasses import dataclass

from loading_mission import Stop


@dataclass(frozen=True)
class ApproachWaypoint:
    radial_mm: float
    height_mm: float
    radial_window: tuple
    height_window: tuple


def above_first_waypoints():
    """Extend above the object, then lower. Do not stretch from the low pose."""
    return (
        ApproachWaypoint(198., 53., (186., 213.), (31., 66.)),
        ApproachWaypoint(211., 55., (189., 216.), (43., 68.)),
        ApproachWaypoint(211.5, 43., (201., 216.), (38.5, 64.)),
    )


def continuation_allowed(position, waypoint):
    """A partly tracked segment may only continue after measured convergence."""
    radius, height = position
    return (abs(radius - waypoint.radial_mm) <= 3.3
            and abs(height - waypoint.height_mm) <= 5.0
            and waypoint.radial_window[0] <= radius <= waypoint.radial_window[1]
            and waypoint.height_window[0] <= height <= waypoint.height_window[1])


def checked_open_waypoint(bot, waypoint, confirm_floor, event):
    """Run one segment without allowing contact or closing the empty jaws."""
    from loading_motion import solve, tip

    q = bot.guard(force=True)
    aperture = bot.bus.read2(4, 60) & 1023
    if not (969 <= q[0] <= 977 and 615 <= q[4] <= 622 and
            465 <= q[3] <= 479 and aperture < 75 and bot.held is None):
        raise Stop('FAR_OPEN_POSE', '연장 접근에 필요한 열린 집게와 창고 방향을 확인하지 못했습니다.')
    if not confirm_floor(bot.fresh()[1]):
        raise Stop('FAR_FLOOR_UNCERTAIN', '연장 접근 전에 큐브가 바닥에 그대로 있는지 확인하지 못했습니다.')

    goal = solve(bot.model, waypoint.radial_mm, waypoint.height_mm, q[1:3])
    if not all(bot.bounds[j][0] + 20 <= goal[j-2] <= bot.bounds[j][1] - 23 for j in (2, 3)):
        raise Stop('FAR_JOINT_MARGIN', '연장 접근을 위한 관절 여유가 부족합니다.')
    try:
        bot.arm(goal, waypoint.radial_window, waypoint.height_window,
                empty_recovery=True, seat_precision=True)
    except Stop as e:
        actual = tip(bot.model, bot.q()[1:3])
        if e.code != 'ARM_STALLED' or not continuation_allowed(actual, waypoint):
            raise
        event('far_waypoint_partial', expected=(waypoint.radial_mm, waypoint.height_mm), actual=actual)
    frame, image = bot.fresh()
    if not confirm_floor(image):
        raise Stop('FAR_FLOOR_UNCERTAIN', '연장 접근 뒤 큐브의 위치를 다시 확인하지 못했습니다.')
    return frame, image, tip(bot.model, bot.q()[1:3])
