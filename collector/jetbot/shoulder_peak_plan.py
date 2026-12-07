"""Find the highest modeled gripper position with only the shoulder moving."""
import math

from grasp_hardware import angle


def plan_peak(model, shoulder_tick, elbow_tick, min_tick, max_tick):
    """Check every encoder step reachable from the start within the supplied bounds."""
    for tick in (shoulder_tick, elbow_tick, min_tick, max_tick):
        if type(tick) is not int or not 0 <= tick <= 1023:
            raise ValueError('Expected integer servo positions in [0, 1023]')
    if not min_tick <= shoulder_tick <= max_tick:
        raise ValueError('Starting shoulder position is outside the supplied bounds')

    elbow_deg = angle(elbow_tick)

    def height_at(tick):
        tip = model.check_pose([angle(tick), elbow_deg])
        height = float(tip[2])
        if not math.isfinite(height):
            raise ValueError('Model returned a nonfinite tip height')
        return height

    start_height = height_at(shoulder_tick)
    best_tick, best_height = shoulder_tick, start_height
    for direction, limit in ((-1, min_tick), (1, max_tick)):
        for tick in range(shoulder_tick + direction, limit + direction, direction):
            try:
                height = height_at(tick)
            except ValueError as error:
                if str(error) not in ('JOINT_LIMITS', 'NEAR_SINGULARITY',
                                      'FLOOR_CLEARANCE', 'MODEL_OBSTACLE_CLEARANCE'):
                    raise
                break
            if (height > best_height or
                    (height == best_height and abs(tick - shoulder_tick) < abs(best_tick - shoulder_tick))):
                best_tick, best_height = tick, height

    return {'start_tick': shoulder_tick, 'elbow_tick': elbow_tick, 'target_tick': best_tick,
            'start_z_mm': start_height, 'target_z_mm': best_height,
            'rise_mm': best_height - start_height}
