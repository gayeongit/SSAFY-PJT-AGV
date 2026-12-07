"""Conservative, stateless dark-tape detection on a light floor.

Anchor steering to tape in the bottom 78--99% of the image. When local geometry
is ambiguous, trace connected tape edges through the wider camera view to
distinguish competing strips and lateral exits. The caller handles stale or
missing frames. This module estimates the track and does not detect obstacles.
"""
import math

import cv2
import numpy as np


def detect_line(frame):
    """Return JSON-safe line geometry; positive ``error`` means steer right.

    ``points`` run from far to near. ``roi`` uses full-frame pixel coordinates.
    Trace near to far so a target requires a continuous stem near the wheels.
    A fork at the farthest sample can be ignored while that stem is clear.
    A supported closer fork remains undetected by default and can provide
    ``fork_choices`` in camera-left/right order for an explicit route choice.
    ``fork_recommendation`` is present when one arm clearly continues the
    incoming tape with less change in heading.
    ``fork_continuations`` can support an already selected fork after it loses
    its shared stem. It does not establish a branch choice by itself.
    ``track_candidates`` contains locally connected lower-image tracks when
    the full contour could not be resolved.
    ``context_points`` are optional whole-camera observations used to resolve
    competing tracks. Only the local ``points`` are used for steering.
    ``turn_hint`` is -1 or +1 for a verified lateral continuation of the
    near strip where the ordinary row trace cannot follow the turn.
    ``turn_row`` locates the start of its lateral tangent in image pixels.
    ``lateral_error`` is near offset in half-frame widths. ``heading`` is the
    forward angle normalized by 90 degrees, positive for a rightward path.
    ``curvature`` is the normalized heading change, a pixel-space bend cue.
    ``confidence`` is width consistency, not a probability.
    """
    result = dict(found=False, error=None, lateral_error=None, heading=None,
                  curvature=None, points=[], roi=None,
                  reason='카메라 영상 없음', confidence=0.0)
    if (frame is None or not isinstance(frame, np.ndarray) or
            frame.ndim != 3 or frame.shape[2] != 3 or
            frame.shape[0] < 60 or frame.shape[1] < 80):
        return result
    height, width = frame.shape[:2]
    top, bottom = int(height * 0.78), int(height * 0.99)
    crop = frame[top:bottom]
    roi_height = bottom - top
    result['roi'] = dict(x=0, y=top, width=int(width), height=int(roi_height))
    blurred = cv2.GaussianBlur(crop, (5, 5), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    floor_light = float(np.percentile(gray, 80))
    if floor_light < 95:
        result['reason'] = '밝은 바닥과 어두운 선이 필요합니다'
        return result
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(30, min(110, floor_light - 45, otsu + 8))
    saturation = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)[:, :, 1]
    mask = _tape_mask(gray, saturation, threshold)
    min_width, max_width = max(3, width * 0.006), width * 0.17
    sample_rows = np.linspace(roi_height * 0.12, roi_height * 0.88, 9).astype(int)
    if np.count_nonzero(mask) > mask.size * 0.35:
        colored = _trace_colored_floor(frame, gray, saturation, threshold, sample_rows,
                                       result['roi'], min_width, max_width)
        if colored is not None:
            return colored
        if floor_light >= 170 and threshold >= 75:
            curve = _trace_shadowed_turn(frame, gray, saturation, threshold, sample_rows,
                                         result['roi'], min_width, max_width)
            if curve is not None:
                return curve
        result['reason'] = '어두운 영역이 너무 넓습니다'
        return result

    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    candidates = []
    compact_tracks = []
    ambiguous = 0
    forks = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < width * roi_height * 0.003:
            continue
        _, y, _, box_height = cv2.boundingRect(contour)
        if box_height < roi_height * 0.78:
            continue
        if y > sample_rows[0] or y + box_height <= sample_rows[-1]:
            continue
        short_side, long_side = sorted(cv2.minAreaRect(contour)[1])
        if short_side < 2:
            continue
        compact = long_side / short_side < 1.8
        # A wide tape can appear square when cropped by the shallow ROI.
        if compact and (y > 1 or y + box_height < roi_height - 1):
            continue
        # The exterior contour can enclose white floor between two arms.
        # Sample only the dark component that belongs to the contour.
        start_x, start_y = contour[0, 0]
        component = labels == labels[start_y, start_x]
        centers, widths, rows = [], [], []
        fork_rows = []
        fork_centers = [[], []]
        fork_widths = [[], []]
        valid = True
        split_seen = False
        clear_edges = 0
        for row in sample_rows[::-1]:
            # Seven lower rows already identify both outgoing tracks. A
            # crossing or join at the top of the crop can wait until nearer.
            optional_far_row = row <= sample_rows[1] and len(fork_rows) >= 7
            pixels = np.flatnonzero(component[row])
            if not len(pixels) or pixels[0] < 2 or pixels[-1] >= width - 2:
                if optional_far_row:
                    continue
                valid = False
                break
            gaps = np.flatnonzero(np.diff(pixels) > 2)
            if gaps.size:
                if compact:
                    valid = False
                    break
                # Measure each arm separately. The gap is not tape width.
                arms = np.split(pixels, gaps + 1)
                arm_widths = [int(arm[-1] - arm[0] + 1) for arm in arms]
                valid_widths = all(min_width <= span <= max_width for span in arm_widths)
                if optional_far_row and (len(arms) != 2 or not valid_widths):
                    continue
                if not valid_widths:
                    valid = False
                    break
                if row == sample_rows[0] and len(arms) == 2 and not split_seen:
                    continue
                if not split_seen:
                    ambiguous += 1
                    split_seen = True
                if len(arms) != 2:
                    valid = False
                    break
                arm_centers = [float(np.mean(arm)) for arm in arms]
                if any(abs(center - (track[-1] if track else centers[-1])) > width * 0.12
                       for center, track in zip(arm_centers, fork_centers) if track or centers):
                    if optional_far_row:
                        continue
                    valid = False
                    break
                fork_rows.append(row)
                for index, center in enumerate(arm_centers):
                    fork_centers[index].append(center)
                    fork_widths[index].append(arm_widths[index])
                continue
            if split_seen:
                if optional_far_row:
                    continue
                # An early merge is too close to verify the outgoing tracks.
                valid = False
                break
            span = int(pixels[-1] - pixels[0] + 1)
            if not min_width <= span <= max_width:
                valid = False
                break
            center = float(np.mean(pixels))
            if centers and abs(center - centers[-1]) > width * 0.12:
                valid = False
                break
            if compact and _has_light_edges(gray[row], pixels[0], pixels[-1]):
                clear_edges += 1
            centers.append(center)
            widths.append(span)
            rows.append(row)
        if not valid:
            continue
        if fork_rows:
            if len(fork_rows) >= 2:
                # The last shared row includes the opening of both arms and
                # can be wider than a strip of tape. It still has to pass the
                # span and continuity checks above.
                tape_widths = [widths[:-1] + arm_widths for arm_widths in fork_widths]
                tracks = [(centers + arm_centers, widths + arm_widths, rows + fork_rows)
                          for arm_centers, arm_widths in zip(fork_centers, fork_widths)]
                if all(max(spans) / float(min(spans)) <= 2.8 for spans in tape_widths):
                    forks.append((tracks, len(rows)))
            continue
        if max(widths) / float(min(widths)) > 2.8:
            continue
        track = (centers, widths, rows)
        if compact:
            if clear_edges < len(sample_rows) - 2:
                continue
            if sum(widths[:3]) < 1.08 * sum(widths[-3:]):
                compact_tracks.append(track)
                continue
        candidates.append(track)

    if not ambiguous and not candidates and len(compact_tracks) == 1:
        # A short view can make a continuous tape seem untapered. Require
        # the same opposed edges farther into view before using it to steer.
        roi = result['roi']
        verified = _trace_extended_tape(frame, roi, sample_rows, threshold, min_width,
                                        max_width, far_support_y=top - roi_height // 4)
        if len(verified) == 1:
            centers, widths, rows = compact_tracks[0]
            extended_columns = {point['y']: point['x'] for point in verified[0]['points']}
            if all(row + top in extended_columns
                   and abs(center - extended_columns[row + top]) <= max(3, span * 0.12)
                   for center, span, row in zip(centers, widths, rows)):
                return _line_geometry(compact_tracks[0], roi, '넓은 화면에서 이어지는 검은 선 감지')

    competing_contours = len(candidates) > 1
    edge_support = [_has_tape_edge_support(gray, track) for track in candidates]
    if competing_contours and any(edge_support) and not ambiguous:
        route = _prefer_full_view_track(frame, result['roi'], threshold, candidates, edge_support)
        if route is not None:
            return route
    candidates = [track for track, supported in zip(candidates, edge_support) if supported]
    if competing_contours and len(candidates) == 1 and not ambiguous:
        # A cast shadow can outlast the short steering crop. Corroborate the
        # sharper strip through the lower half of the full camera image.
        tracks = _trace_extended_tape(frame, result['roi'], sample_rows, threshold,
                                      min_width, max_width, extension=roi_height * 3 // 2,
                                      far_support_y=int(height * 0.62))
        if (len(tracks) == 1
                and abs(tracks[0]['points'][-1]['x'] - candidates[0][0][0]) <= width * 0.025):
            return tracks[0]
        result['reason'] = '넓은 화면에서 이어지는 선을 다시 확인하는 중입니다'
        _add_near_tracks(result, labels, gray, sample_rows, min_width, max_width)
        return result

    if ambiguous:
        result['reason'] = '갈림길에서 진행 방향을 정할 수 없습니다'
        if ambiguous == 1 and len(forks) == 1 and not candidates:
            tracks, stem_samples = forks[0]
            paths = _branch_paths(tracks, result['roi'])
            if stem_samples >= 3:
                result['fork_choices'] = paths
                recommendation = _fork_recommendation(tracks, stem_samples)
            else:
                recommendation = None
                # When the junction is already under the camera, support a
                # fresh start only along a tape reaching the robot's center.
                centered = [side for side, path in paths.items()
                            if abs(path['lateral_error']) <= 0.35]
                if stem_samples == 0 and len(tracks[0][2]) >= 7 and centered:
                    result['fork_choices'] = paths
                    if len(centered) == 1:
                        recommendation = centered[0]
                    else:
                        left, right = (abs(paths[side]['lateral_error']) for side in ('left', 'right'))
                        if abs(left - right) >= 0.10:
                            recommendation = 'left' if left < right else 'right'
                else:
                    result['fork_continuations'] = paths
            if recommendation is not None:
                result['fork_recommendation'] = recommendation
        if 'fork_choices' not in result:
            near_tracks = _add_near_tracks(result, labels, gray, sample_rows, min_width, max_width)
            if ambiguous == 1 and not candidates and not forks:
                if len(near_tracks) == 1:
                    curve = _verify_lateral_turn(frame, result['roi'], threshold, near_tracks[0])
                    if curve is not None:
                        return curve
                colored = _trace_colored_floor(frame, gray, saturation, threshold, sample_rows,
                                               result['roi'], min_width, max_width)
                if colored is not None:
                    return colored
        if candidates or forks or 'track_candidates' in result:
            return result
    if not candidates:
        if not ambiguous:
            result['reason'] = '연속된 어두운 선을 찾지 못했습니다'
            near_tracks = _add_near_tracks(result, labels, gray, sample_rows, min_width, max_width)
            colored = _trace_colored_floor(frame, gray, saturation, threshold, sample_rows,
                                           result['roi'], min_width, max_width)
            if colored is not None:
                return colored
            if len(near_tracks) == 1:
                curve = _verify_lateral_turn(frame, result['roi'], threshold, near_tracks[0])
                if curve is not None:
                    return curve
        if 'track_candidates' not in result and threshold >= 75:
            tracks = _trace_shadowed_tape(gray, saturation, threshold - 30, sample_rows,
                                         result['roi'], min_width, max_width)
            if len(tracks) == 1:
                return tracks[0]
            if not tracks and floor_light >= 170:
                curve = _trace_shadowed_turn(frame, gray, saturation, threshold, sample_rows,
                                             result['roi'], min_width, max_width)
                if curve is not None:
                    return curve
                tracks = _trace_extended_tape(frame, result['roi'], sample_rows,
                                             min(128, threshold + 18), min_width, max_width)
                if len(tracks) == 1:
                    return tracks[0]
        return result
    if len(candidates) != 1:
        result['reason'] = '선이 여러 개여서 방향을 정할 수 없습니다'
        if len(candidates) == 2:
            tracks = sorted(candidates, key=lambda track: track[0][0])
            left, right = [dict(zip(rows, centers)) for centers, _, rows in tracks]
            common_rows = left.keys() & right.keys()
            if len(common_rows) >= 5 and all(right[row] > left[row] for row in common_rows):
                result['fork_continuations'] = _branch_paths(tracks, result['roi'])
        _add_near_tracks(result, labels, gray, sample_rows, min_width, max_width)
        return result
    return _line_geometry(candidates[0], result['roi'], '어두운 선 감지')


def _tape_mask(gray, saturation, threshold, saturation_limit=110):
    mask = cv2.inRange(gray, 0, int(threshold))
    # Saturated blue/green objects may look dark in grayscale but are not black
    # tape. Mild illumination color casts are still allowed.
    mask[saturation > saturation_limit] = 0
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _branch_paths(tracks, roi):
    return {
        side: _line_geometry(track, roi, reason)
        for side, track, reason in zip(
            ('left', 'right'), tracks, ('갈림길 왼쪽 선 감지', '갈림길 오른쪽 선 감지'))
    }


def _add_near_tracks(result, labels, gray, sample_rows, min_width, max_width):
    """Keep only independently supported paths anchored at the nearest row."""
    roi = result['roi']
    tracks = _trace_near_tracks(labels, sample_rows, roi, min_width, max_width, 5)
    tracks = [track for track in tracks if _has_tape_edge_support(gray, track)]
    if not tracks:
        # A steep camera pitch makes the tape appear wider. Accept that case
        # only with one strongly contrasted strip over most of the crop.
        wide = _trace_near_tracks(labels, sample_rows, roi, min_width, roi['width'] * 0.21, 7, gray)
        if len(wide) == 1:
            tracks = wide
    if 1 <= len(tracks) <= 2:
        result['track_candidates'] = [_line_geometry(track, roi, '바퀴 앞 연속된 검은 선 감지')
                                      for track in tracks]
    return tracks


def _trace_near_tracks(labels, sample_rows, roi, min_width, max_width, min_rows, gray=None):
    width = roi['width']
    image_center = (width - 1) / 2.0
    rows = sample_rows[::-1]
    runs_by_row = []
    for row in rows:
        pixels = np.flatnonzero(labels[row])
        runs = []
        if pixels.size:
            breaks = np.flatnonzero((np.diff(pixels) > 2)
                                    | (np.diff(labels[row, pixels]) != 0))
            for part in np.split(pixels, breaks + 1):
                start, end = int(part[0]), int(part[-1])
                span = end - start + 1
                if (start >= 2 and end < width - 2 and min_width <= span <= max_width
                        and (gray is None or _has_light_edges(gray[row], start, end))):
                    runs.append((float(np.mean(part)), span, labels[row, start]))
        runs_by_row.append(runs)

    tracks = []
    for near in runs_by_row[0]:
        # Only paths near the robot's center are useful when the wider view
        # cannot distinguish a fork or a separate tape run.
        if abs(near[0] - image_center) > width * 0.23:
            continue
        centers, widths = [near[0]], [near[1]]
        for index, runs in enumerate(runs_by_row[1:], 1):
            matching = [run for run in runs if run[2] == near[2]
                        and abs(run[0] - centers[-1]) <= width * 0.12
                        and max(run[1], widths[-1]) <= 2.0 * min(run[1], widths[-1])
                        and _black_bridge(labels, rows[index - 1], rows[index],
                                          centers[-1], run[0], near[2],
                                          min(run[1], widths[-1]) / 2.0)]
            if len(matching) != 1:
                break
            center, span, _ = matching[0]
            if max(max(widths), span) > 2.8 * min(min(widths), span):
                break
            centers.append(center)
            widths.append(span)
        if len(centers) >= min_rows:
            tracks.append((centers, widths, rows[:len(centers)]))
    return tracks


def _trace_shadowed_tape(gray, saturation, threshold, sample_rows, roi, min_width, max_width):
    """Recover a full strip when a cast shadow merges into the ordinary mask."""
    mask = _tape_mask(gray, saturation, threshold)
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    tracks = _trace_near_tracks(labels, sample_rows, roi, min_width, max_width, len(sample_rows))
    confirmed = []
    for centers, widths, rows in tracks:
        if min(widths) < 0.75 * max(widths):
            continue
        edges = []
        for center, row in zip(centers, rows):
            column = int(round(center))
            label = labels[row, column]
            pixels = np.flatnonzero(labels[row] == label) if label else []
            edges.append(len(pixels) > 0 and _has_light_edges(gray[row], pixels[0], pixels[-1]))
        # Both ends must have visible tape edges. A short middle stretch can
        # lose contrast where a shadow crosses the strip.
        if sum(edges) >= 6 and sum(edges[:3]) >= 2 and sum(edges[-3:]) >= 2:
            confirmed.append(_line_geometry((centers, widths, rows), roi, '그림자 사이 연속된 검은 선 감지'))
    return confirmed


def _trace_colored_floor(frame, gray, saturation, threshold, sample_rows, roi, min_width, max_width):
    """Verify a neutral tape strip against the chromatic floor around it."""
    if np.count_nonzero(saturation >= 85) < saturation.size * 0.10:
        return None
    width = roi['width']
    observed = []
    for saturation_limit in (80, 72, 64):
        mask = _tape_mask(gray, saturation, threshold, saturation_limit)
        if np.count_nonzero(mask) > mask.size * 0.35:
            continue
        _, labels = cv2.connectedComponents(mask, connectivity=8)
        tracks = _trace_near_tracks(labels, sample_rows, roi, min_width, max_width, 5)
        tracks = [track for track in tracks if _colored_edge_support(gray, saturation, track)]
        if len(tracks) != 1:
            continue
        centers, widths, rows = tracks[0]
        if min(widths[:5]) < 0.70 * max(widths[:5]) or np.max(abs(np.diff(centers))) > width * 0.065:
            continue
        for other in observed:
            shared = min(len(centers), len(other[0]))
            if np.max(abs(np.subtract(centers[:shared], other[0][:shared]))) <= width * 0.018:
                track = max((tracks[0], other), key=lambda item: len(item[2]))
                result = _line_geometry(track, roi, '색이 있는 바닥에서 이어지는 검은 선 감지')
                spans = track[1]
                straight_support = len(spans) >= 7 and min(spans) >= max(width * 0.03, 0.72 * max(spans))
                if not straight_support or result['curvature'] >= 0.17:
                    curve = _verify_lateral_turn(frame, roi, threshold, track,
                                                 saturation_limit=saturation_limit)
                    if curve is not None:
                        return curve
                if straight_support:
                    return result
        observed.append(tracks[0])
    return None


def _colored_edge_support(gray, saturation, track):
    width = gray.shape[1]
    margin = max(3, int(round(width * 0.015)))
    paired = []
    colored_rows = 0
    for center, span, row in zip(*track):
        start = int(round(center - (span - 1) / 2.0))
        end = start + span - 1
        if start < margin + 3 or end + margin + 4 > width:
            return False
        core = slice(int(round(center - span * 0.22)), int(round(center + span * 0.22)) + 1)
        core_light = float(np.median(gray[row, core]))
        core_saturation = float(np.median(saturation[row, core]))
        supports = []
        chromatic = []
        for side in (slice(start - margin - 3, start - 3), slice(end + 3, end + 3 + margin)):
            contrast = float(np.median(gray[row, side])) - core_light
            color_delta = float(np.median(saturation[row, side])) - core_saturation
            color_edge = contrast >= 12 and color_delta >= 33
            supports.append(contrast >= 42 or color_edge)
            chromatic.append(color_edge)
        paired.append(all(supports))
        colored_rows += any(chromatic)
    return (sum(paired) >= len(paired) - 1 and sum(paired[:3]) >= 2
            and colored_rows * 2 >= len(paired))


def _trace_shadowed_turn(frame, gray, saturation, threshold, sample_rows, roi, min_width, max_width):
    """Use a darker core as a seed if a shadow obscures the close tape edges."""
    mask = _tape_mask(gray, saturation, int(round(threshold * 0.84)))
    dark_pixels = np.count_nonzero(mask)
    if not 0 < dark_pixels <= mask.size * 0.35:
        return None
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    seeds = _trace_near_tracks(labels, sample_rows, roi, min_width, max_width, 5)
    if len(seeds) != 1:
        return None
    # A provisional seed never becomes a near candidate. The full trace must
    # recover actual tape edges and agree across two brightness limits first.
    return _verify_lateral_turn(frame, roi, threshold, seeds[0])


def _trace_extended_tape(frame, roi, sample_rows, threshold, min_width, max_width,
                         extension=None, far_support_y=None):
    """Trace a continuous strip beyond the short steering crop."""
    if extension is None:
        extension = roi['height'] * 2 // 3
    extension = min(roi['y'], extension)
    extended = dict(roi, y=roi['y'] - extension, height=roi['height'] + extension)
    crop = cv2.GaussianBlur(frame[extended['y']:roi['y'] + roi['height']], (5, 5), 0)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]
    _, labels = cv2.connectedComponents(_tape_mask(gray, saturation, threshold), connectivity=8)
    shifted = sample_rows + extension
    step = max(1, int(round((shifted[-1] - shifted[0]) / float(len(shifted) - 1))))
    farther = np.arange(shifted[0] - step, -1, -step)[::-1]
    measured = np.concatenate((farther, shifted[:-1]))
    nearby = shifted[-1]
    width = roi['width']
    confirmed = []
    for centers, widths, rows in _trace_near_tracks(labels, measured, extended, min_width,
                                                   max_width, len(sample_rows) + 2, gray):
        if far_support_y is not None and rows[-1] + extended['y'] > far_support_y:
            continue
        near_widths = widths[:len(sample_rows) - 1]
        if min(near_widths) < 0.75 * max(near_widths) or sum(widths[:3]) < 1.05 * sum(widths[-3:]):
            continue
        slope = (centers[0] - centers[2]) / (rows[0] - rows[2])
        near_center = centers[0] + slope * (nearby - rows[0])
        if abs(near_center - (width - 1) / 2.0) > width * 0.18:
            continue
        # Only the first sample may be inferred from adjacent boundaries. Its
        # projected center and the approach must still be on the same tape.
        label = labels[rows[0], int(round(centers[0]))]
        column = int(round(near_center))
        margin = max(1, int(round(widths[0] * 0.18)))
        support = labels[nearby, column - margin:column + margin + 1]
        if (not label or labels[nearby, column] != label or np.mean(support == label) < 0.8
                or not _black_bridge(labels, nearby, rows[0], near_center, centers[0], label, margin)):
            continue
        track = ([near_center] + centers, [widths[0]] + widths, np.r_[nearby, rows])
        confirmed.append(_line_geometry(track, extended, '넓은 화면에서 이어지는 검은 선 감지'))
    return confirmed


def _prefer_full_view_track(frame, roi, threshold, candidates, edge_support):
    """Use distant evidence only to distinguish independently anchored tracks."""
    if len(candidates) != 2:
        return None
    width = frame.shape[1]
    gray, saturation, scale = _full_view_raster(frame)
    _, labels = cv2.connectedComponents(_tape_mask(gray, saturation, threshold), connectivity=8)
    seeds = [_full_view_seed(labels, track, roi, scale) for track in candidates]
    if not all(seed[0] for seed in seeds) or seeds[0][0] == seeds[1][0]:
        # Shared components could be real forks or rejoining arms.
        return None

    evidence = [_follow_full_view_tape(gray, labels, *seed) for seed in seeds]
    winner, runner = sorted(range(2), key=lambda index: evidence[index][0], reverse=True)
    score, length, points, _ = evidence[winner]
    other_score, other_length, _, other_clipped = evidence[runner]
    raster_height = labels.shape[0]
    centers, _, _ = candidates[winner]
    if (not edge_support[winner] or other_clipped
            or abs(centers[0] - (width - 1) / 2.0) > width * 0.18
            or min(point[1] for point in points) > raster_height * 0.50
            or score - other_score < raster_height * 0.13
            or length - other_length < raster_height * 0.08):
        return None
    return _with_context(candidates[winner], roi, points, scale)


def _verify_lateral_turn(frame, roi, threshold, near_track, saturation_limit=110):
    """Confirm a corner in image-plane distance, including horizontal limbs."""
    centers, _, rows = near_track
    if len(rows) < 5 or abs(centers[0] - (roi['width'] - 1) / 2.0) > roi['width'] * 0.18:
        return None
    gray, saturation, scale = _full_view_raster(frame)
    height, width = gray.shape
    chroma = saturation if saturation_limit < 110 else None
    checks = []
    # A lower brightness limit can separate a shadow touching the tape.
    for fraction in (1.0, 0.87, 0.84, 0.91, 0.80):
        cutoff = max(30, int(round(threshold * fraction)))
        mask = _tape_mask(gray, saturation, cutoff, saturation_limit)
        _, labels = cv2.connectedComponents(mask, connectivity=8)
        seed = _full_view_seed(labels, near_track, roi, scale)
        if not seed[0]:
            continue
        score, length, points, _ = _follow_full_view_tape(gray, labels, *seed, chroma=chroma)
        if len(points) < 5 or length < height * 0.43 or score < length * 0.65:
            continue
        shift = points[-1] - points[0]
        if (abs(shift[0]) < max(width * 0.10, abs(shift[1]) * 0.74)
                or np.linalg.norm(shift) < length * 0.82):
            continue
        turn = 1 if shift[0] > 0 else -1
        tail = points[-1] - points[-5]
        if turn * tail[0] < max(width * 0.025, abs(tail[1])):
            continue
        turn_row = _lateral_turn_row(points, turn)
        if turn_row is None:
            continue
        traveled = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        samples = np.array([np.interp(height * np.array([0.16, 0.30, 0.42]), traveled, values)
                            for values in np.array(points).T])
        for previous, direction, matched, matched_row in checks:
            if (cutoff != previous and turn == direction and abs(turn_row - matched_row) <= height * 0.035
                    and np.max(np.linalg.norm(samples - matched, axis=0)) <= width * 0.025):
                row = int(round((min(turn_row, matched_row) + 0.5) / scale - 0.5))
                return dict(_with_context(near_track, roi, points, scale), turn_hint=turn, turn_row=row)
        checks.append((cutoff, turn, samples, turn_row))
    return None


def _lateral_turn_row(points, turn):
    path = np.asarray(points)
    steps = path[2:] - path[:-2]
    lateral = turn * steps[:, 0]
    sideways = (lateral >= 3.0) & (lateral >= 0.9 * abs(steps[:, 1]))
    # Require two successive spans to avoid a single quantized direction change.
    supported = np.flatnonzero(sideways[:-2] & sideways[2:])
    return path[supported[0], 1] if len(supported) else None


def _full_view_raster(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, 320.0 / width)
    small = cv2.resize(frame, (int(round(width * scale)), max(1, int(round(height * scale)))),
                       interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (3, 3), 0)
    return (cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)[:, :, 1], scale)


def _full_view_seed(labels, track, roi, scale):
    centers, widths, rows = track
    near = (np.array([centers[0], rows[0] + roi['y']]) + 0.5) * scale - 0.5
    tangent = np.array([centers[3] - centers[0], rows[3] - rows[0]])
    tangent /= np.linalg.norm(tangent)
    column, row = np.rint(near).astype(int)
    return labels[row, column], near, tangent, scale * widths[0] * abs(tangent[1]) / 2.0


def _with_context(track, roi, points, scale):
    result = _line_geometry(track, roi, '화면 전체에서 이어지는 검은 선 감지')
    result['context_points'] = [dict(x=int(round((x + 0.5) / scale - 0.5)),
                                     y=int(round((y + 0.5) / scale - 0.5)))
                                for x, y in reversed(points)]
    return result


def _follow_full_view_tape(gray, labels, label, center, tangent, radius, chroma=None):
    points = [center]
    visited = np.zeros(labels.shape, dtype=np.uint8)
    length = score = 0.0
    angles = np.deg2rad([0, -18, 18, -36, 36, -54, 54, -72, 72])
    cosines, sines = np.cos(angles), np.sin(angles)
    for _ in range(128):
        perpendicular = np.array([-tangent[1], tangent[0]])
        directions = cosines[:, None] * tangent + sines[:, None] * perpendicular
        section = _full_view_section(gray, labels, label, center, directions, radius, visited, chroma)
        if section is None:
            break
        next_center, direction, next_radius, contrast = section
        distance = float(np.linalg.norm(next_center - center))
        length += distance
        score += distance * min(1.0, contrast / 80.0)
        # Mark the point two steps behind so a tight turn remains permissible.
        if len(points) >= 2:
            previous = tuple(np.rint(points[-2]).astype(int))
            cv2.circle(visited, previous, 2, 1, -1)
        points.append(next_center)
        center, tangent, radius = next_center, direction, next_radius
    height, width = labels.shape
    x, y = center
    clipped = min(x, y, width - 1 - x) <= max(6.0, radius + 3.0)
    return score, length, points, clipped


def _full_view_section(gray, labels, label, center, directions, radius, visited, chroma=None):
    """Find opposed tape edges in cross sections normal to plausible turns."""
    step = min(7.0, max(3.5, radius * 0.70))
    extent = int(math.ceil(radius * 1.55)) + 5
    offsets = np.arange(-extent, extent + 1)
    columns_in_profile = offsets + extent
    normal = directions[:, ::-1] * np.array([-1, 1])
    cross_centers = center + directions * step
    profiles = cross_centers[:, None, :] + offsets[None, :, None] * normal[:, None, :]
    pixels = np.rint(profiles).astype(int)
    height, width = labels.shape
    columns, rows = pixels[:, :, 0], pixels[:, :, 1]
    visible = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
    columns, rows = np.clip(columns, 0, width - 1), np.clip(rows, 0, height - 1)
    dark = (labels[rows, columns] == label) & visible
    brightness = gray[rows, columns]

    # argmin preserves the lower-index pivot on symmetric ties.
    pivots = np.argmin(np.where(dark, abs(offsets), extent + 1), axis=1)
    before = (~dark) & (columns_in_profile < pivots[:, None])
    after = (~dark) & (columns_in_profile > pivots[:, None])
    start = np.where(before, columns_in_profile, -1).max(axis=1) + 1
    end = np.where(after, columns_in_profile, len(offsets)).min(axis=1) - 1
    span = (end - start + 1) / 2.0
    displacement = (start + end) / 2.0 - extent
    possible = ((abs(pivots - extent) <= max(2.0, radius * 0.45))
                & (start >= 3) & (end + 3 < len(offsets))
                & (span >= 0.65 * radius) & (span <= 1.45 * radius)
                & (abs(displacement) <= max(2.0, radius * 0.55)))
    sections = np.flatnonzero(possible)
    if not len(sections):
        return None
    start, end = start[sections], end[sections]
    inside = (columns_in_profile >= start[:, None]) & (columns_in_profile <= end[:, None])
    # Place samples outside each tape strip above the uint8 brightness range.
    sorted_dark = np.sort(np.where(inside, brightness[sections], np.uint16(256)), axis=1)
    indices = np.arange(len(sections))
    middle_low, middle_high = (end - start) // 2, (end - start + 1) // 2
    median = (sorted_dark[indices, middle_low] + sorted_dark[indices, middle_high]) / 2.0
    left_light = (brightness[sections, start - 3].astype(float) + brightness[sections, start - 2]) / 2.0
    right_light = (brightness[sections, end + 2].astype(float) + brightness[sections, end + 3]) / 2.0
    left_contrast, right_contrast = left_light - median, right_light - median
    if chroma is not None:
        color = chroma[rows[sections], columns[sections]]
        sorted_color = np.sort(np.where(inside, color, np.uint16(256)), axis=1)
        core_color = (sorted_color[indices, middle_low] + sorted_color[indices, middle_high]) / 2.0
        left_color = (color[indices, start - 3].astype(float) + color[indices, start - 2]) / 2.0 - core_color
        right_color = (color[indices, end + 2].astype(float) + color[indices, end + 3]) / 2.0 - core_color
        left_contrast = np.where((left_contrast >= 12) & (left_color >= 33),
                                 np.maximum(left_contrast, 55), left_contrast)
        right_contrast = np.where((right_contrast >= 12) & (right_color >= 33),
                                  np.maximum(right_contrast, 55), right_contrast)
    contrasts = np.minimum(left_contrast, right_contrast)
    edge_band = (columns_in_profile >= start[:, None] - 3) & (columns_in_profile <= end[:, None] + 3)
    confirmed = (contrasts >= 45) & (~edge_band | visible[sections]).all(axis=1)

    best, best_cost = None, float('inf')
    for candidate in np.flatnonzero(confirmed):
        index = sections[candidate]
        turn_cost = ((index + 1) // 2) * 0.14
        contrast = float(contrasts[candidate])
        offset = displacement[index]
        cost = abs(offset) / radius + abs(math.log(span[index] / radius)) + turn_cost - contrast * 0.003
        if cost >= best_cost:
            continue
        point = cross_centers[index] + offset * normal[index]
        column, row = np.rint(point).astype(int)
        weights = np.linspace(0., 1., int(math.ceil(step)) + 2)[:, None]
        bridge = np.rint(center + weights * (point - center)).astype(int)
        if visited[row, column] or not np.all(labels[bridge[:, 1], bridge[:, 0]] == label):
            continue
        best_cost = cost
        best = point, directions[index], span[index], contrast
    return best


def _has_tape_edge_support(gray, track):
    centers, widths, rows = track
    clear_rows = 0
    for center, span, row in zip(centers, widths, rows):
        start = int(round(center - (span - 1) / 2.0))
        clear_rows += _has_light_edges(gray[row], start, start + span - 1)
    return clear_rows > len(rows) // 2


def _has_light_edges(row, start, end):
    margin = max(3, int(round(len(row) * 0.0125)))
    if start < margin + 2 or end + margin + 3 > len(row):
        return False
    left = row[start - margin - 2:start - 2]
    right = row[end + 3:end + 3 + margin]
    lower_edge_light = min(float(np.median(left)), float(np.median(right)))
    return lower_edge_light - np.percentile(row[start:end + 1], 60) >= 45


def _black_bridge(labels, near_row, far_row, near_x, far_x, label, half_width):
    """Require real tape between samples in the same local corridor."""
    rows = np.arange(far_row, near_row + 1)
    centers = np.rint(np.linspace(far_x, near_x, len(rows))).astype(int)
    margin = max(2, int(round(half_width)))
    columns = np.clip(centers[:, None] + np.arange(-margin, margin + 1),
                      0, labels.shape[1] - 1)
    return np.all(np.any(labels[rows[:, None], columns] == label, axis=1))


def _fork_recommendation(tracks, stem_samples):
    def angle(track, start, end):
        centers, _, rows = track
        return math.atan2(centers[end] - centers[start], rows[start] - rows[end])

    left_angle, right_angle = [angle(track, stem_samples, stem_samples + 1)
                               for track in tracks]
    # A merged contour can pull the last stem center toward one arm. Compare
    # two nearby estimates of the incoming direction and require agreement.
    margins = []
    for end in (stem_samples - 2, stem_samples - 1):
        incoming = angle(tracks[0], max(0, end - 2), end)
        left_turn, right_turn = abs(left_angle - incoming), abs(right_angle - incoming)
        if min(left_turn, right_turn) > math.radians(45):
            return None
        margins.append(right_turn - left_turn)
    margin = math.radians(9)
    if min(margins) >= margin:
        return 'left'
    if max(margins) <= -margin:
        return 'right'
    return None


def _line_geometry(track, roi, reason):
    centers, widths, rows = track
    near_x, near_y = float(np.mean(centers[:3])), float(np.mean(rows[:3]))
    far_x, far_y = float(np.mean(centers[-3:])), float(np.mean(rows[-3:]))
    middle = len(centers) // 2
    mid_x, mid_y = centers[middle], rows[middle]
    right_angle = math.pi / 2.0
    heading = math.atan2(far_x - near_x, near_y - far_y) / right_angle
    near_heading = math.atan2(mid_x - near_x, near_y - mid_y)
    far_heading = math.atan2(far_x - mid_x, mid_y - far_y)
    curvature = min(1.0, abs(far_heading - near_heading) / right_angle)
    # Keep the blended offset for consumers that do not use heading yet.
    width = roi['width']
    image_center = (width - 1) / 2.0
    lateral_error = (near_x - image_center) / (width / 2.0)
    target_x = 0.7 * near_x + 0.3 * far_x
    error = (target_x - image_center) / (width / 2.0)
    points = [dict(x=int(round(cx)), y=int(row + roi['y']))
              for cx, row in zip(reversed(centers), reversed(rows))]
    return dict(found=True, error=round(error, 4), lateral_error=round(lateral_error, 4),
                heading=round(heading, 4), curvature=round(curvature, 4),
                points=points, roi=roi, confidence=round(float(min(widths)) / max(widths), 3),
                reason=reason)
