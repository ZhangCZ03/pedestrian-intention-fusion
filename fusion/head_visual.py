"""Display Enzo's cached head cues without changing the inputs to Fusion.

Head placement and the projected face-direction convention follow Enzo's shared
headpose/head_crop.py and hp_demo_video.py (MIT; license retained in the bundle).
The inset is a current-frame location preview, not a claim of pixel-identical
preprocessing to the stored model input. No teacher predictions are fabricated.
"""
import cv2
import numpy as np


CYAN = (255, 200, 0)
GREY = (155, 155, 155)


def head_geometry(image_shape, row):
    if row is None:
        return None
    endpoints = getattr(row, "display_head_endpoints", None)
    if endpoints is not None:
        left, right, weight = endpoints
        a, b = head_geometry(image_shape, left), head_geometry(image_shape, right)
        return {"centre": (1 - weight) * a["centre"] + weight * b["centre"],
                "size": (1 - weight) * a["size"] + weight * b["size"],
                "source": "replay_interpolation"}
    height, width = image_shape[:2]
    scale = np.asarray([width / 640, height / 640])
    box = np.asarray([row.x1, row.y1, row.x2, row.y2], float).reshape(2, 2) * scale
    body_height = max(float(box[1, 1] - box[0, 1]), 1.)
    points = np.column_stack([row.kx, row.ky]) * scale
    visible = np.asarray(row.kc) >= .3
    face = [i for i in range(5) if visible[i]]
    size, source = .14 * body_height, "box"
    if len(face) >= 2:
        spread = max(float(np.ptp(points[face, 0])), float(np.ptp(points[face, 1])))
        size = float(np.clip(max(2 * spread, .12 * body_height), .08 * body_height, .25 * body_height))
        centre = points[face].mean(axis=0)
        centre[1] -= .05 * size
        source = "face_keypoints"
    elif len(face) == 1:
        centre = points[face[0]].copy()
        source = "partial_keypoints"
    elif visible[5] and visible[6]:
        centre = points[[5, 6]].mean(axis=0)
        centre[1] -= max(.6 * abs(points[5, 0] - points[6, 0]), .5 * size)
        source = "shoulders"
    else:
        centre = np.asarray([(box[0, 0] + box[1, 0]) / 2, box[0, 1] + .08 * body_height])
    return {"centre": centre, "size": size, "source": source}


def head_region(image, row):
    geometry = head_geometry(image.shape, row)
    if geometry is None:
        return None
    height, width = image.shape[:2]
    centre, size = geometry["centre"], geometry["size"]
    half = 1.3 * size / 2
    x0, y0 = np.rint(centre - half).astype(int)
    x1, y1 = np.rint(centre + half).astype(int)
    x1, y1 = max(x1, x0 + 2), max(y1, y0 + 2)
    pad = max(0, -x0, -y0, x1 - width, y1 - height)
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else image
    crop = padded[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    if not crop.size:
        return None
    return {**geometry, "crop": crop}


def arrow_endpoint(centre, pitch_degrees, yaw_degrees, length):
    """Same pitch/yaw projection used in Enzo's demo; not an eye-gaze estimate."""
    pitch, yaw = np.radians([pitch_degrees, yaw_degrees])
    return np.asarray(centre, float) + [length * np.sin(yaw), -length * np.cos(yaw) * np.sin(pitch)]


def draw_head_cue(picture, image, row, head):
    region = head_region(image, row)
    fields = ["h_pitch_n", "h_yaw_n", "h_look"]
    valid = head is not None and all(k in head and np.isfinite(head[k]) for k in fields)
    if valid and not 0 <= head["h_look"] <= 1:
        raise ValueError("Head looking probability is outside [0,1]")
    ph, pw = picture.shape[:2]
    panel_x, panel_y = 12, 12
    if region is not None and region["centre"][0] * pw / image.shape[1] < 220:
        panel_x = pw - 208
    picture[panel_y:panel_y + 216, panel_x:panel_x + 196] = (18, 18, 18)
    colour = CYAN if valid else GREY
    cv2.putText(picture, "Head direction", (panel_x + 10, panel_y + 21), 0, .51, colour, 1, cv2.LINE_AA)
    if region is not None:
        inset = cv2.resize(region["crop"], (150, 150), interpolation=cv2.INTER_NEAREST)
        picture[panel_y + 30:panel_y + 180, panel_x + 23:panel_x + 173] = inset
        cv2.rectangle(picture, (panel_x + 23, panel_y + 30), (panel_x + 173, panel_y + 180), colour, 1)
    else:
        cv2.putText(picture, "No head detection", (panel_x + 12, panel_y + 95), 0, .45, GREY, 1, cv2.LINE_AA)
    if valid:
        p = float(head["h_look"])
        cv2.rectangle(picture, (panel_x + 18, panel_y + 188), (panel_x + 178, panel_y + 195), (80, 80, 80), -1)
        cv2.rectangle(picture, (panel_x + 18, panel_y + 188), (panel_x + 18 + round(160 * p), panel_y + 195), (80, 205, 90), -1)
        cv2.putText(picture, f"Looking at car: {p:.2f}", (panel_x + 18, panel_y + 210), 0, .43, (240, 240, 240), 1, cv2.LINE_AA)
    else:
        cv2.putText(picture, "Unavailable", (panel_x + 18, panel_y + 207), 0, .47, GREY, 1, cv2.LINE_AA)
    arrow_drawn = bool(valid and region is not None)
    if region is not None:
        scale = np.asarray([pw / image.shape[1], ph / image.shape[0]])
        centre = region["centre"] * scale
        half_size = region["size"] * scale / 2
        cv2.rectangle(picture, tuple(np.rint(centre - half_size).astype(int)),
                      tuple(np.rint(centre + half_size).astype(int)), colour, 1)
        if arrow_drawn:
            body_h = (row.y2 - row.y1) * ph / 640
            endpoint = arrow_endpoint(centre, head["h_pitch_n"] * 90, head["h_yaw_n"] * 90, max(35., .3 * body_h))
            cv2.arrowedLine(picture, tuple(np.rint(centre).astype(int)), tuple(np.rint(endpoint).astype(int)),
                            CYAN, 3, cv2.LINE_AA, tipLength=.3)
    return {"valid_head_cue": bool(valid), "head_region_available": region is not None, "arrow_drawn": arrow_drawn}
