"""Body keypoints in one simple format: a dict  name -> (x, y, confidence)  in pixel units.

Two sources:
  * the dataset's OpenPose BODY_25 json (used for the benchmark, same input for both engines);
  * MediaPipe Pose Landmarker (used for webcam photos in the demo app).
"""
import json
import numpy as np

NAMES = ["nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
         "mid_hip", "r_hip", "l_hip"]

# OpenPose BODY_25 indices of the points we use
_BODY25 = {"nose": 0, "neck": 1, "r_shoulder": 2, "r_elbow": 3, "r_wrist": 4, "l_shoulder": 5,
           "l_elbow": 6, "l_wrist": 7, "mid_hip": 8, "r_hip": 9, "l_hip": 12}

# MediaPipe Pose (33 landmarks) indices
_MP = {"nose": 0, "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14, "l_wrist": 15,
       "r_wrist": 16, "l_hip": 23, "r_hip": 24}
_MP_HAND = {"l": (15, 17, 19, 21), "r": (16, 18, 20, 22)}   # wrist, pinky, index, thumb


def from_openpose(js):
    """OpenPose json text (or dict) -> keypoint dict."""
    d = json.loads(js) if isinstance(js, str) else js
    people = d.get("people", [])
    if not people:
        return {}
    k = np.asarray(people[0]["pose_keypoints_2d"], dtype=np.float32).reshape(-1, 3)
    return {n: (float(k[i, 0]), float(k[i, 1]), float(k[i, 2])) for n, i in _BODY25.items()}


def from_mediapipe(landmarks, width, height):
    """MediaPipe landmark list (normalised x, y, visibility) -> keypoint dict (+ hand points)."""
    out = {}
    for n, i in _MP.items():
        lm = landmarks[i]
        vis = getattr(lm, "visibility", None)
        out[n] = (lm.x * width, lm.y * height, float(vis if vis is not None else 1.0))
    # neck and mid-hip as in OpenPose: the middle of the shoulders / hips
    for mid, (a, b) in {"neck": ("l_shoulder", "r_shoulder"), "mid_hip": ("l_hip", "r_hip")}.items():
        out[mid] = ((out[a][0] + out[b][0]) / 2, (out[a][1] + out[b][1]) / 2, min(out[a][2], out[b][2]))
    for side, idx in _MP_HAND.items():
        out[f"{side}_hand"] = [(landmarks[i].x * width, landmarks[i].y * height) for i in idx]
    return out


def ok(kp, name, min_conf=0.2):
    return name in kp and kp[name][2] >= min_conf


def xy(kp, name):
    return np.array(kp[name][:2], dtype=np.float32)


def shoulder_width(kp):
    if ok(kp, "l_shoulder") and ok(kp, "r_shoulder"):
        return float(np.linalg.norm(xy(kp, "l_shoulder") - xy(kp, "r_shoulder")))
    return None


def check_pose(kp, width, height):
    """The demo's pose check: are both shoulders and both hips visible and inside the photo?
    Returns (ok, message)."""
    need = ["l_shoulder", "r_shoulder", "l_hip", "r_hip"]
    missing = [n.replace("_", " ") for n in need if not ok(kp, n, 0.5)
               or not (0 <= kp[n][0] < width and 0 <= kp[n][1] < height)]
    if missing:
        names = []
        for part in ("shoulder", "hip"):
            both = [f"l {part}", f"r {part}"]
            if all(m in missing for m in both):
                names.append(f"your {part}s")
            else:
                names += [("your left " if m[0] == "l" else "your right ") + part for m in both if m in missing]
        return False, ("Please step back (about 2 m), so the camera sees you down to your hips. I cannot see "
                       + " and ".join(names) + ".")
    sw = shoulder_width(kp)
    if sw < 0.12 * width:
        return False, "Please come closer or turn to face the camera (shoulders look too narrow)."
    return True, "Pose OK: shoulders and hips are visible."


def scale(kp, factor):
    """Keypoints for an image resized by `factor`."""
    out = {}
    for n, v in kp.items():
        if n.endswith("_hand"):
            out[n] = [(x * factor, y * factor) for x, y in v]
        else:
            out[n] = (v[0] * factor, v[1] * factor, v[2])
    return out
