"""Prepare a webcam photo for try-on: pose check, 3:4 crop, human parsing and the try-on mask.

Pose: MediaPipe Pose Landmarker (heavy), CPU.
Parsing: SCHP (Li et al., 2020) trained on LIP, from CatVTON's code (third_party), GPU if available.
Mask: dtio.masks.tryon_mask with the LIP label scheme and MediaPipe's hand points.
Nothing is written to disk.
"""
import sys

import numpy as np
from PIL import Image

from . import masks, paths, pose as P

ASPECT = 3 / 4      # width / height of the try-on frame


class PersonProcessor:
    def __init__(self, device="cuda"):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(paths.MODELS / "mediapipe" / "pose_landmarker_heavy.task")),
            running_mode=vision.RunningMode.IMAGE, num_poses=1)
        self.pose_model = vision.PoseLandmarker.create_from_options(opts)
        if str(paths.CATVTON_CODE) not in sys.path:
            sys.path.insert(0, str(paths.CATVTON_CODE))
        from model.SCHP import SCHP
        self.parser = SCHP(ckpt_path=str(paths.CATVTON_WEIGHTS / "SCHP" / "exp-schp-201908261155-lip.pth"), device=device)

    def keypoints(self, rgb):
        h, w = rgb.shape[:2]
        r = self.pose_model.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not r.pose_landmarks:
            return {}
        return P.from_mediapipe(r.pose_landmarks[0], w, h)

    @staticmethod
    def crop_box(kp, w, h):
        """A 3:4 portrait window around the person, as big as the photo allows."""
        if w / h > ASPECT:                       # landscape webcam frame: full height, centred on the body
            cw, ch = int(round(h * ASPECT)), h
            cx = w / 2
            if P.ok(kp, "l_shoulder", 0.3) and P.ok(kp, "r_shoulder", 0.3):
                cx = 0.5 * (kp["l_shoulder"][0] + kp["r_shoulder"][0])
            x0 = int(np.clip(cx - cw / 2, 0, w - cw))
            return x0, 0, x0 + cw, ch
        cw, ch = w, int(round(w / ASPECT))       # tall photo: full width, keep the head in
        top = 0
        if P.ok(kp, "nose", 0.3):
            top = kp["nose"][1] - 0.18 * ch
        y0 = int(np.clip(top, 0, max(0, h - ch)))
        return 0, y0, cw, y0 + ch

    def __call__(self, photo, max_side=1024):
        """photo: PIL RGB. Returns dict(person, mask, kp, regions, ok, message)."""
        rgb = np.asarray(photo.convert("RGB"))
        h, w = rgb.shape[:2]
        kp = self.keypoints(rgb)
        if not kp:
            return {"ok": False, "message": "No person found. Please stand in front of the camera."}
        x0, y0, x1, y1 = self.crop_box(kp, w, h)
        crop = photo.convert("RGB").crop((x0, y0, x1, y1))
        f = min(1.0, max_side / crop.height)
        if f < 1.0:
            crop = crop.resize((int(round(crop.width * f)), int(round(crop.height * f))), Image.LANCZOS)
        kp = self.keypoints(np.asarray(crop))           # again on the crop: simpler than moving the points
        ok, msg = P.check_pose(kp, crop.width, crop.height) if kp else (False, "No person found in the frame.")
        if not ok:
            return {"ok": False, "message": msg, "person": crop, "kp": kp}
        labels = np.asarray(self.parser(crop))
        reg = masks.regions(labels, masks.LIP)
        m = masks.tryon_mask(reg, kp, hands=None)
        return {"ok": True, "message": msg, "person": crop, "kp": kp, "regions": reg, "labels": labels,
                "mask": Image.fromarray(m)}
