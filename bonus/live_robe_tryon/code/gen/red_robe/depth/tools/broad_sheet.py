"""Side by side: key 12 / key 14, network's light as trained against broad light only (frames of net_compare videos)."""
import sys
import cv2, numpy as np

T = "/home/user/projects/VTON-advanced/gen/red_robe/depth/trained"
out = sys.argv[1]
picks = {"woman_dress_desert": 40, "turning_dancer": 80, "woman_dress_workshop": 50, "lamp_man_turn": 60}


def frame(path, i):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, f = cap.read()
    if not ok:
        raise SystemExit(f"no frame {i} in {path}")
    w = f.shape[1] // 3
    return [f[:, k * w:(k + 1) * w] for k in range(3)]  # camera, first key, second key


def label(im, text):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(im, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return im


rows = []
for clip, i in picks.items():
    _, a12, a14 = frame(f"{T}/cmp26_deep/{clip}.mp4", i)
    _, b12, b14 = frame(f"{T}/test_gain_blur24_video/{clip}.mp4", i)
    h = a12.shape[0]
    y0, y1 = int(h * 0.12), int(h * 0.98)  # (the robe; the label bar at the top is cut)
    cells = [label(x[y0:y1], t) for x, t in ((a12, "key 12 now"), (b12, "key 12 broad light"),
                                              (a14, "key 14 (trained) now"), (b14, "key 14 broad light"))]
    rows.append(np.hstack(cells))
sheet = np.vstack(rows)
s = 2200 / sheet.shape[0]
cv2.imwrite(out, cv2.resize(sheet, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(out, sheet.shape)
