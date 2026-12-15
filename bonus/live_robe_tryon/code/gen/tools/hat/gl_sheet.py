"""The live 3D drawing of the turban at many turns and nods, on grey (live_hat.Drawer). python gl_sheet.py folder out.jpg"""
import os
import sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_hat
folder, out = sys.argv[1], sys.argv[2]
dr = live_hat.Drawer.get()
key = dr.load(folder)
rows = []
for nod in (-20, 0, 20):
    tiles = []
    for turn in range(-180, 180, 30):
        canvas = np.full((380, 420, 3), 128, np.uint8)
        got = dr.draw(key, np.array([210.0, 250.0]), 60.0, live_hat.rotation(turn, nod, 0.0), 0.0, canvas.shape[:2])
        if got is not None:
            pic, x0, y0 = got
            h, w = pic.shape[:2]
            part = canvas[y0:y0 + h, x0:x0 + w].astype(np.float32)
            canvas[y0:y0 + h, x0:x0 + w] = np.clip(pic[:, :, :3] + part * (1 - pic[:, :, 3:4] / 255), 0, 255).astype(np.uint8)
        cv2.drawMarker(canvas, (210, 250), (0, 255, 255), cv2.MARKER_CROSS, 10, 1)
        cv2.putText(canvas, "turn %d nod %d" % (turn, nod), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        tiles.append(canvas)
    rows.append(np.hstack([np.vstack(tiles[i:i + 1]) for i in range(len(tiles))]))
sheet = np.vstack(rows)
sheet = cv2.resize(sheet, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
cv2.imwrite(out, sheet, [1, 90])
print(sheet.shape)
