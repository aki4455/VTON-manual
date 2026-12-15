"""The menu pictures of keys 13 and 14 (the trained versions of keys 11 and 12): the pictures of keys 11 and 12 with
another badge. Writes thumbs/robe13.jpg ("trained") and thumbs/robe14.jpg ("trained + deep red").
    python trained_thumbs.py"""
import os
import cv2, numpy as np

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "thumbs")
for src, dst, text in (("robe11.jpg", "robe13.jpg", "trained"), ("robe12.jpg", "robe14.jpg", "trained + deep red")):
    im = cv2.imread(os.path.join(D, src))
    h, w = im.shape[:2]
    # the old badge: the dark box in the lowest part of the picture
    dark = (im.max(2) < 70).astype(np.uint8)
    dark[: int(h * 0.85)] = 0
    ys, xs = np.nonzero(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 15), np.uint8)))
    assert len(ys), "the old badge was not found in " + src
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    colour = tuple(int(v) for v in np.median(im[y0 + 3:y1 - 3, xs.min() + 2:xs.min() + 6].reshape(-1, 3), 0))
    scale, thick = 0.62, 2
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    # the new badge covers the old one: the wider of the two boxes, the text in its middle
    x0, x1 = min((w - tw) // 2 - 8, int(xs.min())), max((w + tw) // 2 + 8, int(xs.max()) + 1)
    cv2.rectangle(im, (max(x0, 0), y0), (min(x1, w - 1), y1 - 1), colour, -1)
    cv2.putText(im, text, ((x0 + x1 - tw) // 2, y0 + (y1 - y0 + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    cv2.imwrite(os.path.join(D, dst), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", os.path.join(D, dst))
