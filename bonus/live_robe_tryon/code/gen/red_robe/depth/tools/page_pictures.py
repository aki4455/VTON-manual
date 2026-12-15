"""The pictures of the page gen/pages/key11_depth, from cmp_final (views_compare.py) and the puppet folders.
    python page_pictures.py"""
import cv2, numpy as np
P = "/home/user/projects/VTON-advanced"; D = P + "/gen/red_robe/depth"; W = P + "/gen/pages/key11_depth"; h = 768; Wd = 432


def lab(im, t, s=0.7):
    im = im.copy(); cv2.rectangle(im, (0, 0), (im.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(im, t, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), 2, cv2.LINE_AA); return im


def flat(p):
    x = cv2.imread(p, cv2.IMREAD_UNCHANGED); al = x[..., 3:4] / 255.0
    return (x[..., :3] * al + 200 * (1 - al)).astype(np.uint8)


names = ["camera", "key 10 (now)", "key 11", "key 12"]
a = cv2.imread(D + "/cmp_final/woman_dress_desert_turns.jpg"); b = cv2.imread(D + "/cmp_final/woman_dress_workshop_turns.jpg")
r1 = np.hstack([lab(a[90:768, Wd * k + 50:Wd * k + 390], names[k]) for k in range(4)]); r2 = np.hstack([b[90:768, Wd * k + 50:Wd * k + 390] for k in range(4)])
cv2.imwrite(W + "/front.jpg", np.vstack([r1, r2]), [1, 90])
im = cv2.imread(D + "/cmp_final/lamp_man_turn_turns.jpg")
r1 = np.hstack([lab(im[0:h][40:768, Wd * k + 30:Wd * k + 410], names[k]) for k in range(4)])
im2 = cv2.imread(D + "/cmp_final/turning_dancer_turns.jpg")
r2 = np.hstack([im2[2 * h:3 * h][60:720, Wd * k + 30:Wd * k + 410] for k in range(4)])
cv2.imwrite(W + "/back.jpg", np.vstack([r1, r2]), [1, 90])
t = [flat(P + "/RTV/assets/puppets/red_robe/trunk_lit.png"), flat(D + "/puppet_v2/trunk_lit.png"), flat(D + "/puppet_v2_deep/trunk_lit.png")]
hh = 900; rs = lambda x: cv2.resize(x, (int(x.shape[1] * hh / x.shape[0]), hh), interpolation=cv2.INTER_AREA)
cv2.imwrite(W + "/photo.jpg", np.hstack([lab(rs(x[380:1950, 250:900]), n) for x, n in zip(t, ("key 10 (now)", "key 11: deeper folds", "key 12: deeper red too"))]), [1, 90])
rows = []
for name, p in (("key 10 (now): cut from the old video", P + "/RTV/assets/puppets/red_robe"), ("key 11: cut from the new video, deeper folds", D + "/puppet_v2"), ("key 12: deeper red too", D + "/puppet_v2_deep")):
    d = np.load(p + "/views.npz"); ang = list(np.round(d["angles"]).astype(int)); tt = []
    for A in (-90, -135, 180, 135, 90):
        x = d["pictures"][ang.index(A)]; al = x[..., 3:4] / 255.0
        tt.append(cv2.resize((x[..., :3] * al + np.array([200, 200, 200]) * (1 - al)).astype(np.uint8)[280:1230], (200, 475), interpolation=cv2.INTER_AREA))
    rows.append(lab(np.hstack(tt), name, 0.6))
cv2.imwrite(W + "/views.jpg", np.vstack(rows), [1, 90])
print("wrote front.jpg back.jpg photo.jpg views.jpg in", W)
