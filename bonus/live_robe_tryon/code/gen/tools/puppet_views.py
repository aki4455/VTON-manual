"""Cuts the robe's TRUNK (collar, chest, belt, skirt; no sleeves, no person) out of the AI-made video, one picture for
every 15 degrees of turn, for the puppet renderer: gen/red_robe/puppet/views/turn_+000.png ... (RGBA), views.json and two
contact sheets.

TURN: 0 = the person faces the camera. Positive = the person has turned so that THEIR LEFT side comes to the front
(they look towards the left edge of the picture). Negative = their right side is in front. 180 = the back.

What it does for each view:
 1. Upper part (collar, yoke, chest): one frame of the video (VIEWS). Lower part (belt, skirt, hem): for turns of 45 degrees
    and more another frame (LOW), in which the arms are away from the robe. Both are cut out softly, without wall colour.
 2. Both parts are put into one picture. In all pictures the belt, the shoulders and the collar lie on the same rows, and
    the trunk's width follows one simple body shape (BODY), so it changes smoothly from view to view.
 3. The sleeve is cut off along the shoulder seam (the same curve in all views). Plain red cloth is painted there.
 4. The colours are moved to those of the front photo: red cloth, gold thread, the dark ground between the threads.
 5. The front opening (lining, blue piping, gold braid) and the braid along the hem come from the front photo itself.
 6. Small repairs, light sharpening, soft edge; the measurements go to views.json.

Run (about two minutes, CPU only, about 1 GB of memory):
    ~/miniconda3/envs/rtv/bin/python gen/tools/puppet_views.py                # everything
    ~/miniconda3/envs/rtv/bin/python gen/tools/puppet_views.py --only 90,105  # some views (no views.json, no sheets)
    add --out FOLDER to write to another folder
After new pictures run gen/tools/puppet_views_bake.py again (it brings them into the front picture's pose).

Needs: the video frames, and red_robe/puppet/views_photo.png (the trunk cut out of the front photo).
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator, make_interp_spline
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter1d, maximum_filter1d, median_filter, minimum_filter1d

cv2.setNumThreads(4)
ROOT = "/home/user/projects/VTON-advanced/gen/red_robe"
FRAMES = ROOT + "/minimax/chain/frames/%04d.png"
PHOTO = ROOT + "/puppet/views_photo.png"     # the trunk cut out of the front photo
OUT = ROOT + "/puppet/views"
CW, CH, CY = 290, 652, 326                   # the crop of every view, frame pixels: width, height, first row
W, H = 2 * CW, 2 * CH                        # the saved picture
YB = 501.0                                   # in every picture the belt's upper edge lies on this row (frame pixels) ...
SHOULDER = 394.0                             # ... and the shoulders on this one
TOP = 456                                    # the lower parts are used from this row of their own frame on
TRIM = 2.6                                   # the blue-green trim below the hem's gold one in the video, frame pixels
ORDER = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, -165, -150, -135, -120, -105, -90, -75, -60, -45, -30, -15]

# ---------------------------------------------------------------------------------------------- points marked by hand
# The upper frames. All in frame pixels (832 x 1024), x to the right, y down.
#   frame   the video frame
#   neck    the collar's upper edge, left to right: above it is neck, head, hair
#   L, R    the trunk's left / right limit (top to bottom) where a sleeve or an arm touches the trunk; on the side of a near
#           arm it is not marked: there it follows the body shape
#   fill    what the sleeve and the arm cover: plain red cloth is painted there
#   out     more areas that are not trunk (hands, far arms)
#   belt    (x, top, bottom) of the green belt at some places across the trunk
#   slit    (x left, x right) of the front opening at the hem, and the row down to which its lining is real (below it
#           the floor or a shoe shows)


VIEWS = {
    0: dict(frame=336,
            neck=[(398.5, 345.5), (400, 352), (402, 358), (406.5, 365.5), (412.5, 367.5), (420, 367.8), (430, 367.8), (437, 367.5), (442.5, 360), (444.5, 351), (442.8, 343.5)],
            L=[(339, 373), (337, 415), (338, 452)], R=[(494, 367), (497, 415), (497, 453)], belt=[(352, 497, 514), (410, 497.5, 519), (484, 497.5, 515)],
            slit=(407, 429, 903)),
    -15: dict(frame=347, neck=[(398, 344), (399.5, 353.5), (405, 361), (412, 367.5), (418.5, 369.5), (428, 369.8), (437, 369), (441, 362), (442.3, 354), (441.8, 346.5)],
              L=[(341, 372), (338, 420), (338, 457)], R=[(492, 366), (495, 420), (495, 461)], belt=[(357, 501.7, 518), (412, 501.7, 523), (482, 498, 517)],
              slit=(430, 452, 898)),
    -30: dict(frame=353, neck=[(376, 340), (379, 345), (386.5, 357), (396.5, 366), (406, 369), (412, 368.5), (418.5, 366.5), (421, 360), (421.7, 351.5)],
              L=[(326, 374), (323, 415), (323.5, 440), (325, 458), (327.5, 473)], R=[(474, 376), (475, 410), (472.5, 445), (469, 468)],
              belt=[(342, 503, 520), (405, 502.5, 523), (462, 497.5, 517)], slit=(443, 468, 898)),
    -45: dict(frame=357, neck=[(360, 338), (367.5, 343), (376.5, 351.5), (386.5, 360), (393, 365.5), (400, 366.5), (405, 365.5), (406.5, 360), (406.8, 352.5)],
              R=[(452, 374), (453, 420), (450, 455), (448.3, 477)],
              fill=[[(308, 414), (334, 414), (338, 424), (336, 438), (331, 450), (325, 462), (319, 476), (308, 480)]],
              belt=[(329, 502, 519), (385, 502.5, 522.5), (444, 498, 517)], slit=(443, 473, 904)),
    -60: dict(frame=361, neck=[(351.5, 336.5), (357, 338.5), (367, 346), (377, 354.5), (388, 363.8), (394, 366), (397.3, 364), (398.3, 355.8)],
              R=[(437, 390), (437, 412), (438, 440), (435, 470), (432.5, 486)],
              fill=[[(308, 412), (345, 412), (350, 421), (347, 437), (341, 451), (334, 467), (329, 481), (322, 492), (316, 490), (308, 465)]],
              belt=[(327, 503, 517), (380, 504, 524), (430, 500, 518)], slit=(434, 472, 903)),
    -75: dict(frame=366, neck=[(352, 336.5), (358.5, 337.5), (367, 343), (377, 350.3), (388, 359.8), (394, 363.5), (397.5, 364.5), (398, 360.3)],
              R=[(431, 438), (431.8, 457), (432.2, 477), (432.4, 497), (433, 512), (434, 522), (435.5, 535), (437.5, 549)],
              fill=[[(322, 405), (345, 405), (373, 408), (374, 420), (367, 440), (362, 456), (357, 473), (355, 492), (351, 504), (351, 512), (322, 512)]],
              belt=[(341, 505.5, 519), (385, 505.5, 523), (430, 503, 522)], slit=(430, 443, 903)),
    -90: dict(frame=371, neck=[(358, 338.7), (363, 337.5), (373, 339), (383, 345), (393, 353.3), (401.5, 361), (404.5, 362.5)],
              fill=[[(334, 411), (349, 409), (400, 409), (407, 418), (406, 440), (406, 478), (403, 495), (401, 512), (342, 512), (342, 480), (340, 460), (338, 440), (335, 425)]],
              out=[[(443, 520), (470, 520), (470, 550), (447, 550), (445.3, 540), (443.6, 530)]],
              belt=[(344, 500.5, 517.5), (370, 503, 522.5), (395, 503.5, 525), (442, 499.5, 522)]),
    -105: dict(frame=374, neck=[(361.5, 340.5), (370, 339), (380, 340.8), (388.5, 345), (397, 351.7), (406.5, 361)],
               L=[(336.5, 440), (338, 452), (340.2, 464), (342.5, 473), (346.7, 488), (351.3, 497), (351.3, 518), (346.5, 525)],
               R=[(462.5, 587.5), (466, 610), (469, 630), (471, 650), (472.5, 662)],
               fill=[[(361, 412), (374, 408), (428, 408), (436, 418), (438, 433), (440, 447), (444, 470), (446.5, 488), (447, 512), (384, 512), (379, 495), (372, 472), (366, 448),
                     (362, 428)]], out=[[(449.5, 521), (470, 521), (470, 548), (455, 548), (453.4, 541), (451.4, 532)]],
               belt=[(352, 502.5, 518), (387, 506, 526), (415, 505, 526), (448, 500, 520)]),
    -120: dict(frame=379, neck=[(371.5, 338), (380, 337.5), (393, 339), (403, 343), (412.5, 349.5), (418, 356), (420, 361)],
               L=[(333, 408), (336, 430), (340, 450), (345, 465), (350, 483), (353, 497)],
               fill=[[(396, 412), (440, 406), (446, 420), (447, 480), (449, 512), (437, 508), (429, 498), (423, 488), (417, 474), (410, 457), (402, 441), (397, 427)]],
               belt=[(355, 500, 515), (400, 503, 523), (436, 503, 526), (445, 503, 525)]),
    -135: dict(frame=382, neck=[(382, 335.5), (388, 335), (400, 335.7), (410, 338.3), (418.5, 343.3), (425, 349), (427.5, 355), (428.3, 360)],
               L=[(332.5, 392), (332, 398), (334, 408), (337.5, 424), (342, 445), (347.5, 466), (351.7, 482)],
               fill=[[(423, 408), (472, 404), (473, 490), (469, 508), (457, 502), (450, 491), (443, 479), (435, 463), (428, 447), (422, 427)]],
               belt=[(358, 499, 515), (405, 501.7, 518.5), (443, 502.5, 523), (465, 498, 524)]),
    -150: dict(frame=387, neck=[(396, 332), (403, 331.5), (411, 331.5), (423, 333.7), (433, 338.3), (440, 344), (443.3, 349.5)],
               L=[(345, 375), (345, 400), (346, 420), (348.5, 437), (353, 455), (355.8, 473)],
               R=[(480, 363), (481, 380), (482, 400), (484, 420), (486, 445), (489, 465), (491, 482)],
               belt=[(363, 498, 514), (400, 500.8, 516.7), (450, 500, 519), (486, 496.7, 522.5)]),
    -165: dict(frame=391, neck=[(400, 332.5), (410, 331.3), (423, 332.3), (433, 335), (441.5, 339), (447.5, 345.5)],
               L=[(345, 374), (346, 405), (349, 425), (352.5, 445), (354.7, 463)], R=[(492, 364), (493, 390), (494, 410), (494.5, 435), (496, 455), (497.8, 470)],
               belt=[(363, 498, 514), (400, 500.8, 516.7), (453, 500, 518), (490, 496.7, 521.7)]),
    180: dict(frame=398, neck=[(385.5, 339), (393, 337.8), (406.5, 337), (420, 337.5), (428, 338), (431.7, 339)],
              L=[(328, 372), (328, 395), (329, 415), (330.5, 440), (331.7, 457)], R=[(483.5, 370), (484, 395), (484.5, 415), (485, 440), (484.7, 461)],
              belt=[(343, 499, 515), (373, 502.5, 518), (423, 502.5, 519), (473, 500, 520.8)]),
    165: dict(frame=408, neck=[(387.5, 350.5), (393, 344.5), (400, 340), (407, 337.8), (417, 337.3), (427, 338.5), (437.5, 340.5)],
              L=[(341, 372), (340, 395), (339.5, 415), (340, 440), (340.5, 458)], R=[(489, 372), (488, 395), (487, 415), (486, 440), (485.5, 462)],
              out=[[(318, 500), (347.3, 500), (347.8, 510), (347.3, 519), (345.5, 524.5), (341.8, 532.5), (339.6, 538.5), (338.2, 545), (336.3, 555), (318, 555)]],
              belt=[(348, 498, 516.7), (378, 501.7, 518), (433, 500.8, 517.5), (473, 496.7, 515)]),
    150: dict(frame=413, neck=[(403, 352.5), (406, 348.5), (411.7, 343), (420, 339), (428, 337.7), (440, 338.7), (451.5, 339.5)],
              L=[(362, 374), (361, 400), (359.5, 430), (358.6, 455), (357.6, 474)], R=[(498, 377), (498, 400), (497.5, 425), (495, 450), (492.5, 468)],
              out=[[(330, 499), (362, 499), (362.5, 508), (361.5, 519), (358.3, 525.5), (355.3, 531.5), (352.2, 540.5), (350.3, 550), (348.4, 560), (330, 560)]],
              belt=[(363, 500, 520.8), (400, 501.7, 519), (453, 499, 516.7), (481, 495.8, 514)]),
    135: dict(frame=418, neck=[(408, 357), (410.5, 350.8), (415, 345.8), (421.7, 340.8), (430, 337.6), (440, 336.8), (452.5, 336.8)],
              R=[(495, 380), (496, 397), (495.5, 415), (493, 440), (490, 462), (486.3, 478), (484.2, 483.8), (481.5, 488.8), (477.8, 495)],
              fill=[[(411, 406), (405, 402), (366, 404), (366, 498), (378, 500), (384, 488), (391, 471), (398, 455), (405, 439), (411, 422)]],
              out=[[(335, 497), (374, 497), (374.5, 503), (373.5, 513), (371.3, 522.5), (367, 530), (363, 538.5), (360, 545), (357.2, 555), (354.8, 565), (335, 565)]],
              belt=[(373, 498, 522), (400, 500.8, 521), (453, 498, 515), (478, 495, 512.5)]),
    120: dict(frame=422, neck=[(405.8, 358.5), (410, 352), (416.5, 345.8), (425, 340.8), (433, 338.7), (441, 338.5), (449, 339)],
              R=[(490.5, 388), (491.5, 405), (490, 422), (486, 440), (481, 457), (476, 474), (472.5, 488)],
              fill=[[(430, 404), (422, 404), (378, 406), (376, 512), (392, 512), (398, 506), (405, 496), (409, 481), (414, 463), (420, 447), (427, 431)]],
              belt=[(380, 503, 526), (398, 502, 524), (427, 500.5, 518), (466, 496.7, 512.5)]),
    105: dict(frame=426, neck=[(398, 359), (402, 353.5), (407, 349), (415, 342.8), (423, 338.2), (431.5, 336.5), (443, 336.7)],
              L=[(349, 518), (347.5, 543), (343.5, 565), (340.5, 587), (336, 630), (333.5, 650), (332.5, 662)],
              R=[(476, 415), (475, 428), (471, 441), (467, 454), (462, 472), (457, 484), (453, 494), (453, 500), (454, 510), (456.8, 515), (463.4, 531), (468.8, 550)],
              fill=[[(430, 406), (420, 402), (372, 408), (364, 420), (361, 440), (357, 460), (351, 483), (348, 512), (412, 512), (414, 494), (417, 476), (422, 455), (427, 438)]],
              out=[[(335, 516), (349.5, 516), (348.9, 522), (335, 522)]],
              belt=[(348, 497.5, 515), (375, 500, 519.5), (400, 501, 521.5), (425, 499, 518), (453, 495.5, 511.7)]),
    90: dict(frame=429, neck=[(393, 358.5), (398, 353.5), (403, 349), (413, 342.5), (423, 337.8), (430, 336.8), (436.7, 337.2)],
             R=[(457.3, 430), (456.8, 437), (455.2, 450), (453, 464), (450.2, 478), (446.2, 489), (443, 497), (441.2, 503), (442.7, 513), (447, 527), (451, 541), (456, 554), (458.5, 558)],
             fill=[[(444, 408), (436, 404), (384, 406), (374, 416), (372, 440), (371, 460), (371, 482), (371, 512), (438, 512), (437, 494), (438, 474), (438, 455), (441, 440),
                   (446, 424)], [(428, 489), (449, 486), (453, 495), (453, 512), (428, 512)]],
             belt=[(344, 497, 517), (382, 498, 520.5), (428, 498.5, 517.5), (442, 497.5, 512.5)]),
    75: dict(frame=435, neck=[(386, 358.5), (387.5, 362.5), (391, 365.5), (398, 361.5), (407, 353), (417, 345.5), (427, 339.7), (433, 337.5)],
             fill=[[(400, 402), (395, 408), (399, 425), (403, 445), (406, 468), (410, 490), (417, 503), (424, 512), (445, 512), (452, 498), (460, 480), (460, 405)]],
             belt=[(341, 497.5, 519), (395, 499, 519), (425, 499, 517.5), (440, 498, 514)]),
    60: dict(frame=438, neck=[(384, 358.3), (386.5, 363), (391.5, 366), (398, 364), (405, 357), (413, 350), (422, 342.3), (429, 338)],
             L=[(351, 402), (349, 412), (346, 430), (343.5, 450), (343.5, 470), (343.5, 486), (341, 498), (339.5, 503), (339.5, 520), (338.5, 527), (337.5, 535), (335, 552), (331, 568)],
             fill=[[(414, 402), (410, 412), (414, 429), (421, 447), (428, 463), (434, 481), (438, 498), (445, 506), (452, 504), (462, 490), (466, 405)], [(336, 472), (349, 474),
                   (349.5, 494), (336, 496)]], belt=[(341, 497, 516), (355, 497.5, 518), (400, 498, 520), (446, 496.7, 515)], slit=(296, 305, 891)),
    45: dict(frame=443, neck=[(385.8, 354.5), (387.3, 361), (388.5, 366), (396, 366.6), (404.5, 365.6), (413, 356.7), (421.7, 349), (430, 342.3), (435, 338.2)],
             L=[(340, 385), (337, 397), (336, 405), (337, 425), (339.5, 450), (341.5, 470), (342.5, 486)],
             fill=[[(436, 404), (432, 411), (436, 428), (442, 445), (448, 459), (454, 471), (459, 482), (466, 478), (474, 470), (474, 404)]],
             belt=[(343, 495, 514), (377, 498, 518), (423, 498, 519), (457, 496.7, 512)], slit=(309, 333, 903)),
    30: dict(frame=449,
             neck=[(393, 350.5), (394.2, 358), (395.3, 363.5), (401, 364.6), (410, 365.2), (418, 365.2), (425, 357.5), (431.7, 350), (436, 343.5), (437, 336.5)],
             L=[(340, 380), (339, 395), (338.5, 415), (340, 438), (342.5, 455), (345, 469)],
             R=[(482, 360), (482, 370), (482.5, 395), (482, 420), (481.5, 445), (480.8, 462)],
             belt=[(349, 493, 513), (373, 494, 516), (417, 498, 520), (470, 496.7, 511)], slit=(348, 374, 908)),
    15: dict(frame=457,
             neck=[(400.8, 347.5), (401.7, 356.5), (403.2, 363), (406, 365), (414, 365.6), (424, 366), (433, 366.3), (437, 364), (441.7, 355), (445.5, 347), (445.8, 339.2)],
             L=[(345, 374), (344.5, 395), (344, 410), (345, 430), (347.5, 450), (350, 466)], R=[(500, 360), (500, 395), (499, 415), (498, 440), (498, 454)],
             belt=[(358, 495, 512), (383, 496.7, 517), (433, 499, 520.8), (486, 496.7, 516)], slit=(400, 425, 908)),
}


# The lower frames (belt, skirt, hem): the arms are out of the way there.  top = first usable row (else TOP)


LOW = {
    45: dict(frame=1504, belt=[(336, 491, 513), (370, 492, 513.5), (400, 493, 514), (425, 493.5, 514), (440, 494.5, 514)], slit=(315, 338, 890), top=479),
    60: dict(frame=1500, belt=[(342, 490, 512), (375, 492.5, 513.5), (400, 493, 514), (425, 495.5, 515), (440, 496.5, 516.5)], slit=(327, 340, 883), top=479),
    75: dict(frame=1495, belt=[(346, 490, 512), (375, 492.5, 513.5), (395, 494.5, 514), (420, 498, 516.5), (436, 497.5, 516)], top=474),
    90: dict(frame=1490, belt=[(349, 490, 511), (375, 493, 513), (400, 497, 516), (420, 499, 517.5), (438, 498.5, 512.5)]),
    105: dict(frame=1487, belt=[(352, 491, 510), (375, 494.5, 513), (400, 498, 515.5), (425, 498.5, 514.5), (441, 497, 510)]),
    120: dict(frame=1483, belt=[(349, 491, 510), (370, 495, 513), (395, 498, 515.5), (420, 497.5, 513.5), (440, 496, 510)]),
    135: dict(frame=1479, belt=[(331, 490, 510), (355, 495, 513.5), (385, 497.5, 515), (415, 496, 513.5), (437, 494, 509)]),
    150: dict(frame=1475, belt=[(319, 490, 510), (345, 494.5, 513.5), (375, 496.5, 515), (410, 495.5, 513), (430, 492.5, 509.5)]),
    165: dict(frame=1471, belt=[(318, 490.5, 510), (345, 494.5, 513.5), (375, 496.5, 515.5), (410, 495.5, 513.5), (431, 492, 509)]),
    180: dict(frame=1467, belt=[(327, 492, 510), (350, 495, 513.5), (385, 496, 514.5), (420, 495, 512.5), (443, 492.5, 509)]),
    -165: dict(frame=1463, belt=[(336, 494.5, 510.5), (370, 496.5, 514), (400, 497, 514), (430, 495.5, 512.5), (452, 491.5, 509)]),
    -150: dict(frame=1460, belt=[(341, 495, 510), (370, 497.5, 514.5), (400, 497.5, 515), (430, 495.5, 513), (453, 490.5, 509)]),
    -135: dict(frame=1456, belt=[(341, 496, 511), (365, 498, 514.5), (395, 498, 515), (425, 495, 513), (447, 490, 510)]),
    -120: dict(frame=1454, belt=[(338, 496.5, 511), (360, 498.5, 515), (385, 498, 515), (410, 494.5, 512.5), (438, 488.5, 511)]),
    -105: dict(frame=1451, belt=[(332, 497, 510.5), (355, 499, 515.5), (380, 498, 515.5), (405, 494.5, 513.5), (427, 490, 513)]),
    -90: dict(frame=1446, belt=[(330, 499, 514), (350, 500, 518), (375, 498, 517), (400, 494, 515), (418, 490, 516)]),
    -75: dict(frame=1440, belt=[(315, 498.5, 516.5), (345, 497, 516), (380, 494, 516.5), (403, 489, 517)], slit=(414, 429, 893), top=462),
    -60: dict(frame=1433, belt=[(303, 494, 514), (335, 495, 515.5), (365, 494.5, 517), (400, 491, 518)], slit=(418, 447, 903), top=481),
    -45: dict(frame=1429, belt=[(310, 492.5, 513.5), (360, 493.5, 516), (412, 491.5, 517.5)], slit=(418, 445, 903), top=481),
}


# The middle of the trunk at the belt in the upper frames (frame pixels; where an arm hides one end of the belt: from the
# free end and the belt's width).
UCX = {0: 416.8, 15: 421.6, 30: 409.4, 45: 399.9, 60: 392.8, 75: 391.2, 90: 392.5, 105: 398.4, 120: 414.4, 135: 421.0, 150: 422.8, 165: 411.8, 180: 408.9,
       -165: 426.2, -150: 424.4, -135: 415.2, -120: 407.8, -105: 400.9, -90: 393.3, -75: 382.7, -60: 377.0, -45: 385.6, -30: 401.3, -15: 419.3}
# The trunk's cross-section at some rows (belt at YB): half width, half depth, how far its middle lies in front of the belt's
# middle (frame pixels).
BODY = np.array([(345, 25, 28, -24), (355, 34, 31, -24), (365, 45, 35, -23.5), (372, 58, 39.5, -22), (380, 66, 42.5, -21.5), (390, 71, 45, -21),
                 (400, 74, 47, -19), (410, 74.5, 50, -16), (420, 74.5, 52, -13), (430, 74.5, 53.5, -10), (440, 74.5, 54.5, -7), (450, 74.5, 55, -6),
                 (460, 74, 54.5, -5), (476, 72, 52.7, -4.3), (492, 68, 51, -2), (501, 65.25, 49.5, 0)], float)
SIZE = 0.975
BELTW = (65.25, 49.5)                        # half the trunk's width and depth at the belt

# The hem: where one piece of it ends and the next begins (frame pixels); None = the front opening lies between.
HEM = {0: [291, 321, 470, 512.5, 537], 15: [305, 318, 358.5, 472, 524, 556], 30: [298, 314.5, 479, 521],
       45: [289, 297, 315, None, 341, 397.5, 493.5, 501], 60: [321, 328, None, 344, 386.5, 442.5, 484, 513], 75: [336, 374.5, 428, 470.5, 513],
       90: [308, 327.5, 381, 431, 501, 508], 105: [291, 335.5, 480, 497], 120: [265, 283.5, 437.5, 482], 135: [244, 404, 463, 483],
       150: [235, 498], 165: [251, 318.5, 494, 525], 180: [286, 327.5, 492.5, 541], -165: [310, 328.5, 398.5, 475.5, 541],
       -150: [312, 322, 387.5, 467, 536], -135: [306, 367.5, 459, 524], -120: [305, 357.5, 448.5, 512.5, 526], -105: [299, 483, 506],
       -90: [253, 409, 447], -75: [233, 343.5, 392.5, 414, None, 431, 438], -60: [259, 370.5, 418, None, 449, 473],
       -45: [261, 320.5, 418, None, 448, 474.5, 494], -30: [290, 345.5, 506, 533], -15: [301, 337.5, 378.5, 492, 526.5, 541]}
# Hem points (frame pixels) marked by hand where the trim cannot be seen.
HEM_AT = {60: [[(321, 879), (324, 885), (328, 893)]], -135: [[(306, 880), (314, 885.5), (322, 890.5), (330, 893)], [(497, 901), (523, 902.5)]],
          -120: [[(305, 877), (313, 882), (321, 887.5), (331, 894)]], -105: [[(299, 887), (306, 892), (313, 898.5), (322, 904.5)]],
          -150: [[(312, 866.5), (321, 871.5)]], -90: [[(253, 920), (262, 929), (272, 936.5), (281, 942.5), (290, 946.5)]],
          -75: [[(233, 915), (243, 926.5), (252, 936), (262, 943), (275, 949.5), (287, 955.5), (300, 959.5)], [(431, 889.5), (437, 891.5)]],
          90: [[(502, 880.5), (508, 877)]], 45: [[(290, 879), (296, 884)], [(494, 911), (500, 905)]], 30: [[(298, 879), (306, 885), (314, 890)]],
          75: [[(336, 918), (345, 923.5), (355, 926)]], -165: [[(310, 878), (319, 883), (328, 888)]], 120: [[(428, 924.2), (432, 923), (437, 921.5)], [(438, 895), (446, 893)]],
          135: [[(464, 877.5), (470, 873), (476, 867), (482, 859)]]}
# About the middle of the front opening in the saved picture (row, x): where to look for it.
OPENING = {0: [(425, 302), (640, 303), (1200, 318)], 15: [(425, 247), (700, 246), (1210, 252)], 30: [(440, 229), (700, 213), (1215, 200)],
           -15: [(425, 322), (700, 335), (1210, 365)], -30: [(425, 342), (700, 365), (1220, 385)],
           45: [(430, 186), (700, 166), (1230, 150)], 60: [(470, 144), (700, 128), (1120, 125)],
           -45: [(440, 356), (700, 372), (1210, 400)], -60: [(440, 375), (700, 405), (1160, 430)], -75: [(1030, 466), (1180, 468)]}
# The blue strip between the chest's two gold bands in the saved picture: (row, x), only where it can be seen.
CHEST_STRIP = {0: [(150, 307.5), (180, 306.5), (220, 306), (260, 306), (300, 305.5), (340, 305)],
               15: [(150, 258.5), (180, 256.5), (190, 255.5), (220, 252), (240, 250.5), (260, 250.5), (300, 250), (332, 249.5)],
               30: [(152, 257), (180, 254), (200, 251), (220, 247.5), (240, 245), (260, 243.5), (290, 240.5), (310, 238.5), (335, 235)],
               45: [(148, 234), (165, 230.5), (180, 226), (200, 220.5), (220, 215), (240, 213), (260, 213), (280, 211), (300, 207.5), (330, 203.5)],
               60: [(175, 187.5), (190, 183), (200, 180), (220, 174), (240, 169.5), (260, 167), (280, 164), (300, 161), (318, 158.5)],
               -15: [(150, 310), (180, 312.5), (200, 315), (220, 317), (260, 318), (300, 319), (340, 320)],
               -30: [(150, 313.5), (165, 316), (180, 318.5), (200, 322.5), (220, 326), (240, 328.3), (260, 329), (280, 330), (300, 331.8), (320, 333), (337, 334)],
               -45: [(145, 310), (157, 312), (170, 316), (187, 322.5), (200, 327.5), (217, 332), (243, 335), (277, 336), (303, 336.5), (332, 337.5)],
               -60: [(145, 325), (160, 328), (180, 333.5), (200, 339), (220, 344), (240, 347.5), (260, 349), (280, 350.5), (300, 352), (325, 354)]}
TIP = (105, 120, 135, 150)                   # views in which the tip of the pouch looks out at the left: cut off

# ---------------------------------------------------------------------------------------------------- the front photo
# All in the photo's pixels, made as large as the saved pictures (x PHOTO_SCALE).
PHOTO_SCALE = 0.8767
PHOTO_SHOULDER, PHOTO_HEM, PHOTO_LINING_END = 511.1, 1578.0, 1540.0           # rows
# the opening's edges: row, left, right
PHOTO_OPENING = np.array([(505, 486, 494), (700, 485.5, 494), (820, 484, 493.5), (940, 482, 494), (1000, 476, 495), (1045, 472, 497), (1105, 470.5, 498), (1125, 469, 498.7),
                          (1165, 467, 500), (1205, 465, 501.5), (1250, 464, 503), (1285, 463, 504.2), (1325, 461, 505.5), (1400, 459, 508.5), (1445, 457.6, 509.6), (1485, 456, 511.5),
                          (1525, 454.8, 513.5), (1565, 453.6, 515.5)], float)
# the blue strip on the chest: row, middle
PHOTO_STRIP = np.array([(530, 497.6), (545, 494.9), (560, 494), (580, 492.8), (600, 491.8), (620, 490.8), (640, 490.2), (660, 489.4), (680, 489.5), (700, 489.5), (722, 488.8)], float)
PIPING, GOLD_TRIM = 6.5, 13.5                # the trim along the hem (saved pixels): blue-green piping, gold braid above it
# Its colours: median Lab of the red cloth and of the gold at some heights (0 = shoulders, 1 = hem). Rows: height, L, a, b.
PHOTO_RED = np.array([(0.03, 29.5, 47, 36), (0.09, 29, 47.5, 36), (0.16, 31.5, 51, 39.5), (0.28, 29.5, 50, 37.5), (0.36, 30, 50, 38), (0.5, 29.5, 49, 37),
                      (0.64, 28, 48, 36), (0.72, 27, 47, 36), (0.80, 22, 41, 30), (0.87, 19, 38, 27), (0.93, 16.5, 38, 27), (0.98, 17, 40, 29)])
PHOTO_GOLD = np.array([(0.02, 51, 17, 40), (0.08, 53, 16, 41), (0.17, 46, 14, 37), (0.375, 45, 18, 38), (0.525, 43, 20, 36), (0.675, 42, 20, 37), (0.825, 39, 20, 38),
                       (0.95, 35, 18, 34)])
# the red's and the gold's colour at every lightness: L, a, b
RED_CURVE = np.array([(0, 18, 4), (5, 24, 9), (10, 30, 16), (15, 35, 23), (20, 40, 28), (25, 46, 34), (30, 51, 39), (35, 57, 44), (40, 62, 47), (45, 65, 48), (50, 64, 48),
                      (60, 55, 46), (100, 5, 10)])
GOLD_CURVE = np.array([(0, 3, 4), (10, 9, 13), (15, 11, 17), (20, 14, 23), (25, 17, 28), (30, 18, 31), (35, 18, 33), (40, 18, 36), (45, 17, 37), (50, 17, 39), (55, 15, 41),
                       (60, 14, 42), (65, 12, 43), (70, 9, 42), (75, 5, 42), (100, 0, 20)])
LEVEL = np.array([(0.14, 31.0), (0.335, 28.8), (0.42, 29.2), (0.507, 29.3), (0.60, 28.4), (0.665, 27.6)])      # height, mean lightness of the plain red cloth
# The plain cloth's lightness = slow light + folds (long, upright) + clouds (round) + rest; how strong each is in the result
# (the video's folds are flatter than the photo's, its clouds are compression and shadows of the arms).
GAIN = dict(slow=0.85, fold=1.9, cloud=0.6, rest=1.3, dark=22.0)  # dark: how much darker than the photo's cloth the shadows can get
GOLD_GAIN = 1.25
YOKE_RED, BAND_RED = (24.0, 0.95), (11.0, 0.9)     # the ground between the gold threads: lightness, spread
GROUND = (0.31, 0.46)                              # its share of the embroidery: yoke, border

# -------------------------------------------------------------------------------------------------------- for views.json
# turn angles measured in the frames (belt buckle, side discs, shoulder distance): upper frame, lower frame
MEASURED = {0: -2, -15: -15.5, -30: -31, -45: -44, -60: -57.5, -75: -75, -90: -91, -105: -103, -120: -121, -135: -134, -150: -151, -165: -163.5,
            180: 180, 165: 164, 150: 150, 135: 134.5, 120: 120.5, 105: 106.5, 90: 92, 75: 75.5, 60: 58, 45: 46, 30: 30.7, 15: 15}
MEASURED_LOW = {-45: -44, -60: -59, -75: -76, -90: -91, -105: -106, -120: -120, -135: -134, -150: -152, -165: -164, 180: 179, 165: 165, 150: 152,
                135: 135, 120: 120, 105: 102, 90: 91, 75: 73.5, 60: 59, 45: 44.7}
COLLAR_ROW, SHOULDER_ROW = 34.8, (SHOULDER - CY) * 2 + 0.5                     # saved pixels, the same rows in all views
SHARE = dict(hip=0.342, knee=0.662, ankle=0.961)                               # between the shoulders and the hem (from the photo)
STITCHES = 23.0                                                                # the border begins with stitches, this much above its upper gold line
NOTE = ("turn: 0 = facing the camera, + = the person's LEFT side comes to the front, 180 = back. Points are (x, y) in the saved pictures' pixels. "
        "turn_measured / turn_measured_lower: the turn measured in the frames of the upper and the lower part (+-2 degrees). "
        "Collar, shoulder and belt rows are the same in all views; hip, knee and ankle are fixed shares between shoulder and hem. "
        "hem_band_top: the border's first row of stitches (in the middle; _5: for five parts across; _estimated: not seen there, taken from the neighbours and the hem). "
        "edges: [row, left, right]; at the collar with the neck opening in between; collar_pieces: the rows where the cut-out has more than one piece, with all their ends.")


# ---------------------------------------------------------------------------------------------------------- small tools
def to_lab(bgr):
    return cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def to_bgr(lab):
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR) * 255, 0, 255)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def polygon(shape, pts, ss=8):
    """A polygon's coverage, 0..1, with a soft edge of about a pixel."""
    h, w = shape
    p = np.asarray(pts, np.float64)
    x0, y0 = np.floor(p.min(0)).astype(int) - 3
    x1, y1 = np.ceil(p.max(0)).astype(int) + 4
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    big = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    # pixel (x, y) covers x..x+1 of the drawing: its centre is x + 0.5
    cv2.fillPoly(big, [np.round((p + 0.5 - [x0, y0]) * ss).astype(np.int32)], 255)
    out = np.zeros((h, w), np.float32)
    out[y0:y1, x0:x1] = cv2.resize(big, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return out


def push_pull(img, weight, levels=8):
    """img where weight is 1; elsewhere a smooth continuation of it."""
    pyr = [(img.astype(np.float32) * weight[..., None], weight.astype(np.float32))]
    for _ in range(levels):
        c, a = pyr[-1]
        if min(c.shape[:2]) < 4:
            break
        pyr.append((cv2.pyrDown(c), cv2.pyrDown(a)))
    c, a = pyr[-1]
    cur = c / np.maximum(a, 1e-6)[..., None]
    for c, a in pyr[-2::-1]:
        up = cv2.pyrUp(cur, dstsize=(c.shape[1], c.shape[0]))
        k = np.minimum(a * 4, 1)[..., None]
        cur = np.where(a[..., None] > 1e-3, c / np.maximum(a, 1e-3)[..., None], 0) * k + up * (1 - k)
    return cur


def biggest(mask):
    n, l, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    return l == 1 + np.argmax(st[1:, 4])


def guided(x, r, eps):
    """Smooths small differences (video compression blocks), keeps edges and folds."""
    k = (2 * r + 1, 2 * r + 1)
    m = cv2.boxFilter(x, -1, k)
    var = cv2.boxFilter(x * x, -1, k) - m * m
    a = var / (var + eps)
    return cv2.boxFilter(a, -1, k) * x + cv2.boxFilter(m - a * m, -1, k)


def curve(table, l, c):
    return np.interp(l, table[:, 0], table[:, c])


def nb(x, m, sx, sy):
    """Mean of x where m, blurred."""
    g = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy)
    return cv2.GaussianBlur((x * m).astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy) / np.maximum(g, 1e-4), g


def over(lab, new, m):
    return lab * (1 - m[..., None]) + new * m[..., None]


# ---------------------------------------------------------------------------------------- the cut-out of an upper frame
def robe_colours(lab):
    """Surely robe by its colour: (red cloth, gold)."""
    c, hue = np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    red = (lab[..., 1] > 14) & (hue > -25) & (hue < 60) & (c > 16)
    gold = (hue >= 48) & (hue < 100) & (c > 13) & (lab[..., 0] > 14) & (lab[..., 2] > 10)
    return red, gold


def allowed_region(v, shape):
    """1 where the trunk may be, by the hand-marked limits (soft edges)."""
    h, w = shape
    ok = np.ones(shape, np.float32)
    n = v["neck"]
    above = [(0, n[0][1]), *n, (w, n[-1][1]), (w, 0), (0, 0)]
    ok *= 1 - polygon(shape, above)
    for side in ("L", "R"):
        if side in v:
            c = v[side]
            far = -1 if side == "L" else w + 1
            top = [(c[0][0], 300)] if c[0][1] < 420 or v.get(side + "_up", False) else []
            chain = top + list(c)
            ok *= 1 - polygon(shape, [(far, chain[0][1]), *chain, (far, chain[-1][1])])
    for p in v.get("out", ()):
        ok *= 1 - polygon(shape, p)
    return ok


def hem_line(img, v):
    """For every column the lowest row of the hem's gold trim (nan outside the robe); over the front opening a line from
    one panel's corner to the other's."""
    red, gold = robe_colours(to_lab(img))
    robe = (red | gold).astype(np.uint8)
    robe[:300] = 0
    robe = cv2.morphologyEx(robe, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(robe)
    robe = lab == 1 + np.argmax(st[1:, 4])
    line = np.full(img.shape[1], np.nan)
    for x in np.nonzero(robe[780:].any(0))[0]:
        line[x] = np.nonzero(robe[:, x])[0][-1]
    if "slit" in v:
        a, b = v["slit"][:2]
        line[a:b + 1] = np.nan
        ya = np.nanmax(line[a - 5:a]) if np.isfinite(line[a - 5:a]).any() else np.nan
        yb = np.nanmax(line[b + 1:b + 6]) if np.isfinite(line[b + 1:b + 6]).any() else np.nan
        line[a:b + 1] = np.linspace(ya, yb, b - a + 1)
    xs = np.nonzero(np.isfinite(line))[0]
    # single columns that jumped up (dark spots) follow their neighbours
    s = line[xs]
    m = median_filter(s, 5, mode="nearest")
    s = np.where(np.abs(s - m) > 2.5, m, s)
    cut = np.nonzero((np.abs(np.diff(s)) > 3.2) | (np.diff(xs) > 1))[0] + 1
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(s)]):
        s[a:b] = gaussian_filter1d(s[a:b].copy(), min(3.0, (b - a) / 4), mode="nearest")
    line[xs] = s
    return line


def background(img):
    """The picture without the person: the wall as a smooth surface (cubic fit), floor and skirting board as the local
    mean of what is around the person."""
    h, w = img.shape[:2]
    lab = to_lab(img)
    far = np.r_[10:110, w - 110:w - 10]
    rows = np.median(lab[:, far], axis=1)
    d = np.sqrt((((lab - rows[:, None]) * [1, 1.4, 1.4]) ** 2).sum(2))
    person = cv2.morphologyEx((d > 14).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    person[:, :100] = 0
    person[:, w - 100:] = 0
    near = cv2.dilate(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    out = push_pull(img, (~near).astype(np.float32))
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = xx / w * 2 - 1, yy / 730 * 2 - 1
    terms = [x ** i * y ** j for i in range(4) for j in range(4) if i + j <= 3]
    use = ~near & (yy < 728) & (yy > 150)
    A = np.stack([t[use] for t in terms], 1)[::7]
    T = img[use].astype(np.float64)[::7]
    keep = np.ones(len(A), bool)
    for _ in range(3):
        k, *_ = np.linalg.lstsq(A[keep], T[keep], rcond=None)
        r = np.abs(T - A @ k).max(1)
        keep = r < 3 * np.median(r[keep]) + 1
    fit = sum(t[..., None] * c for t, c in zip(terms, k))
    top = smoothstep((731 - yy) / 4.0)[..., None]
    return (fit * top + out * (1 - top)).astype(np.float32)


def cut_below_armpit(fg, v, rows=45):
    """From the last marked point of each side on downwards, follow the trunk's own edge (the first wall pixel outside
    it) and clear everything outside of it: this separates a hanging sleeve from the trunk."""
    for side, sign in (("L", -1), ("R", 1)):
        if side not in v:
            continue
        (xa, ya), (x, y0) = v[side][-2], v[side][-1]
        slope = np.clip((x - xa) / max(y0 - ya, 1), -0.8, 0.8)
        for y in range(int(np.ceil(y0)), int(y0) + rows):
            x += slope
            e = None
            for k in sorted(range(-9, 10), key=abs):        # the edge nearest to where it is expected
                q = int(round(x)) + k
                if fg[y, q - sign] and fg[y, q - 2 * sign] and not fg[y, q] and not fg[y, q + sign]:
                    e = q
                    break
            if e is not None:
                slope = np.clip(0.8 * slope + 0.2 * (e - x + slope), -0.8, 0.8)
                x = e
            q = int(round(x))
            if sign < 0:
                fg[y, :q + 1] = False
            else:
                fg[y, q:] = False
    return fg


def smooth_sides(fg, full, xs, y0=560):
    """The skirt's left and right outline below the hips without small dents. Returns the mask and, for the rows it
    touched, the two outlines (parts of a pixel)."""
    h, w = fg.shape
    left, right = np.full(h, np.nan), np.full(h, np.nan)
    for x_hem, out, first in ((xs[0], left, True), (xs[-1], right, False)):
        y1 = int(full[min(max(x_hem + (4 if first else -4), 0), w - 1)]) - 8
        e = []
        for y in range(y0 - 20, y1):
            c = np.nonzero(fg[y])[0]
            e.append((c[0] if first else c[-1]) if len(c) else np.nan)
        e = np.array(e, np.float64)
        i = np.arange(len(e))
        ok = np.isfinite(e)
        e = np.interp(i, i[ok], e[ok])
        soft = gaussian_filter1d(median_filter(e, 21, mode="nearest"), 6, mode="nearest")
        f = smoothstep(np.arange(len(e) - 20) / 14.0)                 # no step where the smoothing begins
        raw = gaussian_filter1d(e, 1.0, mode="nearest")
        out[y0:y1] = soft[20:] * f + raw[20:] * (1 - f)
    for y in range(y0, h):
        if np.isfinite(left[y]):
            a = int(np.ceil(left[y]))
            fg[y, :a] = False
            fg[y, a:a + 12] = True
        if np.isfinite(right[y]):
            b = int(np.floor(right[y]))
            fg[y, b + 1:] = False
            fg[y, b - 11:b + 1] = True
    return fg, left, right


def no_nibs(fg, y0, y1):
    """Cuts the small corners off that the armpits leave on the chest's outlines (only cuts, never adds)."""
    for first in (True, False):
        e = np.array([(np.nonzero(fg[y])[0][0 if first else -1]) for y in range(y0 - 25, y1 + 12)], np.float64)
        s = gaussian_filter1d(e, 5, mode="nearest")
        for k in range(25, 25 + y1 - y0):
            y = y0 - 25 + k
            if first and e[k] < s[k] - 0.6:
                fg[y, :int(round(s[k]))] = False
            if not first and e[k] > s[k] + 0.6:
                fg[y, int(round(s[k])) + 1:] = False
    return fg


def row_edges(alpha, y0, y1):
    """Left and right edge of the trunk for the rows y0..y1-1 (smooth, with parts of a pixel)."""
    xl, xr = np.full(y1 - y0, np.nan), np.full(y1 - y0, np.nan)
    for y in range(y0, y1):
        r = np.nonzero(alpha[y] > 0.5)[0]
        if len(r):
            i, j = r[0], r[-1]
            xl[y - y0] = i - (alpha[y, i] - 0.5) / max(alpha[y, i] - alpha[y, i - 1], 1e-3)
            xr[y - y0] = j + (alpha[y, j] - 0.5) / max(alpha[y, j] - alpha[y, j + 1], 1e-3)
    ok = np.isfinite(xl)
    i = np.arange(y1 - y0)
    xl, xr = np.interp(i, i[ok], xl[ok]), np.interp(i, i[ok], xr[ok])
    return xl, xr


def belt_lines(v, w=832):
    """Top and bottom row of the green belt for every column."""
    b = np.array(v["belt"], np.float64)
    x = np.clip(np.arange(w), b[0, 0], b[-1, 0])            # level outside the marked places
    k = len(b) - 1 if len(b) <= 3 else 3
    spl = [make_interp_spline(b[:, 0], b[:, c], k=k) if k != 3 else PchipInterpolator(b[:, 0], b[:, c]) for c in (1, 2)]
    return spl[0](x), spl[1](x)


def cut_out(img, v):
    """The trunk as a yes/no mask and a soft one, without anything painted in yet.
    Returns a dict: alpha (0..1), fg, fill (the covered areas, 0..1), hem (row per column), ok, wall."""
    h, w = img.shape[:2]
    ok = allowed_region(v, (h, w))
    lab = to_lab(img)
    red, gold = robe_colours(lab)
    hem = hem_line(img, v)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xs = np.nonzero(np.isfinite(hem))[0]
    full = np.interp(np.arange(w), xs, hem[xs])
    full[:xs[0]], full[xs[-1] + 1:] = hem[xs[0]], hem[xs[-1]]
    below = yy - (full[None] + TRIM)                                  # > 0: under the hem
    wall = background(img)
    d = np.sqrt((((lab - to_lab(wall)) * [1, 1.4, 1.4]) ** 2).sum(2))
    fg = np.where(yy < 728, (d > 9.5) | red, red | gold)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    fg &= (ok > 0.5) & (below < 0)
    fill = np.zeros((h, w), np.float32)
    for p in v.get("fill", ()):
        fill = np.maximum(fill, polygon((h, w), p))
    fg |= (fill > 0.5) & (ok > 0.5)
    if "slit" in v:                                                   # the front opening: its dark lining is robe too
        c0, c1 = v["slit"][:2]
        for y in range(715, int(np.nanmax(hem)) + 4):
            r = np.nonzero(red[y] & (ok[y] > 0.5))[0]
            if len(r):
                fg[y, r[0]:r[-1] + 1] = True
        fg &= below < 0
    light = (lab[..., 0] > 36) & (np.hypot(lab[..., 1], lab[..., 2]) < 17)
    for side in ("L", "R"):
        if side in v:
            xc = int(np.mean([q[0] for q in v[side]]))
            half = slice(0, xc + 12) if side == "L" else slice(xc - 12, w)
            ya = int(v[side][0][1]) + 45 if v[side][0][1] < 420 else int(v[side][0][1])
            zone = np.zeros((h, w), bool)
            zone[ya:700, half] = True
            n, l, st, _ = cv2.connectedComponentsWithStats((light & fg & zone).astype(np.uint8), connectivity=4)
            edge = cv2.dilate((~fg).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            for k in np.unique(l[edge & zone]):
                if k:
                    fg[l == k] = False
    fg = cut_below_armpit(fg, v)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    fg = binary_fill_holes(biggest(fg))
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    smooth = cv2.morphologyEx(cv2.copyMakeBorder(fg.astype(np.uint8), 8, 8, 8, 8, cv2.BORDER_REPLICATE), cv2.MORPH_OPEN, e)[8:-8, 8:-8] > 0
    for side in ("L", "R"):
        if side in v and v[side][-1][1] < 512:
            ya = int(v[side][-1][1])
            xc = int(np.mean([q[0] for q in v[side]]))
            half = slice(0, xc + 25) if side == "L" else slice(xc - 25, w)
            fg[ya - 18:min(ya + 34, 512), half] &= smooth[ya - 18:min(ya + 34, 512), half]
    top, bot = belt_lines(v)
    fg = no_nibs(biggest(fg), 425, int(top.min()) - 2)
    soft = lambda m, s: cv2.GaussianBlur(m.astype(np.float32), (0, 0), s) > 0.5
    fg = np.where(yy > 735, soft(fg, 2.2), fg)
    for x in range(xs[0] + 1, xs[-1]):                                # down to the hem line: the blue-green trim too
        y1 = int(full[x])
        if fg[y1 - 9:y1 - 3, x].any():
            fg[y1 - 8:int(np.ceil(full[x] + TRIM)), x] = True
    if "slit" in v:
        for x in range(v["slit"][0], v["slit"][1] + 1):
            fg[730:int(np.ceil(full[x] + TRIM)), x] = True
    fg = np.where((yy > 780) & (yy < full[None] - 3), soft(fg, 1.6), fg)
    fg = biggest(fg & (below < 0) & (ok > 0.5))
    seen = fg.copy()                                                  # what is robe by its own colour
    fg, left, right = smooth_sides(fg, full, xs)
    # the soft edge: how far each pixel is on the way from the wall's colour to the robe's colour further inside
    inner = cv2.erode(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    rob = push_pull(img, inner.astype(np.float32))
    f, b, c = to_lab(rob), to_lab(wall), lab
    k = np.where((yy < 728)[..., None], [1, 1.4, 1.4], [0.25, 1.4, 1.4])   # on the floor: colour only, not brightness
    num, den = (((c - b) * (f - b)) * k * k).sum(2), (((f - b) * k) ** 2).sum(2)
    a = np.clip(num / np.maximum(den, 1), 0, 1)
    wide = cv2.dilate(fg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    core = cv2.erode(fg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    a = np.where(core, 1, np.where(wide, a, 0))
    trim = (below > -7) & (below < 1) & (xx > xs[0] + 1.5) & (xx < xs[-1] - 1.5)
    a = np.where(trim & wide, 1, a)                                   # the hem's lowest rows: cut by the hem line only
    for e, sign in ((left, 1), (right, -1)):                          # the smoothed outlines
        q = np.nonzero(np.isfinite(e))[0]
        d_out = (xx[q] - e[q][:, None]) * sign
        a[q] = np.where(d_out < 6, np.clip(d_out + 0.5, 0, 1), a[q])
    a = np.maximum(a, fill)
    a = np.minimum(a, ok)
    a = np.minimum(a, smoothstep((0.5 - below) / 1.0))
    return dict(alpha=a.astype(np.float32), fg=fg, fill=fill, hem=full, hem_x=(xs[0], xs[-1]), ok=ok, wall=wall, seen=seen | (fill > 0.5))


def lining_down(img, v, hem):
    """Below slit[2] the front opening shows floor or shoes: the lining runs on there (mirrored rows, getting darker)."""
    if "slit" not in v:
        return img
    xa, xb, y0 = v["slit"]
    red, gold = robe_colours(to_lab(img))
    robe = cv2.morphologyEx((red | gold).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    other = robe == 0                                                 # dark specks inside the gold stay gold
    rows, L, R = np.arange(y0 - 40, y0 - 1), [], []
    for y in rows:                                                    # the lining with its blue trims: between the gold
        c = np.nonzero(other[y, xa - 14:xb + 15])[0]
        runs = np.split(c, np.nonzero(np.diff(c) > 1)[0] + 1)
        best = max(runs, key=len) if len(c) else [np.nan]
        L.append(best[0] + xa - 14)
        R.append(best[-1] + xa - 14)
    L, R = median_filter(np.array(L, float), 9), median_filter(np.array(R, float), 9)
    pl, pr = np.polyfit(rows, L, 1), np.polyfit(rows, R, 1)
    out = img.astype(np.float32).copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats(other.astype(np.uint8), connectivity=4)
    other = cv2.GaussianBlur(np.isin(lab, np.nonzero(st[:, 4] > 60)[0][1:]).astype(np.float32), (0, 0), 0.7)
    src = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.6)
    for y in range(y0, int(max(hem[xa - 2:xb + 3])) + 8):
        ys = max(2 * y0 - 2 - y, y0 - 38)
        x = np.arange(xa - 9, xb + 10)
        u = (x - np.polyval(pl, y)) / max(np.polyval(pr, y) - np.polyval(pl, y), 1)
        xs = np.polyval(pl, ys) + np.clip(u, 0.0, 1.0) * (np.polyval(pr, ys) - np.polyval(pl, ys))
        val = cv2.remap(src, xs[None].astype(np.float32), np.full((1, len(x)), ys, np.float32), cv2.INTER_LINEAR)[0]
        m = smoothstep((other[y, x] - 0.2) / 0.6) * ((u > -0.35) & (u < 1.35))
        m = np.minimum(m, np.clip((y - y0 + 1) / 4, 0, 1))[:, None]
        out[y, x] = out[y, x] * (1 - m) + val * (1 - 0.35 * min((y - y0) / 25, 1)) * m
    return np.clip(out, 0, 255).astype(np.uint8)


def reliable(r, img, t, v):
    """Pixels whose colour has nothing of the wall, the floor or the skin in it."""
    lab = to_lab(img)
    wall = to_lab(r["wall"])
    d = np.sqrt((((lab - wall) * [1, 1.4, 1.4]) ** 2).sum(2))
    pale = (lab[..., 0] > 38) & (np.hypot(lab[..., 1], lab[..., 2]) < 13) & (d < 16)
    edge = cv2.dilate((r["alpha"] < 0.5).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    yy0 = np.arange(img.shape[0])[:, None]
    if "slit" in v:
        pale[:, v["slit"][0] - 4:v["slit"][1] + 5] = False
    fg = ((r["alpha"] > 0.5) & r["seen"] & ~(pale & edge & (yy0 > 440))).astype(np.uint8)
    red, gold = robe_colours(lab)
    # next to a plain outline (no front edge there) only red cloth counts, away from the embroidery, the belt, the hem
    c, hue = np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    inside = r["alpha"] > 0.5
    deep = ((distance_transform_edt(inside) > 7) & (lab[..., 1] > 13) & (hue < 42) & (hue > 0)).astype(np.float32)
    L0 = cv2.GaussianBlur(lab[..., 0] * deep, (0, 0), 9) / np.maximum(cv2.GaussianBlur(deep, (0, 0), 9), 1e-3)
    odd = (lab[..., 0] > L0 + 6) | (c < 14) | (hue > 44) | (hue < -6)
    odd = cv2.dilate(odd.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    top, bot = belt_lines(v)
    xx = np.arange(img.shape[1])[None]
    xl, xr = row_edges(r["alpha"], 440, 770)
    rows, far = yy0[440:770], 12.0 if t == -90 else 7.5
    for side, plain in ((xx - xl[:, None], t not in (60, 75)), (xr[:, None] - xx, t not in (-60, -75))):
        chest = (rows < top[None] - 4) & (side < 7.5) & plain & odd[440:770]
        skirt = (rows > bot[None] + (20 if plain else 60)) & (rows < 765) & (side < far) & (plain or abs(t) == 60) & odd[440:770]
        fg[440:770][chest | skirt] = 0
        if abs(t) == 75 and not plain:                                # the far front edge's stitches, half wall: pale dashes
            dash = ((c < 24) | (lab[..., 0] > L0 + 9))[440:770] & (side < 3.6) & (rows > bot[None] + 30) & (rows < 765)
            fg[440:770][dash] = 0
    sleeve = ((red | gold) & (r["ok"] < 0.5) & (np.arange(img.shape[0])[:, None] > 365)).astype(np.uint8)
    robe = cv2.morphologyEx(cv2.bitwise_or(fg, sleeve), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    d = distance_transform_edt(robe)
    yy = np.arange(img.shape[0])[:, None]
    near_hem = yy > r["hem"][None] - 4
    return (fg > 0) & (d > np.where(near_hem, 1.2, 1.9))


# ----------------------------------------------------------------------------------------- the cut-out of a lower frame
def local_wall(img, robe):
    near = cv2.dilate(robe.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    lab = to_lab(img)
    yy = np.arange(img.shape[0])[:, None]
    bad = (np.hypot(lab[..., 1], lab[..., 2]) > 13) | ((lab[..., 0] < 58) & (yy < 728))      # arms, hands: not wall
    bad = cv2.dilate(bad.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    w = (~near) & ~(bad & (yy < 728))
    w[:TOP - 20] = False
    out = np.zeros_like(img, np.float32)
    out[:728] = push_pull(img[:728], w[:728].astype(np.float32))
    out[728:] = push_pull(img[728:], w[728:].astype(np.float32))
    return out


def side_edges(a, fg, full, xs, y0=560, first_row=None):
    """The outline left and right (parts of a pixel, per row): where the soft cut-out crosses one half; below the hips
    without small dents; straight past the skirting board (dark spots on the wall pull the outline out there)."""
    h, w = fg.shape
    y_a = y0 - 60 if first_row is None else first_row
    out = []
    for x_hem, first in ((xs[0], True), (xs[-1], False)):
        y1 = int(full[min(max(x_hem + (4 if first else -4), 0), w - 1)]) - 8
        e = np.full(h, np.nan)
        for y in range(y_a, y1):
            row = a[y] if y < 728 else fg[y].astype(np.float32)
            c = np.nonzero(row > 0.5)[0]
            if len(c) < 3:
                continue
            if y >= 728:
                e[y] = c[0] + 0.3 if first else c[-1] - 0.3       # the yes/no mask is a little wide
            elif first:
                i = c[0]
                e[y] = i - (row[i] - 0.5) / max(row[i] - row[i - 1], 1e-3)
            else:
                i = c[-1]
                e[y] = i + (row[i] - 0.5) / max(row[i] - row[i + 1], 1e-3)
        yy = np.arange(y_a, y1)
        q = e[y_a:y1]
        k = np.isfinite(q)
        q = np.interp(yy, yy[k], q[k])
        soft = gaussian_filter1d(median_filter(q, 21, mode="nearest"), 5, mode="nearest")
        near = ((yy > 655) & (yy < 716)) | ((yy > 812) & (yy < min(870, y1 - 5)))
        if near.sum() > 30:
            fit = np.polyval(np.polyfit(yy[near], soft[near], 2), yy)
            m = smoothstep((yy - 704) / 16.0) * smoothstep((826 - yy) / 16.0)
            soft = gaussian_filter1d(soft * (1 - m) + fit * m, 3, mode="nearest")
        f = smoothstep((yy - y0) / 20.0)
        e[y_a:y1] = soft * f + gaussian_filter1d(q, 1.0, mode="nearest") * (1 - f)
        out.append(e)
    return out


def soft_alpha(img, lab, fg, wall, hem_field, xs, ok, fill, full, first_row):
    """The soft edge: how far each pixel is on the way from the wall's colour to the robe's colour further inside."""
    h, w = fg.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    inner = cv2.erode(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    rob = push_pull(img, inner.astype(np.float32))
    f, b, c = to_lab(rob), to_lab(wall), lab
    k = np.where((yy < 728)[..., None], [1, 1.4, 1.4], [0.25, 1.4, 1.4])
    num, den = (((c - b) * (f - b)) * k * k).sum(2), (((f - b) * k) ** 2).sum(2)
    a = np.clip(num / np.maximum(den, 1), 0, 1)
    wide = cv2.dilate(fg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    core = cv2.erode(fg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    a = np.where(core, 1, np.where(wide, a, 0))
    trim = (hem_field > -7) & (hem_field < 1) & (xx > xs[0] + 1.5) & (xx < xs[-1] - 1.5)
    a = np.where(trim & wide, 1, a)
    left, right = side_edges(a, fg, full, xs, first_row=first_row)
    for e, sign in ((left, 1), (right, -1)):
        q = np.nonzero(np.isfinite(e))[0]
        d_out = (xx[q] - e[q][:, None]) * sign
        a[q] = np.where(d_out < 8, np.clip(d_out + 0.5, 0, 1), a[q])
    a = np.maximum(a, fill)
    a = np.minimum(a, ok)
    return np.minimum(a, smoothstep((0.5 - hem_field) / 1.0)).astype(np.float32)


def cut_low(img, v):
    """The belt and the skirt (from row TOP down) of a frame in which the arms are out of the way."""
    h, w = img.shape[:2]
    lab = to_lab(img)
    red, gold = robe_colours(lab)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ch = np.hypot(lab[..., 1], lab[..., 2])
    ok = smoothstep((yy - TOP + 1) / 1.0)
    for p in v.get("out", ()):
        ok = ok * (1 - polygon((h, w), p))
    guess = np.where(yy < 728, (lab[..., 0] < 50) | (ch > 16) | red, red | gold) & (ok > 0.5)
    guess = biggest(cv2.morphologyEx(guess.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0)
    hem = hem_line(img, v)
    xs = np.nonzero(np.isfinite(hem))[0]
    full = np.interp(np.arange(w), xs, hem[xs])
    full[:xs[0]], full[xs[-1] + 1:] = hem[xs[0]], hem[xs[-1]]
    below = yy - (full[None] + TRIM)
    wall = local_wall(img, guess & (below < 6))
    wl = to_lab(wall)
    near = cv2.dilate(guess.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    dark = ((wl[..., 0] - lab[..., 0]) > 9) | (np.hypot(lab[..., 1] - wl[..., 1], lab[..., 2] - wl[..., 2]) > 9)
    fg = np.where(yy < 728, (dark & near) | red, red | gold)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    fg &= (ok > 0.5) & (below < 0)
    if "slit" in v:
        for y in range(715, int(np.nanmax(hem)) + 4):
            r = np.nonzero(red[y] & (ok[y] > 0.5))[0]
            if len(r):
                fg[y, r[0]:r[-1] + 1] = True
        fg &= below < 0
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    fg = binary_fill_holes(biggest(fg))
    soft = lambda m, s: cv2.GaussianBlur(m.astype(np.float32), (0, 0), s) > 0.5
    # dark parts of the hem strip that are neither red nor gold: closed
    cl = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    fg = np.where((yy > 800) & (below < -3), cl, fg)
    fg = np.where(yy > 735, soft(fg, 2.2), fg)
    for x in range(xs[0] + 1, xs[-1]):
        y1 = int(full[x])
        if fg[y1 - 9:y1 - 3, x].any():
            fg[y1 - 8:int(np.ceil(full[x] + TRIM)), x] = True
    if "slit" in v:
        for x in range(v["slit"][0], v["slit"][1] + 1):
            fg[730:int(np.ceil(full[x] + TRIM)), x] = True
    fg = np.where((yy > 780) & (yy < full[None] - 3), soft(fg, 1.6), fg)
    fg = binary_fill_holes(biggest(fg & (below < 0) & (ok > 0.5)))
    seen = fg.copy()
    a = soft_alpha(img, lab, fg, wall, below, xs, ok, np.zeros((h, w), np.float32), full, TOP + 3)
    return dict(alpha=a, fg=fg, fill=np.zeros((h, w), np.float32), hem=full, hem_x=(xs[0], xs[-1]), ok=ok, wall=wall, seen=seen)


def reliable_low(r, img, t, v):
    """Pixels of a lower part whose colour has nothing of the wall or the floor in it."""
    lab = to_lab(img)
    fg = ((r["alpha"] > 0.5) & r["seen"]).astype(np.uint8)
    c, hue = np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    inside = r["alpha"] > 0.5
    deep = ((distance_transform_edt(inside) > 7) & (lab[..., 1] > 13) & (hue < 42) & (hue > 0)).astype(np.float32)
    L0 = cv2.GaussianBlur(lab[..., 0] * deep, (0, 0), 9) / np.maximum(cv2.GaussianBlur(deep, (0, 0), 9), 1e-3)
    odd = (lab[..., 0] > L0 + 6) | (c < 14) | (hue > 44) | (hue < -2)
    odd = cv2.dilate(odd.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    top, bot = belt_lines(v)
    xx, yy = np.arange(img.shape[1])[None], np.arange(img.shape[0])[:, None]
    ya, yb = TOP + 2, 775
    xl, xr = row_edges(r["alpha"], ya, yb)
    rows = yy[ya:yb]
    for side, plain in ((xx - xl[:, None], t not in (60, 75, 90)), (xr[:, None] - xx, t not in (-60, -75, -90))):
        zone = ((rows < top[None] - 4) | (rows > bot[None] + (14 if plain else 60))) & (side < 7.5)
        if plain or abs(t) == 60:
            fg[ya:yb][zone & odd[ya:yb]] = 0
    robe = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    d = distance_transform_edt(robe)
    near_hem = yy > r["hem"][None] - 4
    return (fg > 0) & (d > np.where(near_hem, 1.2, 2.2)) & (yy > TOP + 1)


# ---------------------------------------------------------------------------------------------------- the trunk's shape
def belt_width(t):
    c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
    return 2 * np.hypot(BELTW[0] * c, BELTW[1] * s)


def silhouette(t, y):
    """Left and right outline of the trunk (without arms) at row y, from the belt's middle (frame pixels)."""
    a, b, z = [np.interp(y, BODY[:, 0], BODY[:, k]) for k in (1, 2, 3)]
    c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
    half = SIZE * np.hypot(a * c, b * s)
    return -z * s - half, -z * s + half


def arm_side(t):
    """On which side of the picture the near arm hides the trunk's outline: -1 left, 1 right, 0 neither."""
    if not 40 < abs(t) < 140 or abs(t) == 90:
        return 0
    return int(np.sign(np.cos(np.radians(t)) * t))


def arch_outer(t, y):
    """The armhole's outer boundary at row y (X from the belt's middle), and its middle. At the top it reaches up to the
    shoulder line."""
    s, c, si = (1 if t > 0 else -1), np.cos(np.radians(t)), np.sin(np.radians(t))
    half = 30.0 * abs(si) ** 1.6
    k = np.clip((409.5 - y) / 47.0, -1, 1)
    xc = s * 70.0 * c + 18.5 * si - 5.0 * si * np.clip((y - 373.5) / 72.0, 0, 1)
    return xc + arm_side(t) * half * np.sqrt(1 - k ** 2), xc


def trunk_edge(t, y):
    """The trunk's outline on the side of the near arm (X from the belt's middle)."""
    side = arm_side(t)
    y = np.asarray(y, float)
    sl, sr = silhouette(t, y)
    e = sl if side < 0 else sr
    if abs(t) > 110:
        o, xc = arch_outer(t, y)
        o = np.where(y < 363, xc, o)
        d = (o - e) * side                                       # > 0: the armhole lies further out
        out = e + side * 3.0 * np.logaddexp(0, d / 3.0) * (1 - smoothstep((y - 400) / 30.0))
        e = np.where(y < 372, np.where(side * (o - out) < 0, o, out), out)
        e = np.where(y < 363, xc, e)
    return e


def arch(t):
    """The armhole of the near sleeve: X from the belt's middle, row."""
    s, c, si = (1 if t > 0 else -1), np.cos(np.radians(t)), np.sin(np.radians(t))
    th = np.linspace(0, 2 * np.pi, 121)
    half = 30.0 * abs(si) ** 1.6
    y = 409.5 - 36.0 * np.cos(th)
    x = s * 70.0 * c + 18.5 * si + half * np.sin(th) - 5.0 * si * (1 - np.cos(th)) / 2
    return np.stack([x, y], 1)


# ------------------------------------------------------------------------------------------ two frames into one picture
def belt_mid(v):
    b = np.array(v["belt"], float)
    top, bot = belt_lines(v)
    c = int(round((b[0, 0] + b[-1, 0]) / 2))
    return (b[0, 0] + b[-1, 0]) / 2, float(top[c - 4:c + 5].mean()), float(bot[c - 4:c + 5].mean())


_parts = {}                                  # the two cut-outs of the view in work


def grid(shift):
    """The saved picture's pixels as (X, Y): X = frame pixels right of the belt's middle, Y = frame rows (belt at YB)."""
    px, py = np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)
    return (px - 0.5) / 2 - CW / 2 - shift, (py - 0.5) / 2 + CY


def sample(a, mx, my, how=cv2.INTER_LANCZOS4):
    return cv2.remap(a, mx.astype(np.float32), my.astype(np.float32), how, borderMode=cv2.BORDER_REPLICATE)


def enlarged_lab(c, mx, my):
    """The picture at (mx, my), 2x larger: Lanczos, no ringing, softer colours; Lab."""
    big = sample(c, mx, my)
    lo = sample(cv2.erode(c, np.ones((3, 3))), mx, my, cv2.INTER_LINEAR)
    hi = sample(cv2.dilate(c, np.ones((3, 3))), mx, my, cv2.INTER_LINEAR)
    lab = to_lab(np.clip(big, lo - 4, hi + 4))
    for k in (1, 2):
        lab[..., k] = cv2.GaussianBlur(lab[..., k], (0, 0), 1.0)
    return lab


def clean_cloth(img):
    """Takes the compression blocks (a 4 pixel grid) out of the plain red cloth; the embroidery stays as it is."""
    lab = to_lab(img)
    red, gold, cool = class_weights(lab)
    plain = cv2.erode(red, np.ones((5, 5), np.uint8))
    plain = np.maximum(plain, cv2.erode(((lab[..., 0] < 26) & (lab[..., 1] > 10)).astype(np.float32), np.ones((3, 3), np.uint8)))
    w = cv2.GaussianBlur(plain, (0, 0), 1.2)[..., None]
    box = cv2.GaussianBlur(cv2.blur(lab, (4, 4), anchor=(1, 1)) * 0.5 + cv2.blur(lab, (4, 4), anchor=(2, 2)) * 0.5, (0, 0), 0.6)
    smooth = np.stack([guided(lab[..., c].astype(np.float32), 4, e) for c, e in ((0, 9.0), (1, 12.0), (2, 12.0))], -1)
    smooth[..., 0] = 0.5 * smooth[..., 0] + 0.5 * box[..., 0]
    return to_bgr(lab * (1 - w) + smooth * w)


def marks(t):
    """The marks of an upper frame; on the side of the near arm the limit follows the trunk's own outline (a little outside)."""
    v = dict(VIEWS[t])
    side = arm_side(t)
    if side and abs(t) != 105:
        top = belt_mid(v)[1]
        ys = np.r_[np.arange(358, 372, 2), np.arange(372, 502, 5)].astype(float)
        e = trunk_edge(t, ys) + side * 2.5
        v["L" if side < 0 else "R"] = [(UCX[t] + x, y - YB + top) for x, y in zip(e, ys)][0 if abs(t) < 90 else 5:]
    return v


def upper_part(t):
    """The upper frame of view t: the picture without the wall's colour, the soft edge, the marks. Frame pixels."""
    if ("u", t) not in _parts:
        v = marks(t)
        img = cv2.imread(FRAMES % v["frame"])
        r = cut_out(img, v)
        pic = lining_down(img, v, r["hem"])
        keep = reliable(r, pic, t, v) & (r["fill"] < 0.02)
        pic = clean_cloth(np.where(keep[..., None], pic, push_pull(pic, keep.astype(np.float32))).astype(np.float32))
        _parts[("u", t)] = dict(v=v, r=r, pic=pic, keep=keep, mid=belt_mid(v))
    return _parts[("u", t)]


def lower_part(t):
    """The same for the lower frame."""
    if ("l", t) not in _parts:
        v = LOW[t]
        img = cv2.imread(FRAMES % v["frame"])
        r = cut_low(img, v)
        pic = lining_down(img, v, r["hem"])
        keep = reliable_low(r, pic, t, v)
        pic = clean_cloth(np.where(keep[..., None], pic, push_pull(pic, keep.astype(np.float32))).astype(np.float32))
        _parts[("l", t)] = dict(v=v, r=r, pic=pic, keep=keep, mid=belt_mid(v))
    return _parts[("l", t)]


def belt_edges(p, rows):
    """The outline of a part near the belt, relative to the belt's marked middle; rows relative to its upper edge."""
    cx, top, _ = p["mid"]
    y0, y1 = int(round(top + rows[0])), int(round(top + rows[-1])) + 1
    xl, xr = row_edges(p["r"]["alpha"], y0, y1)
    yy = np.arange(y0, y1) - top
    return np.interp(rows, yy, gaussian_filter1d(xl, 1.2) - cx), np.interp(rows, yy, gaussian_filter1d(xr, 1.2) - cx)


def compose(t):
    """Upper and lower part of view t in the saved picture's pixels (not mixed yet), with all that is needed to mix them."""
    u = upper_part(t)
    cxu, topu = UCX[t], u["mid"][1]
    two = t in LOW
    if two:
        l = lower_part(t)
        rows = np.arange(-44, 30, 0.5)
        el, er = belt_edges(l, rows)
        at = (rows > 3) & (rows < 17)
        wl = np.median(er[at] - el[at])
        cl = np.median((er[at] + el[at]) / 2)
        cxl, topl = l["mid"][0] + cl, l["mid"][1]
        sxb = belt_width(t) / wl
        hem_x = l["r"]["hem_x"]
        shift = -((hem_x[0] + hem_x[1]) / 2 - cxl) * 1.035
    else:
        xs = np.nonzero((u["r"]["alpha"] > 0.5).any(0))[0]
        shift = -((xs[0] + xs[-1]) / 2 - cxu)
    shift = round(shift * 2) / 2
    X, Y = grid(shift)
    gx, gy = np.meshgrid(X, Y)
    # ---- maps
    yu = gy - YB + topu
    if two:
        sx = lambda y: 1.035 + (sxb - 1.035) * (1 - smoothstep((y - YB - 24) / 70.0))
        # outlines near the belt
        yr = np.arange(YB - 47, YB + 1, 0.5)
        ul, ur = belt_edges(u, np.arange(-60, 3, 0.5))
        ul = np.interp(yr, YB + np.arange(-60, 3, 0.5), ul) + u["mid"][0] - cxu
        ur = np.interp(yr, YB + np.arange(-60, 3, 0.5), ur) + u["mid"][0] - cxu
        ml, mr = silhouette(t, yr)
        side = arm_side(t)
        if side < 0:
            ul = ml
        if side > 0:
            ur = mr
        ll, lr = [(np.interp(yr, YB + rows, e) - cl) * sxb for e in (el, er)]
        ltop = l["v"].get("top", TOP) + 2.5 - topl + YB                       # the lower part's first row
        ok_rows = yr >= ltop
        ll, lr = [np.where(ok_rows, e, np.interp(ltop, yr, e)) for e in (ll, lr)]
        w = smoothstep((yr - (YB - 17)) / 14.0)
        El, Er = ul * (1 - w) + ll * w, ur * (1 - w) + lr * w
        El, Er = gaussian_filter1d(El, 3), gaussian_filter1d(Er, 3)
        def stretch(y, x, a0, a1):
            """x (from the belt's middle) -> the part's own x, so that the outlines El, Er fall on the part's a0, a1"""
            f = smoothstep((y - (YB - 47)) / 6.0) * smoothstep((YB + 8 - y) / 8.0)
            e0, e1, b0, b1 = [np.interp(y, yr, q) for q in (El, Er, a0, a1)]
            k = (x - e0) / (e1 - e0)
            return x * (1 - f) + (b0 + k * (b1 - b0)) * f
        xu = cxu + stretch(gy, gx, ul, ur)
        yl = gy - YB + topl
        xl_ = cxl + np.where(gy > YB, gx / sx(gy), stretch(gy, gx, ll, lr) / sxb)
        f = smoothstep((gy - YB) / 8.0)
        xl_ = cxl + (stretch(gy, gx, ll, lr) / sxb) * (1 - f) + gx / sx(gy) * f
    else:
        xu = cxu + gx
    # ---- the upper part (or the whole)
    labu = enlarged_lab(u["pic"], xu, yu)
    au = sample(u["r"]["alpha"], xu, yu, cv2.INTER_CUBIC)
    ku = sample(u["keep"].astype(np.float32), xu, yu, cv2.INTER_LINEAR) > 0.95
    hemu = sample((np.arange(1024)[:, None] - u["r"]["hem"][None] - TRIM).astype(np.float32), xu, yu, cv2.INTER_LINEAR)
    res = dict(t=t, shift=shift, gx=gx, gy=gy)
    if two:
        labl = enlarged_lab(l["pic"], xl_, yl)
        al = sample(l["r"]["alpha"], xl_, yl, cv2.INTER_CUBIC)
        kl = sample(l["keep"].astype(np.float32), xl_, yl, cv2.INTER_LINEAR) > 0.95
        heml = sample((np.arange(1024)[:, None] - l["r"]["hem"][None] - TRIM).astype(np.float32), xl_, yl, cv2.INTER_LINEAR)
        hem_row = YB + float(l["r"]["hem"][l["r"]["hem_x"][0]:l["r"]["hem_x"][1]].max()) - topl
        tl = belt_lines(l["v"])[0]
        ttop = sample(np.repeat((tl - topl + YB)[None], 2, 0).astype(np.float32), xl_, np.zeros_like(yl), cv2.INTER_LINEAR)
        res.update(labl=labl, al=al, kl=kl, hem_field=heml, hem_row=hem_row, ttop=ttop, ltop=ltop, El=El, Er=Er, yr=yr, side=side)
    else:
        hem_row = YB + float(u["r"]["hem"][u["r"]["hem_x"][0]:u["r"]["hem_x"][1]].max()) - topu
        res.update(hem_field=hemu, hem_row=hem_row)
    res.update(labu=labu, au=au, ku=ku, cxl=cxl if two else None)
    return res


# ------------------------------------------------------------------------------------------ the border's two gold lines
def path(score, smooth=0.35, step=4):
    """Best row for every column: the highest sum of the scores, minus a price for going up and down."""
    n, w = score.shape
    best, frm = np.zeros((n, w), np.float32), np.zeros((n, w), np.int16)
    best[:, 0] = score[:, 0]
    for x in range(1, w):
        c = np.full((2 * step + 1, n), -1e9, np.float32)
        for k in range(-step, step + 1):
            a = best[:, x - 1]
            if k < 0:
                c[k + step, -k:] = a[:k]
            elif k > 0:
                c[k + step, :-k] = a[k:]
            else:
                c[step] = a
            c[k + step] -= smooth * abs(k)
        j = c.argmax(0)
        best[:, x] = c[j, np.arange(n)] + score[:, x]
        frm[:, x] = j - step
    p = np.zeros(w, int)
    p[-1] = best[:, -1].argmax()
    for x in range(w - 1, 0, -1):
        p[x - 1] = np.clip(p[x] + frm[p[x], x], 0, n - 1)
    return p


def border_lines(L, ok, E, x0, x1):
    """Rows of the border's upper and lower gold line for the columns x0..x1. E = the hem's rows."""
    f, w = np.where(ok, L, 0).astype(np.float32), ok.astype(np.float32)
    g = lambda sx, sy: cv2.GaussianBlur(f, (0, 0), sigmaX=sx, sigmaY=sy) / np.maximum(cv2.GaussianBlur(w, (0, 0), sigmaX=sx, sigmaY=sy), 0.05)
    r = np.clip((g(4, 2.5) - g(4, 9)) * ok, -6, 9)                      # light lines about 10 pixels high
    cols = np.arange(x0, x1 + 1)
    base = np.round(gaussian_filter1d(E[cols].astype(float), 2)).astype(int)
    S = r[np.clip(base[None] - np.arange(300, 20, -1)[:, None], 0, r.shape[0] - 1), cols[None]]      # row 0 = 300 above the hem
    best = None
    for D in range(104, 141, 4):                                       # the distance between the two lines
        up, dn = S[0:130], S[D:D + 130]                                # upper line 300..170 above the hem
        sc = np.maximum(up, -2) + 0.8 * np.maximum(dn, -2)
        p = path(sc)
        v = sc[p, np.arange(len(cols))].sum()
        if best is None or v > best[0]:
            best = (v, D, p)
    _, D, p = best
    # each line alone, close to the pair
    res = []
    for off in (0, D):
        mask = np.abs(np.arange(S.shape[0])[:, None] - (p + off)[None]) <= 9
        q = path(np.where(mask, S, -30))
        res.append(base - (300 - q))
    return cols, res[0], res[1], D


def border_of(q):
    """The border's gold lines in the picture's own frame: rows for all columns, and the mask between them."""
    two = "labl" in q
    L = (q["labl"] if two else q["labu"])[..., 0]
    ok = (q["kl"] & (q["al"] > 0.95)) if two else (q["ku"] & (q["au"] > 0.95))
    ok = ok & (q["hem_field"] < -1)
    row = np.abs(q["hem_field"] + 20).argmin(0)
    E = row - 2 * np.take_along_axis(q["hem_field"], row[None], 0)[0]
    xs = np.nonzero(ok[900:1250].sum(0) > 60)[0]
    cols, up, dn, D = border_lines(L, ok, E, xs[0], xs[-1])
    e = E[cols]
    flat = maximum_filter1d(e, 25) - minimum_filter1d(e, 25) < 12                     # no fold step near
    lines = []
    for v in (up, dn):                                                                # a rosette's arc taken for the line
        usual = e - median_filter(e - v, 101, mode="nearest")
        lines.append(np.where(flat & (np.abs(v - usual) > 6), usual, v))
    up, dn = lines
    up, dn = [median_filter(np.interp(np.arange(W), cols, v), 9, mode="nearest") for v in (up, dn)]
    yy = np.arange(H)[:, None]
    f = cv2.GaussianBlur(np.where(ok, L, 0).astype(np.float32), (0, 0), sigmaX=4, sigmaY=2.5) - cv2.GaussianBlur(np.where(ok, L, 0).astype(np.float32), (0, 0), sigmaX=4, sigmaY=9)
    sure = f[np.clip(up.astype(int), 0, H - 1), np.arange(W)] > 2.0
    sure &= ok[np.clip(up.astype(int), 0, H - 1), np.arange(W)]
    return dict(up=up, dn=dn, E=E, D=D, sure=sure, mask=smoothstep((yy - up + 14) / 8.0) * smoothstep((dn + 14 - yy) / 8.0))


# -------------------------------------------------------------------------------------------------------------- colours
def class_weights(lab, sigma=0.7):
    """How much each pixel is red cloth, gold embroidery, or something else (0..1 each, soft)."""
    l = cv2.GaussianBlur(lab, (0, 0), sigma)
    c, hue = np.hypot(l[..., 1], l[..., 2]), np.degrees(np.arctan2(l[..., 2], l[..., 1]))
    coloured = smoothstep((c - 7) / 9)
    gold = coloured * smoothstep((hue - 43) / 12) * (1 - smoothstep((hue - 82) / 12))
    red = coloured * (1 - smoothstep((hue - 43) / 12)) * smoothstep((hue + 35) / 25)
    red = red * smoothstep((l[..., 1] / curve(RED_CURVE, l[..., 0], 1) - 0.36) / 0.26)      # brown leather is not red cloth
    return red, gold, np.clip(1 - gold - red, 0, 1) * smoothstep((l[..., 0] - 7) / 8)


def band_medians(lab, weight, h, centres, need=240):
    """Median Lab of the pixels with weight > 0.8, at the given heights (bands half way to the next centres)."""
    e = np.concatenate([[-0.05], (centres[1:] + centres[:-1]) / 2, [1.02]])
    out = np.full((len(centres), 3), np.nan)
    for k in range(len(centres)):
        q = (weight > 0.8) & (h >= e[k]) & (h < e[k + 1])
        if q.sum() >= need:
            out[k] = np.median(lab[q], 0)
    ok = np.isfinite(out[:, 0])
    if not ok.any():
        return None
    return np.stack([np.interp(centres, centres[ok], out[ok, c]) for c in range(3)], 1)


def components(L, m, base):
    """The plain red cloth's lightness as: slow light, folds (long, upright), clouds (round), and the rest."""
    A, g = nb(L, m, 26, 45)
    k = smoothstep(g / 0.03)
    A = A * k + base * (1 - k)
    B, g = nb(L, m, 4, 40)
    k = smoothstep(g / 0.05)
    B = B * k + A * (1 - k)
    C, g = nb(L, m, 9, 9)
    k = smoothstep(g / 0.05)
    C = C * k + B * (1 - k)
    Bs, g = nb(B, m, 9, 9)
    k = smoothstep(g / 0.05)
    Bs = Bs * k + B * (1 - k)
    return A, B - A, C - Bs, L - B - (C - Bs)


def match_colours(lab, inside, h, all_red=None, border=None):
    """The photo's colours for an enlarged part (Lab). h = height of every pixel (0 shoulders, 1 hem); all_red = nothing but red
    cloth there; border = 1 between the border's gold lines. Returns Lab and the weights of red cloth, gold, the rest."""
    red, gold, cool = class_weights(lab, 1.0)
    # very dark places in the middle of red cloth (shadows; the video has no colour there any more) are cloth
    around = cv2.GaussianBlur((red > 0.6).astype(np.float32), (0, 0), 14) / np.maximum(cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 14), 0.05)
    shadow = smoothstep((15 - lab[..., 0]) / 5) * smoothstep((around - 0.45) / 0.2)
    red, gold, cool = np.maximum(red, shadow), gold * (1 - shadow), cool * (1 - shadow)
    if all_red is not None:                                                   # there is nothing but red cloth there
        red, gold, cool = np.where(all_red, 1, red), np.where(all_red, 0, gold), np.where(all_red, 0, cool)
    L = lab[..., 0].astype(np.float32)
    collar = smoothstep((cv2.GaussianBlur(cool.astype(np.float32), (0, 0), 6) - 0.10) / 0.15) * (h < 0.1)
    belt = (h > 0.185) & (h < 0.275)
    plain = cv2.erode((red > 0.8).astype(np.uint8), np.ones((13, 13), np.uint8)).astype(np.float32)
    plain = np.where((h > 0.75) & (h < 0.9), (red > 0.8), plain)
    med = band_medians(lab, np.where(inside & ~belt, plain, 0), h, PHOTO_RED[:, 0])
    c0 = np.interp(h, PHOTO_RED[:, 0], med[:, 0])
    c1 = np.interp(h, PHOTO_RED[:, 0], PHOTO_RED[:, 1])
    # shade on the plain chest is cloth, too (the video makes it brown or olive)
    bright = cv2.GaussianBlur((gold * smoothstep((L - c0 + 4) / 4)).astype(np.float32), (0, 0), 9) / np.maximum(cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 9), 0.05)
    shade = smoothstep((h - 0.085) / 0.02) * (1 - smoothstep((h - 0.185) / 0.01)) * (1 - smoothstep((bright - 0.08) / 0.1)) * (1 - collar) * smoothstep((c0 - 1 - L) / 5)
    red, gold, cool = np.maximum(red, shade), gold * (1 - shade), cool * (1 - shade)
    # ---- embroidery: thin light lines are gold, the dark places between them red (the video's colours are too coarse)
    dens = cv2.GaussianBlur(gold, (0, 0), 9) / np.maximum(cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 9), 0.05)
    emb = smoothstep((dens - 0.16) / 0.16) * inside
    yoke = emb * (1 - smoothstep((h - 0.175) / 0.015)) * (1 - collar)
    band = smoothstep((h - 0.69) / 0.03) * (1 - smoothstep((h - 0.93) / 0.03)) * inside
    front = emb * (1 - np.maximum(yoke, band)) * (1 - smoothstep((h - 0.17) / 0.02) * (1 - smoothstep((h - 0.29) / 0.02)))
    front = np.maximum(front, 0)
    m7, g7 = nb(L, inside, 7, 7)
    var, _ = nb((L - m7) ** 2, inside, 7, 7)
    n = cv2.GaussianBlur(L, (0, 0), 0.7) - m7
    n = n / np.maximum(np.sqrt(np.maximum(var, 0)), 3.5)
    ground, seen_yoke = np.zeros_like(L), np.zeros_like(L)
    q = yoke > 0.6
    if q.sum() > 500:
        # the yoke is embroidered everywhere between the collar and its lower edge, also where the video shows only red
        yy = np.arange(L.shape[0])[:, None]
        low = np.where(q.any(0), L.shape[0] - 1 - q[::-1].argmax(0), 0)
        low = gaussian_filter1d(median_filter(low, 5), 1.5)
        closed = cv2.morphologyEx(cv2.copyMakeBorder(q.astype(np.uint8), 30, 30, 30, 30, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))[30:-30, 30:-30] > 0
        hole = inside & closed & (yy < low[None] - 5) & (h > -0.09) & (h < 0.08) & (cool < 0.3)
        hole = cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        yoke = np.maximum(yoke, cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2.0) * (1 - collar))
        emb = np.maximum(emb, yoke)
        ground = yoke * (1 - smoothstep((n - np.quantile(n[q], GROUND[0]) + 0.45) / 0.9))
        seen_yoke = yoke * (1 - smoothstep((h - 0.075) / 0.015)) * smoothstep((np.sqrt(np.maximum(var, 0)) - 1.5) / 2.0) * (1 - smoothstep((cool - 0.2) / 0.2))
        light = smoothstep((n - np.quantile(n[q], GROUND[0]) + 0.45) / 0.9)
        gold, red = gold * (1 - seen_yoke) + seen_yoke * light * (red + gold), red * (1 - seen_yoke) + seen_yoke * (1 - light) * (red + gold)
    # the border: between its two gold lines only light and dark count (the video's colours change from block to block there)
    seen = np.zeros_like(L)
    if border is not None:
        seen = border * inside * smoothstep((np.sqrt(np.maximum(var, 0)) - 1.8) / 2.0)        # where a pattern can be seen
        q = (border > 0.6) & (seen > 0.5)
        if q.sum() > 500:
            light = smoothstep((n - np.quantile(n[q], GROUND[1]) + 0.45) / 0.9)
            ground = np.maximum(ground * (1 - seen), seen * (1 - light))
            gold, red = gold * (1 - seen) + seen * light, red * (1 - seen) + seen * (1 - light)
            cool = cool * (1 - seen)
    near = np.maximum(np.maximum(yoke, band), smoothstep((cv2.GaussianBlur(gold, (0, 0), 11) - 0.05) / 0.12) *
                      (1 - smoothstep((h - 0.17) / 0.02) * (1 - smoothstep((h - 0.29) / 0.02))))
    thin = L - cv2.morphologyEx(L, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    thread = near * smoothstep((thin - 4) / 9) * smoothstep((L - c0 - 3) / 9) * red
    thread = np.minimum(cv2.GaussianBlur(thread.astype(np.float32), (0, 0), 0.8), red) * (1 - ground) * (1 - seen) * (1 - seen_yoke)
    to_red = gold * ground * (1 - seen) * (1 - seen_yoke)
    red, gold = red - thread + to_red, gold + thread - to_red
    t = np.clip(thread / np.maximum(gold, 1e-3), 0, 1)
    # ---- red cloth
    mm = (plain * inside * ~belt).astype(np.float32)
    A, fold, cloud, rest = components(L, mm, c0)
    d = GAIN["slow"] * (A - c0) + GAIN["fold"] * fold + GAIN["cloud"] * cloud + GAIN["rest"] * rest
    l1 = c1 + np.where(d < 0, GAIN["dark"] * np.tanh(d / GAIN["dark"]), 17 * np.tanh(d / 17))
    # the ground between the threads
    for zone, (lv, sp) in ((yoke, YOKE_RED), (band, BAND_RED)):
        g = np.clip(zone * ground, 0, 1)
        q = g > 0.5
        if q.sum() > 300:
            lg = lv + (L - np.median(L[q])) * sp
            if zone is yoke:
                lg = 15 + 3 * np.logaddexp(0, (lg - 15) / 3)                  # no black spots
            l1 = l1 * (1 - g) + lg * g
    l1 = np.where(l1 < 6, 6 * np.exp((l1 - 6) / 6), l1)
    moved = np.stack([l1] + [curve(RED_CURVE, l1, c) + 0.4 * np.clip(lab[..., c] - curve(RED_CURVE, L, c), -12, 6) * (1 - ground) * (1 - shade) for c in (1, 2)], -1)
    out = red[..., None] * moved
    # ---- gold
    gw = np.where(inside & ~belt, np.where((thread > 0.05) | (ground > 0.3), 0, gold), 0)
    gmed = band_medians(lab, gw, h, PHOTO_GOLD[:, 0])
    gmed = PHOTO_GOLD[:, 1:] if gmed is None else gmed
    l1 = np.maximum(np.interp(h, PHOTO_GOLD[:, 0], PHOTO_GOLD[:, 1]) + (L - np.interp(h, PHOTO_GOLD[:, 0], gmed[:, 0])) * GOLD_GAIN, 2) + 8 * t
    ab = []
    for c in (1, 2):
        own = lab[..., c] - curve(GOLD_CURVE, L, c)
        ab.append(curve(GOLD_CURVE, l1, c) + (np.clip(own, -6, 8) * 0.12 - 1.2 if c == 1 else np.clip(own, -8, 8) * 0.25 + 1.5))
    out += gold[..., None] * np.stack([l1] + ab, -1)
    rest_w = np.clip(1 - red - gold, 0, 1)
    out += rest_w[..., None] * lab
    return out.astype(np.float32), np.clip(red, 0, 1), np.clip(gold, 0, 1), rest_w


def level(t, lab, red, a, h):
    """The red cloth is as light as in the photo at every height (what the colour matching has left over)."""
    m = (cv2.erode((red > 0.85).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (a > 0.98)
    off = []
    for k, (c, want) in enumerate(LEVEL):
        half = 0.045 if c < 0.3 else 0.04
        q = m & (np.abs(h - c) < half)
        off.append(np.clip(want - lab[..., 0][q].mean(), -5, 5) if q.sum() > 500 else 0)
    o = np.interp(h[:, 0], LEVEL[:, 0], off)
    o = np.where(h[:, 0] < 0.06, 0, o) * smoothstep((0.75 - h[:, 0]) / 0.06) * smoothstep((h[:, 0] - 0.05) / 0.05)
    o = gaussian_filter1d(o, 12)[:, None] * red
    out = lab.copy()
    out[..., 0] = np.maximum(lab[..., 0] + o * smoothstep((lab[..., 0] - 6) / 10.0), 2)
    if abs(t) >= 150:                                                         # the hanging arm's shadow on the sides of the back
        d = distance_transform_edt(a > 0.5)
        k = 0.6 * smoothstep((h - 0.075) / 0.02) * smoothstep((0.19 - h) / 0.008) * smoothstep((75 - d) / 45.0) * red
        out[..., 0] += k * np.maximum(26 - out[..., 0], 0)
    for c in (1, 2):
        out[..., c] = lab[..., c] + (curve(RED_CURVE, out[..., 0], c) - curve(RED_CURVE, lab[..., 0], c)) * red
    return out.astype(np.float32)


# ----------------------------------------------------------------------------------------- plain cloth where an arm was
def fill_masks(t, q):
    """Where plain red cloth is painted in the saved picture (0..1, soft): the armhole, the sleeve and the arm."""
    u = upper_part(t)
    topu = u["mid"][1]
    to = lambda p: np.array([((x - UCX[t]) + CW / 2 + q["shift"], (y - topu + YB) - CY) for x, y in p]) * 2 + 0.5
    m = np.zeros((H, W), np.float32)
    for p in VIEWS[t].get("fill", ()):
        m = np.maximum(m, polygon((H, W), to(p), ss=4))
    ar = np.zeros((H, W), np.float32)
    if 40 < abs(t) < 140:
        p = (arch(t) + [CW / 2 + q["shift"], -CY]) * 2 + 0.5
        ar = polygon((H, W), p, ss=4)
    return m, ar


def membrane(lab, known, need):
    """Smooth continuation of the known colours into `need` (push-pull, then smoothed inside)."""
    f = push_pull(lab, known.astype(np.float32))
    b = cv2.GaussianBlur(f, (0, 0), 6)
    d = distance_transform_edt(need > 0.02)
    k = smoothstep(d / 14.0)[..., None]
    return f * (1 - k) + b * k


def finish(t, q):
    """The photo's colours, the trunk's outline, plain cloth where the sleeve and the arm were; both parts mixed."""
    gx, gy = q["gx"], q["gy"]
    h = (gy - SHOULDER) / (q["hem_row"] - SHOULDER)
    two = "labl" in q
    info = {}
    insu = q["ku"] & (q["au"] > 0.95)
    info["border"] = bd = border_of(q)
    labu, redu, goldu, coolu = match_colours(q["labu"], insu, h, border=None if two else bd["mask"])
    a = np.clip(q["au"], 0, 1)
    lab, red, gold, cool = labu, redu, goldu, coolu
    if two:
        # ---------------------------------------------------- the trunk's outline on the side of the near arm
        side = q["side"]
        if side:
            edge = trunk_edge(t, gy[:, 0])
            if abs(t) == 105:                                        # the outline is free down to the forearm
                row = int((440 - CY) * 2)
                c = np.nonzero(q["au"][row] > 0.5)[0]
                have = gx[row, c[0] if side < 0 else c[-1]]
                edge = edge + (have - edge[row]) * (1 - smoothstep((gy[:, 0] - 446) / 44.0)) * smoothstep((gy[:, 0] - 372) / 40.0)
            edge = edge[:, None]
            d_in = (gx - edge) if side < 0 else (edge - gx)
            inside = np.clip(d_in * 2 + 0.5, 0, 1)
            on = (gy > 360) & (gy < YB - 8) & ((gx < 0) if side < 0 else (gx > 0))
            first = 446 if abs(t) == 105 else (366 if abs(t) < 90 else 372)
            k = smoothstep((gy - first) / 4.0)
            grow = np.maximum(a, inside * (np.abs(gx - edge) < 22) * k)
            a = np.where(on, np.minimum(grow, inside), a)
        # rows near the belt: the common outline
        e0, e1 = [np.interp(gy[:, 0], q["yr"], e)[:, None] for e in (q["El"], q["Er"])]
        band = np.clip((gx - e0) * 2 + 0.5, 0, 1) * np.clip((e1 - gx) * 2 + 0.5, 0, 1)
        k = smoothstep((gy - (YB - 40)) / 8.0)
        au = a * (1 - k) + np.where(gy < YB + 6, band, a) * k
        insl = q["kl"] & (q["al"] > 0.95)
        fillm, ar = fill_masks(t, q)
        covered = np.maximum(fillm, ar)
        wb = smoothstep((gy - (q["ttop"] - 11)) / 7.0)
        if side and abs(t) != 105:
            xc = arch_outer(t, gy)[1]
            out_ = ((gx - xc) * side > 0) & (gy > (409 if abs(t) < 90 else 388)) & (gy < YB)
            covered = np.maximum(covered, out_.astype(np.float32))
        chest = (cv2.GaussianBlur(covered, (0, 0), 2.0) > 0.1) & (gy < q["ttop"] - 5)
        labl, redl, goldl, cooll = match_colours(q["labl"], insl, h, all_red=chest, border=bd["mask"])
        soft = cv2.GaussianBlur(covered, (0, 0), 2.0)
        wide = np.maximum(soft, cv2.GaussianBlur(covered, (0, 0), 8.0))
        wlow = np.clip(wide, 0, 1) * smoothstep((gy - np.maximum(q["ltop"] + 1, YB - 34)) / 18.0)
        W_ = np.maximum(wb, wlow)
        mix = lambda p, r: p * (1 - W_) + r * W_
        lab = labu * (1 - W_[..., None]) + labl * W_[..., None]           # (the colours the plain cloth is made from)
        red = mix(redu * (1 - soft), redl)
        a = np.where(gy < YB - 8, au, np.where(gy > YB - 2, np.clip(q["al"], 0, 1), au * (1 - wb) + np.clip(q["al"], 0, 1) * wb))
        # ---------------------------------------------------- plain cloth where the sleeve and the arm were
        need = soft * (1 - W_)
        grown = cv2.dilate((np.maximum(covered, 0) > 0.02).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
        cloth = cv2.erode((red > 0.85).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        known = cloth & (a > 0.97) & ~(grown & (W_ < 0.9)) & (gy < YB - 2)
        c1 = np.interp(h, PHOTO_RED[:, 0], PHOTO_RED[:, 1])
        f = membrane(lab, known, need)
        deep = smoothstep(distance_transform_edt(need > 0.5) / 45.0)
        Lf = c1 + (1 - 0.6 * deep) * (f[..., 0] - c1)
        rng = np.random.default_rng(abs(t) + 5)
        g = cv2.GaussianBlur(rng.normal(size=Lf.shape).astype(np.float32), (0, 0), 1.1)
        g2 = cv2.GaussianBlur(rng.normal(size=Lf.shape).astype(np.float32), (0, 0), sigmaX=5, sigmaY=14)
        Lf = Lf + g / g.std() * 0.5 + g2 / g2.std() * 0.8
        # a soft shade along the armhole's seam, where the embroidery ends at it
        if ar.max() > 0:
            d = distance_transform_edt(ar > 0.5) - distance_transform_edt(ar <= 0.5)      # > 0 inside the armhole
            emb = smoothstep((cv2.GaussianBlur((goldu > 0.5).astype(np.float32) * (1 - need), (0, 0), 7) - 0.06) / 0.2)
            Lf = Lf - 4.0 * np.exp(-(np.maximum(d, 0) / 6.0)) * (ar > 0.02) * emb
        fl = np.stack([Lf] + [curve(RED_CURVE, Lf, c) for c in (1, 2)], -1)
        up = labu * (1 - soft[..., None]) + fl * soft[..., None]
        lab = up * (1 - W_[..., None]) + labl * W_[..., None]
        red, gold, cool = mix(redu * (1 - soft) + soft, redl), mix(goldu * (1 - soft), goldl), mix(coolu * (1 - soft), cooll)
        if ar.max() > 0:
            lab[..., 0] -= 6.0 * np.exp(-((d - 0.5) / 1.8) ** 2) * emb * (1 - W_)
    return lab, a, red, gold, cool, h, info


# ---------------------------------------------------------------------------------------- the front opening and the hem
_photo = None


def photo_lab():
    """The front photo's trunk (Lab, as large as the saved pictures)."""
    global _photo
    if _photo is None:
        p = cv2.imread(PHOTO, cv2.IMREAD_UNCHANGED).astype(np.float32)
        p[..., :3] *= p[..., 3:] / 255
        p = cv2.resize(p, None, fx=PHOTO_SCALE, fy=PHOTO_SCALE, interpolation=cv2.INTER_AREA)
        a = p[..., 3] / 255
        bgr = (p[..., :3] * 255 / np.maximum(p[..., 3:], 1)).clip(0, 255)
        ext = push_pull(bgr, (a > 0.98).astype(np.float32))
        _photo = to_lab(np.where((a > 0.98)[..., None], bgr, ext).astype(np.float32))
    return _photo


def from_photo(x, y):
    return cv2.remap(photo_lab(), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def opening_edges(t, q):
    """The front opening (blue piping + lining) in the saved picture: rows, left and right edge."""
    two = "labl" in q
    lab, a = (q["labl"], q["al"]) if two else (q["labu"], q["au"])
    cool = (((lab[..., 2] < 9) & (lab[..., 1] < 14)) | (lab[..., 2] < 0)) & (a > 0.6)
    g = np.array(OPENING[t], float)
    rows = np.arange(int(g[0, 0]), int(g[-1, 0]))
    L, R = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for k, y in enumerate(rows):
        x = int(round(np.interp(y, g[:, 0], g[:, 1]) if k < 3 or not np.isfinite(L[k - 1]) else (L[k - 1] + R[k - 1]) / 2))
        c = np.nonzero(cool[y][x - 16:x + 17])[0]
        if not len(c):
            continue
        r = cv2.morphologyEx(cool[y].astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))[0] > 0
        i = j = x - 16 + c[np.argmin(np.abs(c - 16))]
        while r[i - 1]:
            i -= 1
        while r[j + 1]:
            j += 1
        if j - i >= 3:
            L[k], R[k] = i, j + 1
    return rows, L, R


def steady(rows, e, med=41, s=9.0):
    k = np.isfinite(e)
    return gaussian_filter1d(median_filter(np.interp(rows, rows[k], e[k]), med, mode="nearest"), s, mode="nearest")


def extend(rows, e, new_rows, n=70):
    """A curve over rows, continued in a straight line beyond both ends."""
    out = np.interp(new_rows, rows, e)
    p = np.polyfit(rows[-n:], e[-n:], 1)
    low = new_rows > rows[-1]
    out[low] = e[-1] + p[0] * (new_rows[low] - rows[-1])
    return out


def to_saved(t, q):
    """Frame pixels of the part with the hem -> saved pixels."""
    if "labl" in q:
        l = lower_part(t)
        return (lambda x: ((np.asarray(x, float) - q["cxl"]) * 1.035 + CW / 2 + q["shift"]) * 2 + 0.5,
                lambda y: (np.asarray(y, float) - l["mid"][1] + YB - CY) * 2 + 0.5)
    u = upper_part(t)
    return (lambda x: (np.asarray(x, float) - UCX[t] + CW / 2 + q["shift"]) * 2 + 0.5, lambda y: (np.asarray(y, float) - u["mid"][1] + YB - CY) * 2 + 0.5)


def hem_pieces(t, q):
    """The pieces of the hem's lower edge in the saved picture: (x0, x1, xs, ys)."""
    r = (lower_part(t) if "labl" in q else upper_part(t))["r"]
    fx, fy = to_saved(t, q)
    b = HEM[t]
    out = []
    for x0, x1 in zip(b[:-1], b[1:]):
        if x0 is None or x1 is None:
            continue
        xs = np.arange(int(np.ceil(x0)), int(np.floor(x1)) + 1)
        ys = r["hem"][xs].copy()
        n = len(xs)
        if n > 12:
            m = median_filter(ys, 9, mode="nearest")
            bad = np.abs(ys - m) > 1.5
            bad[:2] = bad[-2:] = True
            g = np.abs(np.gradient(ys))                                               # steep ends (the side of a fold): not the hem
            for e in (range(0, 9), range(n - 1, n - 10, -1)):
                for k in e:
                    if g[k] < 0.9 and not bad[k]:
                        break
                    bad[k] = True
            # the ends of a piece: continued from the inside
            ok = ~bad
            k = np.nonzero(ok)[0]
            ys = np.interp(xs, xs[k], ys[k])
            for end in (slice(0, k[0]), slice(k[-1] + 1, n)):
                near = k[:8] if end.start == 0 else k[-8:]
                p = np.polyfit(xs[near], ys[near], 1)
                ys[end] = ys[k[0] if end.start == 0 else k[-1]] + np.clip(p[0], -0.7, 0.7) * (xs[end] - xs[k[0] if end.start == 0 else k[-1]])
        for p in HEM_AT.get(t, ()):
            p = np.array(p, float)
            inside = (xs >= p[0, 0]) & (xs <= p[-1, 0])
            ys = np.where(inside, np.interp(xs, p[:, 0], p[:, 1]), ys)
        ys = gaussian_filter1d(ys, 2.2, mode="nearest")
        out.append((float(fx(x0 - 0.5)), float(fx(x1 - 0.5)), fx(xs), fy(ys + TRIM)))
    return out


def outlines(a, rows):
    """The left and right outline (parts of a pixel) at some rows."""
    out = np.full((2, len(rows)), np.nan)
    for k, y in enumerate(rows):
        c = np.nonzero(a[y] > 0.5)[0]
        if len(c) > 2:
            i, j = c[0], c[-1]
            out[0, k] = i - (a[y, i] - 0.5) / max(a[y, i] - a[y, max(i - 1, 0)], 1e-3)
            out[1, k] = j + (a[y, j] - 0.5) / max(a[y, j] - a[y, min(j + 1, W - 1)], 1e-3)
    return out


def even_outline(a, y0, y1, s, med, which=(0, 1), keep=()):
    """Takes small steps and dents out of the outline between two rows (its ends stay as they are)."""
    rows = np.arange(y0 - 40, y1 + 40)
    o = outlines(a, rows)
    f = (smoothstep((rows - y0) / 14.0) * smoothstep((y1 - rows) / 14.0))
    xx = np.arange(W)[None]
    out = a.copy()
    for side in which:
        e = np.interp(rows, rows[np.isfinite(o[side])], o[side][np.isfinite(o[side])])
        e0 = e.copy()
        ok = np.ones(len(rows), bool)
        for p, q_ in keep:                                                             # rows with a wrong outline: bridged
            ok &= ~((rows >= p) & (rows <= q_))
        e = np.interp(rows, rows[ok], e[ok])
        m = gaussian_filter1d(median_filter(e, med, mode="nearest"), s, mode="nearest")
        e = e0 * (1 - f) + m * f
        d = (xx - e[:, None]) * (1 if side == 0 else -1)
        near = np.abs(d) < 24
        k = f[:, None] > 0
        out[rows] = np.where(near & k, np.clip(d + 0.5, 0, 1), out[rows])
    return out


def braid_texture():
    """The gold braid of the photo (along the front opening), unrolled: rows = along it, columns = away from its edge."""
    y = np.arange(1150, 1490, dtype=np.float32)
    e = np.interp(y, PHOTO_OPENING[:, 0], PHOTO_OPENING[:, 1])
    d = np.arange(0, 15, 0.5, dtype=np.float32)
    x = e[:, None] - 1.0 - d[None]
    g = from_photo(x, np.repeat(y[:, None], len(d), 1))
    g[..., 0] -= cv2.GaussianBlur(g[..., 0], (0, 0), sigmaX=1e-6 + 8, sigmaY=40) - g[..., 0].mean()
    return g


def opening_and_hem(t, q, lab, a, red, gold, h, info):
    """The same lining, piping and braid in all views (from the photo); a smooth hem."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pieces = hem_pieces(t, q)
    edge = np.full(W, np.nan)
    slope = np.zeros(W)
    X = np.arange(W)
    for x0, x1, xs, ys in pieces:
        k = (X >= x0) & (X < x1)
        e = np.interp(X, xs, ys)
        edge[k] = e[k]
        slope[k] = np.gradient(gaussian_filter1d(e, 3))[k]
    fin = np.nonzero(np.isfinite(edge))[0]
    first, last = fin[0], fin[-1]
    E = np.interp(X, fin, edge[fin])
    E[:first], E[last + 1:] = edge[first], edge[last]
    opening = None
    if t in OPENING:
        rows, L, R = opening_edges(t, q)
        stop = min(float(E[int(np.nanmedian(L[-40:])) - 8]), float(E[min(int(np.nanmedian(R[-40:])) + 8, W - 1)])) - 24
        k = rows < stop
        rows, L, R = rows[k], steady(rows[k], L[k]), steady(rows[k], R[k])
        allr = np.arange(rows[0], H)
        Lx, Rx = extend(rows, L, allr), extend(rows, R, allr)
        opening = (allr, Lx, Rx)
        # the hem goes on up to the opening's edges
        il, ir = [int(round(float(v[np.argmin(np.abs(allr - (stop + 24)))]))) for v in (Lx, Rx)]
        for i, sgn in ((il, -1), (ir, 1)):
            c = i + sgn * 8
            while 0 < c < W - 1 and not np.isfinite(edge[c]) and abs(c - i) < 30:
                c += sgn
            if np.isfinite(edge[c]):
                while c != i - sgn * 12:
                    if not np.isfinite(edge[c]):
                        E[c] = E[c + sgn]
                    c -= sgn
    # ---- the sides go straight down to the hem
    out_a = a.copy()
    inside = np.ones((H, W), np.float32)
    for sgn, col in ((-1, first), (1, last)):
        r_ = (lower_part(t) if "labl" in q else upper_part(t))["r"]
        fx, fy = to_saved(t, q)
        seen = [float(fy(r_["hem"][int(round(c)) + k] + TRIM)) for k in (1, 2, 3) for c in [HEM[t][0] if sgn < 0 else HEM[t][-1] - 4]]
        y1 = int(min(E[col], min(seen))) - 18
        ys = np.arange(y1 - 44, y1)
        e = []
        for y in ys:
            c = np.nonzero(a[y] > 0.5)[0]
            i = c[0] if sgn < 0 else c[-1]
            n = i + sgn
            if not 0 <= n < W:  # (the cloth reaches the picture's edge)
                e.append(float(i))
                continue
            e.append(i + sgn * (a[y, i] - 0.5) / max(a[y, i] - a[y, n], 1e-3))
        p = np.polyfit(ys, e, 1)
        p[0] = np.clip(p[0], *((-0.45, 0.12) if sgn < 0 else (-0.12, 0.45)))
        yr = np.arange(y1 - 10, H)
        side = e[-1] + p[0] * (yr - y1)
        own = np.interp(yr, ys, e)
        k = smoothstep((yr - y1 + 10) / 10.0)
        side = own * (1 - k) + side * k
        inside[yr] = np.minimum(inside[yr], np.clip((xx[yr] - side[:, None]) * -sgn + 0.5, 0, 1))
        rows = (yy >= y1) & ((xx < col + 30) if sgn < 0 else (xx > col - 30))
        out_a = np.where(rows, inside, out_a)
    # ---- the lower edge
    below = yy - E[None]
    sl = np.sqrt(1 + slope ** 2)[None]
    cut = np.clip(0.5 - below / sl, 0, 1)
    inner_cols = (xx > first + 4) & (xx < last - 4)
    up = np.minimum(minimum_filter1d(E, 25, mode="nearest"), E)                        # the higher hem of a neighbouring fold
    grown = np.where((yy > up[None] - 18) & inner_cols & (yy > E[None] - 90), np.minimum(inside, 1), out_a)
    out_a = np.minimum(np.maximum(out_a, grown), cut)
    # ---- lining and piping
    if opening is not None:
        allr, Lx, Rx = opening
        rows_h = h[:, 0]
        l_, r_ = np.full(H, np.nan), np.full(H, np.nan)
        l_[allr], r_[allr] = Lx, Rx
        ok = np.isfinite(l_)
        w = np.maximum(r_ - l_, 1.0)
        c = max(abs(np.cos(np.radians(t))), 0.38)
        dl, dr = xx - l_[:, None], r_[:, None] - xx
        pip = np.minimum(PIPING * c + 0.8, (w / 2))[:, None]
        py = PHOTO_SHOULDER + np.clip(rows_h, 0, 1) * (PHOTO_HEM - PHOTO_SHOULDER)
        pl, pr = [np.interp(py, PHOTO_OPENING[:, 0], PHOTO_OPENING[:, k])[:, None] for k in (1, 2)]
        pyy = np.repeat(py[:, None], W, 1)
        left = from_photo(pl + np.clip(dl, 0, 60) * (PIPING + 0.8) / pip, pyy)
        right = from_photo(pr - np.clip(dr, 0, 60) * (PIPING + 0.8) / pip, pyy)
        ly = np.clip(py, 1128, PHOTO_LINING_END - 8)
        ll, lr = [np.interp(ly, PHOTO_OPENING[:, 0], PHOTO_OPENING[:, k])[:, None] for k in (1, 2)]
        u = np.clip((dl - pip) / np.maximum(w[:, None] - 2 * pip, 1), 0, 1)
        lining = from_photo(ll + PIPING + 1.5 + u * (lr - ll - 2 * PIPING - 3), np.repeat(ly[:, None], W, 1))
        dim = (1 - smoothstep((h - 0.45) / 0.2))                                          # further up the opening is narrow: in shadow
        lining = np.stack([lining[..., 0] * (1 - 0.12 * dim), lining[..., 1] * (0.8 - 0.35 * dim), lining[..., 2] * 0.8 - 0.4], -1)
        m_l = np.clip(dl + 0.5, 0, 1) * np.clip(pip - dl + 0.5, 0, 1)
        m_r = np.clip(dr + 0.5, 0, 1) * np.clip(pip - dr + 0.5, 0, 1)
        inner = np.clip(dl + 0.5, 0, 1) * np.clip(dr + 0.5, 0, 1)
        m_i = np.clip(inner - np.maximum(m_l, m_r), 0, 1)
        new = lining * m_i[..., None] + left * m_l[..., None] + right * (np.clip(m_r - m_l, 0, 1))[..., None]
        wt = np.maximum(m_i + m_l + np.clip(m_r - m_l, 0, 1), 1e-3)
        new = new / wt[..., None]
        top = smoothstep((yy - allr[0]) / 10.0)
        m = np.where(ok[:, None], inner, 0) * top
        if t == -75:
            m = m * smoothstep((yy - 1035) / 20.0)
        m = np.where(np.isfinite(m), m, 0).astype(np.float32)
        lab = lab * (1 - m[..., None]) + np.nan_to_num(new) * m[..., None]
        red, gold = red * (1 - m), gold * (1 - m)
        # the lining's end
        yl, yr = float(E[il - 3]), float(E[min(ir + 3, W - 1)])
        k = np.clip((xx - il) / max(ir - il, 1), 0, 1)
        end = yl + (yr - yl) * k - (20 * c + 4) - 5 * c * 4 * k * (1 - k)
        gone = np.clip(yy - end + 0.5, 0, 1) * np.clip(dl - pip + 0.5, 0, 1) * np.clip(dr - pip + 0.5, 0, 1)
        gone = np.where(np.isfinite(gone), gone, 0)
        near_open = np.clip(dl + 9, 0, 1) * np.clip(dr + 9, 0, 1) * (yy > 1000) * (yy > allr[0]) * inside * cut
        near_open = np.where(np.isfinite(near_open), near_open, 0)
        out_a = np.maximum(out_a, near_open)
        out_a = np.where((yy > min(yl, yr) - 80) & ok[:, None], np.maximum(np.minimum(out_a, 1 - gone), 0), out_a)
        shade = smoothstep((yy - (end - 14)) / 14.0) * (m_i > 0.5)
        lab[..., 0] = lab[..., 0] * (1 - 0.45 * shade)
    # ---- the braid and the piping along the hem
    d = -below / sl                                                                  # distance above the hem's lower edge
    s = np.cumsum(sl[0])[None]
    tex = braid_texture()
    n = tex.shape[0]
    pos = np.abs((np.repeat(s, H, 0) % (2 * n - 2)) - (n - 1))                       # there and back
    g = cv2.remap(tex, np.clip((d - PIPING) * 2 * 14 / GOLD_TRIM, 0, 29).astype(np.float32), pos.astype(np.float32), cv2.INTER_LINEAR)
    gm = np.clip(d - PIPING + 0.5, 0, 1) * np.clip(PIPING + GOLD_TRIM - d + 0.5, 0, 1)
    pm = np.clip(PIPING - d + 0.5, 0, 1)
    inx = np.clip(xx - (first - 40), 0, 1) * np.clip(last + 40 - xx, 0, 1)
    if opening is not None:
        out_l = np.where(np.isfinite(dl), np.clip(0.5 - (dl - 0), 0, 1), 1)
        out_r = np.where(np.isfinite(dr), np.clip(0.5 - (dr - 0), 0, 1), 1)
        mid = 0.5 * (l_ + r_)[:, None]
        keep = np.where(xx < np.nan_to_num(mid), out_l, out_r)
        inx = inx * keep
    gm, pm = gm * inx, pm * inx
    # light along the hem: as the red cloth just above
    above = (d > 24) & (d < 60) & (red > 0.8)
    col = np.where(above, lab[..., 0], 0).sum(0) / np.maximum(above.sum(0), 1)
    have = above.sum(0) > 6
    dev = np.zeros(W)
    if have.sum() > 20:
        dev = np.interp(X, X[have], col[have])
        dev = gaussian_filter1d(dev, 4)
        dev = np.clip((dev - np.median(dev[first:last])) * 0.7, -9, 9)
    g = g.copy()
    g[..., 0] = np.clip((g[..., 0] - tex[..., 0].mean()) * 0.95 + 31.5 + dev[None], 4, 75)
    for k_ in (1, 2):
        g[..., k_] = 0.5 * g[..., k_] + 0.44 * curve(GOLD_CURVE, g[..., 0], k_)
    pl_ = np.stack([27.0 + 0.6 * dev[None] + 0.25 * (g[..., 0] - 35), np.full_like(d, -4.0), np.full_like(d, -3.0)], -1)
    lab = lab * (1 - (gm + pm)[..., None]) + g * gm[..., None] + pl_ * pm[..., None]
    dark = np.exp(-((d - (PIPING + GOLD_TRIM + 1.0)) / 1.2) ** 2) * inx * (d > 0)
    lab[..., 0] -= 3.0 * dark
    red, gold = red * (1 - gm - pm), gold * (1 - pm - gm) + gm
    info.update(E=E, opening=opening, first=first, last=last)
    return lab.astype(np.float32), out_a.astype(np.float32), np.clip(red, 0, 1), np.clip(gold, 0, 1)


# -------------------------------------------------------------------------------------------------------- small repairs
def chest_strip(t, lab, red, gold, h):
    """The blue strip between the chest's gold bands, from the photo."""
    if t not in CHEST_STRIP:
        return lab, red, gold
    p = np.array(CHEST_STRIP[t], float)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rows = np.arange(H)
    c = gaussian_filter1d(np.interp(rows, p[:, 0], p[:, 1]), 5)[:, None]
    half = 3.8 * max(np.cos(np.radians(t)), 0.5)
    py = np.clip(PHOTO_SHOULDER + np.clip(h[:, 0], 0, 1) * (PHOTO_HEM - PHOTO_SHOULDER), 530, 722)
    pm = np.interp(py, PHOTO_STRIP[:, 0], PHOTO_STRIP[:, 1])[:, None]
    new = from_photo(pm + (xx - c) * (3.3 / half), np.repeat(py[:, None], W, 1))
    new[..., 0] = 43 + (new[..., 0] - 48) * 0.8
    f = smoothstep((yy - p[0, 0]) / 8.0) * smoothstep((p[-1, 0] - yy) / 4.0)
    m = np.clip(half - np.abs(xx - c) + 0.5, 0, 1) * f
    out = lab.copy()
    edge = np.exp(-((np.abs(xx - c) - half - 1.0) / 1.1) ** 2) * f
    out[..., 0] = out[..., 0] * (1 - 0.45 * edge)
    return over(out, new, m), red * (1 - m), gold * (1 - m)


def gold_bands(t, lab, red, gold, q, info):
    """The braid along the edges of the front opening (views near the front), from the photo."""
    # width of the braid at the opening's left and right edge (saved pixels)
    wide = {45: (7.5, 5.5), 60: (0, 4.0), -45: (8.0, 11.5), -60: (6.5, 9.5)}.get(t, (GOLD_TRIM * np.cos(np.radians(t)),) * 2)
    if abs(t) > 61:
        return lab, red, gold
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tex = braid_texture()
    n = tex.shape[0]
    allr, Lx, Rx = info["opening"]
    E = info["E"]
    l_, r_ = np.full(H, np.nan), np.full(H, np.nan)
    l_[allr], r_[allr] = Lx, Rx
    y0 = {45: 470, 60: 520, -45: 470, -60: 560}.get(t, 438)
    edges = [(l_, 1, y0, wide[0]), (r_, -1, y0, wide[1])]
    for e, sgn, y0, width in edges:
        if width == 0:
            continue
        d = (e[:, None] - xx) * sgn                                   # > 0: on the cloth
        d = np.where(np.isfinite(d), d, -99)
        pos = np.abs((yy % (2 * n - 2)) - (n - 1))
        g = cv2.remap(tex, np.clip(d * 2 * 14 / width, 0, 29).astype(np.float32), pos.astype(np.float32), cv2.INTER_LINEAR)
        gm = np.clip(d + 0.5, 0, 1) * np.clip(width - d + 0.5, 0, 1) * smoothstep((yy - y0) / 14.0)
        hem = np.clip(E[None] - PIPING - yy + 0.5, 0, 1)
        gm = gm * hem
        own = cv2.GaussianBlur(lab[..., 0] * gm, (0, 0), sigmaX=6, sigmaY=30) / np.maximum(cv2.GaussianBlur(gm.astype(np.float32), (0, 0), sigmaX=6, sigmaY=30), 1e-3)
        g = g.copy()
        g[..., 0] = np.clip((g[..., 0] - tex[..., 0].mean()) * 0.95 + 38 + np.clip((own - 38) * 0.5, -8, 8), 4, 80)
        for k_ in (1, 2):
            g[..., k_] = 0.5 * g[..., k_] + 0.5 * curve(GOLD_CURVE, g[..., 0], k_)
        lab = over(lab, g, gm)
        dark = np.exp(-((d - width - 1.0) / 1.2) ** 2) * smoothstep((yy - y0) / 14.0) * hem
        lab = lab.copy()
        lab[..., 0] -= 3.0 * dark
        red, gold = red * (1 - gm), gold * (1 - gm) + gm
    return lab, red, gold


def hem_strip(t, lab, red, gold, h, info):
    """Below the border the cloth is plain: rests of the video's own trim above the new braid are painted over."""
    E = info["E"]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = E[None] - yy
    bad = (d > PIPING + GOLD_TRIM - 1) & (d < 44) & (xx > info["first"] - 10) & (xx < info["last"] + 10) & (red < 0.75)
    if info["opening"] is not None:
        allr, Lx, Rx = info["opening"]
        l_, r_ = np.full(H, np.nan), np.full(H, np.nan)
        l_[allr], r_[allr] = Lx, Rx
        wl, wr = (14.5, 14.5) if abs(t) < 31 else {45: (8.5, 6.5), 60: (1, 5), -45: (9, 12.5), -60: (7.5, 10.5)}.get(t, (4, 4))
        bad &= ~((xx > l_[:, None] - wl) & (xx < r_[:, None] + wr))
    bad = cv2.dilate(bad.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    bad &= (d > PIPING + GOLD_TRIM - 1) & (d < 48)
    m = cv2.GaussianBlur(bad.astype(np.float32), (0, 0), 1.2) * (d > PIPING + GOLD_TRIM - 1)
    known = (red > 0.85) & (d > PIPING + GOLD_TRIM + 2) & (d < 70) & ~(cv2.dilate(bad.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    f = push_pull(lab, known.astype(np.float32))
    f = cv2.GaussianBlur(f, (0, 0), 2.0)
    L = f[..., 0]
    f = np.stack([L] + [curve(RED_CURVE, L, c) for c in (1, 2)], -1)
    return over(lab, f, m).astype(np.float32), red * (1 - m) + m, gold * (1 - m)


def belt_colours(t, lab, red, gold, q):
    """The belt of the second frames: less green, no white highlights (as in the photo and the front frames)."""
    if "labl" not in q:
        return lab
    yy = q["gy"]
    z = smoothstep((yy - (YB - 14)) / 8.0) * smoothstep((YB + 44 - yy) / 8.0) * (1 - red)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    green = smoothstep((-a - 1.0) / 4.0) * smoothstep((b - 1) / 5.0) * (1 - smoothstep((L - 46) / 10.0))
    pale = smoothstep((L - 34) / 14.0) * smoothstep((22 - np.hypot(a, b)) / 10.0) * (1 - green)
    L1 = np.where(L > 52, 52 + (L - 52) * 0.5, L)
    g = np.stack([L1 * 1.05 + 4.5, a * 0.62, b * 1.10 + 1.0], -1)
    p = np.stack([np.where(L1 > 46, 46 + (L1 - 46) * 0.6, L1), 8 + 0 * L, np.clip(L1 * 0.62, 10, 34)], -1)
    new = np.stack([L1, a + 1.5 * smoothstep((L - 45) / 15.0), np.minimum(b, 36)], -1)
    new = over(new, g, green)
    new = over(new, p, pale)
    lilac = (1 - green) * (1 - pale) * smoothstep((8 - new[..., 2]) / 5.0)                     # no blue or violet on the belt
    new = over(new, np.stack([new[..., 0], np.clip(new[..., 1], 0, 6), np.clip(6 + 0.15 * new[..., 0], 5, 14)], -1), lilac)
    out = over(lab, new, z)
    # red specks on the belt's ends
    xx = np.mgrid[0:H, 0:W][1].astype(np.float32)
    o = outlines(np.clip(q["al"], 0, 1), np.arange(H))
    end = np.minimum(xx - o[0][:, None], o[1][:, None] - xx)
    onbelt = smoothstep((yy - q["ttop"] - 1) / 2.0) * smoothstep((q["ttop"] + 16 - yy) / 2.0) * smoothstep((16 - np.nan_to_num(end, nan=99)) / 4.0)
    out = over(out, np.stack([out[..., 0], out[..., 1] * 0.15, out[..., 2] * 0.5], -1), onbelt * np.clip(red, 0, 1))
    # the gap above the belt: a dark red shadow, not black
    gap = smoothstep((yy - (q["ttop"] - 9)) / 3.0) * smoothstep((q["ttop"] + 2 - yy) / 3.0) * smoothstep((13 - out[..., 0]) / 5.0)
    gap = cv2.GaussianBlur(gap.astype(np.float32), (0, 0), 0.8)
    shadow = np.stack([np.maximum(out[..., 0], 9.0), 0 * L + 19, 0 * L + 12], -1)
    return over(out, shadow, gap).astype(np.float32)


def collar_colours(lab, red, gold, a):
    """The collar: blue-green as in the photo, its dark tips a little lighter."""
    yy = np.mgrid[0:H, 0:W][0].astype(np.float32)
    cool = np.clip(1 - red - gold, 0, 1) * smoothstep((126 - yy) / 10.0)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    ch = np.hypot(A, B)
    teal = cool * smoothstep((26 - ch) / 10.0) * (1 - smoothstep((A - 3) / 4.0))
    L1 = np.where(L < 26, 26 - (26 - L) * 0.55, L)
    n1 = np.stack([L1 * 0.96, A * 0.6 - 2.6, B * 0.45 - 1.0], -1)
    n1[..., 2] = np.where(B < -3, -2.0, n1[..., 2])
    violet = cool * smoothstep((-B - 2) / 4.0)
    n2 = np.stack([L1 * 0.9, 0 * L - 3.0, 0 * L - 1.5], -1)
    out = over(lab, n1, teal)
    return over(out, n2, violet * (yy < 75)).astype(np.float32)


def front_edge(t, lab, red, gold, a, info):
    """The piping seen from the side (views +-75): not black, not violet."""
    if abs(t) != 75:
        return lab
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rows = np.arange(H)
    o = outlines(a, rows)
    e = o[0 if t > 0 else 1]
    d = np.abs(xx - e[:, None])
    cool = np.clip(1 - red - gold, 0, 1)
    m = np.maximum(cool, 0) * smoothstep((16 - d) / 5.0) * (yy > 425) * (yy < 1000)
    m = cv2.GaussianBlur(np.nan_to_num(m).astype(np.float32), (0, 0), 0.8)
    new = np.stack([27 + (lab[..., 0] - 22) * 0.5, 0 * d - 3.5, 0 * d - 4.0], -1)
    return over(lab, new, m).astype(np.float32)


def ref_hue(ref):
    return np.degrees(np.arctan2(ref[..., 2], ref[..., 1]))


def clean_rim(t, lab, red, gold, a, h, info):
    """Cloth next to the outline has cloth colours (the video mixes a little wall into it)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    solid = a > 0.5
    d = distance_transform_edt(solid)
    zone = ((yy > 128) & (yy < 336)) | ((yy > 425) & (yy < info["E"][None] - 24))
    if info["opening"] is not None:
        allr, Lx, Rx = info["opening"]
        l_, r_ = np.full(H, -99.0), np.full(H, -99.0)
        l_[allr], r_[allr] = Lx - 24, Rx + 24
        zone &= ~((xx > l_[:, None]) & (xx < r_[:, None]))
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    ref = push_pull(lab, (solid & (d > 7) & (red + gold > 0.8)).astype(np.float32))
    hue = np.degrees(np.arctan2(B, A))
    odd = (np.hypot(A, B) < 0.62 * np.hypot(ref[..., 1], ref[..., 2])) | ((hue > ref_hue(ref) + 14) & (ref[..., 1] > 25)) | (L > ref[..., 0] + 12)
    m = (odd & zone & (d < 7)).astype(np.float32)
    if abs(t) == 75:
        side = -1 if t > 0 else 1
        m *= (xx * side < (np.nanmean(outlines(a, np.arange(600, 900))[0 if side < 0 else 1]) * side - 30))
    m = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)), (0, 0), 0.8) * zone * smoothstep((8 - d) / 2.0)
    return over(lab, ref, m).astype(np.float32), np.maximum(red, m * (ref[..., 1] > 20)), gold * (1 - m)


def cut_tip(t, a):
    """The outline without the tip of the pouch (in these views it is only a red spike)."""
    if t not in TIP:
        return a
    o = outlines(a, np.arange(H))[0]
    x0, x1 = np.mean(o[397:401]), np.mean(o[436:440])
    rows = np.arange(398, 440)
    line = x0 + (x1 - x0) * smoothstep((rows - 400) / 37.0)
    xx = np.arange(W)
    a = a.copy()
    a[rows] = np.minimum(a[rows], np.clip(xx[None] - line[:, None] + 0.5, 0, 1))
    return a


def hip(t, a):
    """-75: a small corner in the outline of the hip (the hand was there)."""
    return even_outline(a, 420, 600, 14.0, 41, which=(0,), keep=((470, 520),)) if t == -75 else a


# --------------------------------------------------------------------------------- one picture, its numbers, the sheets
def final_picture(t, lab, a, red, gold, h, seed):
    L = lab[..., 0]
    L = L + 0.40 * (L - cv2.GaussianBlur(L, (0, 0), 1.5))
    g = cv2.GaussianBlur(np.random.default_rng(seed).normal(size=L.shape).astype(np.float32), (0, 0), 0.7)
    lab = lab.copy()
    lab[..., 0] = np.clip(L + g / g.std() * 0.6 * cv2.erode(red.astype(np.float32), np.ones((3, 3))) * np.clip(L / 20, 0.2, 1), 0, 100)
    a2 = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.5)
    a2 = np.clip((a2 - 0.56) * 2.6 + 0.5, 0, 1)
    a2 = np.where(biggest(a2 > 0.02), a2, 0)
    solid = binary_fill_holes(a2 > 0.5)
    a2 = np.where((distance_transform_edt(solid) > 2.6) | (solid & (a2 <= 0.5)), 1, a2)
    return to_bgr(lab), a2


def make_view(t):
    """One view: the picture (BGR), its alpha, and what the numbers are taken from."""
    q = compose(t)
    lab, a, red, gold, cool, h, info = finish(t, q)
    lab = level(t, lab, red, a, h)
    lab = belt_colours(t, lab, red, gold, q)
    lab = collar_colours(lab, red, gold, a)
    lab, a, red, gold = opening_and_hem(t, q, lab, a, red, gold, h, info)
    lab, red, gold = gold_bands(t, lab, red, gold, q, info)
    lab, red, gold = chest_strip(t, lab, red, gold, h)
    lab, red, gold = hem_strip(t, lab, red, gold, h, info)
    a = hip(t, cut_tip(t, a))
    a = even_outline(a, 118, 332, 5.0, 25)
    a = even_outline(a, 424, int(min(info["E"][info["first"]], info["E"][info["last"]])) - 24, 10.0, 41)
    lab, red, gold = clean_rim(t, lab, red, gold, a, h, info)
    lab = front_edge(t, lab, red, gold, a, info)
    bgr, a2 = final_picture(t, lab, a, red, gold, h, abs(t) + 1)
    return q, bgr, a2, info


def measure(t, q, a, info):
    """The numbers of one view, in the saved picture's pixels."""
    m = a > 0.5
    rows = np.nonzero(m.any(1))[0]
    E = info["E"]
    edges, pieces = [], []
    for y in range(int(rows[0] // 8 * 8), int(rows[-1]) + 1, 8):
        c = np.nonzero(m[y])[0]
        if not len(c):
            continue
        edges.append([y, int(c[0]), int(c[-1])])
        gaps = np.nonzero(np.diff(c) > 1)[0]
        if len(gaps):
            b = np.r_[c[0], np.stack([c[gaps], c[gaps + 1]], 1).ravel(), c[-1]]
            pieces.append([y] + [int(v) for v in b])
    r1 = lambda v: round(float(v), 1)
    X = lambda x: r1((x + CW / 2 + q["shift"]) * 2 + 0.5)
    s, c = np.sin(np.radians(t)), np.cos(np.radians(t))
    xs, xh = 18.5 * s, 8.0 * s
    joint = {k: r1(SHOULDER_ROW + v * (int(rows[-1]) - SHOULDER_ROW)) for k, v in SHARE.items()}
    part = lower_part(t) if "labl" in q else upper_part(t)
    bt, bb = part["mid"][1], part["mid"][2]
    belt_t, belt_b = (YB - CY) * 2 + 0.5, (YB + bb - bt - CY) * 2 + 0.5
    x0, x1 = info["first"], info["last"]
    w5 = (x1 - x0 + 1) / 5
    bd = info["border"]
    full = bd["up"] - STITCHES                                                       # the first row of stitches above the upper gold line
    ok = bd["sure"]
    hb, est = [], []
    for k in range(5):
        j = np.arange(int(x0 + w5 * k), int(x0 + w5 * (k + 1)))
        hb.append(r1(np.median(full[j])))
        est.append(bool(ok[j].mean() < 0.3))                                     # not seen here: from the neighbours and the hem
    hem5 = [r1(np.median(E[int(x0 + w5 * k + w5 * 0.35):int(x0 + w5 * k + w5 * 0.65)])) for k in range(5)]
    mid = next(hb[k] for k in (2, 1, 3, 0, 4) if not est[k])
    d = dict(file="turn_%+04d.png" % t, frame=VIEWS[t]["frame"], frame_lower=LOW[t]["frame"] if t in LOW else VIEWS[t]["frame"],
             turn=t, turn_measured=MEASURED[t], turn_measured_lower=MEASURED_LOW.get(t, MEASURED[t]),
             crop=[int(round(UCX[t] - CW / 2 - q["shift"])), int(round(CY + upper_part(t)["mid"][1] - YB))],
             mid_shoulder=[X(xs), SHOULDER_ROW], shoulder_left=[X(xs + 69 * c), SHOULDER_ROW], shoulder_right=[X(xs - 69 * c), SHOULDER_ROW],
             mid_hip=[X(xh), joint["hip"]], hip_left=[X(xh + 42.5 * c), joint["hip"]], hip_right=[X(xh - 42.5 * c), joint["hip"]],
             knee_y=joint["knee"], ankle_y=joint["ankle"], collar_top=r1(COLLAR_ROW), top_row=int(rows[0]),
             belt_top=r1(belt_t), belt_bottom=r1(belt_b), hem_band_top=mid, hem_band_top_5=hb, hem_band_top_5_estimated=est,
             hem_bottom=int(rows[-1]), hem_bottom_5=hem5, edges=edges, collar_pieces=[p for p in pieces if p[0] < 140])
    return d


def on_background(path, back=(150, 125, 105)):
    p = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    a = p[..., 3:] / 255
    return p[..., :3] * a + np.array(back, np.float32) * (1 - a)


def sheets():
    """sheet.jpg: all views in order, 300 pixels high. sheet_large.jpg: five views, 1100 pixels high."""
    def tile(t, h):
        q = on_background(os.path.join(OUT, "turn_%+04d.png" % t))
        q = cv2.resize(q, None, fx=h / q.shape[0], fy=h / q.shape[0], interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)
        cv2.putText(q, "%+d" % t if t not in (0, 180) else "%d" % t, (4, 14), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        return q
    al = [-165, -150, -135, -120, -105, -90, -75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180]
    ts = [tile(t, 300) for t in al]
    cv2.imwrite(os.path.join(OUT, "sheet.jpg"), np.concatenate([np.concatenate(ts[k:k + 12], 1) for k in (0, 12)], 0), [1, 93])
    cv2.imwrite(os.path.join(OUT, "sheet_large.jpg"), np.concatenate([tile(t, 1100) for t in (0, 45, 90, 135, 180)], 1), [1, 93])


def main():
    global OUT, FRAMES
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--frames", default=FRAMES, help="the video's frames: a path with %%04d for the routine frame number")
    ap.add_argument("--gain", default="", help="slow,fold,cloud,rest[,dark]: how strong each part of the red cloth's light is "
                                                "in the result, and how dark its shadows can get (default %s)"
                                                % ",".join(str(GAIN[k]) for k in ("slow", "fold", "cloud", "rest", "dark")))
    args = ap.parse_args()
    OUT, FRAMES = args.out, args.frames
    if args.gain:
        GAIN.update(zip(("slow", "fold", "cloud", "rest", "dark"), (float(x) for x in args.gain.split(","))))
        print("gains of the red cloth's light:", GAIN, flush=True)
    views = [int(q) for q in args.only.split(",")] if args.only else ORDER
    os.makedirs(OUT, exist_ok=True)
    info = []
    for t in views:
        t0 = time.time()
        q, bgr, a, more = make_view(t)
        d = measure(t, q, a, more)
        cv2.imwrite(os.path.join(OUT, d["file"]), np.dstack([np.round(bgr), np.round(a * 255)]).astype(np.uint8))
        info.append(d)
        _parts.clear()
        print(d["file"], "frames", d["frame"], d["frame_lower"], "%.1f s" % (time.time() - t0), flush=True)
    if not args.only:
        with open(os.path.join(OUT, "views.json"), "w") as fp:
            json.dump(dict(note=NOTE, scale=2, size=[W, H], views=info), fp, indent=1)
        sheets()


if __name__ == "__main__":
    main()
