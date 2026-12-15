"""Task 7 changes to RTV/live_puppet.py (applied to a copy: python patch_live_puppet.py <in> <out>). All of them are
switched on per garment by <puppet folder>/options.json; without that file the robe is drawn exactly as before."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)


# ---- the garment: its options and the flows between neighbouring views
rep('''        self.folder = folder
        info = json.load(open(os.path.join(folder, "front.json")))''', '''        self.folder = folder
        info = json.load(open(os.path.join(folder, "front.json")))
        # options of this garment (options.json, all off without it): view_morph (move the two mixed side views onto
        # each other: needs views_flow.npz), view_deadband (degrees of the turn's small shake that do not move the side
        # views), sleeve_fix (a strongly bent arm's lilac sleeve: two straight pieces instead of one twisted ribbon; a
        # row of the lilac sleeve right where its picture is mirrored)
        path = os.path.join(folder, "options.json")
        self.options = json.load(open(path)) if os.path.isfile(path) else {}''')
rep('''            if "depth" in d and len(d["depth"]) == len(self.ys):
                self.depth = d["depth"].astype(float)
''', '''            if "depth" in d and len(d["depth"]) == len(self.ys):
                self.depth = d["depth"].astype(float)
        # where each view's pattern lies in its neighbours (view_flow.py)
        self.view_flow = None
        path = os.path.join(self.folder, "views_flow.npz")
        if self.views and self.options.get("view_morph") and os.path.isfile(path):
            f = np.load(path)
            if len(f["angles"]) == len(self.views) and np.allclose(f["angles"], [v["angle"] for v in self.views], atol=0.01):
                self.view_flow = {k: f[k].astype(np.float32) for k in ("flow_next", "flow_prev", "sure_next", "sure_prev")}
                self.view_flow["scale"] = float(f["scale"])
''')
# ---- the placer: the turn the side views follow
rep('''        self.turn_filter2 = OneEuro(min_cutoff=2.6, beta=1.2)
        self.ratio = None  # the person's shoulder width / torso length''', '''        self.turn_filter2 = OneEuro(min_cutoff=2.6, beta=1.2)
        self.view_turn = None  # the turn the side views are chosen and mixed by (_view_turn)
        self.ratio = None  # the person's shoulder width / torso length''')
rep('''    # ---- the trunk's picture
    def _trunk_tex(self, turn, half, deep, c, s):''', '''    # ---- the trunk's picture
    MORPH_MAX = 14.0  # the most a view's pattern is moved while two views are mixed (view pixels)

    def _view_turn(self, turn):
        """The turn the side views are chosen and mixed by: it follows the turn, but changes smaller than the garment's
        view_deadband back and forth (the body model's small shake while the person stands still) do not move it, so
        the mixing of two views does not go to and fro. At most that many degrees behind the turn."""
        band = float(self.g.options.get("view_deadband", 0.0))
        if self.view_turn is None or abs((turn - self.view_turn + 180) % 360 - 180) > 25:
            self.view_turn = turn
        else:
            d = (turn - self.view_turn + 180) % 360 - 180
            if abs(d) > band:
                self.view_turn += d - np.sign(d) * band
        self.view_turn = (self.view_turn + 180) % 360 - 180
        return self.view_turn

    def _morph(self, lay, vw, vh):
        """Moves the two mixed views onto each other (lay: [[view, uv N x 2, weight, facing] x 2], uv changed in place):
        at each vertex view a is read where view b's pattern point lies in a, and b where a's lies in b, each by how far
        the mixing has gone (the flows of view_flow.py; neighbours only). So both show the same pattern point, and the
        pattern slides from a's place to b's while the turn goes from a to b instead of fading (doubling) between them."""
        f = self.g.view_flow
        (a, uva, wa, _), (b, uvb, wb, _) = lay
        K = len(self.g.views)
        if (a + 1) % K == b:
            fab, fba, sab, sba = f["flow_next"][a], f["flow_prev"][b], f["sure_next"][a], f["sure_prev"][b]
        elif (a - 1) % K == b:
            fab, fba, sab, sba = f["flow_prev"][a], f["flow_next"][b], f["sure_prev"][a], f["sure_next"][b]
        else:
            return
        al = wb / max(wa + wb, 1e-6)  # how far the mixing has gone from a to b
        size = np.array([vw, vh], np.float32)
        pa, pb = uva * size - 0.5, uvb * size - 0.5  # (view pixels)
        sc = f["scale"]

        def at(field, p):
            q = ((p + 0.5) / sc - 0.5).astype(np.float32)
            return cv2.remap(field, q[:, :1], q[:, 1:], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(p), -1)

        def most(e):
            n = np.hypot(e[:, 0], e[:, 1])
            return e * np.minimum(1.0, self.MORPH_MAX / np.maximum(n, 1e-6))[:, None]

        # (a's pixels) where b's pattern point lies in a, from a's own place; only as far as the flow is sure there (both
        # ways agree, inside both robes): elsewhere the two views are faded as before (near the front the views show
        # the robe's flanks edge-on, where the flow is often wrong)
        ea = most(pb + at(fba, pb) - pa) * at(sba, pb)
        eb = most(pa + at(fab, pa) - pb) * at(sab, pa)
        lay[0][1] = (pa + al * ea + 0.5) / size
        lay[1][1] = (pb + (1 - al) * eb + 0.5) / size

    def _trunk_tex(self, turn, half, deep, c, s):''')
rep('''            near = sorted(range(len(g.views)), key=lambda k: abs((g.views[k]["angle"] - turn + 180) % 360 - 180))[:2]
            gap = max(abs((g.views[near[0]]["angle"] - g.views[near[1]]["angle"] + 180) % 360 - 180), 1.0)
            for k in near:
                v = g.views[k]
                uv, facing = use(v["angle"], v["left"] * sc, v["right"] * sc, v["cx"] * sc, vw, vh, g.row_v)
                d = abs((v["angle"] - turn + 180) % 360 - 180)
                w = float(step((1 - d / gap - 0.2) / 0.6))
                out.append([k, uv, (1 - photo) * (w + 0.004) * (step((facing - 0.10) / 0.25) + 0.003)])''',
    '''            vturn = self._view_turn(turn) if "view_deadband" in g.options else turn
            near = sorted(range(len(g.views)), key=lambda k: abs((g.views[k]["angle"] - vturn + 180) % 360 - 180))[:2]
            gap = max(abs((g.views[near[0]]["angle"] - g.views[near[1]]["angle"] + 180) % 360 - 180), 1.0)
            lay = []
            for k in near:
                v = g.views[k]
                uv, facing = use(v["angle"], v["left"] * sc, v["right"] * sc, v["cx"] * sc, vw, vh, g.row_v)
                d = abs((v["angle"] - vturn + 180) % 360 - 180)
                lay.append([k, uv, float(step((1 - d / gap - 0.2) / 0.6)), facing])
            if g.view_flow is not None:
                self._morph(lay, vw, vh)
            for k, uv, w, facing in lay:
                out.append([k, uv, (1 - photo) * (w + 0.004) * (step((facing - 0.10) / 0.25) + 0.003)])''')
# ---- the sleeves: two straight pieces at a strongly bent elbow
rep('''        off = np.where(u[None] < 0, u[None] * wi[:, None], u[None] * wo[:, None])
        P_low = line[:, None] + off[..., None] * n[:, None]
        return dict(up=dict(kind="up_" + side, xy=P_up, uv=up["uv"], faces=up["faces"]),
                    low=dict(kind="low_" + side, xy=P_low.reshape(-1, 2), uv=low["uv"], faces=low["faces"]),
                    fore=dict(kind="low_" + side, xy=P_low.reshape(-1, 2), uv=low["uv"], faces=low["elbow_faces"] if tilt > 0.45 else low["fore_faces"]),
                    line=line, t=tt, widths=(wi, wo), normal=n, bend=bend, tilt=tilt)''', '''        off = np.where(u[None] < 0, u[None] * wi[:, None], u[None] * wo[:, None])
        P_low = line[:, None] + off[..., None] * n[:, None]
        if not self.g.options.get("sleeve_fix"):
            fore_faces = low["elbow_faces"] if tilt > 0.45 else low["fore_faces"]
            return dict(up=dict(kind="up_" + side, xy=P_up, uv=up["uv"], faces=up["faces"]),
                        low=dict(kind="low_" + side, xy=P_low.reshape(-1, 2), uv=low["uv"], faces=low["faces"]),
                        fore=dict(kind="low_" + side, xy=P_low.reshape(-1, 2), uv=low["uv"], faces=fore_faces),
                        line=line, t=tt, widths=(wi, wo), normal=n, bend=bend, tilt=tilt)
        # a strongly bent arm: the ribbon's rows turning round the elbow fan out on its outer side (the picture
        # stretched 2-3 times: a bright blob) and fold over on its inner side. Instead the part above the elbow and the
        # forearm become two straight pieces (rows square to the upper arm, and to the forearm), each going on a little
        # beyond the elbow (below the over-sleeve), so they overlap there like a bent sleeve's two halves (the forearm's
        # drawn after: on top).
        # Gradually from a bend of 0.5 to 1.1 (radians); below 0.5 the two pieces are the ribbon's two halves.
        k = float(step((bend - 0.5) / 0.6))
        P_up_part, P_fore_part = P_low, P_low
        if k > 0:
            line_u = E2 + (tt * low["L2"] * ky / max(l1, 1))[:, None] * v1
            line_f = E2 + np.where(tt >= 0, tl_, tt)[:, None] * v2
            n_u = np.array([np.sin(a1), -np.cos(a1)]) * sign
            P_up_part = P_low + k * (line_u[:, None] + off[..., None] * n_u - P_low)
            P_fore_part = P_low + k * (line_f[:, None] + off[..., None] * n2 - P_low)
        F, rows = low["faces"], low["face_row"]  # (each face's top row)
        first, elbow = int(np.searchsorted(tt, 0.0)), int(np.searchsorted(tt, -0.14))  # (as fore_faces, elbow_faces)
        b0, b1 = (int(x) for x in np.searchsorted(tt, [-0.12 * k, 0.12 * k]))  # (each piece goes on beyond the elbow)
        part = lambda xy, faces: dict(kind="low_" + side, xy=xy.reshape(-1, 2), uv=low["uv"], faces=faces)
        return dict(up=dict(kind="up_" + side, xy=P_up, uv=up["uv"], faces=up["faces"]),
                    low=part(P_up_part, F[rows < max(first, b1)]), low2=part(P_fore_part, F[rows >= min(first, b0)]),
                    # (the forearm drawn over the over-sleeve starts where it did: the lilac picture's top rows are
                    # dark, in the over-sleeve's shadow in the photo; its part beyond the elbow stays below the over-sleeve)
                    fore=dict(part(P_fore_part, F[rows >= (elbow if tilt > 0.45 else first)]), faces_elbow=F[rows >= elbow]),
                    line=line, t=tt, widths=(wi, wo), normal=n, bend=bend, tilt=tilt, tubes=k)''')
rep('''        out["low"]["elbow_faces"] = f[f.min(1) >= int(np.searchsorted(tt, -0.14)) * len(u)]  # and the elbow''',
    '''        out["low"]["elbow_faces"] = f[f.min(1) >= int(np.searchsorted(tt, -0.14)) * len(u)]  # and the elbow
        out["low"]["face_row"] = f.min(1) // len(u)''')
# the garment's lilac sleeve: a row right where its picture is mirrored (else the row across that line shows a strip
# of the picture 1-2 pixels tall drawn 5-7 pixels tall: a thin streak across the forearm below the elbow)
rep('''        tt = np.linspace(-0.42, t_end + 0.02, 44)  # a little above the elbow, inside the over-sleeve
''', '''        tt = np.linspace(-0.42, t_end + 0.02, 44)  # a little above the elbow, inside the over-sleeve
        if self.options.get("sleeve_fix"):
            tt[int(np.argmin(np.abs(tt - t_top)))] = t_top  # (a row where the picture is mirrored: no row stretched across it)
''')
# the placer: the forearm piece goes wherever the ribbon goes, right after it
rep('''            for n, hidden in (("up", behind_up), ("low", behind_low), ("fore", behind_low)):
                mesh[n]["limit"] = 0.012 * tl + 1 if hidden else 0.14 * tl + 3''', '''            for n, hidden in (("up", behind_up), ("low", behind_low), ("low2", behind_low), ("fore", behind_low)):
                if n in mesh:
                    mesh[n]["limit"] = 0.012 * tl + 1 if hidden else 0.14 * tl + 3
            low_parts = [mesh["low"]] + ([mesh["low2"]] if "low2" in mesh else [])''')
rep('''                group_up.append(mesh["low"])
                group_up.append(mesh["up"])
                group_up.append(mesh["fore"])''', '''                group_up += low_parts
                group_up.append(mesh["up"])
                group_up.append(mesh["fore"])''')
rep('''                parts_behind += [dict(mesh["low"], limit=mesh["up"]["limit"]), mesh["up"]]
                parts_front.append(dict(mesh["fore"], faces=g.sleeves[side]["low"]["elbow_faces"]))''', '''                parts_behind += [dict(p, limit=mesh["up"]["limit"]) for p in low_parts] + [mesh["up"]]
                parts_front.append(dict(mesh["fore"], faces=g.sleeves[side]["low"]["elbow_faces"]) if "low2" not in mesh else
                                   dict(mesh["fore"], faces=mesh["fore"]["faces_elbow"]))''')
rep('''            else:
                group_low.append(mesh["low"])
                group_up.append(mesh["up"])
            ease[side] = mesh''', '''            else:
                group_low += low_parts
                group_up.append(mesh["up"])
            ease[side] = mesh''')
open(dst, "w").write(s)
print("patched", dst)
