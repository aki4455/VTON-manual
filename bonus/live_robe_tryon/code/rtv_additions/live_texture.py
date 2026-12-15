"""The garment's own texture on the body model, as a third input picture for our garment networks.

Why: the network draws the garment from pictures of the body model (vm: RTV's checkerboard; ssdp: body parts) and has
to remember where every bit of embroidery goes in every pose. It memorises its training frames (sharp there) and blurs
for poses it has not seen exactly (the live camera). With the garment's colours baked onto the body model's surface and
drawn in the live pose, the embroidery is already in the right place: the network refines it instead of guessing.

- UV codes: the body model (FullBodySMPL's mesh, RTV's vm, without head, hands and feet) drawn with a texture whose
  every texel holds its own position: decode_uv() gives, per pixel, the texel (1024 x 1024) of the body's surface.
  RTV's renderer samples textures with GL_NEAREST, so codes come back exact.
- BodyTexture.render(verts, h, w): the body model drawn with a texture (a baked garment texture, or the UV codes),
  in its own OpenGL context (made current for the draw, the previous one restored, as live_inputs.BodyParts).
Baking: gen/tools/texture_dataset.py.
"""
import os

import cv2
import numpy as np

UV_N = 1024  # texture size (texels per side)
ROOT = os.path.dirname(os.path.abspath(__file__))


def uv_code_file():
    """Texture whose texel (row j, column i) holds (i & 255, j & 255, 128 | i >> 8 | (j >> 8) << 2) in the order the
    renderer gives back (its pictures are BGR as read by OpenCV; cv2.imwrite stores this array so they match)."""
    path = os.path.join(ROOT, "assets", "color_pattern", f"uv_code_{UV_N}.png")
    if not os.path.isfile(path):
        j, i = np.mgrid[0:UV_N, 0:UV_N]
        code = np.stack([i & 255, j & 255, 128 | (i >> 8) | ((j >> 8) << 2)], 2).astype(np.uint8)
        cv2.imwrite(path, code)
    return path


def decode_uv(img):
    """Picture drawn with the UV codes -> (valid mask, texel column i, texel row j)."""
    img = img.astype(np.int32)
    valid = img[:, :, 2] >= 128
    i = img[:, :, 0] | ((img[:, :, 2] & 3) << 8)
    j = img[:, :, 1] | (((img[:, :, 2] >> 2) & 3) << 8)
    return valid, i, j


class BodyTexture:
    def __init__(self, full_body, tex_path):
        """full_body: RTV's FullBodySMPL (its mesh, UVs and the map from SMPL's 6890 vertices to the mesh's)."""
        self.full_body = full_body
        self.tex_path = tex_path
        self.uv = np.ascontiguousarray(np.asarray(full_body.uv, np.float32))  # not /12 as the checkerboard
        self.faces = np.ascontiguousarray(np.asarray(full_body.f_uv, np.uint32).reshape(-1))
        self.renderer = None

    def render(self, verts, height, width):
        """verts: SMPL vertices as SMPL_Regressor.get_raw_verts gives them (6890 x 3). Returns a BGR picture."""
        import OpenGL.EGL as egl
        from OffscreenRenderer.flat_renderer import FlatRenderer

        previous = (egl.eglGetCurrentDisplay(), egl.eglGetCurrentSurface(egl.EGL_DRAW),
                    egl.eglGetCurrentSurface(egl.EGL_READ), egl.eglGetCurrentContext())
        try:
            if self.renderer is None:  # creating it makes its context current
                self.renderer = FlatRenderer(texPath=self.tex_path, height=height, width=width)
            else:
                r = self.renderer
                egl.eglMakeCurrent(r.display, r.egl_surf, r.egl_surf, r.opengl_context)
            fb = self.full_body
            projection = np.array(__import__("glm").perspective(np.pi / 3, width / height, 0.1, 100).to_list())
            mesh_verts = fb.uv_map_matrix.dot(np.asarray(verts)).astype(np.float32)
            return self.renderer.render(mesh_verts, self.uv, self.faces, fb.model, fb.view, projection)
        finally:
            if previous[0] and previous[3]:  # (null pointers are false; a fresh process has no current context)
                egl.eglMakeCurrent(*previous)


def face_of_texel(full_body):
    """For each texel, the index of the mesh triangle covering it in the UV layout (-1: none)."""
    out = np.full((UV_N, UV_N), -1, np.int32)
    tri = (np.asarray(full_body.uv)[np.asarray(full_body.f_uv)] * UV_N).astype(np.float32)  # faces x 3 x (u, v)
    for f, t in enumerate(tri):
        cv2.fillConvexPoly(out, np.round(t * 16).astype(np.int32), int(f), lineType=cv2.LINE_8, shift=4)
    return out
