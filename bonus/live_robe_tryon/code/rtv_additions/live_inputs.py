"""Garment-network inputs drawn from the 3D body model only, without DensePose (for our own garments).

RTV's full-body garments get two pictures: the body model drawn with a colour pattern ("vm", FullBodySMPL) and the
simplified DensePose ("SSDP": the body white, each arm's upper arm, forearm and hand in its own colour; computed by
DensePose from the camera picture, 25 ms + 7 ms per frame on the RTX A6000). BodyParts draws the SSDP's picture from
the body model instead (about 2 ms): the whole SMPL mesh, every vertex in the colour of its SMPL bone (skinning
weights), the same colours as RTV's IUV2SSDP. A garment trained on these inputs (gen/tools/paired_dataset.py --mesh-parts) needs no
DensePose at all live (MESH_INPUT_GARMENTS in live_server.py).

- BodyParts(full_body, smpl): one per FullBodySMPL; render(verts) -> H x W x 3 uint8, the SSDP's channel order.
- prepare(proc, frame, mesh_parts) and finish(proc, frame, prepared): FullBodySeqFrameProcessor.forward in two halves
  (body model and drawings / garment network and blending; finish = run_network + blend, for the live server's
  threads: GPU, finishing, composing); mesh_parts=False
  takes DensePose's picture as RTV does. mesh_forward(proc, frame): both, with the drawn parts.

OpenGL: RTV's FlatRenderer makes its EGL context current only when it is created, and renders into whatever context is
current. BodyParts has a renderer (context) of its own, made current for its draw and the previous one restored, so
RTV's renderers keep theirs.
"""
import os

import cv2
import numpy as np

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

RTV = os.path.dirname(os.path.abspath(__file__))
# The SSDP's colours (live_speedups.fast_ssdp, from RTV's IUV2SSDP) by SMPL bone. Stripes of the part texture, in an
# order where touching parts are neighbours (texture coordinates between two vertices of a triangle then only cross
# the stripes of those two parts): right hand, right forearm, right upper arm, body, left upper arm, left forearm,
# left hand. SMPL joints: 16/17 shoulders (upper arms), 18/19 elbows (forearms), 20-23 wrists and hands; left = 16, 18,
# 20, 22 (the person's left, as DensePose's parts 15/17, 19/21, 4).
STRIPES = [((0, 255, 0), (21, 23)), ((0, 255, 255), (19,)), ((0, 0, 255), (17,)), ((255, 255, 255), ()),
           ((255, 0, 0), (16,)), ((255, 255, 0), (18,)), ((255, 0, 255), (20, 22))]
STRIPE_PX = 16


def _texture_file():
    path = os.path.join(RTV, "assets", "color_pattern", "ssdp_parts_stripes.png")
    if not os.path.isfile(path):
        tex = np.zeros((STRIPE_PX, STRIPE_PX * len(STRIPES), 3), np.uint8)
        for k, (colour, _) in enumerate(STRIPES):
            tex[:, k * STRIPE_PX:(k + 1) * STRIPE_PX] = colour
        # read_texture (OffscreenRenderer) reverses the channels of the file it reads, and glReadPixels returns RGB:
        # stored reversed here, the rendered picture has the colour tuples above in channel order 0, 1, 2.
        cv2.imwrite(path, tex)  # cv2 writes channel 0 as blue; PIL reads it back as the last channel
    return path


class BodyParts:
    def __init__(self, full_body, smpl=None):
        """smpl: an SMPL model with skinning weights (6890 x 24) and triangles (default: SMPL/smpl_np_base.py's,
        as SMPL_Regressor's .smpl). The whole SMPL mesh is drawn, head, hands and feet included as in DensePose's
        picture (FullBodySMPL's mesh has none of them)."""
        if smpl is None:
            from SMPL.smpl_np_base import SMPLModel

            smpl = SMPLModel()
        self.full_body = full_body
        bone = np.asarray(smpl.weights).argmax(1)
        stripe_of_joint = np.full(24, 3)  # body
        for k, (_, joints) in enumerate(STRIPES):
            for j in joints:
                stripe_of_joint[j] = k
        stripe = stripe_of_joint[bone]
        self.uv = np.stack([(stripe + 0.5) / len(STRIPES), np.full(len(stripe), 0.5)], 1).astype(np.float32)
        self.faces = np.ascontiguousarray(np.asarray(smpl.faces, np.uint32).reshape(-1))
        self.renderer = None

    def render(self, verts, height, width):
        import OpenGL.EGL as egl
        from OffscreenRenderer.flat_renderer import FlatRenderer

        previous = (egl.eglGetCurrentDisplay(), egl.eglGetCurrentSurface(egl.EGL_DRAW),
                    egl.eglGetCurrentSurface(egl.EGL_READ), egl.eglGetCurrentContext())
        try:
            if self.renderer is None:  # creating it makes its context current
                self.renderer = FlatRenderer(texPath=_texture_file(), height=height, width=width)
            else:
                r = self.renderer
                egl.eglMakeCurrent(r.display, r.egl_surf, r.egl_surf, r.opengl_context)
            fb = self.full_body
            projection = np.array(__import__("glm").perspective(np.pi / 3, width / height, 0.1, 100).to_list())
            verts = np.asarray(verts)
            return self.renderer.render(verts.astype(np.float32), self.uv, self.faces, fb.model, fb.view, projection)
        finally:
            if previous[0] and previous[3]:  # (null pointers are false; a fresh process has no current context)
                egl.eglMakeCurrent(*previous)


# RTV's FullBodySeqFrameProcessor.forward in two halves, so the live server can run them on two threads at once (the
# body model and drawings of the next frame while the garment network of this one runs). Same steps and settings.
def prepare(proc, raw_image, mesh_parts=True):
    """First half, on the thread that owns the OpenGL contexts: body model (BEV), crop, the two input pictures.
    mesh_parts: the simplified DensePose drawn from the body model (BodyParts) instead of DensePose's. Returns the
    network's inputs and the way back to the frame, or None when nobody is found."""
    import torch
    import VITON.viton_fullbody_seq as seq

    height, width = raw_image.shape[:2]
    smpl_param = proc.smpl_regressor.forward(raw_image, False)
    if smpl_param is None:
        return None
    trans2roi, inv_trans = proc.smpl_regressor.get_fullbody_trans2roi(smpl_param, s=1.4, new_h=proc.roi_height,
                                                                      new_w=proc.roi_width)
    trans2roi, inv_trans = proc.temporal_smoothing(trans2roi)
    verts = torch.from_numpy(proc.smpl_regressor.get_raw_verts(smpl_param))
    raw_vm = proc.full_body.render(verts, height=height, width=width)
    if mesh_parts:
        parts = getattr(proc, "body_parts", None)
        if parts is None:
            parts = proc.body_parts = BodyParts(proc.full_body, proc.smpl_regressor.smpl)
        raw_ssdp = parts.render(verts, height, width)
    else:
        iuv = proc.densepose_extractor.get_IUV(raw_image, isRGB=False)
        raw_ssdp = seq.IUV2SSDP(iuv if iuv is not None else np.zeros_like(raw_image))
    roi = (proc.roi_width, proc.roi_height)
    roi_vm = cv2.warpAffine(raw_vm, trans2roi, roi, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0))
    roi_ssdp = cv2.warpAffine(raw_ssdp, trans2roi, roi, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(0, 0, 0))
    texture = getattr(proc, "body_texture", None)  # live_texture.BodyTexture: a garment trained with its texture
    if texture is None:
        return roi_vm, roi_ssdp, inv_trans
    roi_tex = cv2.warpAffine(texture.render(verts, height, width), trans2roi, roi, flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))  # as gen/tools/fullbody_data.py
    return roi_vm, roi_ssdp, inv_trans, roi_tex


def run_network(proc, raw_image, prepared):
    """Second half, step 1 (any one thread, no OpenGL): the garment network (its memory carries over frame to frame, so
    frames must come in order). Returns (garment picture, its mask, the way back to the frame), all in the crop, or
    None when nobody was found."""
    if prepared is None:
        return None
    roi_vm, roi_ssdp, inv_trans = prepared[:3]
    if len(prepared) > 3:  # with the garment's texture on the body model: 9 input channels
        roi_target, roi_alpha = textured_net(proc, roi_vm, roi_ssdp, prepared[3])
    else:
        roi_target, roi_alpha = proc(roi_vm, roi_ssdp)
    return roi_target, roi_alpha, inv_trans


def blend(raw_image, drawn, compositor=None, masks=None):
    """Second half, step 2 (any one thread): run_network()'s garment back onto the frame, blended with
    live_compose.clean_overlay, or with compositor (a live_compose.Compositor) given masks (live_parser.Parser.masks of
    raw_image): own clothes hidden, real face and hands in front."""
    from live_compose import clean_overlay

    if drawn is None:
        return raw_image
    roi_target, roi_alpha, inv_trans = drawn
    size = (raw_image.shape[1], raw_image.shape[0])
    raw_target = cv2.warpAffine(roi_target, inv_trans, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0))
    raw_alpha = cv2.warpAffine(roi_alpha, inv_trans, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0,))
    if compositor is not None and masks is not None:
        return compositor(raw_image, raw_target, raw_alpha, masks)
    return clean_overlay(raw_image, raw_target, raw_alpha)


def finish(proc, raw_image, prepared, compositor=None, masks=None):
    """Second half in one go: run_network() and blend()."""
    return blend(raw_image, run_network(proc, raw_image, prepared), compositor, masks)


def textured_net(proc, roi_vm, roi_ssdp, roi_tex):
    """RTV's FullBodySeqFrameProcessor.__call__ with a third picture, the garment's texture on the body model (its
    channels reversed as vm's, as in training: gen/tools/fullbody_data.py)."""
    import torch
    import util.util as util

    vm = util.im2tensor(roi_vm) * 2.0 - 1.0
    dp = util.im2tensor(roi_ssdp) * 2.0 - 1.0
    tex = util.im2tensor(roi_tex) * 2.0 - 1.0
    x = torch.cat([vm[:, [2, 1, 0]], dp, tex[:, [2, 1, 0]]], 1)
    with torch.no_grad():
        out = proc.viton_model.forward(x.cuda())
    roi_target = util.tensor2im(out[0, [0, 1, 2], :, :], normalize=True, rgb=False)
    roi_alpha = ((out[0, 3, :, :].clamp(min=-1.0, max=1.0) / 2.0 + 0.5).cpu().numpy() * 255).astype(np.uint8)
    return roi_target, roi_alpha


def mesh_forward(proc, raw_image):
    """Both halves in one go (offline use): RTV's forward with the simplified DensePose drawn from the body model."""
    return finish(proc, raw_image, prepare(proc, raw_image, mesh_parts=True))
