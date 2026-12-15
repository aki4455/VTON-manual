"""Try-on engines. Both have the same interface:

    engine.try_on(person, mask, garment, garment_mask, **hints) -> PIL.Image

person       -- PIL RGB photo of the person
mask         -- PIL L, 255 = the area where the new top is drawn (dtio.masks.tryon_mask)
garment      -- PIL RGB product photo of the top (white background)
garment_mask -- PIL L, 255 = garment pixels in the product photo
hints        -- engine-specific extras (keypoints for the classical engine, steps/seed for CatVTON)
"""


def load_engine(name, **kw):
    if name == "classical":
        from .classical import ClassicalEngine
        return ClassicalEngine(**kw)
    if name == "catvton":
        from .catvton_engine import CatVTONEngine
        return CatVTONEngine(**kw)
    if name == "refine":                      # Engine C: classical warp + our U-Net (trained in this project)
        from .refine import RefineEngine
        return RefineEngine(**kw)
    raise ValueError(name)
