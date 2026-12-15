import os, sys, json, glob, torch, numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
torch.set_num_threads(4)
D = "/home/user/projects/VTON-advanced/data/train_people/"
name = "openai/clip-vit-large-patch14"
m = CLIPModel.from_pretrained(name, use_safetensors=True).eval().cuda().half(); pr = CLIPProcessor.from_pretrained(name)
child = ["a photo of a child", "a photo of a little boy", "a photo of a little girl", "a photo of a baby", "a photo of a kid", "a photo of a teenage boy", "a photo of a teenage girl"]
adult = ["a photo of an adult", "a photo of a man", "a photo of a woman", "a photo of an old person", "a photo of a young adult woman", "a photo of a young adult man"]
with torch.no_grad():
    t = m.get_text_features(**pr(text=child + adult, return_tensors="pt", padding=True).to("cuda"))
    t = getattr(t, "pooler_output", t); t = t / t.norm(dim=-1, keepdim=True)
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(D + "crops/*.jpg")); out = {}
    for a in range(0, len(ids), 64):
        ims = []
        for i in ids[a:a + 64]:
            im = Image.open(f"{D}crops/{i}.jpg").convert("RGB"); ims.append(im.crop((0, 0, 576, 700)))
        x = pr(images=ims, return_tensors="pt")["pixel_values"].cuda().half()
        f = m.get_image_features(pixel_values=x); f = getattr(f, "pooler_output", f); f = f / f.norm(dim=-1, keepdim=True)
        p = (100 * f.float() @ t.float().T).softmax(-1).cpu().numpy()
        for i, v in zip(ids[a:a + 64], p): out[i] = [round(float(v[:5].sum()), 4), round(float(v[:7].sum()), 4), round(float(v[:].max()), 3)]
json.dump(out, open("/tmp/claude-1000/-home-user-projects-VTON-advanced/3be8fb50-00c6-4339-b201-2214fc6ec290/scratchpad/ai/clip_adults.json", "w"))
v = sorted(((o[1], i) for i, o in out.items()), reverse=True)
print(len(v), "child share > .9/.7/.5/.3/.2/.1:", [sum(a > x for a, _ in v) for x in (.9, .7, .5, .3, .2, .1)]); print("known child", out.get("a00e5080506bca37"), [i for _, i in v].index("a00e5080506bca37"))
