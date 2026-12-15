"""python turn_client.py <port> <garment> <clip name> <out dir> [every]: a test clip (data/test_people, its box, 576x1024)
through a (test) live server with 2 frames in flight, as the page does; prints frames per second and the server's median ms;
saves every <every>-th result (default 25) and the camera frames beside it (in_<clip>).
Env: BOX=x,y,w,h a closer crop (like a webcam near the person); TAG=<name> for the camera frames' folder."""
import asyncio, json, os, struct, sys, time
import aiohttp, cv2, numpy as np
port, garment, name, out = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
EVERY = int(sys.argv[5]) if len(sys.argv) > 5 else 25
os.makedirs(out, exist_ok=True)
T = "/home/user/projects/VTON-advanced/data/test_people"
c = [x for x in json.load(open(T + "/clips.json")) if x["name"] == name][0]
cap = cv2.VideoCapture(os.path.join(T, c["file"]))
fps = cap.get(cv2.CAP_PROP_FPS) or 25
cap.set(cv2.CAP_PROP_POS_MSEC, c["start"] * 1000)
F = []
box = c.get("box")
if os.environ.get("BOX"):  # a closer crop (x,y,w,h), like a webcam near the person
    box = [int(v) for v in os.environ["BOX"].split(",")]
while True:
    ok, f = cap.read()
    if not ok or cap.get(cv2.CAP_PROP_POS_MSEC) > c["end"] * 1000:
        break
    if box:
        bx, by, bw, bh = box
        f = f[by:by + bh, bx:bx + bw]
    else:  # (the middle 9:16)
        h, w = f.shape[:2]
        if w > h * 9 / 16:
            x = int((w - h * 9 / 16) / 2); f = f[:, x:w - x]
    F.append(cv2.imencode(".jpg", cv2.resize(f, (576, 1024), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
async def main():
    async with aiohttp.ClientSession() as s, s.ws_connect(f"http://127.0.0.1:{port}/ws?test=1", max_msg_size=0) as ws:
        await ws.receive_json()
        await ws.send_str(json.dumps({"type": "select", "garment": garment}))
        while True:
            m = await ws.receive(timeout=180)
            if m.type == aiohttp.WSMsgType.TEXT:
                st = json.loads(m.data)
                if st.get("type") == "status" and st.get("ready") and st.get("requested") == garment and st.get("pending") is None:
                    break
        sent = got = 0
        ms, t0 = [], None
        while got < len(F):
            while sent < len(F) and sent - got < 2:
                await ws.send_bytes(struct.pack("<I", sent) + F[sent]); sent += 1
            m = await ws.receive(timeout=60)
            if m.type != aiohttp.WSMsgType.BINARY:
                continue
            k, t = struct.unpack("<If", m.data[:8])
            got += 1
            if got == 10:
                t0 = time.time()
            ms.append(t)
            if k % EVERY == 0 and not os.path.exists(os.path.join(out, "..", "in_" + os.environ.get("TAG", name), f"{k:04d}.jpg")):
                os.makedirs(os.path.join(out, "..", "in_" + os.environ.get("TAG", name)), exist_ok=True)
                open(os.path.join(out, "..", "in_" + os.environ.get("TAG", name), f"{k:04d}.jpg"), "wb").write(F[k])
            if k % EVERY == 0:
                cv2.imwrite(os.path.join(out, f"{k:04d}.jpg"), cv2.imdecode(np.frombuffer(m.data[8:], np.uint8), 1), [1, 90])
        el = time.time() - t0
        print(f"{name}: {garment} {(got - 10) / el:.1f} frames/s, server {np.median(ms[10:]):.0f} ms median ({got} frames)")
asyncio.run(main())
