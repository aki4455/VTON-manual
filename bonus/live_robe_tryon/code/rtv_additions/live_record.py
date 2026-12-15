"""Recordings of the live try-on: the page's "Record 10 s" button, so the user can show the developer a problem.

A window records only its own pictures: live_server.py hands a recording only the frames of the window whose button was
pressed. It ends by itself after SECONDS, or when the button is pressed again. Each recording gets a folder of its own,
recordings/<date-time>/, outside live_web/, so no web server shows it, and git ignores it:

    in_00000.jpg ...   the camera pictures, exactly as received
    out_00000.jpg ...  the results, exactly as sent back (none if the frame failed)
    frames.json        written at the end. Per frame: its number, when it was received and its result sent (seconds
                       from the start; null: the window was gone), its garment, the server's milliseconds per stage,
                       the sizes in bytes
    frames.jsonl       the same, one line per saved frame, written at once: the list if the server is killed in the
                       middle. Deleted when frames.json is there

The files are written on a background thread, and at most QUEUE_FRAMES frames may wait for it: a slow disk loses frames
of the recording, never of the stream.
"""
import asyncio
import contextlib
import json
import logging
import os
import shutil
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(ROOT, "recordings")
SECONDS = 10.0  # length of a recording
MAX_FRAMES = 400  # per recording
MAX_BYTES = 2_000_000_000  # all recordings together
MIN_ROOM = 50_000_000  # a new recording needs this much room (10 s take about 20-50 MB)
MIN_FREE = 5_000_000_000  # this much of the server's disk is left free for everything else
QUEUE_FRAMES = 32  # frames waiting for the disk: about 1.5 s of pictures, 5 MB
STAGES = ("decode_ms", "body_model_ms", "network_ms", "blend_jpeg_ms")  # as in the server's log
FULL = (f"The recordings folder is full ({MAX_BYTES / 1e9:.0f} GB). Please delete old recordings in "
        f"{os.path.basename(ROOT)}/recordings on the server, then try again.")
DISK_FULL = "The server's disk is nearly full. Please free some space on it, then try again."

log = logging.getLogger("rtv-live")


class Refused(Exception):
    """Why a recording cannot be made, in words for the user."""


def folder_bytes(folder):
    total = 0
    for path, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(path, name))
            except OSError:
                pass  # deleted meanwhile
    return total


class Recording:
    """One recording of one window. Built on the writer thread (it looks through the folder). frame_in, frame_out and
    finish belong to the server's event loop, so they need no locks; only _write and _write_list touch the disk, on
    the writer thread."""

    def __init__(self, writer, about):
        """writer: an executor with one thread. about: what else frames.json should say (a dict)."""
        os.makedirs(FOLDER, mode=0o700, exist_ok=True)  # the user's own pictures: readable by this account only
        ignore = os.path.join(FOLDER, ".gitignore")  # RTV is a clone of a public project: never added to git by mistake
        if not os.path.exists(ignore):
            with open(ignore, "w") as fh:
                fh.write("*\n")
        self.room, self.full = min((MAX_BYTES - folder_bytes(FOLDER), FULL),  # whichever is full first
                                   (shutil.disk_usage(FOLDER).free - MIN_FREE, DISK_FULL))
        if self.room < MIN_ROOM:
            raise Refused(self.full)
        stamp = name = time.strftime("%Y-%m-%d_%H-%M-%S")
        n = 1
        while True:
            try:
                os.mkdir(os.path.join(FOLDER, name), mode=0o700)
                break
            except FileExistsError:  # another recording began in the same second
                n += 1
                name = f"{stamp}_{n}"
        self.folder = os.path.join(FOLDER, name)
        self.name = os.path.join(os.path.basename(ROOT), "recordings", name)  # shown to the user
        self.writer = writer
        self.about = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "started_unix": round(time.time(), 3), **about}
        self.t0 = time.monotonic()
        self.rows = []  # one per frame, in the order they were received
        self.on_the_way = 0  # frames received whose result has not been sent yet
        self.waiting = 0  # frames handed to the writer thread, not written yet
        self.bytes = 0
        self.ended = False  # takes no new frames
        self.closed = False  # takes no more results either
        self.problem = ""  # why it ended early, in words for the user
        self.timer = None  # the server's timer that ends it

    def frame_in(self, frame_id):
        """A camera picture of the window has arrived: its row in frames.json, or None when the recording is over."""
        if self.ended or len(self.rows) >= MAX_FRAMES:
            return None
        row = {"number": len(self.rows), "id": frame_id, "received": self._now(), "sent": None, "garment": None,
               "saved": False}
        self.rows.append(row)
        self.on_the_way += 1
        return row

    def frame_out(self, row, jpeg, result, garment, stages, sent=True):
        """Its result has been sent back (sent False: the window was gone): both pictures go to the writer thread.
        Returns False if the recording must end now."""
        self.on_the_way -= 1
        if self.closed:
            return True
        row.update(sent=self._now() if sent else None, garment=garment, in_bytes=len(jpeg), out_bytes=len(result))
        if stages is not None:
            row.update((name, round(ms, 2)) for name, ms in zip(STAGES, stages))
        if self.bytes + len(jpeg) + len(result) > self.room:
            self.problem = self.full
        elif self.waiting < QUEUE_FRAMES:  # else: the disk is too slow, this frame is not saved
            self.bytes += len(jpeg) + len(result)
            self.waiting += 1
            job = asyncio.get_running_loop().run_in_executor(self.writer, self._write, row, jpeg, result)
            job.add_done_callback(self._written)
        return not self.problem and len(self.rows) < MAX_FRAMES

    async def finish(self):
        """End it: waits for the frames on the way (at most 2 s) and the disk. Returns the number of frames saved."""
        self.ended = True
        length = self._now()
        for _ in range(100):
            if self.on_the_way == 0:
                break
            await asyncio.sleep(0.02)
        self.closed = True
        late = self.on_the_way
        try:
            saved = await asyncio.get_running_loop().run_in_executor(self.writer, self._write_list, length)
        except Exception as exc:  # whatever it is, the page must hear that the recording has ended
            log.exception("recording %s: could not write frames.json", self.folder)
            saved = sum(row["saved"] for row in self.rows)
            self.problem = self.problem or f"The server could not write frames.json ({exc})."
        if not self.problem:
            lost = (len(self.rows) - saved - late, "the disk was too slow"), (late, "the server had not finished them")
            self.problem = " ".join(f"{n} more frames could not be saved ({why})." for n, why in lost if n > 0)
        log.info("recorded %d of %d frames in %.1f s: %s", saved, len(self.rows), length, self.folder)
        return saved

    def _now(self):
        return round(time.monotonic() - self.t0, 4)

    def _written(self, job):
        self.waiting -= 1
        if not job.cancelled() and job.exception() is not None and not self.problem:
            self.problem = f"The server could not write the pictures ({job.exception()})."
            log.warning("recording %s: %s", self.folder, self.problem)

    # -- writer thread -----------------------------------------------------------------
    def _save(self, files):
        """Write these files (name: bytes). If one fails (the disk is full), none of them is left behind cut off."""
        try:
            for name, data in files.items():
                with open(os.path.join(self.folder, name), "wb") as fh:
                    fh.write(data)
        except OSError:
            for name in files:
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(self.folder, name))
            raise

    def _write(self, row, jpeg, result):
        self._save({f"{kind}_{row['number']:05d}.jpg": data for kind, data in (("in", jpeg), ("out", result)) if data})
        row["saved"] = True
        with open(os.path.join(self.folder, "frames.jsonl"), "a") as fh:
            if fh.tell() == 0:
                fh.write(json.dumps(self.about) + "\n")
            fh.write(json.dumps(row, default=str) + "\n")

    def _write_list(self, length):
        saved = sum(row["saved"] for row in self.rows)
        if not self.rows:  # nothing came in: leave no empty folder behind
            os.rmdir(self.folder)
            return 0
        head = dict(self.about, seconds=length, frames_received=len(self.rows), frames_saved=saved)
        text = (json.dumps(head, indent=1, ensure_ascii=False)[:-2] + ',\n "frames": [\n  '
                + ",\n  ".join(json.dumps(row, default=str) for row in self.rows) + "\n ]\n}\n")  # one line per frame
        self._save({"frames.json": text.encode("utf-8", "replace")})  # replace: half a character from the page
        with contextlib.suppress(OSError):
            os.remove(os.path.join(self.folder, "frames.jsonl"))
        return saved
