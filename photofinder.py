"""Find the original of an image from a poor-quality reference (e.g. a photo of a screen).

    photofinder.cmd [REFERENCE FOLDER]

Produces a page of at most 11 pictures to check by eye. Everything runs locally and only
pixels are compared, in two independent ways:

* Geometry: SIFT features that land in the right place under one perspective warp from the
  candidate onto the reference. Practically conclusive when it succeeds.
* Looks: similarity of DINOv2 neural-net embeddings. Less exact, but still works when the
  reference is too blurred or small for geometry.

Results are cached in index.sqlite beside this script, so an interrupted scan resumes and
later runs read only new or changed files. (Path, size and mtime are used to spot changed
files, never to match.) The searched folder is only ever read.
"""
import argparse
import base64
import ctypes
import html
import io
import os
import sqlite3
import ssl
import stat
import sys
import threading
import time
import urllib.request
import warnings
import webbrowser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, chain, zip_longest
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per image; set before numpy loads

import certifi
import cv2
import numpy as np
import pillow_heif
import rawpy
import torch
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

INDEX = Path(__file__).with_name("index.sqlite")
RESULTS = Path(__file__).with_name("results.html")
SHORTLIST = 11
# Working resolution (longest side) and feature count. The reference gets more of both
# because the picture may fill only part of it. Delete index.sqlite if you change IMAGE_*.
IMAGE_SIDE, IMAGE_FEATURES = 800, 1000
REFERENCE_SIDE, REFERENCE_FEATURES = 1600, 4000
MATCH_RATIO = 0.8
WARP_TOLERANCE = 6.0      # reference pixels, at working resolution
CONFIDENT_SCORE = 30      # unrelated memes reach ~20 by sharing caption lettering
RECALL_ON_DATA_ACCESS = 0x400000  # Windows: cloud-only file, reading it would download it

Image.MAX_IMAGE_PIXELS = 250_000_000  # Pillow refuses to decode beyond twice this
warnings.simplefilter("ignore", Image.DecompressionBombWarning)
warnings.filterwarnings("ignore", message="xFormers")  # optional speed-up, not needed
ImageFile.LOAD_TRUNCATED_IMAGES = True  # a partly damaged photo can still be matched
pillow_heif.register_heif_opener()
cv2.setNumThreads(1)      # we parallelise per image instead
READ_LOCK = threading.Lock()  # one file at a time: parallel reads make a hard disk thrash
NOT_PICTURES = {"MPEG", "BUFR", "GRIB", "HDF5"}  # Pillow recognises but cannot decode these


def is_raw(head):
    """Could these first bytes belong to a camera RAW file (or a TIFF, which many RAWs are)?"""
    return head.startswith((b"II", b"MM", b"FUJIFILM", b"\0MRM", b"FOVb")) or head[4:11] == b"ftypcrx"


def load_image(path, side):
    """Decode any supported image, upright, to at most side pixels. Returns (image, full size)."""
    with READ_LOCK, open(path, "rb") as f:
        raw = is_raw(f.read(16))
        f.seek(0)
        if not raw:  # check it is a picture before reading what may be a huge video
            with Image.open(f) as im:
                if im.format in NOT_PICTURES:
                    raise UnidentifiedImageError(path)
            f.seek(0)
        data = f.read()
    if raw:
        try:
            with rawpy.imread(io.BytesIO(data)) as r:
                size = (r.sizes.width, r.sizes.height)
                im = Image.fromarray(r.postprocess(half_size=True, use_camera_wb=True))
            im.thumbnail((side, side), Image.Resampling.LANCZOS)
            return im, size
        except rawpy.LibRawError:
            pass  # an ordinary TIFF, or not an image at all
    with Image.open(io.BytesIO(data)) as im:
        size = im.size
        im.draft("RGB", (side, side))  # fast reduced-size decode for JPEG
        im = ImageOps.exif_transpose(im)
        if im.mode.startswith(("I", "F")):   # high bit depth: stretch to 8 bits
            a = np.asarray(im, np.float32)
            im = Image.fromarray(np.uint8(255 * (a - a.min()) / max(np.ptp(a), 1e-9)))
        elif im.has_transparency_data:
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        im = im.convert("RGB")
        im.thumbnail((side, side), Image.Resampling.LANCZOS)
        return im, size


def load_gray(path, side):
    return np.asarray(load_image(path, side)[0].convert("L"))


class Looks:
    """DINOv2 image embeddings. The model is downloaded once, then loaded from disk."""

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Download using certifi's root certificates: an out-of-date Windows may lack GitHub's
        context = ssl.create_default_context(cafile=certifi.where())
        urllib.request.install_opener(
            urllib.request.build_opener(urllib.request.HTTPSHandler(context=context)))
        # Pinned revision; with it and skip_validation, a cached model needs no network at all
        self.model = torch.hub.load(
            "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8", "dinov2_vits14",
            trust_repo=True, skip_validation=True, verbose=False).eval().to(self.device)

    @staticmethod
    def prepare(gray):
        return cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)

    @torch.inference_mode()
    def embed(self, prepared):
        """Unit-length embeddings (N x 384) of prepared images."""
        out = []
        for chunk in batched(prepared, 64):
            x = torch.from_numpy(np.stack(chunk)).to(self.device).float()
            x = ((x / 255 - 0.45) / 0.226)[:, None].expand(-1, 3, -1, -1)
            out.append(torch.nn.functional.normalize(self.model(x), dim=1).cpu().numpy())
        return np.concatenate(out)


def crops(gray):
    """The whole reference plus overlapping parts, since the picture may fill only some of it."""
    h, w = gray.shape
    for scale in (1, 0.75, 0.5):
        for aspect in (1, 1.5, 0.67):
            ch = max(1, min(h, int(max(h, w) * scale * min(1, 1 / aspect))))
            cw = max(1, min(w, int(max(h, w) * scale * min(1, aspect))))
            for y in {0, (h - ch) // 2, h - ch}:
                for x in {0, (w - cw) // 2, w - cw}:
                    yield gray[y:y + ch, x:x + cw]


def features(gray, limit):
    """Return (points Nx2 float32, descriptors Nx128 uint8)."""
    sift = cv2.SIFT_create(nfeatures=limit, nOctaveLayers=3, contrastThreshold=0.02,
                           edgeThreshold=10, sigma=1.6, descriptorType=cv2.CV_8U)
    keypoints, desc = sift.detectAndCompute(gray, None)
    if desc is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.uint8)
    return np.float32([k.pt for k in keypoints])[:limit], desc[:limit]


def match(desc, ref_desc):
    """Nearest reference feature for each feature, and whether it clearly beats the runner-up.

    Both are float32. Squared distances by matrix product give the same result as
    cv2.BFMatcher, many times faster; small in-place blocks stay in CPU cache.
    """
    ref_sq = np.einsum("ij,ij->i", ref_desc, ref_desc)
    nearest, good = [], []
    for i in range(0, len(desc), 64):
        block = desc[i:i + 64]
        dist = block @ ref_desc.T
        dist *= -2
        dist += ref_sq
        dist += np.einsum("ij,ij->i", block, block)[:, None]
        rows, idx = np.arange(len(block)), dist.argmin(1)
        best = dist[rows, idx]
        dist[rows, idx] = np.inf
        nearest.append(idx)
        good.append(best < MATCH_RATIO ** 2 * dist.min(1))
    return np.concatenate(nearest), np.concatenate(good)


def score(ref_pts, ref_desc, pts, desc):
    """Number of distinct reference features explained by one warp of the candidate."""
    if len(desc) < 4 or len(ref_desc) < 4:
        return 0
    nearest, good = match(desc.astype(np.float32), ref_desc)
    if good.sum() < 4:
        return 0
    src, dst = pts[good], ref_pts[nearest[good]]
    warp, inliers = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, WARP_TOLERANCE,
                                       maxIters=2000, confidence=0.999)
    if warp is None:
        return 0
    return len(np.unique(dst[inliers.ravel() == 1], axis=0))


def open_index(path=INDEX):
    db = sqlite3.connect(path)
    # the blobs are NULL for files that are not images
    db.execute("CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, mtime INTEGER,"
               " size INTEGER, points BLOB, descriptors BLOB, embedding BLOB)")
    return db


def scan(folder):
    """Yield (path, mtime, size) of regular local files; report what is passed over."""
    cloud_only = 0
    for root, _, names in os.walk(folder, onerror=lambda e: print(f"  skipped: {e}", file=sys.stderr)):
        for name in names:
            path = os.path.join(root, name)
            try:
                st = os.stat(path)
            except OSError as e:
                print(f"  skipped: {e}", file=sys.stderr)
                continue
            if getattr(st, "st_file_attributes", 0) & RECALL_ON_DATA_ACCESS:
                cloud_only += 1
            elif stat.S_ISREG(st.st_mode):
                yield path, st.st_mtime_ns, st.st_size
    if cloud_only:
        print(f"  skipped {cloud_only} cloud-only files (not downloaded to this PC)", file=sys.stderr)


def extract(entry):
    """Return (index row without embedding, image prepared for embedding, error message)."""
    path, mtime, size = entry
    try:
        gray = load_gray(path, IMAGE_SIDE)
    except UnidentifiedImageError:
        return (path, mtime, size, None, None), None, None
    except Exception as e:  # one damaged file must not stop the scan; retried next run
        return None, None, f"  could not read {path}: {e}"
    pts, desc = features(gray, IMAGE_FEATURES)
    return (path, mtime, size, pts.tobytes(), desc.tobytes()), Looks.prepare(gray), None


def update_index(db, folder, looks, pool):
    """Bring the index up to date and return the paths currently in the folder."""
    known = {p: (m, s) for p, m, s in db.execute("SELECT path, mtime, size FROM files")}
    print("  listing files (can take several minutes on a big drive)...", file=sys.stderr)
    current = list(scan(folder))
    todo = [e for e in current if known.get(e[0]) != e[1:]]
    failed = set()
    done, start = 0, time.monotonic()
    waiting = batched(todo, 256)
    running = deque()
    while True:
        while len(running) < 2 and (batch := next(waiting, None)):  # decode ahead while embedding
            running.append((batch, [pool.submit(extract, e) for e in batch]))
        if not running:
            break
        batch, futures = running.popleft()
        rows, pictures, prepared = [], [], []
        for entry, future in zip(batch, futures):
            row, image, error = future.result()
            if error:
                failed.add(entry[0])
                print(error, file=sys.stderr)
            elif image is None:
                rows.append((*row, None))
            else:
                pictures.append(row)
                prepared.append(image)
        if pictures:
            rows += [(*row, e.tobytes()) for row, e in zip(pictures, looks.embed(prepared))]
        with db:
            db.executemany("INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?)", rows)
        done += len(batch)
        left = (time.monotonic() - start) / done * (len(todo) - done) / 60
        print(f"  indexed {done:,} of {len(todo):,} new files, about {left:.0f} min left", file=sys.stderr)
    if failed:
        print(f"  {len(failed)} files could not be read (listed above)", file=sys.stderr)
    return [e[0] for e in current if e[0] not in failed]


def search(db, paths, reference_gray, looks, pool):
    """Return [(geometry score, looks similarity, path)] for every image among paths."""
    ref_pts, ref_desc = features(reference_gray, REFERENCE_FEATURES)
    ref_desc = ref_desc.astype(np.float32)
    ref_looks = looks.embed([Looks.prepare(c) for c in crops(reference_gray)])

    def score_row(row):
        path, pts, desc, embedding = row
        return (score(ref_pts, ref_desc, np.frombuffer(pts, np.float32).reshape(-1, 2),
                      np.frombuffer(desc, np.uint8).reshape(-1, 128)),
                float((ref_looks @ np.frombuffer(embedding, np.float32)).max()), path)

    results = []
    for n, batch in enumerate(batched(paths, 512)):  # keeps memory flat for any library size
        if n % 20 == 0:
            print(f"  comparing {n * 512:,} of {len(paths):,} files", file=sys.stderr)
        rows = db.execute("SELECT path, points, descriptors, embedding FROM files WHERE points"
                          f" IS NOT NULL AND path IN ({','.join('?' * len(batch))})", batch).fetchall()
        results.extend(pool.map(score_row, rows))
    return results


def ranked(results):
    """Confident geometry matches first, then the best of each method in turn."""
    by_geometry = sorted(results, key=lambda r: (-r[0], -r[1]))
    by_looks = sorted(results, key=lambda r: -r[1])
    sure = [r for r in by_geometry if r[0] >= CONFIDENT_SCORE]
    order = chain(sure, *zip_longest(by_looks, by_geometry[len(sure):]))
    return list(dict.fromkeys(r for r in order if r))


def shortlist(results):
    """Up to SHORTLIST different pictures, each a list of copies with the largest first.

    A copy is (pixels, bytes, size, path, geometry score); pictures are (thumbnail, copies).
    """
    groups = []
    for points, _, path in ranked(results)[:300]:
        try:
            image, size = load_image(path, 480)
            copy = (size[0] * size[1], os.path.getsize(path), size, path, points)
        except Exception as e:
            print(f"  could not reopen {path}: {e}", file=sys.stderr)
            continue
        tiny = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.BOX), np.float32)
        aspect = image.width / image.height
        for group in groups:
            if abs(aspect / group["aspect"] - 1) < 0.03 and np.abs(tiny - group["tiny"]).mean() < 3:
                group["copies"].append(copy)
                break
        else:
            if len(groups) == SHORTLIST:
                break
            groups.append({"tiny": tiny, "aspect": aspect, "image": image, "copies": [copy]})
    return [(g["image"], sorted(g["copies"], reverse=True)) for g in groups]


def write_page(reference, pictures, out=RESULTS):
    def img(image):
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=85)
        return f'<img alt="" src="data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}">'

    cards = []
    for n, (image, copies) in enumerate(pictures, 1):
        sure = " &middot; strong match" if max(c[4] for c in copies) >= CONFIDENT_SCORE else ""
        files = "".join(f'<li><a href="{html.escape(Path(path).as_uri())}">{html.escape(path)}</a>'
                        f" ({w}&times;{h}, {size / 1e6:.1f} MB)</li>"
                        for _, size, (w, h), path, _ in copies)
        cards.append(f"<section><h2>{n}{sure}</h2>{img(image)}<ul>{files}</ul></section>")
    out.write_text(f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Photo finder results</title>
<style>body{{font:16px system-ui;margin:24px;background:#222;color:#eee}}a{{color:#9cf}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:24px}}
img{{max-width:100%;max-height:420px}}ul{{padding-left:18px;overflow-wrap:anywhere;font-size:14px}}
h2{{font-size:18px}}</style>
<h1>Looking for</h1>{img(reference)}<h1>Closest pictures</h1>
<p>Copies of the same picture are listed together, largest first.</p><main>{''.join(cards)}</main></html>""",
                   encoding="utf-8")


def ask(question, ok, complaint):
    """Prompt until ok(path). Accepts a file dragged into the window, which arrives quoted."""
    while True:
        path = Path(input(question).strip().removeprefix("& ").strip("\"' "))
        if ok(path):
            return path
        print(f"  {complaint}: {path}")


def main():
    ap = argparse.ArgumentParser(description="Find the original of an image from a poor-quality reference.")
    ap.add_argument("reference", type=Path, nargs="?", help="photo, screenshot or low-quality copy")
    ap.add_argument("folder", type=Path, nargs="?", help="drive or folder to search, including subfolders")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
    if args.reference is None:
        args.reference = ask("Reference photo (drag the file into this window, then press Enter): ",
                             Path.is_file, "File not found")
    if args.folder is None:
        args.folder = ask("Drive or folder to search (for example E:\\): ",
                          lambda p: p != Path() and p.is_dir(), "Folder not found")
    args.folder = Path(str(args.folder).rstrip('"'))  # Windows turns a final \\" into a quote
    if not args.folder.is_dir():
        ap.error(f"not a folder: {args.folder}")
    try:
        reference = load_image(args.reference, REFERENCE_SIDE)[0]
    except Exception as e:
        ap.error(f"cannot read reference image: {e}")

    if sys.platform == "win32":  # a long scan must not be cut short by the PC going to sleep
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    looks = Looks()
    print(f"  using {'the graphics card' if looks.device == 'cuda' else 'the processor (no usable NVIDIA GPU)'}",
          file=sys.stderr)
    db = open_index()
    # Matching is limited by memory speed, so it runs best on physical cores only
    with ThreadPoolExecutor(os.cpu_count()) as pool, \
            ThreadPoolExecutor(max(1, os.cpu_count() // 2)) as match_pool:
        paths = update_index(db, args.folder.resolve(), looks, pool)
        own = str(args.reference.resolve())
        results = search(db, [p for p in paths if p != own], np.asarray(reference.convert("L")),
                         looks, match_pool)
    db.close()

    pictures = shortlist(results)
    print(f"Searched {len(results):,} images.")
    if not pictures:
        return
    for n, (_, copies) in enumerate(pictures, 1):
        points = max(c[4] for c in copies)
        more = f"  (+{len(copies) - 1} copies)" if len(copies) > 1 else ""
        print(f"{n:3d}. {'STRONG ' if points >= CONFIDENT_SCORE else '       '}{copies[0][3]}{more}")
    reference.thumbnail((480, 480))
    write_page(reference, pictures)
    print(f"Compare them side by side: {RESULTS}")
    webbrowser.open(RESULTS.as_uri())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to continue where it left off.")
