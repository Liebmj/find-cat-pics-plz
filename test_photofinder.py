import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import photofinder as pf


def picture(seed):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (30, 40, 3), np.uint8)
    return cv2.resize(small, (640, 480), interpolation=cv2.INTER_CUBIC)


def screen_photo(img):
    """Tilted, blurred, dimmed and noisy view of img on a dark background."""
    h, w = img.shape[:2]
    corners = np.float32([[90, 160], [760, 130], [740, 690], [120, 640]])
    warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), corners)
    out = cv2.warpPerspective(img, warp, (850, 850), borderValue=(40, 40, 45))
    out = cv2.GaussianBlur(out, (0, 0), 1.5) * 0.7 + 20
    return np.uint8(np.clip(out + np.random.default_rng(0).normal(0, 8, out.shape), 0, 255))


class PhotoFinderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.looks = pf.Looks()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "library"
        self.root.mkdir()
        self.db = pf.open_index(Path(tmp.name) / "index.sqlite")
        self.addCleanup(self.db.close)
        self.pool = ThreadPoolExecutor(4)
        self.addCleanup(self.pool.shutdown)

    def find(self, img):
        paths = pf.update_index(self.db, self.root, self.looks, self.pool)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return [(points, path) for points, _, path in
                pf.ranked(pf.search(self.db, paths, gray, self.looks, self.pool))]

    def test_finds_original_whatever_the_file_is_called(self):
        for i in range(5):
            Image.fromarray(picture(i)).save(self.root / f"{i}.png")
        disguised = self.root / "nested" / "Ünïcode 日本.txt"
        disguised.parent.mkdir()
        Image.fromarray(picture(99)).save(disguised, "WEBP")
        results = self.find(screen_photo(picture(99)))
        self.assertEqual(results[0][1], str(disguised))
        self.assertGreaterEqual(results[0][0], pf.CONFIDENT_SCORE)
        self.assertLess(results[1][0], pf.CONFIDENT_SCORE)

    def test_awkward_files_do_not_stop_the_scan(self):
        (self.root / "notes.jpg").write_text("not an image")
        (self.root / "empty.png").touch()
        Image.fromarray(picture(1)).save(self.root / "good.png")
        (self.root / "cut.png").write_bytes((self.root / "good.png").read_bytes()[:5000])
        (self.root / "fake_raw.cr2").write_bytes(b"II*\0" + bytes(500))
        (self.root / "movie.mpg").write_bytes(b"\0\0\x01\xb3" + bytes(500))
        Image.new("RGB", (1, 1)).save(self.root / "pixel.png")
        Image.new("RGB", (3000, 1)).save(self.root / "line.png")
        Image.new("P", (300, 300)).save(self.root / "flat.gif")
        Image.fromarray(np.uint16(picture(2)[..., 0]) * 200).save(self.root / "deep.png")
        Image.fromarray(np.dstack([picture(3), picture(4)[..., 0]])).save(self.root / "alpha.png")
        results = self.find(picture(1))
        self.assertEqual(Path(results[0][1]).name, "good.png")
        self.assertEqual({Path(p).name for _, p in results},
                         {"good.png", "cut.png", "pixel.png", "line.png", "flat.gif", "deep.png", "alpha.png"})

    def test_heic_tiff_and_sideways_jpeg(self):
        Image.fromarray(picture(1)).save(self.root / "a.heic")
        Image.fromarray(picture(2)).save(self.root / "b.tif")
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.fromarray(np.rot90(picture(3))).save(self.root / "c.jpg", exif=exif)
        for seed, name in ((1, "a.heic"), (2, "b.tif"), (3, "c.jpg")):
            points, path = self.find(screen_photo(picture(seed)))[0]
            self.assertEqual(Path(path).name, name)
            self.assertGreaterEqual(points, pf.CONFIDENT_SCORE)
        self.assertEqual(pf.load_image(self.root / "c.jpg", 800)[0].size, (640, 480))

    def test_shortlist_is_short_and_groups_copies(self):
        paths = []
        for i in range(15):
            paths.append(str(self.root / f"{i}.png"))
            Image.fromarray(picture(i)).save(paths[-1])
        thumb = str(self.root / "thumb & copy.jpg")
        Image.fromarray(picture(0)).resize((160, 120)).save(thumb)
        pictures = pf.shortlist([(90, 0.9, thumb), (80, 0.9, paths[0])]
                                + [(5, 0.5 - i / 100, p) for i, p in enumerate(paths[1:])])
        self.assertEqual(len(pictures), pf.SHORTLIST)
        self.assertLess(len(pictures), 12)
        self.assertEqual([c[3] for c in pictures[0][1]], [paths[0], thumb])
        page = self.root / "page.html"
        pf.write_page(Image.fromarray(picture(0)), pictures, page)
        self.assertIn("thumb &amp; copy.jpg", page.read_text(encoding="utf-8"))

    def test_index_follows_changed_and_deleted_files(self):
        a, b = self.root / "a.png", self.root / "b.png"
        Image.fromarray(picture(1)).save(a)
        Image.fromarray(picture(2)).save(b)
        self.assertEqual(self.find(picture(1))[0][1], str(a))
        Image.fromarray(picture(1)).save(b, compress_level=1)
        a.unlink()
        self.assertEqual([p for _, p in self.find(picture(1))], [str(b)])


if __name__ == "__main__":
    unittest.main()
