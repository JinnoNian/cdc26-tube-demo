"""Render the experiment's spatial error sections as a PNG and looping GIF.

Run from anywhere with Python 3.9+, NumPy and Pillow. The input geometry and
sample trajectories are read directly from the web demo's generated dataset.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
CANVAS = (1440, 800)
BG = (10, 22, 31)
TEXT = (229, 239, 239)
QUIET = (157, 181, 186)
TEAL = (110, 236, 217)
GOLD = (255, 204, 127)
LILAC = (196, 172, 255)
GATE = (101, 133, 153)


def normalize(vector):
    return vector / max(np.linalg.norm(vector), 1e-12)


def font(size, bold=False):
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    paths = [filename, f"/usr/share/fonts/truetype/dejavu/{filename}"]
    paths += ["/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf"]
    for path in paths:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def background():
    w, h = CANVAS
    yy, xx = np.mgrid[:h, :w]
    halo = np.exp(-((xx - w * .60) / (w * .48))**2 - ((yy - h * .52) / (h * .41))**2)
    rgb = np.array(BG) + halo[..., None] * [5, 16, 18]
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


class Camera:
    """A fixed, equal-unit orthographic view for all steps of the horizon."""

    def __init__(self, geometry):
        self.eye = normalize(np.array([.50, -1., .16]))
        self.right = normalize(np.cross([0., 0., 1.], self.eye))
        self.up = np.cross(self.eye, self.right)
        self.basis = np.stack([self.right, -self.up], axis=1)
        projected = geometry @ self.basis
        lo, hi = projected.min(axis=0), projected.max(axis=0)
        self.mid = (lo + hi) / 2
        self.scale = min(1280 / (hi[0] - lo[0]), 468 / (hi[1] - lo[1]))

    def __call__(self, xyz):
        return (np.asarray(xyz) @ self.basis - self.mid) * self.scale + [720, 439]


def xy(points):
    return [tuple(p) for p in points]


class AntialiasDraw:
    """Draw scene geometry at twice the native resolution."""

    def __init__(self, image):
        self.draw = ImageDraw.Draw(image, "RGBA")

    def line(self, points, fill, width=1, joint=None):
        self.draw.line([(2*x, 2*y) for x, y in points], fill=fill, width=2*width, joint=joint)

    def ellipse(self, bounds, fill=None, outline=None, width=1):
        self.draw.ellipse(tuple(2*v for v in bounds), fill=fill, outline=outline, width=2*width)

    def polygon(self, points, fill):
        self.draw.polygon([(2*x, 2*y) for x, y in points], fill=fill)


def draw_line(draw, coords, color, width=1):
    draw.line(xy(coords), fill=color, width=width, joint="curve")


def circle(draw, center, radius, color, width=0):
    x, y = center
    bounds = (x-radius, y-radius, x+radius, y+radius)
    if width:
        draw.ellipse(bounds, outline=color, width=width)
    else:
        draw.ellipse(bounds, fill=color)


def draw_text(draw, position, text, size=18, color=TEXT, bold=False, anchor="la"):
    draw.text(position, text, fill=color, font=font(size, bold), anchor=anchor)


class Plate:
    def __init__(self, data):
        self.centers = np.array(data["centers"])
        self.rings = np.array(data["rings"])
        self.rollouts = np.array(data["rollouts"])
        self.corridor = np.array(data["corridor"])
        self.gates = data["gates"]
        self.critical = data["filter"]["limitingStep"]
        self.eps = np.array(data["radii"])
        self.limit = data["params"]["limit"]
        landmarks = [np.concatenate(self.rings)] + [g["ring"] for g in self.gates[1::2]]
        self.camera = Camera(np.concatenate(landmarks))
        self.contact = self.contact_point(data)
        self.spine = self.camera(self.centers)
        self.screen = self.camera(self.rings)
        self.n = len(self.eps)-1
        self.tracks = np.linspace(0, len(self.rollouts)-1, 4, dtype=int)
        self.base = self.draw_base()

    def contact_point(self, data):
        """Support point of the limiting ellipsoid in the tightest wall normal."""
        gate = next(gate for gate in self.gates if gate["step"] == self.critical)
        vertices = np.asarray(gate["ring"])[:, 1:]
        nominal = self.centers[self.critical]
        normals = np.asarray(data["model"]["wallNormals"])
        inv_metric = np.linalg.inv(np.asarray(data["model"]["M"]))
        duals = normals @ inv_metric
        support = np.sqrt((duals * normals).sum(axis=1))
        slack = (vertices @ normals.T).max(axis=0) - normals @ nominal[1:] - self.eps[self.critical]*support
        wall = np.argmin(slack)
        contact = np.r_[nominal[0], nominal[1:] + self.eps[self.critical]*duals[wall]/support[wall]]
        return self.camera(contact)

    def draw_floor(self, draw):
        low, high = self.corridor.reshape(-1, 3).min(0), self.corridor.reshape(-1, 3).max(0)
        z = low[2] - .16
        for y in np.arange(math.floor(low[1])-1, math.ceil(high[1])+2):
            points = [[low[0]-.8, y, z], [high[0]+.8, y, z]]
            draw_line(draw, self.camera(points), (105, 143, 157, 42))
        for x in np.arange(math.floor(low[0])-1, math.ceil(high[0])+2):
            points = [[x, low[1]-1, z], [x, high[1]+1, z]]
            draw_line(draw, self.camera(points), (105, 143, 157, 42))

    def draw_corridor(self, draw):
        for gate in self.gates[1::2]:
            boundary = self.camera(gate["ring"])
            draw_line(draw, np.concatenate([boundary, boundary[:1]]), (*GATE, 155 if gate["step"] == self.critical else 85), 2)

    def shell_faces(self):
        """Split the glass into two layers, leaving trajectories inside the shell."""
        result = [[], []]
        n_angles = self.rings.shape[1]
        light = normalize(np.array([-.32, -.43, .84]))
        for step in range(self.n):
            for j in range(n_angles):
                k = (j+1) % n_angles
                face = self.rings[[step, step+1, step+1, step], [j, j, k, k]]
                screen = self.screen[[step, step+1, step+1, step], [j, j, k, k]]
                normal = normalize(np.cross(face[1]-face[0], face[2]-face[1]))
                radial = face.mean(0) - (self.centers[step]+self.centers[step+1])/2
                if normal @ radial < 0:
                    normal = -normal
                view = normal @ self.camera.eye
                shine = max(0, normal @ light)
                rim = (1-abs(view))**3
                front = int(view >= 0)
                color = (int(45+56*shine), int(139+78*shine), int(145+59*shine),
                         int(18+44*shine+47*rim) if front else int(30+55*shine+45*rim))
                result[front].append((face.mean(0) @ self.camera.eye, xy(screen), color))
        return [sorted(layer, key=lambda item: item[0]) for layer in result]

    def draw_base(self):
        image = background().resize((CANVAS[0]*2, CANVAS[1]*2), Image.Resampling.BILINEAR)
        draw = AntialiasDraw(image)
        self.draw_floor(draw)
        self.draw_corridor(draw)
        back, front = self.shell_faces()
        for _, poly, color in back:
            draw.polygon(poly, fill=color)

        for i in self.tracks:
            draw_line(draw, self.camera(self.rollouts[i]), (*LILAC, 225), 2)
        draw_line(draw, self.spine, (*GOLD, 32), 10)
        draw_line(draw, self.spine, (*GOLD, 248), 3)
        for _, poly, color in front:
            draw.polygon(poly, fill=color)

        # Cross-sections are generated by the certificate at sample instants.
        # Fainter longitudinal lines are display guides between those instants.
        for j in range(0, self.screen.shape[1], max(1, self.screen.shape[1]//12)):
            draw_line(draw, self.screen[:, j], (*TEAL, 52))
        spacing = max(1, int(round(self.n/28)))
        for i in range(1, self.n+1):
            if i % spacing and i != self.n:
                continue
            edge = np.concatenate([self.screen[i], self.screen[i, :1]])
            last = i == self.n
            draw_line(draw, edge, (*TEAL, 216 if last else 126), 3 if last else 2)
        for i in (0, self.n):
            circle(draw, self.spine[i], 4, GOLD)

        # Keep the whole stage behind the typographic margins.
        self.stage = image
        image = image.resize(CANVAS, Image.Resampling.LANCZOS)
        clean = background()
        clean.paste(image.crop((0, 165, 1440, 685)), (0, 165))
        draw = ImageDraw.Draw(clean, "RGBA")
        draw_text(draw, (62, 41), "CDC 2026    /    SPATIAL TRACKING", 17, TEAL, True)
        draw_text(draw, (59, 77), "Contraction-tightened tube", 55, TEXT, True)
        draw_text(draw, (62, 140), "A nominal path and its bounded tracking errors", 23, QUIET)
        draw.line([(60, 696), (1380, 696)], fill=(71, 98, 109), width=1)
        self.draw_legend(draw)
        return clean

    def draw_legend(self, draw):
        items = [(62, TEAL, "Certified section"), (323, GOLD, "Nominal plan"),
                 (534, LILAC, "Sample tracks"), (766, GATE, "Corridor gate")]
        for left, color, label in items:
            draw.line([(left, 746), (left+29, 746)], fill=color, width=3)
            draw_text(draw, (left+41, 746), label, 18, TEXT, anchor="lm")

    def draw_curve(self, draw, step):
        # This chart uses the weighted error norm. Its scale is independent
        # of the three world coordinates used in the main projection.
        x0, y0, x1, y1 = 1092, 126, 1380, 171
        points = np.column_stack([np.linspace(x0, x1, self.n+1),
                                  y1-(y1-y0)*self.eps/self.limit])
        draw.line([(x0, y0), (x1, y0)], fill=(86, 113, 125), width=1)
        draw_line(draw, points, (73, 124, 130), 2)
        if step > 0:
            draw_line(draw, points[:step+1], TEAL, 3)
        circle(draw, points[step], 4, TEAL)
        draw_text(draw, (1092, 47), "METRIC ERROR RADIUS", 14, QUIET, True)
        draw_text(draw, (1090, 73), f"{self.eps[step]:.3f}", 35, TEXT, True)
        draw_text(draw, (1380, 103), f"limit  {self.limit:.3f}", 17, QUIET, anchor="rs")

    def frame(self, step):
        image = self.base.copy()
        stage = self.stage.copy()
        draw = AntialiasDraw(stage)
        if step:
            ring = np.concatenate([self.screen[step], self.screen[step, :1]])
            draw.polygon(xy(ring), fill=(*TEAL, 22))
            draw_line(draw, ring, (*TEAL, 46), 12)
            draw_line(draw, ring, (*TEAL, 247), 3)
        for track in self.tracks:
            center = self.camera(self.rollouts[track, step])
            circle(draw, center, 3, LILAC)
        circle(draw, self.spine[step], 10, (*GOLD, 55))
        circle(draw, self.spine[step], 5, GOLD)
        extent = (0, 165, 1440, 685)
        area = tuple(2*v for v in extent)
        image.paste(stage.crop(area).resize((extent[2], extent[3]-extent[1]), Image.Resampling.LANCZOS), (0, extent[1]))
        draw = ImageDraw.Draw(image, "RGBA")
        if step == self.critical:
            x, y = self.contact
            draw.line([(x-5, y+5), (x-100, y+56), (x-256, y+56)], fill=(*TEAL, 180), width=1)
            circle(draw, self.contact, 5, TEAL, 2)
            draw_text(draw, (x-253, y+47), "Wall contact", 19, TEAL, True, anchor="ls")
        self.draw_curve(draw, step)
        draw_text(draw, (1380, 746), f"PREDICTION STEP    {step:02d} / {self.n:02d}",
                  18, TEXT, True, anchor="rm")
        return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "docs/data/experiment.json")
    parser.add_argument("--output", type=Path, default=ROOT / "media")
    parser.add_argument("--still-only", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    plate = Plate(data)
    hero = plate.frame(plate.critical)
    hero.save(args.output / "tube-preview.png", optimize=True)
    if args.still_only:
        return
    steps = np.rint(np.linspace(0, plate.n, min(plate.n+1, 64))).astype(int)
    frames = []
    palette = hero.resize((900, 500), Image.Resampling.LANCZOS).quantize(colors=224)
    for step in steps:
        small = plate.frame(step).resize((900, 500), Image.Resampling.LANCZOS)
        frames.append(small.quantize(palette=palette, dither=Image.Dither.NONE))
    durations = [max(85, round(5700 / len(frames)))] * len(frames)
    durations[int(np.argmin(abs(steps-plate.critical)))] = 950
    durations[0], durations[-1] = 500, 1250
    frames[0].save(args.output / "tube-flight.gif", save_all=True,
                   append_images=frames[1:], loop=0, duration=durations,
                   optimize=True, disposal=1)


if __name__ == "__main__":
    main()
