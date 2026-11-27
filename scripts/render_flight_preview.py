"""Render a paired quadrotor flight from the web viewer's recorded numerical data.

Usage: python scripts/render_flight_preview.py [--gif]
The quadrotor is an enlarged locator glyph. Its illustrated attitude follows
the commanded acceleration, while its center follows the recorded position.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SIZE = (1440, 810)
PAPER = (242, 244, 236)
INK = (23, 48, 48)
MUTED = (81, 101, 96)
MINT = (112, 246, 194)
CORAL = (255, 149, 125)
BLUE = (124, 201, 224)
GOLD = (255, 205, 140)
TUBE_RADIUS_DISPLAY_SCALE = 4


@lru_cache(maxsize=None)
def font(size, bold=False):
    suffix = "-Bold" if bold else ""
    for name in [
        f"DejaVuSans{suffix}.ttf",
        f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf",
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
    ]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def text(draw, x, y, value, size=23, color=INK, bold=False, anchor="la"):
    draw.text((round(x), round(y)), value, fill=color, font=font(size, bold), anchor=anchor)


def unit(vector):
    arr = np.asarray(vector, dtype=float)
    return arr / max(np.linalg.norm(arr), 1e-12)


def pts(arr):
    return [tuple(point) for point in np.asarray(arr)]


def line(draw, arr, color, width=1):
    if len(arr) >= 2:
        draw.line(pts(arr), fill=color, width=width, joint="curve")


def dot(draw, point, radius, color, outline=None, width=1):
    x, y = point
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius), fill=color, outline=outline, width=width
    )


def read_export(path):
    raw = path.read_text()
    return json.loads(raw[raw.index("{") : raw.rindex("}") + 1])


class Camera:
    def __init__(self, points, eye):
        self.eye = unit(eye)
        right = unit(np.cross([0, 0, 1], self.eye))
        self.axes = np.stack((right, -np.cross(self.eye, right)), axis=1)
        projected = np.asarray(points) @ self.axes
        lo, hi = projected.min(0), projected.max(0)
        self.scale = min(884 / max(hi[0] - lo[0], 0.1), 450 / max(hi[1] - lo[1], 0.1))
        self.center = (lo + hi) / 2

    def __call__(self, points):
        return ((np.asarray(points) @ self.axes) - self.center) * self.scale + [472, 280]


def draw_drone(draw, camera, pos, action, velocity, phase):
    """Small 3D mesh viewed through the same camera as the model trajectory."""
    up = unit(np.asarray(action) + [0.0, 0.0, 9.81])
    forward = (
        unit([velocity[0], velocity[1], 0.0])
        if np.linalg.norm(velocity[:2]) > 0.1
        else unit([1.0, 0.3, 0.0])
    )
    right = unit(np.cross(forward, up))
    forward = unit(np.cross(up, right))
    orientation = np.stack([forward, right, up])
    symbol_scale = 0.36
    size = 100 * symbol_scale / camera.scale

    def world(local):
        return pos + (np.asarray(local) @ orientation) * size

    def screen(arr):
        return camera(world(arr))

    def poly(arr, color):
        draw.polygon(pts(screen(arr)), fill=color)

    def cord(arr, color, width=1):
        line(draw, screen(arr), color, max(1, round(width * symbol_scale)))

    def ring(center, rx, ry, z=0.0, count=65):
        ang = np.linspace(0, 2 * np.pi, count)
        return np.column_stack(
            (center[0] + rx * np.cos(ang), center[1] + ry * np.sin(ang), np.full(count, z))
        )

    hubs = [[i * 0.70, j * 0.62, 0.10] for i in (-1, 1) for j in (-1, 1)]
    hubs = sorted(hubs, key=lambda p: world(p) @ camera.eye)
    for x, y, z in hubs:
        edge = [(0, 0, 0), (x * 0.30, y * 0.45, 0.0), (x, y, z)]
        cord(edge, (25, 46, 50), 10)
        cord(edge, (152, 176, 177), 5)
        cord([(x * 0.29, y * 0.45, 0.025), (x * 0.84, y * 0.90, z + 0.015)], (218, 226, 220), 2)
        cord(ring((x, y), 0.305, 0.305, z - 0.024), (31, 63, 67), 3)
        cord(ring((x, y), 0.302, 0.302, z), (191, 217, 210), 2)
    # Faceted shell under a dark aerodynamic canopy.
    outline = np.array(
        [
            [0.41, 0],
            [0.22, 0.20],
            [-0.19, 0.22],
            [-0.36, 0.10],
            [-0.36, -0.10],
            [-0.19, -0.22],
            [0.22, -0.20],
        ]
    )
    for z, factor, color in [
        (-0.11, 0.93, (30, 57, 61)),
        (-0.035, 1.04, (175, 191, 189)),
        (0.025, 1.0, (224, 229, 217)),
    ]:
        vertices = np.column_stack((outline * factor, np.full(len(outline), z)))
        poly(vertices, color)
    poly(
        [
            [0.28, 0, 0.06],
            [0.14, 0.14, 0.075],
            [-0.20, 0.13, 0.07],
            [-0.29, 0, 0.068],
            [-0.20, -0.13, 0.07],
            [0.14, -0.14, 0.075],
        ],
        (52, 76, 79),
    )
    cord([[-0.20, -0.12, 0.08], [0.10, -0.12, 0.08], [0.24, -0.035, 0.08]], MINT, 3)
    for xx in (-0.13, -0.06, 0.01):
        cord([[xx, -0.071, 0.091], [xx + 0.025, 0.064, 0.091]], (122, 143, 141), 2)
    for k, (x, y, z) in enumerate(hubs):
        hub = screen([x, y, z])
        dot(draw, hub, 5 * symbol_scale, (45, 75, 81), (200, 217, 210), 1)
        for j in range(3):
            theta = phase * (1 if k in (0, 3) else -1) + j * 2 * np.pi / 3 + k * 0.92
            spin = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
            blade = (
                np.array(
                    [
                        [0.025, -0.025],
                        [0.16, -0.055],
                        [0.265, -0.015],
                        [0.26, 0.016],
                        [0.12, 0.033],
                        [0.025, 0.023],
                    ]
                )
                @ spin
            )
            poly(np.column_stack((blade + [x, y], np.full(len(blade), z + 0.028))), (160, 192, 196))
        dot(draw, hub, 1.2, MINT if x > 0 else (235, 199, 147))


def shaded_stage(w=958, h=566):
    yy, xx = np.mgrid[:h, :w]
    glow = np.exp(-(((xx - w * 0.58) / (w * 0.58)) ** 2) - ((yy - h * 0.40) / (h * 0.64)) ** 2)
    rgb = np.array([12.0, 29.0, 35.0]) + glow[..., None] * np.array([18.0, 42.0, 42.0])
    return Image.fromarray(rgb.astype("uint8"))


class Preview:
    def __init__(self, data):
        self.data = data
        self.dt = data["dt"]
        replay = data.get("longHorizon", data)
        self.horizon = replay["horizon"]
        self.benchmark = replay["benchmark"]
        self.safe = replay["flights"]["contraction"]
        self.raw = replay["flights"]["rl"]
        self.scalar_path = np.array(replay["flights"]["euclidean"]["positions"])
        self.path = np.array(self.safe["positions"])
        self.raw_path = np.array(self.raw["positions"])
        self.low, self.high = self.bounds(data["bounds"])
        self.N = min(len(self.path), len(self.raw_path)) - 1
        self.k = self.select_frame()
        corners = np.array(
            [
                [x, y, z]
                for x in (self.low[0], self.high[0])
                for y in (self.low[1], self.high[1])
                for z in (self.low[2], self.high[2])
            ]
        )
        points = np.vstack((corners, self.path, self.raw_path))
        options = [
            Camera(points, eye)
            for eye in ((-0.85, 1, 0.44), (-0.60, 1, 0.44), (-0.40, 1, 0.44), (0.65, 1, 0.44))
        ]

        def view_score(cam):
            sample = cam(self.path[: self.N]) - cam(self.raw_path[: self.N])
            featured_plan = cam(self.safe["plans"][self.k]["centers"])
            # Keep the featured wall crossing and prediction readable in the still frame.
            return (
                np.percentile(np.linalg.norm(sample, axis=1), 80)
                + np.linalg.norm(sample[self.k])
                + 0.55 * np.linalg.norm(featured_plan[-1] - featured_plan[0])
                + 0.12 * np.ptp(cam(self.path), axis=0)[0]
            )

        self.camera = max(options, key=view_score)
        self.backdrop = self.make_backdrop()
        self.template = self.make_template()

    @staticmethod
    def bounds(b):
        if isinstance(b, dict):
            if all(k in b for k in ("x", "y", "z")):
                return np.array([b[k] for k in ("x", "y", "z")], float).T
            return np.array(b["min"]), np.array(b["max"])
        return np.array(b, float).T

    def clearance(self, p):
        return np.minimum(p - self.low, self.high - p).min(axis=1)

    def select_frame(self):
        cr = self.clearance(self.raw_path[: self.N])
        split = np.linalg.norm(self.path[: self.N] - self.raw_path[: self.N], axis=1)
        score = np.maximum(-cr, 0) + 0.42 * split
        start, end = self.N // 5, int(self.N * 0.92)
        return int(start + np.argmax(score[start:end]))

    def make_backdrop(self):
        img = shaded_stage()
        d = ImageDraw.Draw(img, "RGBA")
        c = self.camera
        lo, hi = self.low, self.high
        floor = [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
        ]
        d.polygon(pts(c(floor)), fill=(42, 78, 82, 175))
        for x in np.arange(np.ceil(lo[0]), hi[0] + 0.05):
            line(d, c([[x, lo[1], lo[2]], [x, hi[1], lo[2]]]), (138, 193, 191, 48))
        for y in np.arange(np.ceil(lo[1]), hi[1] + 0.05):
            line(d, c([[lo[0], y, lo[2]], [hi[0], y, lo[2]]]), (138, 193, 191, 48))
        k = self.k
        direction = np.r_[lo - self.raw_path[k], self.raw_path[k] - hi].argmax()
        axis = direction % 3
        value = lo[axis] if direction < 3 else hi[axis]
        other = [i for i in range(3) if i != axis]
        face = np.tile(lo, (4, 1))
        for i, (a, b) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
            face[i, axis] = value
            for dim, side in zip(other, (a, b)):
                face[i, dim] = (lo, hi)[side][dim]
        d.polygon(pts(c(face)), fill=(222, 154, 115, 43))
        line(d, c(np.vstack((face, face[0]))), (244, 171, 129, 140), 2)
        line(d, c(np.asarray(floor + [floor[0]])), (134, 177, 179, 160), 1)
        for p in floor:
            end = np.array(p)
            end[2] = hi[2]
            line(d, c([p, end]), (127, 164, 169, 92), 1)
        top = np.array(floor)
        top[:, 2] = hi[2]
        line(d, c(np.vstack((top, top[0]))), (127, 164, 169, 120), 1)
        left = floor[np.argmin(c(floor)[:, 0])]
        for altitude in np.linspace(lo[2], hi[2], 3):
            px, py = c([left[0], left[1], altitude])
            d.line((px - 4, py, px, py), fill=(179, 209, 210, 175))
            text(d, px - 8, py, f"{altitude:g} m", 13, (168, 194, 195), anchor="rm")
        return img

    def make_template(self):
        img = Image.new("RGB", SIZE, PAPER)
        d = ImageDraw.Draw(img)
        text(d, 44, 30, "IEEE CDC 2026   /   PREDICTIVE SAFETY FILTERING", 17, MUTED, True)
        text(d, 41, 61, "Flight under constraint.", 61, INK, True)
        text(
            d,
            45,
            142,
            "A learned quadrotor policy and its contraction-tightened safety filter.",
            24,
            MUTED,
        )
        d.line((44, 193, 1396, 193), fill=(191, 202, 193), width=2)
        return img

    def draw_predictions(self, d, k):
        if k >= len(self.safe["plans"]) or not (plan := self.safe["plans"][k]):
            return
        centers, radii = np.asarray(plan["centers"]), np.asarray(plan["radii"])
        if len(centers) < 2 or np.max(radii) <= 0:
            return
        angles = np.linspace(0, 2 * np.pi, 49)
        normal = None
        rings = []
        for i, (center, radius) in enumerate(zip(centers, radii)):
            chord = centers[min(i + 1, len(centers) - 1)] - centers[max(i - 1, 0)]
            if np.linalg.norm(chord) > 1e-8:
                tangent = unit(chord)
            elif i == 0:
                tangent = np.array([1.0, 0.0, 0.0])
            # Transport the ring frame along the centerline to avoid twisting the rails.
            if normal is None or abs(np.dot(tangent, normal)) > .99:
                normal = unit(np.cross(tangent, np.eye(3)[np.argmin(np.abs(tangent))]))
            else:
                normal = unit(normal - tangent * np.dot(tangent, normal))
            side = np.cross(tangent, normal)
            circle = np.outer(np.cos(angles), normal) + np.outer(np.sin(angles), side)
            rings.append(center + radius * TUBE_RADIUS_DISPLAY_SCALE * circle)
        rings = np.asarray(rings)
        projected = self.camera(rings)
        for first, second in zip(projected[:-1], projected[1:]):
            # A translucent strip connects the cross-sections' two projected silhouettes.
            step = second[:-1].mean(axis=0) - first[:-1].mean(axis=0)
            lateral = unit([-step[1], step[0]])
            a, b = first @ lateral, second @ lateral
            d.polygon(
                pts([first[a.argmin()], second[b.argmin()], second[b.argmax()], first[a.argmax()]]),
                fill=(77, 200, 233, 62),
            )
        for ring in projected[1:]:
            line(d, ring, (144, 220, 239, 180), 1)
        for j in (0, 12, 24, 36):
            line(d, projected[:, j], (164, 232, 249, 190), 1)
        line(d, projected[-1], (187, 242, 251, 238), 2)
        line(d, self.camera(centers), (215, 248, 254, 235), 2)
        self.tube_detail(d, centers, radii[-1], rings)

    def tube_detail(self, d, centers, end_radius, rings):
        # Rotate the local viewing angle to keep the plan legible at any heading.
        heading = centers[-1] - centers[0]
        if np.linalg.norm(heading) < 1e-5:
            heading = np.array([1.0, 0.0, 0.0])
        horizontal = unit([heading[0], heading[1], 0.0])
        if not np.any(horizontal):
            horizontal = np.array([1.0, 0.0, 0.0])
        eye = unit(horizontal * 0.52 - np.cross([0, 0, 1], horizontal) + [0, 0, 0.70])
        right = unit(np.cross([0, 0, 1], eye))
        axes = np.stack((right, -np.cross(eye, right)), axis=1)
        rings = rings @ axes
        lo, hi = rings.min((0, 1)), rings.max((0, 1))
        scale = min(176 / max(hi[0] - lo[0], 1e-5), 62 / max(hi[1] - lo[1], 1e-5))
        rings = (rings - (lo + hi) / 2) * scale + [826, 112]
        d.rounded_rectangle(
            (715, 54, 937, 175),
            radius=9,
            fill=(14, 35, 43, 225),
            outline=(100, 145, 150, 125),
            width=1,
        )
        text(d, 729, 64, f"TUBE RADIUS   ×{TUBE_RADIUS_DISPLAY_SCALE}", 14, (183, 217, 219), True)
        for i in range(1, len(rings)):
            first, second = rings[i - 1], rings[i]
            for a in range(0, 48, 4):
                d.polygon(
                    pts([first[a], first[a + 4], second[a + 4], second[a]]),
                    fill=(102, 196, 215, 37),
                )
            line(d, second, (153, 225, 236, 210), 1)
        for j in (0, 12, 24, 36):
            line(d, rings[:, j], (183, 229, 238, 135), 1)
        text(d, 729, 148, f"True final radius   {end_radius:.2f} m", 15, (196, 224, 223))

    def stage(self, k):
        im = self.backdrop.copy()
        d = ImageDraw.Draw(im, "RGBA")
        cam = self.camera
        # Draw recorded tails plus hairline views of the rest of this replay.
        for path, color in ((self.raw_path, CORAL), (self.path, MINT)):
            line(d, cam(path), (*color, 105), 2)
            line(d, cam(path[: k + 1]), (*color, 38), 9)
            line(d, cam(path[: k + 1]), (*color, 255), 3)
            dot(d, cam(path[0]), 4, (*color, 230))
        if self.horizon >= 12:
            line(d, cam(self.scalar_path[: k + 1]), (*GOLD, 200), 2)
            dot(d, cam(self.scalar_path[k]), 5, (*GOLD, 255), (47, 50, 44), 1)
        self.draw_predictions(d, k)
        raw = cam(self.raw_path[k])
        dot(d, raw, 8, (*CORAL, 60), (*CORAL, 255), 2)
        dot(d, raw, 3, (*CORAL, 255))
        pos = self.path[k]
        a = np.asarray(self.safe["actions"][min(k, self.N - 1)])
        v = np.asarray(self.safe["states"][k])[3:6]
        draw_drone(d, cam, pos, a, v, k * 0.29)
        text(d, 25, 21, "3D FLIGHT REPLAY", 16, (204, 234, 221), True)
        text(
            d,
            931,
            21,
            f"N = {self.horizon}   /   {k*self.dt:.1f} s",
            18,
            (204, 234, 221),
            True,
            "ra",
        )
        d.line((26, 531, 54, 531), fill=MINT, width=4)
        text(d, 63, 531, "Filtered RL", 18, (227, 241, 229), False, "lm")
        d.line((202, 531, 230, 531), fill=CORAL, width=4)
        text(d, 239, 531, "Unfiltered RL", 18, (227, 241, 229), False, "lm")
        if self.horizon >= 12:
            dot(d, (403, 531), 4, GOLD)
            text(d, 421, 531, "Euclidean PSF", 18, (227, 241, 229), False, "lm")
        return im

    def chart(self, d, k):
        x0, y0, x1, y1 = 1042, 573, 1378, 705
        safe = self.clearance(self.path)
        raw = self.clearance(self.raw_path)
        lo = min(raw.min(), safe.min(), -0.05)
        hi = max(raw.max(), safe.max(), 0.1)

        def project(series):
            return np.column_stack(
                (np.linspace(x0, x1, len(series)), y1 - (series - lo) / (hi - lo) * (y1 - y0))
            )

        zero = y1 - (-lo) / (hi - lo) * (y1 - y0)
        d.rectangle((x0, zero, x1, y1), fill=(247, 224, 209))
        d.line((x0, zero, x1, zero), fill=(174, 129, 103))
        for s, color in ((raw, (183, 86, 62)), (safe, (15, 126, 91))):
            arr = project(s)
            line(d, arr, color, 3)
            dot(d, arr[k], 4, color)
        text(d, x0, y1 + 10, "0 s", 15, MUTED)
        text(d, x1, y1 + 10, f"{self.N*self.dt:g} s", 15, MUTED, anchor="ra")
        text(d, x1, zero - 4, "wall", 15, (128, 77, 54), anchor="rs")

    def image(self, k):
        img = self.template.copy()
        img.paste(self.stage(k), (42, 211))
        d = ImageDraw.Draw(img)
        x = 1042
        text(d, x, 227, f"{self.benchmark['episodes']} PAIRED EPISODES", 17, MUTED, True)
        text(d, x, 259, "Tracking error", 34, INK, True)
        text(d, x, 307, "3D position RMSE", 19, MUTED)
        metrics = self.benchmark["metrics"]
        methods = (
            ("contraction", "Contraction PSF", (15, 126, 91)),
            ("exact", "Exact-support MPC", (66, 121, 134)),
            ("euclidean", "Euclidean PSF", (157, 116, 75)),
            ("open", "Open-loop PSF", (157, 116, 75)),
        )
        maximum = max(metrics[i]["rmsTrackingError"] for i, _, _ in methods)
        for j, (method, label, color) in enumerate(methods):
            y = 350 + 40 * j
            value = metrics[method]["rmsTrackingError"]
            text(d, x, y, label, 19, INK, False)
            text(d, 1378, y, f"{value:.2f} m", 19, color, True, "ra")
            d.line((x, y + 29, 1378, y + 29), fill=(216, 223, 213), width=3)
            d.line((x, y + 29, x + (1378 - x) * value / maximum, y + 29), fill=color, width=3)
        text(d, x, 529, "Signed wall clearance", 20, INK, True)
        text(d, x, 554, f"Replay seed {self.safe['seed']}", 15, MUTED)
        self.chart(d, k)
        text(
            d,
            x,
            740,
            f"Filtered minimum   {self.clearance(self.path).min():+.2f} m",
            16,
            (15, 126, 91),
        )
        text(
            d,
            x,
            761,
            f"Raw minimum         {self.clearance(self.raw_path).min():+.2f} m",
            16,
            (171, 77, 55),
        )
        text(
            d,
            43,
            785,
            f"Positions in metres. Tube radii drawn ×{TUBE_RADIUS_DISPLAY_SCALE}. The inset reports the true radius.",
            15,
            MUTED,
        )
        text(d, 1395, 785, "Jiaxun Sun  /  Hengyu Xue", 15, MUTED, anchor="ra")
        return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gif", action="store_true", help="also render the animated README preview"
    )
    args = parser.parse_args()
    data = read_export(ROOT / "docs" / "data" / "flights.js")
    p = Preview(data)
    out = ROOT / "media"
    out.mkdir(exist_ok=True)
    p.image(p.k).save(out / "flight-preview.png", optimize=True)
    if args.gif:
        steps = np.unique(np.r_[np.linspace(0, p.N, min(48, p.N + 1)).astype(int), p.k])
        frames = [
            p.image(int(k))
            .resize((864, 486), Image.Resampling.LANCZOS)
            .convert("P", palette=Image.Palette.ADAPTIVE, colors=112)
            for k in steps
        ]
        durations = [130 if k != p.k else 850 for k in steps]
        durations[-1] = 800
        frames[0].save(
            out / "flight-preview.gif",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            disposal=1,
            optimize=True,
        )
    print(f"Preview at {p.k*p.dt:.1f} s of {p.N*p.dt:.1f} s")


if __name__ == "__main__":
    main()
