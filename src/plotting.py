"""Figure writer for the toy demo (synthetic data).

Uses matplotlib with the Agg backend when it is installed. If it is not,
a small standard-library PNG renderer draws the same chart (axes, ticks,
labels, legend, line styles, markers) so the demo still runs cleanly.
"""

import math
import struct
import zlib

MPL_STYLES = {"solid": "-", "dashed": "--", "dotted": ":", "none": "None"}
DASH = {"solid": None, "dashed": (12, 7), "dotted": (3, 5)}


def save_figure(spec, path):
    """Draw spec to path. Returns the name of the backend used."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        _save_stdlib(spec, path)
        return "stdlib"
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=120)
    ax.axhline(0.0, color="0.6", linewidth=0.8)
    for s in spec["series"]:
        ax.plot(s["x"], s["y"], color="black",
                linestyle=MPL_STYLES[s["style"]], marker=s.get("marker"),
                markerfacecolor="white", markersize=6, linewidth=1.5,
                label=s["label"])
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel(spec["ylabel"])
    ax.set_title(spec["title"], fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return "matplotlib"


# 5x7 bitmap font for the fallback renderer. Each glyph is 7 rows,
# each row is 2 hex digits, the low 5 bits are the pixels.
FONT = {
    "A": "0E11111F111111", "B": "1E11111E11111E", "C": "0E11101010110E",
    "D": "1E11111111111E", "E": "1F10101E10101F", "F": "1F10101E101010",
    "G": "0E11101711110F", "H": "1111111F111111", "I": "0E04040404040E",
    "J": "0702020202120C", "K": "11121418141211", "L": "1010101010101F",
    "M": "111B1515111111", "N": "11111915131111", "O": "0E11111111110E",
    "P": "1E11111E101010", "Q": "0E11111115120D", "R": "1E11111E141211",
    "S": "0F10100E01011E", "T": "1F040404040404", "U": "1111111111110E",
    "V": "11111111110A04", "W": "1111111515150A", "X": "11110A040A1111",
    "Y": "1111110A040404", "Z": "1F01020408101F",
    "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F",
    "3": "1F020402011110E"[:14], "4": "02060A121F0202", "5": "1F101E0101110E",
    "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E",
    "9": "0E11110F01020C", ".": "00000000000C0C", ",": "000000000C0408",
    "-": "0000001F000000", "(": "02040808080402", ")": "08040202020408",
    "=": "00001F001F0000", "+": "0004041F040400", "/": "01010204081010",
}


class _Canvas:
    """Grayscale pixel canvas, white background."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def dot(self, x, y, r=0, v=0):
        xi, yi = int(round(x)), int(round(y))
        for yy in range(yi - r, yi + r + 1):
            for xx in range(xi - r, xi + r + 1):
                if 0 <= xx < self.w and 0 <= yy < self.h:
                    self.px[yy * self.w + xx] = v

    def polyline(self, pts, r=1, dash=None, v=0):
        """Connected line through pts. dash is (on, off) in pixels."""
        step = 0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            n = max(int(max(abs(x1 - x0), abs(y1 - y0))), 1)
            for i in range(n):
                step += 1
                if dash and step % (dash[0] + dash[1]) >= dash[0]:
                    continue
                t = i / n
                self.dot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, v)
        if pts and not dash:
            self.dot(pts[-1][0], pts[-1][1], r, v)

    def text(self, x, y, s, scale=2, vertical=False, v=0):
        """Upper-case bitmap text. vertical text reads bottom to top."""
        x, y = int(x), int(y)
        for ch in s.upper():
            code = FONT.get(ch, "0" * 14)
            for row in range(7):
                bits = int(code[2 * row:2 * row + 2], 16)
                for col in range(5):
                    if not bits & (16 >> col):
                        continue
                    for a in range(scale):
                        for b in range(scale):
                            if vertical:
                                px, py = x + row * scale + b, y - col * scale - a
                            else:
                                px, py = x + col * scale + a, y + row * scale + b
                            if 0 <= px < self.w and 0 <= py < self.h:
                                self.px[py * self.w + px] = v
            if vertical:
                y -= 6 * scale
            else:
                x += 6 * scale


def _tw(s, scale=2):
    """Pixel width of a text string."""
    return len(s) * 6 * scale - scale


def _ticks(lo, hi, n=5):
    """Round tick positions and labels between lo and hi."""
    raw = (hi - lo) / n
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    dec = max(0, -int(math.floor(math.log10(step))))
    out = []
    v = math.ceil(lo / step) * step
    while v <= hi + 1e-9:
        t = 0.0 if abs(v) < step * 1e-6 else v
        out.append((t, "%.*f" % (dec, t)))
        v += step
    return out


def _marker(cv, x, y, kind):
    """Hollow circle (o) or hollow triangle (^)."""
    if kind == "o":
        pts = [(x + 5 * math.cos(a * math.pi / 12),
                y + 5 * math.sin(a * math.pi / 12)) for a in range(25)]
    else:
        pts = [(x, y - 6), (x + 6, y + 5), (x - 6, y + 5), (x, y - 6)]
    cv.polyline(pts, r=1)


def _write_png(path, w, h, px):
    """Write an 8-bit grayscale PNG with zlib and struct."""
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(px[y * w:(y + 1) * w])

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(png)


def _save_stdlib(spec, path):
    """Fallback renderer used only when matplotlib is not installed."""
    W, H, L, R, T, B = 840, 560, 100, 20, 50, 70
    cv = _Canvas(W, H)
    series = spec["series"]
    xs = [v for s in series for v in s["x"]]
    ys = [v for s in series for v in s["y"]] + [0.0]
    xpad = 0.04 * ((max(xs) - min(xs)) or 1.0)
    ypad = 0.08 * ((max(ys) - min(ys)) or 1.0)
    x0, x1 = min(xs) - xpad, max(xs) + xpad
    y0, y1 = min(ys) - ypad, max(ys) + ypad

    def sx(v):
        return L + (v - x0) / (x1 - x0) * (W - L - R)

    def sy(v):
        return H - B - (v - y0) / (y1 - y0) * (H - T - B)

    cv.polyline([(L, T), (W - R, T), (W - R, H - B), (L, H - B), (L, T)], r=0)
    cv.polyline([(L, sy(0.0)), (W - R, sy(0.0))], r=0, dash=(4, 4), v=150)
    for v, lab in _ticks(x0, x1):
        px = sx(v)
        cv.polyline([(px, H - B), (px, H - B + 6)], r=0)
        cv.text(px - _tw(lab) / 2, H - B + 12, lab)
    for v, lab in _ticks(y0, y1):
        py = sy(v)
        cv.polyline([(L - 6, py), (L, py)], r=0)
        cv.text(L - 10 - _tw(lab), py - 7, lab)
    cv.text(L + (W - L - R) / 2 - _tw(spec["xlabel"]) / 2, H - 28, spec["xlabel"])
    cv.text(14, T + (H - T - B) / 2 + _tw(spec["ylabel"]) / 2, spec["ylabel"],
            vertical=True)
    cv.text(W / 2 - _tw(spec["title"]) / 2, 16, spec["title"])
    for s in series:
        pts = [(sx(a), sy(b)) for a, b in zip(s["x"], s["y"])]
        if s["style"] in DASH:
            cv.polyline(pts, r=1, dash=DASH[s["style"]])
        if s.get("marker"):
            for p in pts:
                _marker(cv, p[0], p[1], s["marker"])
    lx = W - R - 10 - max(_tw(s["label"]) for s in series) - 50
    ly = T + 10
    for s in series:
        if s["style"] in DASH:
            cv.polyline([(lx, ly + 7), (lx + 36, ly + 7)], r=1, dash=DASH[s["style"]])
        if s.get("marker"):
            _marker(cv, lx + 18, ly + 7, s["marker"])
        cv.text(lx + 46, ly, s["label"])
        ly += 20
    _write_png(path, W, H, cv.px)
