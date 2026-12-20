"""Draws the misti mark as PNG and ICO files (the same shapes as misti-mark.svg), with Pillow.

  python -I make_icon.py [OUT_DIR]

Writes misti-256.png, misti-64.png and misti.ico (16 to 256 px) beside this file or into OUT_DIR. The mark is drawn
at 16x and reduced, so the small sizes stay clean. The mark: a misti is a llama-alpaca cross and Misti is a
stratovolcano, so it is a camelid seen from the front whose neck flares into a volcano's flanks, layered like strata,
with its ears as the lit crater rim. Written by an AI agent (Claude Fable 5.2).
"""
import os
import sys

from PIL import Image, ImageChops, ImageDraw

S = 16          # supersampling: the SVG's 64-unit box is drawn at 1024 px
N = 64 * S


def p(x, y):
    return (x * S, y * S)


def quad(p0, c, p1, n=24):
    """Points of a quadratic curve from p0 to p1 with control point c."""
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t * t * p1[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t * t * p1[1]) for t in (i / n for i in range(1, n + 1))]


def cubic(p0, c1, c2, p1, n=40):
    """Points of a cubic curve from p0 to p1 with control points c1 and c2."""
    out = []
    for i in range(1, n + 1):
        t = i / n
        a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3
        out.append((a * p0[0] + b * c1[0] + c * c2[0] + d * p1[0], a * p0[1] + b * c1[1] + c * c2[1] + d * p1[1]))
    return out


def body():
    """The SVG's clip path: flank, neck, head, two ears, head, neck, flank."""
    pts = [(5, 56)]
    pts += cubic((5, 56), (18, 54.5), (25.5, 47), (26, 37))
    pts += cubic((26, 37), (23, 35), (22.5, 27), (23.8, 19))
    pts += quad((23.8, 19), (23.2, 10), (26.4, 5))
    pts += quad((26.4, 5), (28.6, 9), (29, 16))
    pts += quad((29, 16), (32, 18), (35, 16))
    pts += quad((35, 16), (35.4, 9), (37.6, 5))
    pts += quad((37.6, 5), (40.8, 10), (40.2, 19))
    pts += cubic((40.2, 19), (41.5, 27), (41, 35), (38, 37))
    pts += cubic((38, 37), (38.5, 47), (46, 54.5), (59, 56))
    return pts


def mark():
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle([0, 0, N - 1, N - 1], radius=14 * S, fill="#15171b")
    mask = Image.new("L", (N, N), 0)
    ImageDraw.Draw(mask).polygon([p(x, y) for x, y in body()], fill=255)
    fill = Image.new("RGBA", (N, N), "#2c3138")
    d = ImageDraw.Draw(fill)
    d.rectangle([p(0, 40), p(64, 46)], fill="#3d444d")
    d.rectangle([p(0, 46), p(64, 51.5)], fill="#515a65")
    d.rectangle([p(0, 51.5), p(64, 57)], fill="#68727f")
    cap = [(0, 0), (64, 0), (64, 19.5), (41, 19.5), (38, 22), (35.5, 19.5), (32, 22.5), (28.5, 19.5), (26, 22), (23, 19.5),
           (0, 19.5)]
    d.polygon([p(x, y) for x, y in cap], fill="#ff7a3d")
    img.paste(fill, (0, 0), ImageChops.multiply(mask, img.split()[3]))
    d = ImageDraw.Draw(img)
    for cx in (27.2, 36.8):
        d.ellipse([p(cx - 1.4, 26 - 1.4), p(cx + 1.4, 26 + 1.4)], fill="#d8dee6")
    d.ellipse([p(32 - 4, 32.4 - 3), p(32 + 4, 32.4 + 3)], fill="#68727f")
    w = int(0.9 * S)
    d.line([p(30.6, 31.4), p(32, 32.8), p(33.4, 31.4)], fill="#15171b", width=w, joint="curve")
    d.line([p(32, 32.8), p(32, 34.4)], fill="#15171b", width=w)
    return img


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    big = mark()
    big.resize((256, 256), Image.LANCZOS).save(os.path.join(out, "misti-256.png"))
    big.resize((64, 64), Image.LANCZOS).save(os.path.join(out, "misti-64.png"))
    big.resize((256, 256), Image.LANCZOS).save(os.path.join(out, "misti.ico"),
                                               sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote misti-256.png, misti-64.png, misti.ico in", out)


main()
