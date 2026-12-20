"""Draws the misti mark as PNG and ICO files (the same shapes as misti-mark.svg), with Pillow.

  python -I make_icon.py [OUT_DIR]

Writes misti-256.png, misti-64.png and misti.ico (16 to 256 px) beside this file or into OUT_DIR. The mark is drawn
at 16x and reduced, so the small sizes stay clean. Written by an AI agent (Claude Fable 5.2).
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
    out = []
    for i in range(1, n + 1):
        t = i / n
        out.append(((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t * t * p1[0],
                    (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t * t * p1[1]))
    return out


def mark():
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle([0, 0, N - 1, N - 1], radius=14 * S, fill="#15171b")
    cone = [(5, 55), (25, 19.5)] + quad((25, 19.5), (26.8, 16.4), (29.6, 17.6)) + [(32, 19.2), (34.4, 17.6)] \
        + quad((34.4, 17.6), (37.2, 16.4), (39, 19.5)) + [(59, 55)]
    mask = Image.new("L", (N, N), 0)
    ImageDraw.Draw(mask).polygon([p(x, y) for x, y in cone], fill=255)
    body = Image.new("RGBA", (N, N), "#2c3138")
    d = ImageDraw.Draw(body)
    d.rectangle([p(0, 31), p(64, 39)], fill="#3d444d")
    d.rectangle([p(0, 39), p(64, 47)], fill="#515a65")
    d.rectangle([p(0, 47), p(64, 56)], fill="#68727f")
    cap = [(0, 0), (64, 0), (64, 24.5), (41, 24.5), (36.5, 29), (32, 23.5), (27.5, 29), (23, 24.5), (0, 24.5)]
    d.polygon([p(x, y) for x, y in cap], fill="#ff7a3d")
    img.paste(body, (0, 0), ImageChops.multiply(mask, img.split()[3]))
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
