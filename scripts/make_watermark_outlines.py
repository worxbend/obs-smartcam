#!/usr/bin/env python3
"""Write src/overlay/watermark_outlines.hpp, the shapes of the --watermark logo and text.

Only needed to change the logo or the font. Needs fontTools:
    scripts/make_watermark_outlines.py linux-svgrepo-com.svg DejaVuSans-Bold.ttf > src/overlay/watermark_outlines.hpp
"""
import math
import sys
import xml.etree.ElementTree as ET

from fontTools.pens.basePen import BasePen
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont


class Flatten(BasePen):
    """Turns curves into lines that stay within `tolerance` of them, and scales to integers."""

    def __init__(self, glyphs, scale_x, scale_y, tolerance):
        super().__init__(glyphs)
        self.contours, self.sx, self.sy, self.tolerance = [], scale_x, scale_y, tolerance

    def _add(self, p):
        q = (round(p[0] * self.sx), round(p[1] * self.sy))
        if not self.contours[-1] or self.contours[-1][-1] != q:
            self.contours[-1].append(q)

    def _moveTo(self, p):
        self.contours.append([])
        self._add(p)

    _lineTo = _add

    def _curve(self, points, bend, at):
        n = max(1, math.ceil(math.sqrt(bend * abs(self.sx) / self.tolerance)))
        for i in range(1, n + 1):
            self._add([at(i / n, *axis) for axis in zip(*points)])

    def _curveToOne(self, *ends):
        p = [self._getCurrentPoint(), *ends]
        bend = max(math.dist((a[0] + c[0], a[1] + c[1]), (2 * b[0], 2 * b[1])) for a, b, c in (p[:3], p[1:]))
        self._curve(p, 0.75 * bend, lambda t, a, b, c, d:
                    a * (1 - t) ** 3 + 3 * b * t * (1 - t) ** 2 + 3 * c * t * t * (1 - t) + d * t ** 3)

    def _qCurveToOne(self, *ends):
        a, b, c = p = [self._getCurrentPoint(), *ends]
        bend = math.dist((a[0] + c[0], a[1] + c[1]), (2 * b[0], 2 * b[1]))
        self._curve(p, 0.25 * bend, lambda t, a, b, c: a * (1 - t) ** 2 + 2 * b * t * (1 - t) + c * t * t)

    def _closePath(self):
        if self.contours[-1][0] == self.contours[-1][-1]:
            self.contours[-1].pop()

    def numbers(self):
        out = [len(self.contours)]
        for c in self.contours:
            out += [len(c), *(v for p in c for v in p)]
        return ",".join(map(str, out))


def main():
    svg, font_path = sys.argv[1:]
    tux = Flatten(None, 10, 10, 4)
    parse_path(ET.parse(svg).find(".//{http://www.w3.org/2000/svg}path").get("d"), tux)

    font = TTFont(font_path)
    glyphs, names = font.getGlyphSet(), font.getBestCmap()
    scale = 1000 / font["head"].unitsPerEm
    print("""#pragma once

#include <cstdint>

// Made by scripts/make_watermark_outlines.py; do not edit. Filled outlines, y down, written as: number of
// contours, then for each its number of points and x,y pairs. Holes run the other way round.
// clang-format off
namespace ofe {

// The penguin of the logo, in tenths of the SVG's units.
inline constexpr int16_t kTuxOutline[] = {""")
    print(tux.numbers())
    print("""};

// DejaVu Sans Bold (see THIRD_PARTY_NOTICES.md), 1000 units per em, baseline at y = 0. One line for each
// character from ' ' to '~': its advance, then its outline.
inline constexpr int16_t kGlyphOutlines[] = {""")
    for code in range(32, 127):
        pen = Flatten(glyphs, scale, -scale, 3)
        glyph = glyphs[names[code]]
        glyph.draw(pen)
        print(f"{round(glyph.width * scale)},{pen.numbers()},")
    print("""};

} // namespace ofe""")


main()
