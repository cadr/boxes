# Copyright (C) 2026
#
#   This program is free software: you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.
#
#   This program is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#   GNU General Public License for more details.
#
#   You should have received a copy of the GNU General Public License
#   along with this program.  If not, see <http://www.gnu.org/licenses/>.

import math
from functools import lru_cache

from shapely.geometry import Polygon

from boxes import *

# Clearance kept between sound holes and the walls / the neck (mm)
HOLE_MARGIN = 5.0
# Extra length of the fret template behind the last fret (mm)
FRET_MARGIN = 10.0
# Total length of a true_f_holes f-hole as a multiple of soundhole_diameter
TRUE_F_LENGTH = 3.5


def _cubic(p0, p1, p2, p3, n):
    """n points of a cubic Bezier curve (without its start point)."""
    pts = []
    for i in range(1, n + 1):
        t = i / n
        s = 1 - t
        a, b, c, d = s ** 3, 3 * s * s * t, 3 * s * t * t, t ** 3
        pts.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
                    a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return pts


def _quad(p0, p1, p2, n):
    """n + 1 points of a quadratic Bezier curve."""
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1])
            for t in (i / n for i in range(n + 1))]


@lru_cache(maxsize=1)
def true_f_outline():
    """Outline of a calligraphic violin / archtop f-hole as one closed polygon.

    The hole is one bold integral-sign stroke: thick in the middle, thinner
    towards both ends, curling over at each end into a round ball (upper
    ball towards the neck, lower ball away from it), with two small pointed
    spurs sticking out sideways in the middle like the crossbar of an "f".

    Returned in unit coordinates: u runs along the hole from the upper
    (headstock side) end at 0 to the lower end at 1, v is across it,
    positive = away from the neck. Use the bounds to centre it.

    Construction: the upper half is designed in a drawing frame (x right =
    towards the neck, y down = towards the tail, about 1000 units long): a
    centre line of two cubic Beziers from the upper ball to the centre M,
    offset by a smoothly varying half width, plus the ball (a circle) and one
    spur (two quadratic Beziers). The lower half is the upper half rotated
    by 180 degrees about M, so the stroke is point symmetric like an
    integral sign. The union is smoothed slightly (round inner corners,
    tiny tip radius so the spur points survive the laser).
    """
    from shapely.affinity import rotate
    from shapely.geometry import Point
    from shapely.ops import unary_union

    M = (192.0, 546.0)                       # centre of the stroke
    ball, ball_r = (205.0, 96.0), 48.0       # upper ball
    segs = (((200, 88), (155, 50), (102, 105), (99, 200)),   # hook
            ((99, 200), (96, 300), (160, 470), M))           # stem
    spur = ((200, 488), (236, 524), (284, 518), (250, 532), (226, 555))

    def half_width(s):  # s = 0 at the ball, 1 at M
        return 26 + 7 * s - 12 * math.exp(-((s - 0.3) / 0.18) ** 2)

    centre = [segs[0][0]]
    for seg in segs:
        centre += _cubic(*seg, 60)
    dist = [0.0]
    for a, b in zip(centre, centre[1:]):
        dist.append(dist[-1] + math.dist(a, b))
    left, right = [], []
    for i, (x, y) in enumerate(centre):
        a, b = centre[max(i - 1, 0)], centre[min(i + 1, len(centre) - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        l = math.hypot(dx, dy)
        w = half_width(dist[i] / dist[-1])
        left.append((x - dy / l * w, y + dx / l * w))
        right.append((x + dy / l * w, y - dx / l * w))
    band = Polygon(left + right[::-1]).buffer(0)
    spur_poly = Polygon(_quad(*spur[:3], 20) + _quad(*spur[2:], 20)[1:]).buffer(0)
    half = unary_union([band, Point(ball).buffer(ball_r, 64), spur_poly,
                        Point(M).buffer(half_width(1.0), 32)])
    poly = unary_union([half, rotate(half, 180, origin=M)])
    poly = poly.buffer(10, 32).buffer(-10, 32)      # round inner corners
    poly = poly.buffer(-2.5, 16).buffer(2.5, 16)    # tiny tip radius

    # drawing frame -> unit frame: u = y (down = towards the tail),
    # v = -x (the hook of the upper ball points towards the neck)
    _, y0, _, y1 = poly.bounds
    k = 1.0 / (y1 - y0)
    poly = Polygon([((y - y0) * k, -x * k) for x, y in poly.exterior.coords])
    assert poly.geom_type == "Polygon" and poly.is_valid and not poly.interiors
    return poly


class NeckNotchEdge(edges.BaseEdge):
    """Plain edge with an open U-notch for a through-neck.

    The notch starts ``start`` mm after the beginning of the edge (in drawing
    direction), is ``width`` wide and ``depth`` deep (into the part).
    """

    char = None
    description = "Straight edge with an open notch for the neck"

    def __init__(self, boxes, start, width, depth) -> None:
        super().__init__(boxes, None)
        self.start = start
        self.width = width
        self.depth = depth

    def __call__(self, length, **kw):
        rest = length - self.start - self.width
        self.edge(self.start, tabs=1)
        # a left turn heads into the part (parts are drawn counter-clockwise)
        self.corner(90)
        self.edge(self.depth)
        self.corner(-90)
        self.edge(self.width)
        self.corner(-90)
        self.edge(self.depth)
        self.corner(90)
        self.edge(rest, tabs=1)


class FingerNotchEdge(edges.BaseEdge):
    """Finger joint counterpart edge ('F') interrupted by an open U-notch.

    Used for the top of the end walls with ``top_joint=fingers``: finger
    slots for the top plate on both sides of the neck notch. The notch depth
    is measured from the outer face (the edge's base line).
    """

    char = None
    description = "Finger joint (counterpart) edge with an open notch"

    def __init__(self, boxes, start, width, depth) -> None:
        super().__init__(boxes, None)
        self.start = start
        self.width = width
        self.depth = depth

    def startWidth(self) -> float:
        return self.edges["F"].startWidth()

    def margin(self) -> float:
        return self.edges["F"].margin()

    def __call__(self, length, **kw):
        rest = length - self.start - self.width
        self.edges["F"](self.start)
        self.corner(90)
        self.edge(self.depth)
        self.corner(-90)
        self.edge(self.width)
        self.corner(-90)
        self.edge(self.depth)
        self.corner(90)
        self.edges["F"](rest)


class FingerTabEdge(edges.BaseEdge):
    """Finger joint edge ('f') interrupted by a solid tab.

    Used for the end edges of the top plate with ``top_joint=fingers``: the
    tab (``width`` wide, protruding one thickness) fills the top of the neck
    notch in the end wall; the finger runs on both sides mate with
    FingerNotchEdge segments of the same lengths.
    """

    char = None
    description = "Finger joint edge with a solid tab"

    def __init__(self, boxes, start, width) -> None:
        super().__init__(boxes, None)
        self.start = start
        self.width = width

    def startWidth(self) -> float:
        return self.edges["f"].startWidth()

    def margin(self) -> float:
        return self.edges["f"].margin()

    def __call__(self, length, **kw):
        t = self.settings_thickness
        rest = length - self.start - self.width
        self.edges["f"](self.start)
        # a right turn heads out of the part
        self.corner(-90)
        self.edge(t)
        self.corner(90)
        self.edge(self.width)
        self.corner(90)
        self.edge(t)
        self.corner(-90)
        self.edges["f"](rest)

    @property
    def settings_thickness(self):
        return self.boxes.thickness


class CigarBoxGuitar(Boxes):
    """Cigar Box Guitar body for a through-neck"""

    ui_group = "Misc"

    description = """
Laser cut body of a **through-neck cigar box guitar**: an open finger jointed
tray (two side walls, two end walls, back) plus a flat top (soundboard) and an
optional fret marking template.

#### Coordinates and parts
* `x` is the length of the box along the neck, `y` the width across the neck,
  `h` the depth. Without `outside` these are inner dimensions. With
  `outside` x/y are the outer size of the tray (top overhang not included)
  and h is the total height of the body **including the back and the top
  plate**.
* The neck (default a 1x2 board, 19.05 x 38.1 mm) runs through U-notches that
  are open at the top of both end walls. Notch width =
  `neck_width + 2*neck_clearance`, notch depth =
  `neck_thickness + neck_drop + neck_clearance`.
* `top_joint` = `glued` (default): all walls have a flat top edge, the top
  plate is glued onto the walls and onto the neck. It is larger than the
  tray by `top_overhang` on all sides. Cleaner look, allows an overhang.
* `top_joint` = `fingers`: the top plate is finger jointed into all four
  walls like the back. Over each neck notch the plate has a solid tab that
  fills the top of the notch and rests on the neck, so the notch is one
  plate thickness deeper (measured from the top edge of the wall). The parts
  self-align during glue-up, but the finger ends show on the top and no
  overhang is possible.
* The end walls are drawn **as seen from the outside** (labels tell which is
  which). This matters only for `neck_offset != 0` and for the jack hole.
  A positive `neck_offset` moves the neck towards the upper edge of the top
  plate drawing (headstock on the left).

#### Top plate
* Sound holes (`soundhole_style`): `none`, `round` (one hole centred in the
  wider free area beside the neck), `two_round` (one on each side of the
  neck), `f_holes` (simple stylised approximation, length 2 x diameter),
  `true_f_holes` (calligraphic violin / archtop style f-holes: one bold
  S-stroke with a round ball at each end and two small spurs in the middle,
  3.5 x diameter long, upper balls towards the neck)
  or `slots` (rounded slots, 1.6 x diameter long). `soundhole_diameter` is the size reference for
  all styles. Holes keep 5 mm away from the neck and the walls. **If they do
  not fit, an error is raised** (nothing is silently shrunk) - reduce the
  diameter or change the position. Sound holes must not lie under the
  bridge line either (error).
* `soundhole_spread` moves paired holes (`two_round`, `f_holes`,
  `true_f_holes`, `slots`) further away from the neck: each hole's lateral
  offset grows by this value, the gap between them by twice the value.
  Negative values are rejected (at 0 the holes already sit at the 5 mm neck
  margin); holes pushed into the side walls raise an error. It is ignored
  for the single `round` hole, which is already centred in the free area.
* `top_marks` controls the etching on the (visible) top: `minimal` (default)
  etches only short ticks at the plate edges for the bridge saddle line and
  the neck edges, `all` etches the full bridge line plus the dashed neck
  outline and centre line, `none` etches nothing. No text goes on the top.
* `bridge_position` is measured from the inner face of the tail wall to the
  saddle line (0 = 25% of the inner length). It is clamped to stay at least
  10 mm away from the end walls; the back panel label shows the value used.

#### Nut position
The nut has to sit `scale_length - (distance headstock outer face -> bridge)`
in front of the headstock end of the box. This value is etched on the fret
template (next to the nut) and on the back panel.

#### Fret template
A strip `neck_width` wide. Its left (cut) end is the nut; fret lines at
12-TET positions are etched with their numbers. The strip ends 10 mm behind
the last fret but never reaches beyond the edge of the top plate: frets that
would lie over the body are left out (this is noted on the strip).
The strip is split into pieces no longer than `max_strip_length` (and into at
least `fret_template_pieces` pieces), in the middle between two frets close
to even divisions; matching letters and centre marks are etched on both sides
of each joint. The pieces are stacked in a row below the box parts.

#### Assembly
1. Glue the four walls and the back together (finger joints).
2. Drop the neck into the notches; with `tail_notch` off the neck ends on a
   tail block inside the box.
3. Mount the 1/4" jack in the tail wall hole before closing the box.
4. Glue the top on the walls and the neck, aligning the etched neck marks
   (with `top_joint=fingers` the fingers and tabs locate it).
"""

    def __init__(self) -> None:
        Boxes.__init__(self)
        self.addSettingsArgs(edges.FingerJointSettings)
        self.buildArgParser(x=230, y=180, h=75, outside=False)
        add = self.argparser.add_argument
        add("--neck_width", action="store", type=float, default=38.1,
            help="width of the neck in mm (1.5\" = 38.1 mm for a 1x2 board)")
        add("--neck_thickness", action="store", type=float, default=19.05,
            help="thickness of the neck in mm (0.75\" = 19.05 mm for a 1x2 board)")
        add("--neck_clearance", action="store", type=float, default=0.1,
            help="extra gap per side of the neck notches in mm (burn correction is applied separately)")
        add("--neck_drop", action="store", type=float, default=0.0,
            help="how far the top face of the neck sits below the top of the walls in mm")
        add("--neck_offset", action="store", type=float, default=0.0,
            help="lateral offset of the neck from the centre line in mm (positive = towards the upper edge of the top plate drawing)")
        add("--tail_notch", action="store", type=boolarg, default=True,
            help="cut a notch into the tail wall too (off: neck ends on a tail block inside the box)")
        add("--bottom", action="store", type=boolarg, default=True,
            help="generate the back panel (off: walls get a plain bottom edge)")
        add("--top_joint", action="store", type=str, default="glued",
            choices=["glued", "fingers"],
            help="how the top attaches: glued = flat on top of the walls (cleaner look, allows an overhang); fingers = finger jointed into the walls like the back (self-aligning, no overhang)")
        add("--top_overhang", action="store", type=float, default=0.0,
            help="how far the top plate overhangs the walls on every side in mm (glued top only)")
        add("--soundhole_style", action="store", type=str, default="two_round",
            choices=["none", "round", "two_round", "f_holes", "true_f_holes", "slots"],
            help="style of the sound hole(s) in the top: f_holes = simple stylised f-holes, true_f_holes = calligraphic violin/archtop f-holes (S-stroke with end balls and middle spurs)")
        add("--soundhole_diameter", action="store", type=float, default=35.0,
            help="diameter of round sound holes in mm, size reference for the other styles (an error is raised if they do not fit)")
        add("--soundhole_position", action="store", type=float, default=0.3,
            help="position of the sound hole centre as fraction of the inner length from the headstock end")
        add("--soundhole_spread", action="store", type=float, default=0.0,
            help="extra lateral distance in mm added to each hole of a pair (two_round, f_holes, true_f_holes, slots) on top of the 5 mm neck margin; the gap between the pair grows by twice this value. Must not be negative (the holes already sit at the minimum neck margin). Ignored for round and none")
        add("--bridge_position", action="store", type=float, default=0.0,
            help="distance of the bridge saddle line from the inner face of the tail wall in mm (0 = a quarter of the inner box length)")
        add("--scale_length", action="store", type=float, default=635.0,
            help="scale length (nut to saddle) in mm (25\" = 635 mm)")
        add("--top_marks", action="store", type=str, default="minimal",
            choices=["none", "minimal", "all"],
            help="etching on the top: none; minimal = short ticks at the plate edges for bridge line and neck edges; all = full bridge line, neck outline and centre line")
        add("--fret_template", action="store", type=boolarg, default=True,
            help="generate a fret marking template strip")
        add("--frets", action="store", type=int, default=17,
            help="number of frets on the template")
        add("--fret_template_pieces", action="store", type=int, default=1,
            help="split the fret template into at least this many pieces")
        add("--max_strip_length", action="store", type=float, default=400.0,
            help="maximum length of one fret template piece in mm; longer strips are split automatically")
        add("--jack_hole", action="store", type=boolarg, default=True,
            help="hole for a 1/4\" output jack in the tail wall, beside the neck")
        add("--jack_diameter", action="store", type=float, default=9.5,
            help="diameter of the jack hole in mm")
        add("--info_label", action="store", type=boolarg, default=True,
            help="engrave the key dimensions onto the back panel")

    # ------------------------------------------------------------------
    # helpers

    def _etch_line(self, x1, y1, x2, y2):
        self.ctx.stroke()
        with self.saved_context():
            self.set_source_color(Color.ETCHING)
            self.ctx.move_to(x1, y1)
            self.ctx.line_to(x2, y2)
            self.ctx.stroke()
        self.ctx.move_to(0, 0)

    def _etch_dashed(self, x1, y1, x2, y2, dash=6.0, gap=4.0):
        length = math.hypot(x2 - x1, y2 - y1)
        if length <= 0:
            return
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        pos = 0.0
        while pos < length:
            end = min(pos + dash, length)
            self._etch_line(x1 + ux * pos, y1 + uy * pos,
                            x1 + ux * end, y1 + uy * end)
            pos += dash + gap

    def _etch_text(self, text, x, y, angle=0, fontsize=4.0, align="middle center"):
        self.text(text, x, y, angle, fontsize=fontsize, align=align,
                  color=Color.ETCHING)

    def _closed_path(self, points, color=Color.INNER_CUT):
        self.ctx.stroke()
        with self.saved_context():
            self.set_source_color(color)
            self.ctx.move_to(*points[0])
            for p in points[1:]:
                self.ctx.line_to(*p)
            self.ctx.line_to(*points[0])
            self.ctx.stroke()
        self.ctx.move_to(0, 0)

    def f_hole(self, cx, cy, length, side):
        """Approximated f-hole centred at (cx, cy), lengthwise along x.

        side = +1 / -1: which side of the neck the hole is on. The end of the
        hole towards the headstock (smaller x) is closer to the neck.
        """
        A = self.f_amplitude
        re = self.f_eye_r - self.burn
        hb = self.f_body_hw - self.burn
        k = 0.1
        n = 60

        def centre(s):
            return ((s - 0.5) * length, side * -A * math.cos(math.pi * s))

        def tangent(s):
            dx = length
            dy = side * A * math.pi * math.sin(math.pi * s)
            l = math.hypot(dx, dy)
            return dx / l, dy / l

        def hw(s):
            return hb + (re - hb) * (math.exp(-(s / k) ** 2) +
                                     math.exp(-((1 - s) / k) ** 2))

        left, right = [], []
        for i in range(n + 1):
            s = i / n
            (px, py), (tx, ty), w = centre(s), tangent(s), hw(s)
            nx, ny = -ty, tx
            left.append((cx + px + nx * w, cy + py + ny * w))
            right.append((cx + px - nx * w, cy + py - ny * w))

        def cap(s, start_angle):
            px, py = centre(s)
            w = hw(s)
            pts = []
            for j in range(1, 24):
                a = start_angle - math.pi * j / 24
                pts.append((cx + px + w * math.cos(a), cy + py + w * math.sin(a)))
            return pts

        # left side head->tail, cap around the tail end (normal points +y at
        # the ends as the tangent is along +x there), right side back, cap
        # around the head end
        pts = left + cap(1.0, math.pi / 2) + right[::-1] + cap(0.0, -math.pi / 2)
        self._closed_path(pts)

    def true_f_points(self, hole):
        """Cut outline of a true_f_holes hole in inner box coordinates.

        hole = ("true_f", X, w, ex, ey, side, scale). The outline is scaled,
        centred on (X, w), mirrored for side = -1 (so the S curves the other
        way and the upper eye still points at the neck) and shrunk by the
        burn correction.
        """
        _, X, w, _, _, side, k = hole
        poly = true_f_outline()
        u0, v0, u1, v1 = poly.bounds
        uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
        pts = [(X + (u - uc) * k, w + side * (v - vc) * k)
               for u, v in poly.exterior.coords[:-1]]
        poly = Polygon(pts)
        if self.burn > 0:
            poly = poly.buffer(-self.burn, 8)
            if poly.geom_type != "Polygon" or poly.is_empty:
                raise ValueError(
                    "true_f_holes sound holes are too small for the burn "
                    "correction. Increase soundhole_diameter.")
        return list(poly.exterior.coords)[:-1]

    # ------------------------------------------------------------------
    # geometry

    def _compute(self):
        t = self.thickness
        x, y, h = self.x, self.y, self.h

        for name in ("x", "y", "h", "thickness", "neck_width", "neck_thickness",
                     "neck_clearance", "neck_drop", "neck_offset",
                     "top_overhang", "bridge_position", "scale_length",
                     "soundhole_diameter", "soundhole_position", "soundhole_spread",
                     "jack_diameter", "max_strip_length"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be a finite number")
        for name in ("x", "y", "h", "neck_width", "neck_thickness",
                     "scale_length", "soundhole_diameter"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than 0")
        for name in ("neck_clearance", "neck_drop", "top_overhang",
                     "bridge_position", "soundhole_spread"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        if self.jack_hole and self.jack_diameter <= 0:
            raise ValueError("jack_diameter must be greater than 0")
        if self.fret_template:
            if self.frets < 1:
                raise ValueError("frets must be at least 1")
            if self.fret_template_pieces < 1:
                raise ValueError("fret_template_pieces must be at least 1")
        if self.fret_template and self.max_strip_length <= 0:
            raise ValueError("max_strip_length must be greater than 0")
        if not 0 < self.soundhole_position < 1:
            raise ValueError("soundhole_position must be between 0 and 1 (exclusive)")
        if self.top_joint == "fingers" and self.top_overhang > 0:
            raise ValueError(
                "top_overhang is not possible with top_joint=fingers: the top plate "
                "is jointed into the walls. Set top_overhang to 0 or use "
                "top_joint=glued.")

        if self.outside:
            x = self.adjustSize(x)
            y = self.adjustSize(y)
            # h includes the back (if any) and the top plate
            h = self.adjustSize(h, "F" if self.bottom else False, True)
            if min(x, y, h) <= 0:
                raise ValueError("outer dimensions are too small for the material thickness")
        self.ix, self.iy, self.ih = x, y, h

        # --- neck / notches
        self.notch_w = self.neck_width + 2 * self.neck_clearance
        self.notch_d = self.neck_thickness + self.neck_drop + self.neck_clearance
        if self.notch_w + 2 * t > y:
            raise ValueError(
                f"Neck too wide: the notch ({self.notch_w:.1f} mm) plus "
                f"{t:.1f} mm of wall material on each side needs an inner box "
                f"width (y) of at least {self.notch_w + 2 * t:.1f} mm, but y is {y:.1f} mm")
        self.neck_c = y / 2 + self.neck_offset  # across the box, plan view
        lo = self.neck_c - self.notch_w / 2
        hi = self.neck_c + self.notch_w / 2
        if lo < t or hi > y - t:
            raise ValueError(
                f"neck_offset {self.neck_offset:.1f} mm moves the neck notch into the "
                f"side walls; with this box width the offset must be within "
                f"+/-{max(0.0, (y - self.notch_w) / 2 - t):.1f} mm")
        if self.notch_d > h - t:
            raise ValueError(
                f"Neck too thick for the box: the notch depth (neck_thickness + "
                f"neck_drop + clearance = {self.notch_d:.1f} mm) must leave at least "
                f"{t:.1f} mm of wall below it, so the inner depth h must be at least "
                f"{self.notch_d + t:.1f} mm, but it is {h:.1f} mm")

        # --- bridge / scale
        bp = self.bridge_position or 0.25 * x
        bmin, bmax = 10.0, x - 10.0
        self.bridge_clamped = False
        if bmax < bmin:
            raise ValueError("box is too short (x) for a bridge")
        if bp < bmin or bp > bmax:
            bp = min(max(bp, bmin), bmax)
            self.bridge_clamped = True
        self.bridge = bp
        self.bridge_x = x - bp  # from headstock inner face
        head_to_bridge = t + self.bridge_x  # from headstock outer face
        self.nut_dist = self.scale_length - head_to_bridge
        if self.nut_dist <= self.top_overhang:
            raise ValueError(
                f"scale_length {self.scale_length:.1f} mm is too short: the bridge is "
                f"{head_to_bridge:.1f} mm from the headstock end of the box, so the nut "
                f"would be on the body. Increase scale_length or bridge_position.")

        # --- sound holes: list of (kind, X, w, extra)
        self.holes = self._soundholes(x, y)

        # --- jack
        self.jack = None
        if self.jack_hole:
            r = self.jack_diameter / 2
            # tail wall outside view: u == w (plan view)
            left = (0.0, lo)
            right = (hi, y)
            a, b = right if (right[1] - right[0]) >= (left[1] - left[0]) else left
            if b - a < 2 * r + 2 * HOLE_MARGIN:
                raise ValueError(
                    f"jack hole (d={self.jack_diameter:.1f} mm) does not fit beside the "
                    f"neck notch: only {b - a:.1f} mm of tail wall width left")
            if h < 2 * r + 2 * HOLE_MARGIN:
                raise ValueError("jack hole does not fit into the wall height")
            self.jack = ((a + b) / 2, h / 2)

    def _soundholes(self, x, y):
        style = self.soundhole_style
        D = self.soundhole_diameter
        m = HOLE_MARGIN
        X = self.soundhole_position * x
        nc, nw = self.neck_c, self.neck_width
        # extra lateral distance of paired holes (ignored for "round")
        spread = self.soundhole_spread
        holes = []
        if style == "none":
            return holes
        if style == "round":
            r = D / 2
            below = (m, nc - nw / 2 - m)
            above = (nc + nw / 2 + m, y - m)
            a, b = above if above[1] - above[0] >= below[1] - below[0] else below
            if b - a < D:
                raise ValueError(
                    f"round sound hole (d={D:.1f} mm) does not fit beside the neck: "
                    f"only {max(0.0, b - a):.1f} mm free between neck and wall "
                    f"(incl. {m:.0f} mm margins). Reduce soundhole_diameter.")
            holes.append(("round", X, (a + b) / 2, r, r))
        elif style == "two_round":
            r = D / 2
            off = nw / 2 + r + m + spread
            for s in (1, -1):
                holes.append(("round", X, nc + s * off, r, r))
        elif style == "slots":
            L, W = 1.6 * D, 0.4 * D
            off = nw / 2 + m + W / 2 + spread
            for s in (1, -1):
                holes.append(("slot", X, nc + s * off, L / 2, W / 2))
        elif style == "f_holes":
            L = 2.0 * D
            self.f_amplitude = 0.08 * L
            self.f_eye_r = 0.13 * D
            self.f_body_hw = 0.06 * D
            half_w = self.f_amplitude + self.f_eye_r
            off = nw / 2 + m + half_w + spread
            for s in (1, -1):
                holes.append(("f", X, nc + s * off, L / 2 + self.f_eye_r, half_w, s, L))
        elif style == "true_f_holes":
            L = TRUE_F_LENGTH * D
            u0, v0, u1, v1 = true_f_outline().bounds
            k = L / (u1 - u0)
            half_w = (v1 - v0) * k / 2
            off = nw / 2 + m + half_w + spread
            for s in (1, -1):
                holes.append(("true_f", X, nc + s * off, L / 2, half_w, s, k))
        for hole in holes:
            _, hx, hw_, ex, ey = hole[:5]
            if hx - ex < m or hx + ex > x - m or hw_ - ey < m or hw_ + ey > y - m:
                if spread and style != "round" and not (hx - ex < m or hx + ex > x - m):
                    over = max(max(m - (h[2] - h[4]), (h[2] + h[4]) - (y - m))
                               for h in holes)
                    raise ValueError(
                        f"{style} sound holes (size {D:.1f} mm) pushed out by "
                        f"soundhole_spread={spread:.1f} mm run into the side walls "
                        f"({m:.0f} mm margin). Reduce soundhole_spread (at most "
                        f"{max(0.0, spread - over):.1f} mm fits here) or "
                        f"soundhole_diameter.")
                raise ValueError(
                    f"{style} sound holes (size {D:.1f} mm) do not fit between the neck "
                    f"and the walls with {m:.0f} mm margin at soundhole_position "
                    f"{self.soundhole_position}. Reduce soundhole_diameter, move them or "
                    f"use a bigger box.")
            if hx - ex - 1.0 <= self.bridge_x <= hx + ex + 1.0:
                raise ValueError(
                    f"{style} sound hole (spanning {hx - ex:.1f} to {hx + ex:.1f} mm from "
                    f"the headstock inner wall) overlaps the bridge line at "
                    f"{self.bridge_x:.1f} mm ({self.bridge:.1f} mm from the tail inner "
                    f"wall). Move the sound holes (soundhole_position), make them "
                    f"smaller or change bridge_position.")
        return holes

    # ------------------------------------------------------------------
    # callbacks

    def jack_cb(self):
        if self.jack:
            self.hole(self.jack[0], self.jack[1], d=self.jack_diameter)

    def top_cb(self):
        x, y, t = self.ix, self.iy, self.thickness
        fingers = self.top_joint == "fingers"
        # o: offset of the inner box corner from the callback origin. With
        # fingers the plate is drawn at inner size (fingers protrude), so the
        # callback origin already is the inner corner.
        o = 0.0 if fingers else t + self.top_overhang
        W = x + 2 * o
        nc, nw = self.neck_c, self.neck_width

        for hole in self.holes:
            kind, X, w = hole[:3]
            px, py = o + X, o + w
            if kind == "round":
                self.hole(px, py, r=hole[3])
            elif kind == "slot":
                self.rectangularHole(px, py, 2 * hole[3], 2 * hole[4], r=hole[4])
            elif kind == "f":
                self.f_hole(px, py, hole[6], hole[5])
            elif kind == "true_f":
                self._closed_path([(o + u, o + v) for u, v in self.true_f_points(hole)])

        H = y + 2 * o
        bx = o + self.bridge_x
        neck_edges = (o + nc - nw / 2, o + nc + nw / 2)
        if fingers:
            self._top_marks_fingers(bx, neck_edges)
        elif self.top_marks == "minimal":
            # short ticks at the plate edges only (mostly over the wall tops)
            tick = max(5.0, o + 3.0)
            self._etch_line(bx, 0, bx, tick)
            self._etch_line(bx, H - tick, bx, H)
            for e in neck_edges:
                self._etch_line(0, e, tick, e)
                if self.tail_notch:
                    self._etch_line(W - tick, e, W, e)
        elif self.top_marks == "all":
            # bridge saddle line
            half = nw / 2 + 15
            self._etch_line(bx, o + max(0.0, nc - half), bx, o + min(y, nc + half))
            # neck outline and centre line
            end = W if self.tail_notch else o + x
            for e in neck_edges:
                self._etch_dashed(0, e, end, e, dash=3, gap=3)
            self._etch_dashed(0, o + nc, end, o + nc, dash=8, gap=4)

    def _top_marks_fingers(self, bx, neck_edges):
        """top_marks for a finger jointed top (inner coordinates)."""
        x, y, t = self.ix, self.iy, self.thickness
        nc, nw = self.neck_c, self.neck_width
        tail_end = x + t if self.tail_notch else x
        if self.top_marks == "minimal":
            # bridge ticks just inside the finger joints of the long edges,
            # neck edge ticks across the solid tabs over the notches
            tick = 4.0
            self._etch_line(bx, 0, bx, tick)
            self._etch_line(bx, y - tick, bx, y)
            for e in neck_edges:
                self._etch_line(-t, e, tick, e)
                if self.tail_notch:
                    self._etch_line(x - tick, e, tail_end, e)
        elif self.top_marks == "all":
            half = nw / 2 + 15
            self._etch_line(bx, max(0.0, nc - half), bx, min(y, nc + half))
            for e in neck_edges:
                self._etch_dashed(-t, e, tail_end, e, dash=3, gap=3)
            self._etch_dashed(-t, nc, tail_end, nc, dash=8, gap=4)

    def bottom_cb(self):
        if not self.info_label:
            return
        x, y = self.ix, self.iy
        txt = (f"Cigar box guitar - inner {x:.1f} x {y:.1f} x {self.ih:.1f} mm\n"
               f"neck {self.neck_width:.2f} x {self.neck_thickness:.2f} mm, "
               f"scale {self.scale_length:.1f} mm\n"
               f"nut {self.nut_dist:.1f} mm in front of headstock end\n"
               f"bridge {self.bridge:.1f} mm from inner tail wall")
        fs = max(2.0, min(4.0, y / 30, x / 70))
        self._etch_text(txt, x / 2, y * 0.7, fontsize=fs)

    # ------------------------------------------------------------------
    # fret template

    def _fret_layout(self):
        L = self.scale_length
        frets = [L - L / 2 ** (n / 12) for n in range(1, self.frets + 1)]
        body = self.nut_dist - self.top_overhang  # top plate edge from nut
        usable = [d for d in frets if d <= body - 3]
        if not usable:
            raise ValueError("no fret fits in front of the body; check scale_length")
        length = min(usable[-1] + FRET_MARGIN, body)
        mids = [(a + b) / 2 for a, b in zip(usable, usable[1:])]
        if length - usable[-1] > 6:
            mids.append((usable[-1] + length) / 2)
        if self.fret_template_pieces - 1 > len(mids):
            raise ValueError(
                f"fret_template_pieces={self.fret_template_pieces} is too many "
                f"for {len(usable)} frets")
        maxlen = self.max_strip_length
        pieces = max(self.fret_template_pieces, math.ceil(length / maxlen - 1e-9))
        while True:
            if pieces - 1 > len(mids):
                raise ValueError(
                    f"max_strip_length={maxlen:.1f} mm is too short: the fret template "
                    f"cannot be split between frets into pieces that short")
            bounds = self._split(length, mids, pieces)
            if max(b - a for a, b in zip(bounds, bounds[1:])) <= maxlen + 1e-9:
                return usable, length, bounds
            pieces += 1

    @staticmethod
    def _split(length, mids, pieces):
        """Choose pieces-1 cut positions from mids close to even divisions."""
        cuts = []
        last = 0.0
        for k in range(1, pieces):
            target = k * length / pieces
            cand = [c for c in mids if c > last + 1e-6]
            # leave enough candidates for the remaining cuts
            cand = cand[:len(cand) - (pieces - 1 - k)]
            c = min(cand, key=lambda c: abs(c - target))
            cuts.append(c)
            last = c
        return [0.0] + cuts + [length]

    def fret_piece_cb(self, idx, start, end, frets, total):
        nw = self.neck_width
        fs = min(3.5, nw / 8)
        for n, d in enumerate(frets, 1):
            if start < d < end:
                p = d - start
                self._etch_line(p, 0, p, nw)
                self._etch_text(str(n), p - 0.8, 1.5, fontsize=fs,
                                align="bottom right")
        if idx == 0:
            self._etch_text("NUT", 2.5, nw / 2, angle=90, fontsize=fs)
            info = (f"scale {self.scale_length:.1f} mm\n"
                    f"nut {self.nut_dist:.1f} mm\nin front of box")
            if len(frets) < self.frets:
                info += f"\nfrets {len(frets) + 1}+ over body"
            first = frets[0] if frets else end
            self._etch_text(info, min(first, end - start) / 2 + 2, nw * 0.62,
                            fontsize=min(fs, 2.5))
        # registration marks at the joints
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        lng = end - start
        if idx > 0:
            ch = letters[(idx - 1) % 26]
            self._etch_line(0, nw / 2, 4, nw / 2)
            self._etch_text(ch, 2.5, nw / 2 + 4, fontsize=fs)
        if idx < total - 1:
            ch = letters[idx % 26]
            self._etch_line(lng - 4, nw / 2, lng, nw / 2)
            self._etch_text(ch, lng - 2.5, nw / 2 + 4, fontsize=fs)

    # ------------------------------------------------------------------

    def render(self):
        self._compute()
        x, y, h = self.ix, self.iy, self.ih
        t = self.thickness
        ov = self.top_overhang

        b = "F" if self.bottom else "e"

        # top edges of the end walls (drawn from right to left as seen from
        # outside, so the start of the notch is measured from the right)
        fingers = self.top_joint == "fingers"

        def notch(uc):
            if fingers:
                # the top plate's thickness sits inside the wall height, the
                # neck top stays flush with the underside of the top
                return FingerNotchEdge(self, y - uc - self.notch_w / 2,
                                       self.notch_w, self.notch_d + t)
            return NeckNotchEdge(self, y - uc - self.notch_w / 2,
                                 self.notch_w, self.notch_d)

        # outside views: headstock wall has the plan "w" axis pointing left,
        # tail wall has it pointing right
        plain_top = "F" if fingers else "e"
        head_top = notch(y - self.neck_c)
        tail_top = notch(self.neck_c) if self.tail_notch else plain_top

        side_edges = [b, "F", plain_top, "F"]

        # bottom: fret template pieces. They are packed in rows no wider than
        # the box parts above them (i.e. stacked when they do not fit side by
        # side), so the sheet stays compact.
        W, H = x + 2 * (t + ov), y + 2 * (t + ov)
        sp = self.spacing
        parts_width = (max(x, y) + 2 * t + sp) + (max(W, x + 2 * t) + sp)
        if self.fret_template:
            frets, length, bounds = self._fret_layout()
            total = len(bounds) - 1
            rows, row, used = [], [], 0.0
            for i in range(total):
                w = bounds[i + 1] - bounds[i] + sp
                if row and used + w > parts_width:
                    rows.append(row)
                    row, used = [], 0.0
                row.append(i)
                used += w
            rows.append(row)
            for row in reversed(rows):  # first piece ends up top left
                with self.saved_context():
                    for i in row:
                        s, e = bounds[i], bounds[i + 1]
                        self.rectangularWall(
                            e - s, self.neck_width, "eeee",
                            callback=[lambda i=i, s=s, e=e:
                                      self.fret_piece_cb(i, s, e, frets, total)],
                            move="right",
                            label=f"Fret template {i + 1}/{total}")
                self.rectangularWall(10, self.neck_width, "eeee", move="up only")

        # above it, column 1: walls
        with self.saved_context():
            self.rectangularWall(x, h, side_edges, move="up", label="Side wall")
            self.rectangularWall(x, h, side_edges, move="up", label="Side wall")
            self.rectangularWall(y, h, [b, "f", head_top, "f"], move="up",
                                 label="Headstock end wall\n(outside view)")
            self.rectangularWall(y, h, [b, "f", tail_top, "f"],
                                 callback=[self.jack_cb], move="up",
                                 label="Tail end wall\n(outside view)")
        if x >= y:
            self.rectangularWall(x, h, side_edges, move="right only")
        else:
            self.rectangularWall(y, h, [b, "f", plain_top, "f"], move="right only")

        # column 2: back and top
        with self.saved_context():
            if self.bottom:
                self.rectangularWall(x, y, "ffff", callback=[self.bottom_cb],
                                     move="up", label="Back (outside)")
            if fingers:
                lo = self.neck_c - self.notch_w / 2
                hi = self.neck_c + self.notch_w / 2
                # edge 1 (tail end) runs along +w, edge 3 (headstock) along -w
                tail_e = (FingerTabEdge(self, lo, self.notch_w)
                          if self.tail_notch else "f")
                head_e = FingerTabEdge(self, y - hi, self.notch_w)
                self.rectangularWall(x, y, ["f", tail_e, "f", head_e],
                                     callback=[self.top_cb], move="up",
                                     label="Top (soundboard)")
            else:
                self.rectangularWall(W, H, "eeee", callback=[self.top_cb],
                                     move="up", label="Top (soundboard)")
        if fingers:
            self.rectangularWall(x, y, "ffff", move="right only")
        else:
            self.rectangularWall(W, H, "eeee", move="right only")
