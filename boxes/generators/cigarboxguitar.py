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


@lru_cache(maxsize=1)
def true_f_outline():
    """Outline of a violin style f-hole as one closed polygon.

    Unit coordinates: u runs along the hole from the upper (headstock side)
    end at about 0 to the lower end at about 1, v is across it, positive =
    away from the neck. The polygon is not centred; use its bounds.

    Construction (all curves are cubic Beziers, sampled into points):

    * the stem is a lens around an S-shaped centre line, pointed at both ends
      (the wing tips) and widest in the middle, where a small V-shaped nick
      is cut into each side;
    * the upper eye (closer to the neck) and the lower eye (away from the
      neck) are circles joined to the stem by a narrow neck that peels off
      the stem edge, leaving the pointed wooden "wing" between neck and stem
      tip. Upper end: eye on the inner side; lower end: eye on the outer side.

    The contour runs clockwise: outer stem edge from the upper tip to the
    lower neck, around the lower eye, to the lower tip, inner stem edge back
    to the upper neck, around the upper eye, back to the upper tip.
    """
    st = ((0.03, 0.018), (0.33, 0.12), (0.62, -0.08), (0.97, 0.03))
    hmax, pw = 0.04, 0.9            # stem half width, end sharpness
    tj, ts = 0.16, 0.09             # neck leaves / rejoins the stem at t
    beta = math.radians(50)         # angle of the wooden wing tip
    upper = ((0.05, -0.052), 0.038, 0.30)   # eye centre, radius, half angle
    lower = ((0.95, 0.098), 0.045, 0.28)    # of the neck at the eye
    k1, k2 = 0.065, 0.035           # Bezier handle lengths of the necks
    nick_w, nick_d = 0.01, 0.014    # nick half width (in t) and depth

    def C(t):
        s = 1 - t
        return tuple(s ** 3 * st[0][i] + 3 * s * s * t * st[1][i]
                     + 3 * s * t * t * st[2][i] + t ** 3 * st[3][i] for i in (0, 1))

    def T(t):
        s = 1 - t
        d = [3 * s * s * (st[1][i] - st[0][i]) + 6 * s * t * (st[2][i] - st[1][i])
             + 3 * t * t * (st[3][i] - st[2][i]) for i in (0, 1)]
        l = math.hypot(*d)
        return d[0] / l, d[1] / l

    def edge(t, side, extra=0.0):  # side +1 = outer, -1 = inner
        (x, y), (tx, ty) = C(t), T(t)
        w = (hmax * math.sin(math.pi * t) ** pw + extra) * side
        return x - ty * w, y + tx * w

    def run(t0, t1, side):
        n = max(2, int(abs(t1 - t0) * 300))
        return [edge(t0 + (t1 - t0) * i / n, side) for i in range(1, n + 1)]

    def add(a, b, k=1.0):
        return a[0] + k * b[0], a[1] + k * b[1]

    def eye(start, start_dir, end, end_dir, centre, r, delta):
        """Neck from the stem at start to the eye, clockwise round the eye
        (the long way), neck back to the stem at end."""
        cx, cy = centre
        phi = math.atan2((start[1] + end[1]) / 2 - cy, (start[0] + end[0]) / 2 - cx)
        a_in, a_out = phi - delta, phi + delta - 2 * math.pi
        p_in = (cx + r * math.cos(a_in), cy + r * math.sin(a_in))
        p_out = (cx + r * math.cos(a_out), cy + r * math.sin(a_out))
        # the necks meet the eye radially
        d_in = (-math.cos(a_in), -math.sin(a_in))
        d_out = (math.cos(a_out), math.sin(a_out))
        pts = _cubic(start, add(start, start_dir, k1), add(p_in, d_in, -0.6 * k1), p_in, 30)
        n = 72
        for i in range(1, n + 1):
            a = a_in + (a_out - a_in) * i / n
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        pts += _cubic(p_out, add(p_out, d_out, k2), add(end, end_dir, -0.6 * k2), end, 30)
        return pts

    def nick(side):
        return [edge(0.5 - side * nick_w, side), edge(0.5, side, nick_d),
                edge(0.5 + side * nick_w, side)]

    def neg(a):
        return -a[0], -a[1]

    pts = [edge(0.0, 1)]
    # outer edge with nick, lower eye (outer side), lower wing tip
    pts += run(0.0, 0.5 - nick_w, 1)[:-1] + nick(1) + run(0.5 + nick_w, 1 - tj, 1)
    t1 = T(1 - ts)
    n1 = (-t1[1], t1[0])
    arrive = (-n1[0] * math.cos(beta) - t1[0] * math.sin(beta),
              -n1[1] * math.cos(beta) - t1[1] * math.sin(beta))
    pts += eye(edge(1 - tj, 1), T(1 - tj), edge(1 - ts, 1), arrive, *lower)
    pts += run(1 - ts, 1.0, 1)
    # inner edge with nick, upper eye (inner side), back to the upper tip
    pts += run(1.0, 0.5 + nick_w, -1)[:-1] + nick(-1) + run(0.5 - nick_w, tj, -1)
    t1 = T(ts)
    n1 = (-t1[1], t1[0])
    arrive = (n1[0] * math.cos(beta) + t1[0] * math.sin(beta),
              n1[1] * math.cos(beta) + t1[1] * math.sin(beta))
    pts += eye(edge(tj, -1), neg(T(tj)), edge(ts, -1), arrive, *upper)
    pts += run(ts, 0.0, -1)[:-1]

    poly = Polygon(pts)
    # slightly round the sharp wing tips, nicks and the wing roots so the
    # laser does not burn the tips away
    r = 0.003
    poly = poly.buffer(-r, 16).buffer(2 * r, 16).buffer(-r, 16)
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
* All walls have a flat top edge, the top plate is glued onto the walls and
  onto the neck. It is larger than the tray by `top_overhang` on all sides.
* The end walls are drawn **as seen from the outside** (labels tell which is
  which). This matters only for `neck_offset != 0` and for the jack hole.
  A positive `neck_offset` moves the neck towards the upper edge of the top
  plate drawing (headstock on the left).

#### Top plate
* Sound holes (`soundhole_style`): `none`, `round` (one hole centred in the
  wider free area beside the neck), `two_round` (one on each side of the
  neck), `f_holes` (simple stylised approximation, length 2 x diameter),
  `true_f_holes` (violin / archtop style f-holes with round eyes, pointed
  wings and the two nicks, 3.5 x diameter long, upper eyes towards the neck)
  or `slots` (rounded slots, 1.6 x diameter long). `soundhole_diameter` is the size reference for
  all styles. Holes keep 5 mm away from the neck and the walls. **If they do
  not fit, an error is raised** (nothing is silently shrunk) - reduce the
  diameter or change the position. Sound holes must not lie under the
  bridge line either (error).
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
4. Glue the top on the walls and the neck, aligning the etched neck marks.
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
        add("--top_overhang", action="store", type=float, default=0.0,
            help="how far the top plate overhangs the walls on every side in mm")
        add("--soundhole_style", action="store", type=str, default="two_round",
            choices=["none", "round", "two_round", "f_holes", "true_f_holes", "slots"],
            help="style of the sound hole(s) in the top: f_holes = simple stylised f-holes, true_f_holes = violin style f-holes with eyes, wings and nicks")
        add("--soundhole_diameter", action="store", type=float, default=35.0,
            help="diameter of round sound holes in mm, size reference for the other styles (an error is raised if they do not fit)")
        add("--soundhole_position", action="store", type=float, default=0.3,
            help="position of the sound hole centre as fraction of the inner length from the headstock end")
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
                     "soundhole_diameter", "soundhole_position",
                     "jack_diameter", "max_strip_length"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be a finite number")
        for name in ("x", "y", "h", "neck_width", "neck_thickness",
                     "scale_length", "soundhole_diameter"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than 0")
        for name in ("neck_clearance", "neck_drop", "top_overhang",
                     "bridge_position"):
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
            off = nw / 2 + r + m
            for s in (1, -1):
                holes.append(("round", X, nc + s * off, r, r))
        elif style == "slots":
            L, W = 1.6 * D, 0.4 * D
            off = nw / 2 + m + W / 2
            for s in (1, -1):
                holes.append(("slot", X, nc + s * off, L / 2, W / 2))
        elif style == "f_holes":
            L = 2.0 * D
            self.f_amplitude = 0.08 * L
            self.f_eye_r = 0.13 * D
            self.f_body_hw = 0.06 * D
            half_w = self.f_amplitude + self.f_eye_r
            off = nw / 2 + m + half_w
            for s in (1, -1):
                holes.append(("f", X, nc + s * off, L / 2 + self.f_eye_r, half_w, s, L))
        elif style == "true_f_holes":
            L = TRUE_F_LENGTH * D
            u0, v0, u1, v1 = true_f_outline().bounds
            k = L / (u1 - u0)
            half_w = (v1 - v0) * k / 2
            off = nw / 2 + m + half_w
            for s in (1, -1):
                holes.append(("true_f", X, nc + s * off, L / 2, half_w, s, k))
        for hole in holes:
            _, hx, hw_, ex, ey = hole[:5]
            if hx - ex < m or hx + ex > x - m or hw_ - ey < m or hw_ + ey > y - m:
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
        o = t + self.top_overhang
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
        if self.top_marks == "minimal":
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
        def notch(uc):
            return NeckNotchEdge(self, y - uc - self.notch_w / 2,
                                 self.notch_w, self.notch_d)

        # outside views: headstock wall has the plan "w" axis pointing left,
        # tail wall has it pointing right
        head_top = notch(y - self.neck_c)
        tail_top = notch(self.neck_c) if self.tail_notch else "e"

        side_edges = [b, "F", "e", "F"]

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
            self.rectangularWall(y, h, [b, "f", "e", "f"], move="right only")

        # column 2: back and top
        with self.saved_context():
            if self.bottom:
                self.rectangularWall(x, y, "ffff", callback=[self.bottom_cb],
                                     move="up", label="Back (outside)")
            self.rectangularWall(W, H, "eeee", callback=[self.top_cb],
                                 move="up", label="Top (soundboard)")
        self.rectangularWall(W, H, "eeee", move="right only")
