"""Smoke and geometry tests for the CigarBoxGuitar generator."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
from lxml import etree

try:
    import boxes
except ImportError:
    sys.path.append(Path(__file__).resolve().parent.parent.__str__())
    import boxes

from shapely.geometry import Polygon

from boxes.generators.cigarboxguitar import CigarBoxGuitar, true_f_outline


def build(*args: str):
    box = CigarBoxGuitar()
    box.parseArgs(list(args))
    box.metadata["reproducible"] = True
    box.open()
    box.render()
    data = box.close().getvalue()
    return box, data


@pytest.mark.parametrize("args", [
    [],
    ["--soundhole_style=none"],
    ["--soundhole_style=round"],
    ["--soundhole_style=two_round"],
    ["--soundhole_style=f_holes"],
    ["--soundhole_style=true_f_holes"],
    ["--soundhole_style=slots"],
    ["--outside=1"],
    ["--neck_offset=10"],
    ["--neck_offset=-10", "--soundhole_style=round"],
    ["--neck_drop=3"],
    ["--tail_notch=0"],
    ["--bottom=0"],
    ["--fret_template=0", "--jack_hole=0", "--info_label=0", "--top_marks=none"],
    ["--fret_template_pieces=3"],
    ["--top_overhang=5", "--soundhole_style=f_holes"],
    ["--neck_width=88.9", "--neck_thickness=38.1"],  # 2x4 laid flat
    ["--scale_length=400", "--frets=24"],  # frets over the body are dropped
    ["--bridge_position=500", "--soundhole_position=0.6"],  # clamped
    ["--top_marks=none"],
    ["--top_marks=minimal"],
    ["--top_marks=all", "--tail_notch=0"],
    ["--max_strip_length=150"],
    ["--scale_length=900", "--frets=22"],
])
def test_variants_render_valid_svg(args, capsys):
    _, data = build(*args)
    etree.fromstring(data)
    out, err = capsys.readouterr()
    assert out == "" and err == ""


@pytest.mark.parametrize("args, message", [
    (["--neck_width=38.1", "--neck_thickness=88.9"], "Neck too thick"),
    (["--y=40"], "Neck too wide"),
    (["--neck_offset=80"], "neck_offset"),
    (["--x=100", "--y=60", "--h=30"], "sound holes"),
    (["--soundhole_diameter=80"], "sound holes"),
    (["--soundhole_style=round", "--y=90", "--soundhole_diameter=40"], "round sound hole"),
    (["--scale_length=150"], "scale_length"),
    (["--jack_diameter=80", "--soundhole_style=none"], "jack hole"),
    (["--fret_template_pieces=40"], "fret_template_pieces"),
    (["--soundhole_position=1.2"], "soundhole_position"),
    (["--soundhole_position=0.75"], "overlaps the bridge line"),
    (["--soundhole_style=slots", "--bridge_position=150"], "overlaps the bridge line"),
    (["--max_strip_length=10"], "max_strip_length"),
])
def test_errors(args, message):
    with pytest.raises(ValueError, match=message):
        build(*args)


def _end_wall_notches(svg: bytes, min_depth: float = 5.0):
    """Find open U-notches (H, V down, H, V up) at the top of a path.

    Only valid for burn=0 output, where the outlines consist of H/V moves.
    Returns (width, depth, notch_centre - path_centre) per notch found.
    Shallow notches (finger joint gaps, depth <= min_depth) are ignored.
    """
    root = etree.fromstring(svg)
    found = []
    for p in root.iter("{http://www.w3.org/2000/svg}path"):
        toks = re.findall(r"[MHVLZ]|-?\d+\.\d+", p.get("d"))
        x = y = 0.0
        pts = []
        i = 0
        while i < len(toks):
            c = toks[i]
            if c in "ML":
                x, y = float(toks[i + 1]), float(toks[i + 2]); i += 3
            elif c == "H":
                x = float(toks[i + 1]); i += 2
            elif c == "V":
                y = float(toks[i + 1]); i += 2
            else:
                i += 1
                continue
            pts.append((x, y))
        if len(pts) < 5:
            continue
        ys = [pt[1] for pt in pts]
        xs = [pt[0] for pt in pts]
        top = min(ys)  # SVG y points down: top edge has the smallest y
        for a, b, c, d in zip(pts, pts[1:], pts[2:], pts[3:]):
            if (abs(a[1] - top) < 1e-6 and a[0] == b[0] and b[1] > top
                    and abs(c[1] - b[1]) < 1e-6 and c[0] == d[0]
                    and abs(d[1] - top) < 1e-6 and b[1] - top > min_depth):
                found.append((abs(c[0] - b[0]), b[1] - top,
                              (b[0] + c[0]) / 2 - (min(xs) + max(xs)) / 2))
    return found


def test_notch_geometry_defaults():
    box, data = build("--burn=0")
    assert box.notch_w == pytest.approx(38.1 + 2 * 0.1)
    assert box.notch_d == pytest.approx(19.05 + 0 + 0.1)
    notches = _end_wall_notches(data)
    assert len(notches) == 2
    for w, d, off in notches:
        assert w == pytest.approx(38.3, abs=1e-3)
        assert d == pytest.approx(19.15, abs=1e-3)
        assert off == pytest.approx(0, abs=1e-3)


def test_notch_geometry_offset_and_drop():
    box, data = build("--burn=0", "--neck_offset=10", "--neck_drop=3",
                      "--neck_clearance=0.25")
    notches = _end_wall_notches(data)
    assert len(notches) == 2
    for w, d, _ in notches:
        assert w == pytest.approx(38.1 + 0.5, abs=1e-3)
        assert d == pytest.approx(19.05 + 3 + 0.25, abs=1e-3)
    # seen from outside the two end walls are mirror images
    assert sorted(round(o, 3) for _, _, o in notches) == [-10.0, 10.0]


def test_tail_notch_off():
    _, data = build("--burn=0", "--tail_notch=0")
    assert len(_end_wall_notches(data)) == 1


def test_nut_position():
    box, _ = build()
    # bridge 25 % of 230 from the tail; 3 mm wall at the headstock end
    assert box.bridge == pytest.approx(57.5)
    assert box.nut_dist == pytest.approx(635 - (3 + 230 - 57.5))


def test_fret_template_split():
    box, _ = build("--fret_template_pieces=3")
    frets, length, bounds = box._fret_layout()
    assert len(bounds) == 4 and bounds[0] == 0 and bounds[-1] == length
    # cuts never coincide with a fret line
    for cut in bounds[1:-1]:
        assert min(abs(cut - f) for f in frets) > 3
    assert frets[11] == pytest.approx(635 / 2)


@pytest.mark.parametrize("args", [[], ["--scale_length=900", "--frets=22"],
                                  ["--max_strip_length=150"],
                                  ["--fret_template_pieces=4"]])
def test_fret_strip_max_length(args):
    box, _ = build(*args)
    _, length, bounds = box._fret_layout()
    pieces = [b - a for a, b in zip(bounds, bounds[1:])]
    assert all(p <= box.max_strip_length + 1e-9 for p in pieces)
    assert len(pieces) >= box.fret_template_pieces
    assert sum(pieces) == pytest.approx(length)


def test_top_has_no_text():
    for marks in ("none", "minimal", "all"):
        box, data = build(f"--top_marks={marks}", "--labels=0",
                          "--info_label=0", "--fret_template=0")
        texts = [t.text or "" for t in etree.fromstring(data).iter(
            "{http://www.w3.org/2000/svg}text")]
        # only the reference rectangle text remains: nothing etched on the top
        assert not any("Nut" in t or "Bridge" in t or "nut" in t for t in texts)


def test_default_sheet_fits_typical_bed():
    _, data = build()
    root = etree.fromstring(data)
    _, _, w, h = map(float, root.get("viewBox").split())
    assert w <= 600 and h <= 600


# --- true_f_holes ---------------------------------------------------------

TRUE_F_SIZES = [
    [],
    ["--burn=0"],
    ["--x=300", "--y=220", "--soundhole_diameter=45"],
    ["--x=180", "--y=150", "--soundhole_diameter=25", "--soundhole_position=0.35"],
    ["--outside=1", "--neck_offset=8"],
    ["--neck_width=88.9", "--neck_thickness=38.1", "--y=250"],
    ["--top_overhang=5", "--burn=0.2"],
]


@pytest.mark.parametrize("args", TRUE_F_SIZES)
def test_true_f_holes_render(args, capsys):
    box, data = build("--soundhole_style=true_f_holes", *args)
    etree.fromstring(data)
    out, err = capsys.readouterr()
    assert out == "" and err == ""
    assert len(box.holes) == 2 and {h[5] for h in box.holes} == {1, -1}


def test_true_f_unit_outline_is_one_valid_closed_path():
    poly = true_f_outline()
    assert poly.geom_type == "Polygon" and poly.is_valid
    assert not poly.interiors
    u0, v0, u1, v1 = poly.bounds
    # long axis along u, slender
    assert 3 < (u1 - u0) / (v1 - v0) < 6


@pytest.mark.parametrize("args", TRUE_F_SIZES)
def test_true_f_outlines_valid_and_clear_of_neck(args):
    box, _ = build("--soundhole_style=true_f_holes", *args)
    lo = box.neck_c - box.neck_width / 2
    hi = box.neck_c + box.neck_width / 2
    outlines = []
    for hole in box.holes:
        pts = box.true_f_points(hole)
        poly = Polygon(pts)
        assert poly.is_valid and not poly.interiors and poly.area > 0
        # one closed outline: the drawn path returns to its start point
        assert len(pts) > 100
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        # >= 5 mm away from the neck and from the walls
        if hole[5] > 0:
            assert min(ys) >= hi + 5 - 1e-6
        else:
            assert max(ys) <= lo - 5 + 1e-6
        assert min(xs) >= 5 - 1e-6 and max(xs) <= box.ix - 5 + 1e-6
        assert min(ys) >= 5 - 1e-6 and max(ys) <= box.iy - 5 + 1e-6
        # long axis along the box length, about 3.5 x the diameter
        assert max(xs) - min(xs) == pytest.approx(
            3.5 * box.soundhole_diameter - 2 * box.burn, abs=0.5)
        assert max(xs) - min(xs) > 3 * (max(ys) - min(ys))
        outlines.append((hole, poly))
    # the two holes mirror each other across the neck centre line
    (h1, p1), (h2, p2) = outlines
    mirrored = Polygon([(x, 2 * box.neck_c - y) for x, y in p1.exterior.coords])
    assert mirrored.symmetric_difference(p2).area < 1e-6 * p2.area + 1e-6


def test_true_f_outline_in_svg_is_a_single_closed_path():
    _, data = build("--soundhole_style=true_f_holes", "--burn=0",
                    "--fret_template=0", "--jack_hole=0", "--info_label=0",
                    "--top_marks=none")
    root = etree.fromstring(data)
    long_paths = [p.get("d") for p in root.iter("{http://www.w3.org/2000/svg}path")
                  if p.get("d").count("L") > 100]
    assert len(long_paths) == 2
    for d in long_paths:
        assert d.count("M") == 1
        assert set(re.findall(r"[A-Za-z]", d)) <= set("MLHVZ")
        toks = re.findall(r"[MLHVZ]|-?\d+\.?\d*", d)
        pts, i, x, y = [], 0, 0.0, 0.0
        while i < len(toks):
            c = toks[i]
            if c in "ML":
                x, y = float(toks[i + 1]), float(toks[i + 2]); i += 3
            elif c == "H":
                x = float(toks[i + 1]); i += 2
            elif c == "V":
                y = float(toks[i + 1]); i += 2
            else:
                i += 1
                continue
            pts.append((x, y))
        assert pts[0] == pytest.approx(pts[-1], abs=1e-3)
        assert Polygon(pts).is_valid


@pytest.mark.parametrize("args, message", [
    (["--x=100", "--y=60", "--h=30"], "true_f_holes sound holes .* do not fit"),
    (["--y=110"], "do not fit"),
    (["--soundhole_diameter=70"], "do not fit"),
    (["--soundhole_position=0.65"], "overlaps the bridge line"),
    (["--soundhole_diameter=5", "--burn=0.3"], "too small for the burn"),
])
def test_true_f_holes_errors(args, message):
    with pytest.raises(ValueError, match=message):
        build("--soundhole_style=true_f_holes", *args)


# ----------------------------------------------------------------------
# top_joint=fingers: measure the mating of top plate and wall tops

SVG = "{http://www.w3.org/2000/svg}"


def _parts(svg: bytes):
    """[(label, outline polyline)] for every part (burn=0 output: H/V/M/L only)."""
    res = []
    for g in etree.fromstring(svg).iter(SVG + "g"):
        if not (g.get("id") or "").startswith("p-"):
            continue
        label = " ".join((t.text or "") for t in g.iter(SVG + "text"))
        for p in g.iter(SVG + "path"):
            if p.get("stroke") != "rgb(0,0,0)":
                continue
            toks = re.findall(r"[MHVLZ]|-?\d+\.\d+", p.get("d"))
            x = y = 0.0
            pts = []
            i = 0
            while i < len(toks):
                c = toks[i]
                if c in "ML":
                    x, y = float(toks[i + 1]), float(toks[i + 2]); i += 3
                elif c == "H":
                    x = float(toks[i + 1]); i += 2
                elif c == "V":
                    y = float(toks[i + 1]); i += 2
                else:
                    i += 1
                    continue
                pts.append((x, y))
            res.append((label, pts))
            break
    return res


def _segs(pts, axis, level, origin, sign=1):
    """Intervals of the outline lying on coordinate `level` of `axis`
    (axis 1: horizontal segments y == level, measured along x).
    Positions are converted to origin + sign * coordinate."""
    out = []
    for a, b in zip(pts, pts[1:] + pts[:1]):
        if abs(a[axis] - level) < 1e-3 and abs(b[axis] - level) < 1e-3:
            u, v = sorted(((a[1 - axis] - origin) * sign, (b[1 - axis] - origin) * sign))
            if v - u > 1e-3:
                out.append((round(u, 3), round(v, 3)))
    return _merge(sorted(out))


def _merge(iv):
    out = []
    for a, b in iv:
        if out and abs(out[-1][1] - a) < 1e-3:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def measure_finger_top(*args):
    """Return measurements of a top_joint=fingers build (burn=0)."""
    box, data = build("--burn=0", "--top_joint=fingers", *args)
    t, x, y = box.thickness, box.ix, box.iy
    P = _parts(data)
    get = lambda key: [v for k, v in P if key in k]
    top = get("Top (soundboard)")[0]
    xs, ys = [q[0] for q in top], [q[1] for q in top]
    X0, Y0 = min(xs) + t, max(ys) - t        # inner corner (svg y points down)
    assert max(xs) - min(xs) == pytest.approx(x + 2 * t)
    assert max(ys) - min(ys) == pytest.approx(y + 2 * t)
    plate = {
        # long edges: finger tips, measured along x from the headstock end
        "long_hi": _segs(top, 1, min(ys), X0),
        "long_lo": _segs(top, 1, max(ys), X0),
        # end edges: tips + tab, measured as w (plan view, svg y flipped)
        "head": _segs(top, 0, min(xs), Y0, -1),
        "tail": _segs(top, 0, max(xs), Y0, -1),
        "inner_origin": (X0, Y0),
    }
    walls = {}
    for key in ("Side wall", "Headstock", "Tail end"):
        for i, w in enumerate(get(key)):
            wx, wy = [q[0] for q in w], [q[1] for q in w]
            top_y, left = min(wy), min(wx) + t
            slots = _segs(w, 1, top_y + t, left)
            deep = [(a, b, yy) for a, b in zip(w, w[1:] + w[:1])
                    for yy in [a[1]] if abs(a[1] - b[1]) < 1e-3
                    and abs(b[0] - a[0]) > 2 * t
                    and yy > top_y + t + 1e-3 and yy < top_y + 0.8 * (max(wy) - top_y)]
            notch = None
            if deep:
                a, b, yy = max(deep, key=lambda d: abs(d[1][0] - d[0][0]))
                u0, u1 = sorted((a[0] - left, b[0] - left))
                notch = (round(u0, 3), round(u1, 3), round(yy - top_y, 3))
            walls[f"{key} {i}"] = {"slots": slots, "notch": notch,
                                   "height": max(wy) - top_y}
    return box, plate, walls


def _mirror(iv, length):
    return sorted((round(length - b, 3), round(length - a, 3)) for a, b in iv)


def _close(a, b):
    return len(a) == len(b) and all(
        abs(p - r) < 2e-3 and abs(q - s) < 2e-3 for (p, q), (r, s) in zip(a, b))


@pytest.mark.parametrize("args", [
    [], ["--neck_offset=10"], ["--neck_offset=-17", "--neck_drop=2"],
    ["--tail_notch=0"], ["--outside=1"], ["--thickness=6"],
    ["--thickness=6", "--neck_offset=12", "--tail_notch=0", "--outside=1"],
])
def test_finger_top_mates_with_walls(args):
    box, plate, walls = measure_finger_top(*args)
    t, x, y = box.thickness, box.ix, box.iy
    nc, nwn = box.neck_c, box.notch_w
    tab = (round(nc - nwn / 2, 3), round(nc + nwn / 2, 3))
    # long edges of the plate == slots of both side walls
    assert plate["long_hi"] and _close(plate["long_hi"], plate["long_lo"])
    for k in ("Side wall 0", "Side wall 1"):
        s = walls[k]["slots"]
        assert _close(s, plate["long_hi"]) or _close(_mirror(s, x), plate["long_hi"])
        assert walls[k]["notch"] is None
    # end edges: plate tips (incl. the tab) == wall slots + notch, mapped to w
    for key, edge, to_w in (("Headstock 0", "head", lambda iv: _mirror(iv, y)),
                            ("Tail end 0", "tail", lambda iv: iv)):
        if key.startswith("Tail") and not box.tail_notch:
            assert walls[key]["notch"] is None
            assert _close(to_w(walls[key]["slots"]), plate[edge])
            assert tab not in plate[edge]
            continue
        n = walls[key]["notch"]
        assert n is not None
        width, depth = n[1] - n[0], n[2]
        assert width == pytest.approx(box.notch_w, abs=1e-3)
        assert depth == pytest.approx(t + box.neck_thickness + box.neck_drop
                                      + box.neck_clearance, abs=1e-3)
        expected = _merge(sorted(to_w(walls[key]["slots"] + [(n[0], n[1])])))
        assert _close(expected, plate[edge])
        assert any(_close([iv], [tab]) for iv in plate[edge])
    # walls are one plate thickness taller than with a glued top
    assert walls["Side wall 0"]["height"] == pytest.approx(box.ih + 2 * t
                                                         if box.bottom else box.ih + t)


def test_finger_top_features_relative_to_inner_box():
    """Sound holes, bridge line and neck marks land at the same place
    relative to the inner box for glued and finger jointed tops."""
    def features(*args):
        box, data = build("--burn=0", "--top_marks=all", *args)
        g = [g for g in etree.fromstring(data).iter(SVG + "g")
             if "Top (soundboard)" in " ".join(
                 (t.text or "") for t in g.iter(SVG + "text"))][0]
        outline = [pts for label, pts in _parts(etree.tostring(g))][0]
        X0 = min(q[0] for q in outline) + box.thickness
        Y0 = max(q[1] for q in outline) - box.thickness
        res = []
        for p in g.iter(SVG + "path"):
            if p.get("stroke") in ("rgb(0,0,255)", "rgb(0,255,0)"):
                nums = [float(v) for v in re.findall(r"-?\d+\.\d+", p.get("d"))]
                # all of these paths use absolute M/L/C coordinates (x y pairs)
                rel = tuple(round(v - (X0 if i % 2 == 0 else Y0), 2)
                            for i, v in enumerate(nums))
                res.append((p.get("stroke"), rel))
        return sorted(res)
    for extra in ([], ["--neck_offset=15", "--soundhole_style=round"],
                  ["--soundhole_style=true_f_holes", "--neck_offset=-8"],
                  ["--soundhole_style=slots", "--tail_notch=0"]):
        glued = features(*extra)
        fingers = features("--top_joint=fingers", *extra)
        assert any(c == "rgb(0,0,255)" for c, _ in glued) or "none" in extra
        assert glued == fingers


def test_finger_top_errors_and_outside():
    with pytest.raises(ValueError, match="top_overhang is not possible"):
        build("--top_joint=fingers", "--top_overhang=3")
    g, _ = build("--outside=1")
    f, _ = build("--outside=1", "--top_joint=fingers")
    # same inner box; with fingers the side walls span the full outer height
    assert (g.ix, g.iy, g.ih) == (f.ix, f.iy, f.ih) == (224.0, 174.0, 69.0)
    _, _, walls = measure_finger_top("--outside=1")
    assert walls["Side wall 0"]["height"] == pytest.approx(75.0)


# ----------------------------------------------------------------------
# soundhole_spread

PAIRED = ["two_round", "f_holes", "true_f_holes", "slots"]


def _lateral(box):
    return sorted(h[2] for h in box.holes)


def test_spread_default_is_unchanged():
    _, a = build()
    _, b = build("--soundhole_spread=0")
    # the command line is recorded in the metadata, so compare the drawing
    paths = lambda d: re.findall(rb'<path d="[^"]*"', d)
    assert paths(a) and paths(a) == paths(b)
    ref = (Path(__file__).resolve().parent.parent / "examples" / "CigarBoxGuitar.svg")
    assert paths(ref.read_bytes()) == paths(a)


@pytest.mark.parametrize("style", PAIRED)
@pytest.mark.parametrize("extra", [[], ["--neck_offset=-8"],
                                   ["--top_joint=fingers"], ["--outside=1"]])
def test_spread_increases_gap_by_twice_spread(style, extra):
    base, _ = build(f"--soundhole_style={style}", "--y=230", *extra)
    sp, data = build(f"--soundhole_style={style}", "--y=230",
                     "--soundhole_spread=12.5", *extra)
    (l0, h0), (l1, h1) = _lateral(base), _lateral(sp)
    assert (h1 - l1) - (h0 - l0) == pytest.approx(25.0)
    # symmetric about the (possibly offset) neck
    assert (l1 + h1) / 2 == pytest.approx(sp.neck_c)
    assert l0 - l1 == pytest.approx(12.5) and h1 - h0 == pytest.approx(12.5)
    etree.fromstring(data)


def test_spread_ignored_for_round():
    a, _ = build("--soundhole_style=round")
    b, _ = build("--soundhole_style=round", "--soundhole_spread=20")
    assert a.holes == b.holes


@pytest.mark.parametrize("style", PAIRED)
def test_spread_into_wall_errors(style):
    with pytest.raises(ValueError, match="soundhole_spread=60.0 mm run into the side walls"):
        build(f"--soundhole_style={style}", "--soundhole_spread=60")


def test_spread_negative_rejected():
    with pytest.raises(ValueError, match="soundhole_spread must not be negative"):
        build("--soundhole_spread=-1")
