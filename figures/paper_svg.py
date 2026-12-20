"""Shared editing and print primitives for Paper 1's native SVG figures.

One drawing unit is 1/100 inch. Render to a vector PDF with librsvg and Cairo,
then verify and rasterize that PDF with Poppler. No Python graphics packages.
"""
from __future__ import annotations

import ctypes as ct
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET


from paper_palette import E as BLUE, E as TEAL, A as RED, INK, SLATE, WHITE, preview

UNITS_PER_IN = 100
GRAY = SLATE
SANS, COMPACT = "DejaVu Sans", "Liberation Sans"


def node(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def group(parent, name, **attrs):
    return node(parent, "g", id=name, **attrs)


def label(parent, x, y, text, size=17, color=INK, *, bold=False, anchor="middle",
          family=SANS, **attrs):
    """Keep a single editable label, with italic math runs delimited by $."""
    t = node(parent, "text", x=x, y=y, fill=color, font_family=family, font_size=size,
             font_weight="bold" if bold else "normal", text_anchor=anchor, **attrs)
    runs = text.split("$")
    t.text = runs[0]
    for i in range(1, len(runs), 2):
        span = node(t, "tspan", font_style="italic")
        span.text, span.tail = runs[i:i + 2]
    return t


def box(parent, x, y, w, h, fill, r=0, **attrs):
    node(parent, "rect", x=x, y=y, width=w, height=h, rx=r, fill=fill, **attrs)


def dot(parent, x, y, r, color, **attrs):
    node(parent, "circle", cx=x, cy=y, r=r, fill=color, **attrs)


def line(parent, d, color, width=2, dash=None, **attrs):
    if dash:
        attrs["stroke_dasharray"] = dash
    node(parent, "path", d=d, fill="none", stroke=color, stroke_width=width,
         stroke_linecap="round", stroke_linejoin="round", **attrs)


def tip(parent, x, y, color, angle=0, scale=1):
    node(parent, "path", d="M 0,0 -11,-5.4 -11,5.4 Z", fill=color,
         transform=f"translate({x} {y}) rotate({angle}) scale({scale})")


def right_arrow(parent, x1, x2, y, color, width=2.8, scale=1):
    line(parent, f"M{x1},{y} H{x2 - 9 * scale}", color, width)
    tip(parent, x2, y, color, scale=scale)


def loop_icon(parent, x, y, radius, color, *, idle=False):
    """The same circular motion for the Core header and its stalled state."""
    g = node(parent, "g", transform=f"translate({x} {y}) scale({radius / 24})")
    for angle in (0, 180):
        half = node(g, "g", transform=f"rotate({angle})")
        line(half, "M-23,-7 A24,24 0 0 1 19,-15", color,
             2.8 if idle else 4, "5.5 5" if idle else None)
        tip(half, 24, -4, color, 64, 1.08 if idle else 1.3)


def clock_icon(parent, x, y, color=WHITE):
    g = group(parent, "arithmetic-clock", transform=f"translate({x} {y})")
    dot(g, 0, 0, 14, "none", stroke=color, stroke_width=2)
    for angle in range(0, 360, 90):
        line(g, "M0,-11 V-10", color, 1.7, transform=f"rotate({angle})")
    line(g, "M0,-7 V0 L6,3", color, 2.2)
    dot(g, 0, 0, 1.8, color)


def write_svg(path, width, height, title, *panels):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                      width=f"{width/UNITS_PER_IN:g}in", height=f"{height/UNITS_PER_IN:g}in",
                      viewBox=f"0 0 {width} {height}")
    node(root, "title").text = title
    box(root, 0, 0, width, height, WHITE)
    for panel, x in panels:
        if x:
            wrapper = node(root, "g", transform=f"translate({x} 0)")
            wrapper.append(panel)
        else:
            root.append(panel)
    ET.indent(root)
    # Indentation is significant within mixed SVG text/tspan content.
    for t in root.iter("text"):
        if len(t):
            t.text = t.text.lstrip()
            t[-1].tail = t[-1].tail.rstrip()
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def render_pdf(svg: Path, pdf: Path):
    """Use the librsvg document API and Cairo's vector surface, retaining text."""
    document = ET.parse(svg).getroot()
    _, _, width, height = map(float, document.get("viewBox").split())
    pdf_title = document.findtext("{http://www.w3.org/2000/svg}title")
    cairo = ct.CDLL("libcairo.so.2")
    rsvg = ct.CDLL("librsvg-2.so.2")
    gobject = ct.CDLL("libgobject-2.0.so.0")
    ptr, string, number, integer = ct.c_void_p, ct.c_char_p, ct.c_double, ct.c_int

    def bind(f, result, *args):
        f.restype, f.argtypes = result, args
        return f

    class Viewport(ct.Structure):
        _fields_ = [(n, number) for n in ("x", "y", "width", "height")]

    load = bind(rsvg.rsvg_handle_new_from_file, ptr, string, ptr)
    render = bind(rsvg.rsvg_handle_render_document, integer, ptr, ptr, ct.POINTER(Viewport), ptr)
    surface_create = bind(cairo.cairo_pdf_surface_create, ptr, string, number, number)
    status = bind(cairo.cairo_surface_status, integer, ptr)
    scale = 72 / UNITS_PER_IN
    image = load(bytes(svg), None)
    if not image:
        raise RuntimeError(f"librsvg could not load {svg}")
    surface = surface_create(bytes(pdf), width * scale, height * scale)
    context = bind(cairo.cairo_create, ptr, ptr)(surface)
    try:
        # Omit Cairo's wall-clock timestamp for identical reruns.
        set_metadata = bind(cairo.cairo_pdf_surface_set_metadata, None, ptr, integer, string)
        title, create_date = 0, 5  # cairo_pdf_metadata_t
        set_metadata(surface, title, pdf_title.encode("utf-8"))
        set_metadata(surface, create_date, b"")
        bind(cairo.cairo_scale, None, ptr, number, number)(context, scale, scale)
        if not render(image, context, ct.byref(Viewport(0, 0, width, height)), None):
            raise RuntimeError(f"librsvg could not draw {svg}")
        bind(cairo.cairo_show_page, None, ptr)(context)
        bind(cairo.cairo_surface_finish, None, ptr)(surface)
        if status(surface) or bind(cairo.cairo_status, integer, ptr)(context):
            raise RuntimeError(f"Cairo could not write {pdf}")
    finally:
        bind(cairo.cairo_destroy, None, ptr)(context)
        bind(cairo.cairo_surface_destroy, None, ptr)(surface)
        bind(gobject.g_object_unref, None, ptr)(image)


def check_pdf(svg, pdf):
    """Check both the vector surface and all text, including math glyphs."""
    listing = subprocess.check_output(["pdfimages", "-list", pdf], text=True)
    if listing.splitlines()[2:]:
        raise RuntimeError(f"Unexpected embedded images in {pdf}\n{listing}")
    labels = ET.parse(svg).findall(".//{http://www.w3.org/2000/svg}text")
    expected = "".join("".join(t.itertext()) for t in labels)
    actual = subprocess.check_output(["pdftotext", "-raw", pdf, "-"], encoding="utf-8")
    if "".join(expected.split()) != "".join(actual.split()):
        raise RuntimeError(f"Text changed during SVG to PDF conversion in {pdf}")


def export_figure(stem: Path, width, height, title, *panels):
    """Write editable panels on a common baseline and preview the verified PDF."""
    svg, pdf = stem.with_suffix(".svg"), stem.with_suffix(".pdf")
    write_svg(svg, width, height, title, *panels)
    render_pdf(svg, pdf)
    check_pdf(svg, pdf)
    preview(pdf)
