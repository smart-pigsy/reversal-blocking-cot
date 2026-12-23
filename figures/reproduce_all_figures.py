"""Rebuild the V4.1 vector figures from the frozen local measurements on CPU."""

from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
import re
from tempfile import TemporaryDirectory

# Manuscript order, legacy TeX basename, layout module and page size in PDF points.
FIGURES = (
    ("fig_teaser", "diagrams", 468, 324),
    ("fig2_reversal_blocking", "evidence", 468, 203),
    ("fig_sec2_33model_wall", "evidence", 468, 370),
    ("fig1_loop_scaling", "evidence", 468, 183.6),
    ("fig3_hypothesis_arch", "diagrams", 468, 294),
    ("fig_sec3_nonlooped_probes", "evidence", 468, 190.8),
    ("fig_sec3_1_localization", "evidence", 468, 342),
    ("fig_sec3_1_subtypes", "diagrams", 468, 142.465),
    ("fig4_coda_circuit", "coda", 468, 419),
    ("fig_sec4_reusability", "coda", 468, 183.6),
    ("fig_sec5_interventions", "coda", 468, 489.491),
    ("fig_sec6_monitorability", "audit_panels", 468, 216),
    ("fig_sec3_ek_curves", "evidence", 280.8, 183.6),
    ("fig_appendix_traces", "audit_panels", 468, 212.4),
    ("fig_appendix_hygiene", "audit_panels", 468, 348),
)
PDFS = {name: (w, h) for name, _, w, h in FIGURES}


def draw(number):
    name, module, _, _ = FIGURES[number - 1]
    package = f"{__package__}.v41" if __package__ else "v41"
    layout = import_module(f"{package}.{module}")
    page, rows, cols = getattr(layout, f"figure{number:02d}")()
    page.check_alignment(rows, cols)
    return name, page


def check_pdf(path):
    """Check the single-page MediaBox written by the Matplotlib PDF backend."""
    data = path.read_bytes()
    boxes = re.findall(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF") or len(boxes) != 1:
        raise ValueError(f"Expected a complete single-page PDF for {path.name}")
    actual = tuple(map(float, boxes[0]))
    if any(abs(a - b) > 0.001 for a, b in zip(actual, PDFS[path.stem])):
        raise ValueError(f"Unexpected dimensions for {path.name} {actual}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", type=int, help="Figure numbers 1–15 (default all)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--extras", action="store_true", help="Also export PNG, SVG and SVG_outlined")
    parser.add_argument("--dpi", type=int, default=600, help="PNG resolution with --extras")
    args = parser.parse_args()
    ids = args.ids or list(range(1, len(FIGURES) + 1))
    if len(set(ids)) != len(ids) or any(i < 1 or i > len(FIGURES) for i in ids):
        parser.error("Choose distinct figure numbers from 1 to 15")
    if args.dpi < 1:
        parser.error("PNG resolution must be positive")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        for i in ids:
            name, page = draw(i)
            page.save(name, work, extras=args.extras, dpi=args.dpi)
            check_pdf(work / f"{name}.pdf")
            print(f"{i:02d}  {name}.pdf", flush=True)
        for file in sorted(work.rglob("*")):
            if file.is_file():
                target = out / file.relative_to(work)
                target.parent.mkdir(parents=True, exist_ok=True)
                file.replace(target)
    print(f"Verified {len(ids)} PDFs in {out}")


if __name__ == "__main__":
    main()
