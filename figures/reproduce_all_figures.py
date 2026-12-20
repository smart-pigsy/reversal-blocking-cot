"""Build all paper PDFs with CPU-only, offline renderers."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree
from tempfile import TemporaryDirectory

SCRIPTS = (
    "fig1_teaser",
    "sec2_figures",
    "sec34_figures",
    "sec3_1_localization",
    "sec3_1_subtypes",
    "fig4_coda_circuit",
    "fig_sec5_interventions",
    "fig_sec6_monitorability",
    "appendix_traces",
    "fig_appendix_hygiene",
)
# Approved page dimensions in PDF points.
PDFS = {
    "fig_teaser": (468.0, 324.0),
    "fig2_reversal_blocking": (468.0, 203.0),
    "fig_sec2_33model_wall": (468.0, 370.0),
    "fig1_loop_scaling": (468.0, 183.6),
    "fig3_hypothesis_arch": (468.0, 294.0),
    "fig_sec3_nonlooped_probes": (468.0, 190.8),
    "fig_sec3_1_localization": (468.0, 342.0),
    "fig_sec3_1_subtypes": (468.0, 142.465),
    "fig4_coda_circuit": (468.0, 419.0),
    "fig_sec4_reusability": (468.0, 183.6),
    "fig_sec5_interventions": (468.0, 489.491),
    "fig_sec6_monitorability": (468.0, 216.0),
    "fig_sec3_ek_curves": (280.8, 183.6),
    "fig_appendix_traces": (468.0, 212.4),
    "fig_appendix_hygiene": (468.0, 348.0),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    tools = ("pdftotext", "pdfimages", "pdffonts", "pdftoppm")
    missing = [tool for tool in tools if not shutil.which(tool)]
    if missing:
        parser.error("Missing Poppler executables " + ", ".join(missing))
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as work:
        env = dict(os.environ, RB_FIGURES=work, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="")
        for script in SCRIPTS:
            path = Path(__file__).with_name(f"plot_{script}.py")
            subprocess.run([sys.executable, "-B", str(path)], check=True, env=env)
        if {p.stem for p in Path(work).glob("*.pdf")} != PDFS.keys():
            raise ValueError("Figure set differs from the release manifest")
        files = [Path(work) / (name + ".pdf") for name in PDFS]
        for path in files:
            data = path.read_bytes()
            if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF"):
                raise ValueError(f"Incomplete PDF: {path.name}")
            xml = subprocess.check_output(["pdftotext", "-bbox", path, "-"])
            page, = ElementTree.fromstring(xml).findall(".//{*}page")
            size = (float(page.get("width")), float(page.get("height")))
            if any(abs(x - y) > 0.001 for x, y in zip(size, PDFS[path.stem])):
                raise ValueError(f"Unexpected dimensions for {path.name} {size}")
        for path in files:
            path.replace(out / path.name)
    print(f"Verified {len(files)} PDFs in {out}")


if __name__ == "__main__":
    main()
