"""Render executed notebooks as GitHub Markdown. Run with --check to detect drift."""
import argparse
import base64
from pathlib import Path
import re
import nbformat

root = Path(__file__).resolve().parents[1]
destination = root / "chapters"
sections = {
    6: "01-foundations",
    12: "02-electrostatics",
    18: "03-response-and-derivatives",
    24: "04-vibrations-and-spectra",
    30: "05-magnetic-response",
    36: "06-optical-and-nonlinear-properties",
    42: "07-real-space-analysis-and-bonding",
    48: "08-electronic-transitions-and-vibronic-structure",
    54: "09-thermochemistry-and-environment",
    60: "10-correlated-properties-and-research-validation",
}
alt = {
    "49": "Ideal-gas partition contributions and vibrational activation with temperature",
    "50": "Energy contributions and Gibbs energy of gas-phase water–ammonia association",
    "51": "Torsion scan, quantum levels and conformer populations at a selected temperature",
    "52": "Cavity sensitivity of continuum solvation and the pressure-to-concentration correction",
    "53": "Contributions to a one-electron potential and the effect of changing reference",
    "55": "Signed CO dipole increments and totals with and without orbital relaxation",
    "56": "Right-state, adjoint and relaxed CCSD dipoles and their deviations from field slopes",
    "57": "Hydrogen halide dipoles and isolated operator corrections under scalar X2C",
    "58": "Basis size versus molecular response and field step sensitivity",
    "59": "Gas heat capacities and signed errors of two vibrational models",
    "60": "Held-out deviations by molecule and field convergence for the largest residual",
    "54": "Hydroquinone charge-state fractions and predictions for substituted phenols",
    "43": "Singlet oscillator strengths and polarization dependence of a selected transition",
    "44": "Transition and difference fields in a slice above the molecular plane",
    "45": "Natural transition orbital weights and error from truncating a transition matrix",
    "46": "Exchange of electronic character and dipole slopes through an avoided crossing",
    "47": "Vertical absorption, emission and excited-state absorption at a selected geometry",
    "48": "Franck–Condon progression and Duschinsky mode mixing",
    "37": "LiF charge versus separation and contributions from individual lithium shells",
    "38": "Atomic stockholder weights along a bond and convergence of the charge iteration",
    "39": "Fitted site charges and out-of-sample electrostatic potential errors",
    "40": "Mayer and Wiberg indices during stretching and an atom pair matrix",
    "41": "A hydrocarbon localization map and a transverse profile through the bond",
    "42": "Log density, gradient paths and Hessian eigenvalues at a bond critical point",
    "31": "Real and absorptive parts of a damped water polarizability with a selected photon energy",
    "32": "Gas refractivity as a function of wavelength and pressure",
    "33": "Projected first hyperpolarizability of water for static and second-harmonic fields",
    "34": "Sensitivity of the fourth energy derivative to the field window and polynomial order",
    "35": "Opposite optical rotations of propylene oxide enantiomers and finite basis gauge differences",
    "36": "Absorption and signed circular dichroism of mirror-related methyloxirane structures",
    "25": "Change in water shielding as the common gauge origin moves, with the London result for comparison",
    "26": "Principal magnetizabilities and field direction response of benzene",
    "27": "Water shielding along rotating field directions and its tensor components",
    "28": "Ethanol carbon shifts from TMS referencing and a held-out calibration",
    "29": "Contact, spin dipole and orbital contributions to a fluoromethane coupling",
    "30": "Field-swept spin Hamiltonian spectrum and angle dependence of trapped nitric oxide",
    "19": "Water equilibrium and signed bending displacement with a harmonic energy profile",
    "20": "Matched water isotope frequencies and overlaps between Cartesian mode directions",
    "21": "Infrared sticks and dipole change along a water normal mode",
    "22": "Raman polarization dependence and relative Stokes weights of carbon dioxide",
    "23": "Broadened spectrum and integrated band areas in two spectral coordinates",
    "24": "Avoided crossing and redistribution of intensity in a carbon dioxide Fermi doublet",
    "13": "Field-step errors in the signed dipole and static polarizability of carbon monoxide",
    "14": "Relaxation of the water polarizability and contributions of coupled orbital pairs",
    "15": "CO axial polarizability and kernel checks across grids and exact exchange fractions",
    "16": "Direct and adjoint response costs and derivatives of a molecular second moment",
    "17": "Molecular energy gradients with and without one derivative contribution",
    "18": "Cartesian Hessian and a selected atom pair block of water",
    "09": "Electrostatic potential and axial field along a probe path outside formaldehyde",
    "10": "Water site charges and potential errors with all sites and with one omitted",
    "11": "Water response ellipsoid and direction-dependent polarizability in two bases",
    "12": "Mutual induction energy and stability boundary for a water dimer",
    "01": "Rotating the molecule changes its projection on the detector",
    "02": "A density slice and line through triplet oxygen",
    "03": "H₂ restricted and exact finite-basis energies with natural occupations",
    "04": "Dipole and quadrupole as the expansion centre moves",
    "05": "Directional polarizabilities and contributions from successive excited states",
    "06": "Bond energy and slopes with and without the overlap derivative",
    "07": "Opposing nuclear and electronic dipoles as water bends",
    "08": "Moving the origin changes individual moments and the truncated potential",
}


def github_math(text):
    """Keep GitHub's Markdown layer from rewriting TeX before MathJax sees it."""
    def display(m):
        # A terminal double backslash otherwise gains a third slash in the HTML.
        tex = m[1].strip().replace("\\\\\n", "\\\\[0pt]\n")
        return "```math\n" + tex + "\n```"

    def inline_tex(expr):
        # Literal inequalities can become double-escaped HTML entities.
        tex = expr.replace("<", r"\lt ").replace(">", r"\gt ")
        return "$`" + tex + "`$" if re.search(r"[\\_*]", tex) else "$" + expr + "$"

    return re.sub(r"\$\$(.*?)\$\$|\$([^$\n`]+)\$",
                  lambda m: display(m) if m[1] is not None else inline_tex(m[2]), text, flags=re.S)


def render(path):
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    blocks = []
    figures = {}
    for cell in book.cells:
        if cell.cell_type == "markdown":
            # GitHub can mistake a bare less-than sign followed by a letter for HTML.
            for formula in re.findall(r"\$\$(.*?)\$\$", cell.source, flags=re.S):
                if re.search(r"<[a-zA-Z]", formula):
                    raise ValueError(f"Use a LaTeX less-than command in {path.name}, cell {cell.id}")
            blocks.append(github_math(cell.source).strip())
        elif cell.cell_type == "code":
            if cell.execution_count is None:
                raise ValueError(f"Run all cells in {path} first")
            blocks.append("```python\n" + cell.source.rstrip() + "\n```")
            for out in cell.outputs:
                if out.output_type == "stream":
                    text = out.text
                elif out.output_type in ("display_data", "execute_result"):
                    if "image/png" in out.data:
                        name = f"figures/{path.stem}-{len(figures)+1}.png"
                        figures[name] = base64.b64decode(out.data["image/png"])
                        key = path.stem.split("-")[0]
                        caption = alt.get(f"{key}-{len(figures)}",alt.get(key,"Notebook figure"))
                        blocks.append(f"![{caption}]({name})")
                        continue
                    text = out.data["text/plain"]
                else:
                    raise ValueError(f"Unexpected output in {path.name}: {out.output_type}")
                blocks.append("```text\n" + "\n".join(line.rstrip() for line in text.rstrip().splitlines()) + "\n```")
        else:
            raise ValueError(f"Unsupported cell type {cell.cell_type}")
    return {path.stem + ".md": ("\n\n".join(blocks) + "\n").encode(), **figures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", help="Run one or more prefixes such as 06 07")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run", action="store_true", help="Reexecute locally before rendering")
    args = parser.parse_args()
    if args.check and args.run:
        parser.error("Use --check on saved outputs, or --run to regenerate them")
    paths = sorted(p for p in (root / "notebooks").rglob("*.ipynb")
                   if p.stem.startswith(tuple(args.only or [""])))
    if not paths:
        parser.error("No matching notebooks")
    for path in paths:
        if args.run:
            from nbclient import NotebookClient
            book = nbformat.read(path, as_version=4)
            NotebookClient(book, kernel_name="python3", timeout=180, record_timing=False).execute()
            book.metadata.pop("language_info", None)
            # Keep static plots portable. Recreate live controls only on Run all.
            if any("interactive" in c.metadata.get("tags", []) for c in book.cells):
                book.metadata.pop("widgets", None)
                for cell in book.cells:
                    if "interactive" in cell.metadata.get("tags", []):
                        if any(o.output_type == "error" or o.output_type == "stream"
                               for o in cell.outputs):
                            raise RuntimeError(f"Inspect widget output in {path}")
                        cell.outputs = []
            nbformat.write(book, path)
        number = int(path.stem[:2])
        section = next((folder for last, folder in sections.items() if number <= last), None)
        if section is None:
            parser.error(f"Define a section for Chapter {number}")
        for name, data in render(path).items():
            file = destination / section / name
            if args.check:
                if not file.exists() or file.read_bytes() != data:
                    raise SystemExit(f"Out of date: {name}")
            else:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
        print(f"OK  {path.name}")


if __name__ == "__main__":
    main()
