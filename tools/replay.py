"""Run clean kernels, scientific assertions and alternate widget settings in memory."""
import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
# The calls exercise nondefault controls without requiring a running browser.
CASES = {
    "49": "partition_view('N2', 700, 2.0)",
    "50": "thermal_view(450, 5.0)",
    "51": "rotor_view('Ethanol', 450, .5)",
    "52": "solvation_view('Methanol', 1.1, '1 atm')",
    "53": "redox_view('MeBQ', 'BQ', False)",
    "55": "pair_view('HF','aug-cc-pvdz')",
    "56": "lambda_view('HF')",
    "57": "heavy_view('Br')",
    "58": "basis_view('F-', 'alpha')",
    "59": "data_view('NH3', 600)",
    "60": "panel_view('mu','cc-pvdz','analytic')",
    "54": "acid_view(8.0, 'Acetic acid')",
    "43": "moment_view('Water', 'TDHF', 2)",
    "44": "map_view('Ethylene', 'Attachment', .5)",
    "45": "nto_view('Formaldehyde', 3)",
    "46": "crossing_view(0.0)",
    "47": "optical_view('Coumarin', 3)",
    "48": "envelope_view(.6, False, 5)",
    "37": "charge_view('Löwdin', 'cc-pvdz', 2)",
    "38": "stock_view('Ammonium', 3)",
    "39": "fit_view('Benzene', 1.8, 0.001, False)",
    "40": "index_view('Ethylene', 'cc-pvdz', 2)",
    "41": "elf_view('Acetylene', .6, -3)",
    "42": ("selector.value = 'Ethene'\nprogress.value = .6\n"
           "assert picture.value != initial_png\ndisplay(Image(data=bytes(picture.value)))"),
    "31": "dispersion_view('Ethylene', 9., .35)",
    "32": "index_view('N₂', 720, .55)",
    "33": "shg_view('Urea', 60, 800)",
    "34": "window_view('Ethylene', 8, 3)",
    "35": "rotation_view('Velocity', 450, 3)",
    "36": "cd_view('Alanine B', 'Length', .32)",
    "25": "gauge_view('Benzene', -2)",
    "26": "tensor_view('N₂', 65)",
    "27": "shield_view('CH₄', 1, 55)",
    "28": "shift_view(450, 2.0, 'Calibrated')",
    "29": "coupling_plot('HF', True)",
    "30": "epr_view('CH₃', 70, 'yz')",
    "19": "mode_view('CO₂', 3, 4)",
    "20": "isotope_view(True, True)",
    "21": "ir_view('CO₂', 3)",
    "22": "raman_view('H₂O', 785, 75)",
    "23": "spectrum_view('Acetone', 'Lorentzian', 24, 12, 450)",
    "24": "fermi_view(0, 0)",
    "13": "step_view('HF', 'loose')",
    "14": "coupling_view(0.2, 'x')",
    "15": "kernel_view('H₂O', 0.5)",
    "16": "adjoint_view('LiH', 6)",
    "17": "force_view('NH₃', 'metric')",
    "18": "block_view('CO₂', 1, 2)",
    "09": "path_view('HF', -3.)",
    "10": "sites_view('C₆H₆', 4., 0, 9)",
    "11": "response_view('N₂', 70, 45)",
    "12": "induction_view('HF · Ne', 7.)",
    "01": "frame_view(180, 'H₂O')",
    "02": "spin_view(1., 'Total')",
    "03": "bond_view(.6)",
    "04": "origin_view('NH₄⁺', 90, -1.)",
    "05": "spectrum_view(len(groups))",
    "06": "gradient_view(False, 1.8)",
    "07": "bend_view(120.)",
    "08": "probe_view('CO₂', -1.2, 18)",
}


def png(cell):
    return [o.data["image/png"] for o in cell.outputs if "image/png" in o.get("data", {})]


def replay(path):
    book = nbformat.read(path, as_version=4)
    for c in book.cells:
        if c.cell_type == "code":
            c.outputs = []
            c.execution_count = None
    book.cells.append(nbformat.v4.new_code_cell(CASES[path.name[:2]]))
    NotebookClient(book, kernel_name="python3", timeout=240, record_timing=False).execute()
    cells = [c for c in book.cells if c.cell_type == "code"]
    default = [p for c in cells[:-1] for p in png(c)]
    alternate = png(cells[-1])
    if len(default) != 1 or len(alternate) != 1 or alternate == default:
        raise RuntimeError(f"Inspect the default and alternate figures for {path}")
    for c in cells:
        if "interactive" in c.metadata.get("tags", []):
            if not any("application/vnd.jupyter.widget-view+json" in o.get("data", {}) for o in c.outputs):
                raise RuntimeError(f"Missing widget in {path}")
            if any(o.output_type == "stream" for o in c.outputs):
                raise RuntimeError(f"Unexpected widget output in {path}")
    print("PASS", path.stem, "and", CASES[path.name[:2]], flush=True)


def shard(paths, number=1, count=1):
    """Use one-based round-robin groups, validating the full list before slicing."""
    if not 1 <= number <= count <= len(paths):
        raise ValueError("Require 1 <= group <= groups <= notebook count")
    return paths[number-1::count]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, nargs=2, default=(1,1), metavar=("GROUP","GROUPS"))
    args = parser.parse_args()
    paths = sorted((ROOT/"notebooks").glob("*.ipynb"))
    if [p.name[:2] for p in paths] != sorted(CASES):
        raise RuntimeError("Every chapter needs an alternate interaction test")
    for path in shard(paths,*args.shard):
        replay(path)
