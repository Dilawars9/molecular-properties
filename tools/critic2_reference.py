"""Regenerate Chapter 42 reference tables with Critic2 1.7 on the supplied WFN files."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

INPUT = Path(__file__).resolve().parents[1]/"benchmarks"/"critic2"
NAMES = ("h2","ethene","water-dimer","co")


def extract(name,text,commands):
    if "CRITIC2 ended successfully" not in text or "ERROR (" in text:
        raise ValueError(f"Failed Critic2 calculation for {name}")
    bonds = []
    for line in text.splitlines():
        row = line.split()
        if row[1:3]==["(3,-1)","bond"]:
            bonds.append([name,row[6],*row[3:6],*row[7:10]])
    if not bonds:
        raise ValueError("Missing saddle table")
    theta = [line.split()[2] for line in commands.splitlines() if line.startswith("integrals gauleg")]
    groups = text.split("* Integrated atomic properties")[1:]
    if len(groups)!=len(theta):
        raise ValueError("Missing integral results")
    basins = []
    for n,block in zip(theta,groups):
        rows = block.splitlines()
        header = next(i for i,line in enumerate(rows) if line.split()[-2:]==["Pop","Lap"])
        for i in (1,2):
            row = rows[header+i].split()
            if int(row[0])!=i or len(row)!=8:
                raise ValueError("Unexpected population table")
            basins.append([name,n,i,row[3],*row[-2:]])
    return bonds,basins


def run(name):
    with TemporaryDirectory() as tmp:
        for ext in (".wfn",".cri"):
            shutil.copy(INPUT/(name+ext),tmp)
        commands = (INPUT/(name+".cri")).read_text()
        subprocess.run(["critic2",name+".cri","result.cro"],cwd=tmp,check=True)
        return extract(name,(Path(tmp)/"result.cro").read_text(),commands)


def write_tables(out,records):
    out.mkdir(parents=True,exist_ok=True)
    for i,(name,header) in enumerate([
            ("saddles","system,label,x_A,y_A,z_A,rho_au,gradient_norm_au,laplacian_au"),
            ("basins","system,polar_nodes,atom,symbol,population,integrated_laplacian_au")]):
        with (out/(name+".csv")).open("w",newline="") as target:
            writer = csv.writer(target,lineterminator="\n")
            writer.writerow(header.split(","))
            for record in records:
                writer.writerows(record[i])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,help="New output folder for the two CSV files")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output folder")
    write_tables(args.out,[run(name) for name in NAMES])
