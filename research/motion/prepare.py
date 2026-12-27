"""Prepare synthetic smoke tests by default. Use --cmu to fetch the research inputs."""
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote
import argparse, hashlib, json, math

BASE = Path(__file__).resolve().parent
URL = "https://huggingface.co/datasets/EntVista/metrixel-cmu-mocap-clean/raw/6fb1a0e673f023f44684fd53aeb695e492aa36d5/data/"

def synthetic(subject):
    rows = ["Frame Time: 0.01666667"]
    for frame in range(96):
        phase = frame * (.08 + .002 * subject)
        angles = [30 * math.sin(phase * (1 + j % 4) + j) for j in range(93)]
        rows.append("0 0 0 " + " ".join(f"{x:.5f}" for x in angles))
    return ("\n".join(rows) + "\n").encode()

def prepare(folder, cmu=False):
    folder.mkdir(exist_ok=cmu)
    rows = []
    if cmu:
        for row in (BASE / "sources.tsv").read_text(encoding="utf8").splitlines():
            name, count, fps, sha = row.split("\t")
            if not name.endswith(".bvh") or (folder / name).resolve().parent != folder.resolve():
                raise ValueError("Unexpected name")
            path = folder / name
            if not path.exists():
                with urlopen(URL + quote(name), timeout=45) as response:
                    data = response.read(32 * 1024**2)
                if hashlib.sha256(data).hexdigest() != sha:
                    raise ValueError(name)
                with path.open("xb") as f:
                    f.write(data)
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError(name)
            rows.append(dict(file=name, n=int(count), fps=int(fps), sha256=sha))
    else:
        for i in (1, 5, 2):
            data = synthetic(i)
            name = f"{i:02}_demo.bvh"
            (folder / name).write_bytes(data)
            rows.append(dict(file=name, n=96, fps=60, sha256=hashlib.sha256(data).hexdigest()))
    with (folder / "receipts.json").open("x") as out:
        json.dump(rows, out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmu", action="store_true")
    prepare(BASE / "local", parser.parse_args().cmu)
