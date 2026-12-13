"""Agent isolation for PU 7C sets B and C: move everything except the eight new 7C agent folders out of reach.

While the LLM agents c5-c12 worked on 7C, `hide` renamed into a private store on the same drive (reversible): all
other folders and files in runs/shiftsim/ and runs/, the scripts folder experiments/ and the prepared-data folder
with the target-condition files. `restore` moves everything back and checks the SHA-256 of the prepared PU arrays.
Kept as a record (Section IV-C of the paper). The paths are those of the original project layout (runs/shiftsim/
is now simulators/ and results/, the protocols in runs/ are now protocols/, experiments/ is now scripts/).
The script was then experiments/89_isolate7C.py; a copy in the store was used while experiments/ was hidden.

Protocol: protocols/pu_7c_sets_b_c.md

Usage (original layout):
    python 89_isolate7C.py hide | restore | status

Environment: SHIFTSIM_STORE (private store), SHIFTSIM_DATA
"""
import hashlib, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = Path(os.environ.get("SHIFTSIM_STORE", "private_store"))      # outside the project, same drive
HIDDEN = Path(os.environ.get("SHIFTSIM_DATA", "data/prepared"))      # prepared arrays, including the target files
MAN = STORE / "manifest7C.json"
KEEP = {f"7C_c{i}" for i in range(5, 13)}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def items():
    s = ROOT / "runs" / "shiftsim"
    out = [p for p in s.iterdir() if p.name not in KEEP]
    out += [p for p in (ROOT / "runs").iterdir() if p.name != "shiftsim"]
    return out + [ROOT / "experiments", HIDDEN]


def hide():
    assert not MAN.exists(), "already hidden"
    shutil.copy(Path(__file__), STORE / "89_isolate7C.py")
    h = {p.name: sha(p) for p in sorted((HIDDEN / "dgfd").glob("*.npy"))}
    plan = [[str(p), str(STORE / f"h{i:03d}_{p.name}")] for i, p in enumerate(items())]
    MAN.write_text(json.dumps({"sha": h, "moves": plan}, indent=1), encoding="utf-8")
    for a, b in plan:
        os.rename(a, b)
    print("moved", len(plan))


def restore():
    m = json.loads(MAN.read_text(encoding="utf-8"))
    for a, b in m["moves"]:
        if Path(b).exists():
            assert not Path(a).exists(), a
            os.rename(b, a)
    bad = [n for n, v in m["sha"].items() if sha(HIDDEN / "dgfd" / n) != v]
    left = [a for a, b in m["moves"] if not Path(a).exists()]
    assert not bad and not left, (bad, left)
    MAN.rename(STORE / "manifest7C_restored.json")
    print("restored", len(m["moves"]), "sha256 of dgfd files identical")


def status():
    left = [str(p) for p in (ROOT).rglob("*load7*") if ".venv" not in p.parts]
    print("hidden now:", MAN.exists(), "| load7 in project:", left, "| temp hidden dir:", HIDDEN.exists(),
          "| runs:", [p.name for p in (ROOT / "runs").iterdir()], [p.name for p in (ROOT / "runs/shiftsim").iterdir()])


if __name__ == "__main__":
    {"hide": hide, "restore": restore, "status": status}[sys.argv[1]]()
