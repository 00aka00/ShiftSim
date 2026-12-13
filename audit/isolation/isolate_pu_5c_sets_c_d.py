"""Agent isolation for PU 5C sets C and D: move target-condition data, earlier simulators and results away.

While the LLM agents c9-c16 worked, `hide` renamed into a private store on the same drive (reversible, manifest
kept): the earlier agent folders (5C c1-c8, 7C c1-c4), the stored predictions, the result files, the protocols and
lab notebooks, every other load9 (5C target) array in the project and the prepared-data folder. `restore` moves
everything back and checks the SHA-256 of the prepared PU arrays. Kept as a record (Section IV-C of the paper). The
paths are those of the original project layout, where runs/shiftsim/ held the agent folders (now simulators/), the
predictions (probs/, now results/predictions/) and the result files, and runs/ the protocols and notebooks.

Protocol: protocols/pu_5c_sets_c_d.md

Usage (original layout, where the script was experiments/87_isolate.py):
    python experiments/87_isolate.py hide | restore | status

Environment: SHIFTSIM_STORE (private store), SHIFTSIM_DATA
"""
import hashlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = Path(os.environ.get("SHIFTSIM_STORE", "private_store"))      # outside the project, same drive
HIDDEN = Path(os.environ.get("SHIFTSIM_DATA", "data/prepared"))      # prepared arrays, including the target files
MAN = STORE / "manifest.json"
OLD = [f"5C_c{i}" for i in range(1, 9)] + [f"7C_c{i}" for i in range(1, 5)] + ["probs"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def items():
    s = ROOT / "runs" / "shiftsim"
    out = [s / n for n in OLD if (s / n).exists()]
    out += [p for p in s.iterdir() if p.is_file()]
    out += sorted(p for p in (ROOT / "runs").rglob("load9_*.npy") if s not in p.parents)
    out += sorted((ROOT / "runs").glob("RESULTS*")) + sorted((ROOT / "runs").glob("PROTOCOL*"))
    return out + [HIDDEN]


def hide():
    assert not MAN.exists(), "already hidden"
    STORE.mkdir(exist_ok=True)
    h = {p.name: sha(p) for p in sorted((HIDDEN / "dgfd").glob("*.npy"))}
    plan = [[str(p), str(STORE / f"{i:03d}_{p.name}")] for i, p in enumerate(items())]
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
    MAN.rename(STORE / "manifest_restored.json")
    print("restored", len(m["moves"]), "sha256 of dgfd files identical")


def status():
    left = [str(p) for p in ROOT.rglob("*load9*") if ".venv" not in p.parts]
    print("hidden now:", MAN.exists(), "| load9 files in project:", left, "| temp hidden dir:", HIDDEN.exists())


if __name__ == "__main__":
    {"hide": hide, "restore": restore, "status": status}[sys.argv[1]]()
