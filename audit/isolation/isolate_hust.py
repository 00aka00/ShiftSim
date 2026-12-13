"""Agent isolation for the HUST confirmation: move everything except the eight HUST agent folders out of reach.

While the LLM agents h1-h8 worked, `hide` renamed into a private store on the same drive (reversible): the
other agent folders and result files, the protocols and notebooks, the scripts, the paper, the raw HUST data, the
prepared arrays with the target-condition files, and the shared task-output and temporary folders of the agent
client. It
saves a manifest with the SHA-256 of the prepared HUST arrays; `restore` moves everything back and checks the
hashes. Kept as a record (Section IV-C of the paper). The paths are those of the original project layout, where
runs/shiftsim/ held the agent folders (now simulators/) and results, runs/ the protocols, and experiments/ the
scripts (now scripts/). The script was then experiments/93_isolate_hust.py; a copy in the store was used while
experiments/ was hidden.

Protocol: protocols/hust_confirmation.md

Usage (original layout):
    python 93_isolate_hust.py hide | restore | status

Environment: SHIFTSIM_STORE (private store), SHIFTSIM_DATA, AGENT_TASK_OUTPUT, AGENT_SCRATCH
"""
import hashlib, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = Path(os.environ.get("SHIFTSIM_STORE", "private_store"))      # outside the project, same drive
HIDDEN = Path(os.environ.get("SHIFTSIM_DATA", "data/prepared"))      # prepared arrays, including the target files
TASKS = Path(os.environ["AGENT_TASK_OUTPUT"])      # task-output folder of the agent client, shared by all agents
SCRATCH = Path(os.environ["AGENT_SCRATCH"])      # temporary folder shared by all agents
MAN = STORE / "manifest_hust.json"
KEEP = {f"17C_h{i}" for i in range(1, 5)} | {f"20C_h{i}" for i in range(5, 9)}
ROOT_MOVE = ["experiments", "paper", "archive", "generated", "outputs", "AGENT_zh.md", "README.md", "data/hust_raw"]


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
    out += [ROOT / r for r in ROOT_MOVE if (ROOT / r).exists()]
    out += [p for p in TASKS.iterdir()] + [p for p in SCRATCH.iterdir()]
    return out + [HIDDEN]


def hide():
    assert not MAN.exists(), "already hidden"
    shutil.copy(Path(__file__), STORE / "93_isolate_hust.py")
    h = {p.name: sha(p) for p in sorted((HIDDEN / "hust").glob("f*.npy"))}
    plan = [[str(p), str(STORE / f"u{i:03d}_{p.name}")] for i, p in enumerate(items())]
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
    bad = [n for n, v in m["sha"].items() if sha(HIDDEN / "hust" / n) != v]
    left = [a for a, b in m["moves"] if not Path(a).exists()]
    assert not bad and not left, (bad, left)
    MAN.rename(STORE / "manifest_hust_restored.json")
    print("restored", len(m["moves"]), "sha256 of hust files identical")


def status():
    hits = [str(p) for p in ROOT.rglob("f80*") if ".venv" not in p.parts] + [str(p) for p in ROOT.rglob("f65*") if ".venv" not in p.parts]
    print("hidden now:", MAN.exists(), "| f65/f80 files in project:", hits, "| temp hidden dir:", HIDDEN.exists(),
          "| runs:", [p.name for p in (ROOT / "runs").iterdir()], "| shiftsim:", [p.name for p in (ROOT / "runs/shiftsim").iterdir()],
          "| root:", [p.name for p in ROOT.iterdir()])


if __name__ == "__main__":
    {"hide": hide, "restore": restore, "status": status}[sys.argv[1]]()
