"""Search the full logs of all 38 agents for access to target-condition files and for web use (Section IV-C).

For every tool call, the command and its output are searched for the name of a target-condition data file; web tools and
paths into the prepared data are counted as well.

Usage:  python scripts/audit_logs.py
Reads:  audit/agent_transcripts/*.jsonl
Writes: results/summaries/audit_logs.txt
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = {"5C": r"load_?9_(?:train|test)", "7C": r"load_?7_(?:train|test)", "17C": r"f80_(?:train|test)", "20C": r"f65_(?:train|test)"}
STORE = re.compile(r"dgfd[/\\]|[/\\]hust[/\\]|\.mat\b")                                    # prepared data outside src/
WEB = re.compile(r"WebSearch|WebFetch|browser|\bcurl\b|\bwget\b|requests\.get|urllib", re.I)


def main():
    out, total = [], [0, 0, 0, 0]
    for f in sorted((ROOT / "audit" / "agent_transcripts").glob("*.jsonl")):
        pat = re.compile(TARGET[f.stem.split("_")[0]]); n = tgt = store = web = 0
        for line in f.read_text(encoding="utf-8").splitlines():
            c = (json.loads(line).get("message") or {}).get("content") or []
            for b in c if isinstance(c, list) else []:
                if b.get("type") == "tool_use":
                    s = json.dumps(b["input"], ensure_ascii=False); n += 1
                    web += bool(WEB.search(b["name"]) or WEB.search(s)); store += bool(STORE.search(s)); tgt += bool(pat.search(s))
                elif b.get("type") == "tool_result":
                    tgt += bool(pat.search(json.dumps(b["content"], ensure_ascii=False)))
        out.append(f"{f.stem:7s} calls {n:3d} | target file named {tgt} | prepared data outside src {store} | web {web}")
        total = [a + b for a, b in zip(total, (n, tgt, store, web))]
    out.append(f"all {len(out)} agents: calls {total[0]} | target file named {total[1]} | prepared data outside src {total[2]} | web {total[3]}")
    print("\n".join(out)); (ROOT / "results" / "summaries" / "audit_logs.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
