"""Wall-clock time, tool calls and generated tokens of each LLM agent that wrote a simulator.

Used for the cost figures in Section V-F (Scope and Cost) of the paper. Reads the agent transcripts (one JSON
record per line, *.jsonl or *.jsonl.gz), keeps those whose first message names an agent folder <task>_<agent>, and
counts the minutes from the first to the last record, the tool calls and the output tokens.

Usage:
    python scripts/agent_cost.py [transcript folder]   # default: audit/agent_transcripts

Reads:  audit/agent_transcripts/*.jsonl[.gz]
Writes: results/agent_cost.csv; prints the median and range of minutes and tokens
"""
import csv, datetime as dt, glob, gzip, json, os, re, statistics as st, sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "audit", "agent_transcripts")
out_csv = os.path.join(root, "results", "agent_cost.csv")
rows = []
for f in sorted(glob.glob(os.path.join(src, "*.jsonl")) + glob.glob(os.path.join(src, "*.jsonl.gz"))):
    opener = gzip.open if f.endswith(".gz") else open
    with opener(f, "rt", encoding="utf-8") as fh:
        L = fh.read().splitlines()
    try:
        first, last = json.loads(L[0]), json.loads(L[-1])
    except Exception:
        continue
    # the agents worked in runs/shiftsim/<task>_<agent>, the original location of simulators/<task>_<agent>
    m = re.search(r"shiftsim[/\\]+((?:5C|7C|17C|20C)_[ch]\d+)", json.dumps(first).replace("\\\\", "/"))
    if not m:
        continue
    t0 = dt.datetime.fromisoformat(first["timestamp"].replace("Z", ""))
    t1 = dt.datetime.fromisoformat(last["timestamp"].replace("Z", ""))
    tools = out = 0
    for l in L:
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("type") != "assistant":
            continue
        msg = r.get("message", {})
        c = msg.get("content")
        if isinstance(c, list):
            tools += sum(1 for b in c if isinstance(b, dict) and b.get("type") == "tool_use")
        out += (msg.get("usage") or {}).get("output_tokens", 0)
    rows.append((m.group(1), round((t1 - t0).total_seconds() / 60, 1), tools, out))
rows.sort()
with open(out_csv, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["agent", "minutes", "tool_calls", "output_tokens"])
    w.writerows(rows)
d = [r[1] for r in rows]
tok = [r[3] for r in rows]
print("n", len(rows), "median min", st.median(d), "range", min(d), max(d),
      "tokens", min(tok), max(tok), "median tokens", st.median(tok))
