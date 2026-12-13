"""Refresh the markdown cells of an executed notebook without re-running it.

Usage: python tools/inject_obs.py airbnb|beijing

Rebuilds the notebook from tools/build_<name>.py into a temporary file, checks that every code
cell is identical to the executed notebook, and copies the executed outputs across. Only the
markdown (observation) cells change, so the outputs remain those of the real run.
"""
import json, subprocess, sys, shutil, os

name = sys.argv[1]
target = {"airbnb": "part1/01_tabular_airbnb_nyc.ipynb",
          "beijing": "part1/02_timeseries_beijing_air_quality.ipynb"}[name]
backup = target + ".executed"
shutil.copy(target, backup)
subprocess.run([sys.executable, f"tools/build_{name}.py"], check=True)   # overwrites target, no outputs
new = json.load(open(target)); old = json.load(open(backup))
oc = [c for c in old["cells"] if c["cell_type"] == "code"]
nc = [c for c in new["cells"] if c["cell_type"] == "code"]
assert len(oc) == len(nc), "code cell count changed - re-execute instead"
for a, b in zip(oc, nc):
    assert "".join(a["source"]) == "".join(b["source"]), "code changed - re-execute instead:\n" + "".join(b["source"])[:200]
    b["outputs"], b["execution_count"] = a["outputs"], a["execution_count"]
new["metadata"] = old["metadata"]
json.dump(new, open(target, "w"), indent=1, ensure_ascii=False)
os.remove(backup)
print("markdown refreshed in", target)
