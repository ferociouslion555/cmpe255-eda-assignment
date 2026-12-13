"""Print the text outputs of an executed notebook, skipping AutoViML/AutoViz logs."""
import json, sys
nb = json.load(open(sys.argv[1]))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    for o in c.get("outputs", []):
        if o["output_type"] == "stream":
            t = "".join(o["text"])
            if any(k in t for k in ["#####", "Imported", "nltk", "Classifying", "%|", "Could not draw"]):
                keep = [l for l in t.splitlines() if any(k in l for k in ["features,", "features selected", "   [", "finished", "alerts", " - ["])]
                if keep: print(f"--- {i} (filtered)"); print("\n".join(keep)[:1500])
                continue
            print(f"--- {i}"); print(t[:2500])
        elif o["output_type"] in ("execute_result", "display_data"):
            d = o["data"]
            if "image/png" in d: continue
            if "text/markdown" in d: print(f"--- {i} md:", "".join(d["text/markdown"])[:160]); continue
            t = "".join(d.get("text/plain", ""))
            if "Styler" in t or "HTML object" in t: continue
            print(f"--- {i}"); print(t[:3500])
        elif o["output_type"] == "error":
            print("ERROR", o["ename"], o["evalue"])
