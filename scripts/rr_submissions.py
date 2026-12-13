"""R25.37 sampled dispatch bindings, in host submit order, not GPU completion."""
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

PRE = {"7168dd781ca7efb9", "d2b169b82f67ec5b", "ff6fdf23ce0b9048"}
FIELD = re.compile(r'\b(\w+)="?([-\w]+)')
def inspect(lines):
    batches, events = defaultdict(list), defaultdict(list)
    for line in lines:
        if "vodka build build=" in line:
            batches.clear()
            events.clear()
        if "R25.37 RR submission" not in line and "t388 binding" not in line:
            continue
        e = dict(FIELD.findall(re.sub(r'\x1b\[[0-9;]*m', '', line)))
        if "list_id" not in e:
            continue
        k = (int(e["frame"]), int(e["list_id"]))
        if "seq" in e:
            batches[k].append((int(e["seq"]), int(e["pos"]), e["queue"], e["tail"]))
        else:
            events[k].append(e)
    timeline = []
    for (frame, lid), data in events.items():
        for seq, pos, queue, tail in batches[frame, lid]:
            for i, e in enumerate(data):
                timeline.append(((frame,seq,pos,i,lid),queue,tail,e))
    print("Bound lists",len(events),"without matching submit",sum(not batches[k] for k in events))
    writers, copies = {}, {}
    for (frame, seq, pos, i, lid), queue, tail, e in sorted(timeline):
        key = (frame,e["token"],e["sub"])
        tag = e["shader"]
        loc = f"{tag} word={e['word']} list={lid} batch={seq}.{pos} queue={queue} tail={tail}"
        if key[2] != "0":
            continue
        if tag in PRE:
            writers[key] = loc
        elif tag in ("copy-src","region-src"):
            copies[frame,lid,i+1] = writers.get(key,"unknown") + " -> " + loc
        elif tag in ("copy-dst","region-dst"):
            writers[key] = copies.get((frame,lid,i),"unknown") + " -> " + loc
        elif (tag=="63381c3250b287fa" and e["word"]=="56") or tag=="ffx-color":
            print(frame, "candidate",writers.get(key,"unknown"),"->",loc)
    print("Only sampled candidates. A bound UAV, indirect dispatch or batch tail cannot prove a completed write.")
if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(os.environ['APPDATA'])/'app.skuza.vodka/logs/launcher.log'
    with path.open(encoding='utf8',errors='replace') as log:
        inspect(log)
