"""Summarize R25.36 host-texture identities within individual sampled frames."""
import collections
import os
from pathlib import Path
import re
import sys

SPATIAL = "63381c3250b287fa"
OPAQUE = "71883e40620a567a"
NAMES = {
    (SPATIAL, 16): "spatial.t388", (SPATIAL, 56): "spatial.t331",
    (SPATIAL, 72): "spatial.u31", (SPATIAL, 80): "spatial.u32",
    (OPAQUE, 16): "opaque.t388", ("9a33a94e28209a2f", 16): "water.t388",
    ("89ed0b981f99573c", 56): "fog.t388", ("4be59685cba35bdf", 64): "ssr.t388",
}
FIELDS = re.compile(r'\b(frame|shader|word|token|w|h|format)="?([0-9a-f]+)')
ANSI = re.compile(r'\x1b\[[0-9;]*m')


def samples(lines):
    rows = collections.defaultdict(lambda: collections.defaultdict(set))
    for line in lines:
        if "R25.36 t388 binding" not in line:
            continue
        fields = dict(FIELDS.findall(ANSI.sub("", line)))
        if len(fields) != 7:
            continue
        shader, word = fields["shader"], int(fields["word"])
        name = NAMES.get((shader, word))
        if name is None and shader == OPAQUE:
            name = "opaque.word" + str(word)
        if name:
            key = (fields["token"], fields["w"], fields["h"], fields["format"])
            rows[int(fields["frame"])][name].add(key)
    return rows


def summarize(rows):
    print("Sampled frame numbers:", len(rows))
    for target in ("opaque.t388", "water.t388", "fog.t388", "ssr.t388"):
        matches = collections.Counter()
        formats = collections.Counter()
        count = unique = 0
        for row in rows.values():
            if target not in row:
                continue
            count += 1
            if len(row[target]) != 1:
                continue
            unique += 1
            _, w, h, fmt = next(iter(row[target]))
            formats[f"{w}x{h} DXGI {fmt}"] += 1
            for source, tokens in row.items():
                if source != target and tokens == row[target]:
                    matches[source] += 1
        print(target, "seen", count, "unambiguous", unique, "formats", dict(formats),
              "same host texture", dict(matches))
    print("Bindings alone do not establish executed writes, units or subresources.")


if __name__ == "__main__":
    path = (Path(sys.argv[1]) if len(sys.argv) > 1 else
            Path(os.environ["APPDATA"]) / "app.skuza.vodka/logs/launcher.log")
    with path.open(encoding="utf-8", errors="replace") as stream:
        summarize(samples(stream))
