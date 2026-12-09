"""Summarize REA `inspect-model-artifact` evidence into an architecture map.

Usage: python3 summarize_rea.py <rea-evidence.json> [<rea-evidence.json> ...] > out.md

Reads only REA's JSON output (tensor names, dtypes, shapes, parameter counts);
it never opens the model file itself.
"""
import json
import re
import sys
from collections import OrderedDict, defaultdict


def load(path):
    with open(path, encoding="utf-8") as f:
        ev = json.load(f)
    res = ev["normalized_result"]
    return ev, res


def human(n):
    n = int(n)
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.2f}{unit}"
    return str(n)


def module_of(name, depth=1):
    parts = name.split(".")
    return ".".join(parts[:depth])


def layer_pattern(name):
    """Collapse layer indices so one row describes a repeated block."""
    return re.sub(r"\.(\d+)\.", ".N.", name)


def summarize(path):
    ev, res = load(path)
    art = res["artifact"]
    tensors = res["tensors"]
    out = []
    out.append(f"## `{art['path'].split('/')[-1]}`\n")
    out.append(f"- Format: **{res['format']}**, {len(tensors)} tensors, file {art['file_size']:,} bytes, "
               f"header {art['header_length']:,} bytes (header SHA-256 `{art['header_sha256'][:16]}…`)")
    dtypes = defaultdict(int)
    for t in tensors:
        dtypes[t["type"]] += int(t["parameter_count"])
    total = sum(dtypes.values())
    out.append(f"- Parameters: **{human(total)}** ({total:,}); dtypes: "
               + ", ".join(f"{k} {human(v)}" for k, v in dtypes.items()))
    out.append(f"- REA evidence id: `{ev.get('evidence_id', '?')}`\n")

    # Top-level modules
    top = OrderedDict()
    for t in tensors:
        m = module_of(t["name"])
        top.setdefault(m, [0, 0])
        top[m][0] += int(t["parameter_count"])
        top[m][1] += 1
    out.append("### Top-level modules\n")
    out.append("| Module | Tensors | Parameters | Share |")
    out.append("| --- | ---: | ---: | ---: |")
    for m, (p, n) in sorted(top.items(), key=lambda kv: -kv[1][0]):
        out.append(f"| `{m}` | {n} | {human(p)} | {100 * p / total:.1f}% |")
    out.append("")

    # Layer counts per stack (anything with .layers.N.)
    stacks = defaultdict(set)
    for t in tensors:
        m = re.match(r"(.*?\.layers)\.(\d+)\.", t["name"])
        if m:
            stacks[m.group(1)].add(int(m.group(2)))
    if stacks:
        out.append("### Repeated transformer stacks\n")
        out.append("| Stack | Layers |")
        out.append("| --- | ---: |")
        for s, idx in sorted(stacks.items()):
            out.append(f"| `{s}` | {max(idx) + 1} |")
        out.append("")

    # One representative row per collapsed name (first occurrence)
    out.append("### Tensor shapes (layer index collapsed to N)\n")
    out.append("| Tensor | dtype | Shape |")
    out.append("| --- | --- | --- |")
    seen = set()
    for t in tensors:
        key = layer_pattern(t["name"])
        if key in seen:
            continue
        seen.add(key)
        out.append(f"| `{key}` | {t['type']} | {' × '.join(t['shape']) or 'scalar'} |")
    out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    print("\n\n".join(summarize(p) for p in sys.argv[1:]))
