# For each dumped dispatch: shader, group count, which tracked resources it
# changed and which byte ranges of the scratch buffer it wrote.
import sys, os, re
O, H, G = sys.argv[1], sys.argv[2], sys.argv[3]  # dump dir, hashes.txt, glsl dir
num = {}
for l in open(H):
    h, f = l.split(); num.setdefault(h, f.split('.')[0])
disp = {}
for l in open(os.path.join(O, "dispatches.txt")):
    m = re.match(r"(\d+) ([0-9a-f]{16}) (\d+) (\d+) (\d+) dumped 1", l)
    if m: disp[int(m.group(1))] = (m.group(2), int(m.group(3)), int(m.group(4)))
snaps = sorted(d for d in os.listdir(O) if re.match(r"\d{4}_", d))
def files(d):
    return {re.sub(r"\.\d+\.mip", ".mip", f): os.path.join(O, d, f) for f in os.listdir(os.path.join(O, d))}
def ranges(a, b, gran=4096):
    out = []; start = None
    for off in range(0, len(a), gran):
        ch = a[off:off+gran] != b[off:off+gran]
        if ch and start is None: start = off
        if not ch and start is not None: out.append((start, off)); start = None
    if start is not None: out.append((start, len(a)))
    return out
prev = files(snaps[0]) if snaps[0].endswith("before") else None
order = [s for s in snaps if not s.endswith("before")]
for s in order:
    idx = int(s[:4]); h, x, y = disp[idx]
    n = num.get(h, "?"); g = open(os.path.join(G, n + ".glsl")).read() if os.path.exists(os.path.join(G, n + ".glsl")) else ""
    loc = re.search(r"local_size_x = (\d+), local_size_y = (\d+)", g)
    i8 = len(re.findall(r"i8vec4|dotPacked|int8", g))
    cur = files(s); changed = []
    for k, f in sorted(cur.items()):
        if k.startswith("va_") or prev is None or k not in prev: continue
        a = open(prev[k], "rb").read(); b = open(f, "rb").read()
        if a != b:
            if "ScratchBuffer" in k:
                rs = ranges(a, b)
                changed.append("scratch[" + " ".join("%d-%d" % r for r in rs[:6]) + (" +%d" % (len(rs)-6) if len(rs) > 6 else "") + "]")
            else:
                changed.append(k.replace(".mip0.bin", "").replace("FSR4UPSCALER_", ""))
    print("%d %s %s groups %dx%d local %s i8 %d -> %s" % (idx, h[:8], n, x, y, "x".join(loc.groups()) if loc else "?", i8, ", ".join(changed)))
    prev = cur
