# Compact outline of a dxil-spirv GLSL compute shader from the FSR 4 INT8 DLL:
# keeps the lines that define addresses, loads, stores, bias fetches,
# requantization and float math; drops the inline weight constants and
# the long dot-product loops (replaced by a one-line note).
import sys, re
src = open(sys.argv[1]).read().split("\n")
out = []
in_loop = 0
for l in src:
    s = l.strip()
    if re.match(r"_\d+\[\d+u\] = \d+u;$", s) or re.match(r"uint _\d+ = \d+u;$", s):
        continue
    if "bitfieldExtract" in s and s.count("bitfieldExtract") >= 16:
        m = re.findall(r"bitfieldExtract\(int\((_\d+)\)", s)
        srcs = sorted(set(m))
        out.append("    DOT16 acc=" + s.split("=")[0].strip() + " operands " + " ".join(srcs[:6]))
        continue
    if s in ("{", "}", "else", "break;", "continue;") or s.startswith("bool _") or re.match(r"uint _\d+;$", s):
        continue
    if re.match(r"_\d+ = _\d+\[[0-9u +*()_]+\];$", s) or re.match(r"_\d+ = _\d+;$", s) or re.match(r"_\d+ = _\d+ [=+] [0-9]+u;$", s):
        continue
    if re.match(r"if \(_\d+\)$", s):
        continue
    out.append(l[:400])
print("\n".join(out))
