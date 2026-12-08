# Print vkd3d-proton's FNV-1 hash of each extracted DXBC container.
import sys, os
M = (1 << 64) - 1
for f in sorted(os.listdir(sys.argv[1])):
    if not f.endswith(".dxbc"): continue
    h = 0xcbf29ce484222325
    for b in open(os.path.join(sys.argv[1], f), "rb").read():
        h = ((h * 0x100000001b3) & M) ^ b
    print("%016x %s" % (h, f))
