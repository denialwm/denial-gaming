#!/usr/bin/env python3
import struct, sys

out_path = sys.argv[1]
names = sys.argv[2:]
lines = [
    "/* Auto-generated SPIR-V binaries for FSR 4 compute passes. */\n",
    "#ifndef FSR4_SHADERS_SPV_H\n",
    "#define FSR4_SHADERS_SPV_H\n",
    "#include <stddef.h>\n",
    "#include <stdint.h>\n\n",
]
for name in names:
    data = open(name + ".spv", "rb").read()
    words = struct.unpack("<%dI" % (len(data) // 4), data)
    lines.append(f"static const uint32_t fsr4_spv_{name}[] = {{\n")
    for i in range(0, len(words), 8):
        lines.append("    " + ", ".join(f"0x{w:08x}u" for w in words[i:i + 8]) + ",\n")
    lines.append("};\n")
    lines.append(f"static const size_t fsr4_spv_{name}_size = sizeof(fsr4_spv_{name});\n\n")
lines.append("#endif\n")
open(out_path, "w").write("".join(lines))
