#!/usr/bin/env python3
"""Stamp Wine's 32-byte 'Wine builtin DLL' signature at PE DOS offset 0x40
so WINEDLLOVERRIDES='foo=b' treats this PE DLL as a Wine builtin."""
import struct
import sys

SIG = b"Wine builtin DLL" + b"\x00" * 16
assert len(SIG) == 32

for path in sys.argv[1:]:
    with open(path, "r+b") as f:
        hdr = f.read(256)
        if len(hdr) < 0x80 or hdr[0:2] != b"MZ":
            raise SystemExit(f"{path}: not a PE file")
        e_lfanew = struct.unpack_from("<I", hdr, 0x3C)[0]
        if e_lfanew < 0x60 or hdr[e_lfanew : e_lfanew + 4] != b"PE\x00\x00":
            raise SystemExit(f"{path}: unexpected PE header offset 0x{e_lfanew:x}")
        f.seek(0x40)
        f.write(SIG)
    print(f"stamped Wine builtin DLL signature: {path} (e_lfanew=0x{e_lfanew:x})")
