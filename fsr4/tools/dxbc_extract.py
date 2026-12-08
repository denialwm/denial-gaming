# Extract DXBC containers from a file: writes each to OUT/NNNN.dxbc, prints a table.
import struct, sys, os
src, out = sys.argv[1], sys.argv[2]
d = open(src, 'rb').read()
os.makedirs(out, exist_ok=True)
pos, n = 0, 0
rows = []
while True:
    i = d.find(b'DXBC', pos)
    if i < 0: break
    try:
        ver_maj, ver_min, size, nparts = struct.unpack_from('<HHII', d, i + 20)
    except struct.error:
        break
    if not (0 < size < 50_000_000 and 0 < nparts < 64):
        pos = i + 4; continue
    blob = d[i:i + size]
    parts = {}
    offs = struct.unpack_from('<%dI' % nparts, blob, 32)
    for o in offs:
        fourcc = blob[o:o + 4].decode('latin1')
        psize = struct.unpack_from('<I', blob, o + 4)[0]
        parts[fourcc] = blob[o + 8:o + 8 + psize]
    name = ''
    if 'ILDN' in parts:
        p = parts['ILDN']
        flags, ln = struct.unpack_from('<HH', p, 0)
        name = p[4:4 + ln].decode('latin1')
    open(os.path.join(out, '%04d.dxbc' % n), 'wb').write(blob)
    rows.append((n, i, size, ','.join(parts), len(parts.get('DXIL', b'')), name))
    n += 1
    pos = i + size
for r in rows:
    print('%04d off=%08x size=%8d dxil=%8d parts=%s %s' % (r[0], r[1], r[2], r[4], r[3], r[5]))
