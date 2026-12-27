#!/usr/bin/env python3
"""Copy an SDT GGUF adding sdt.head_screen=1 metadata (opt-in head
screening: INT4 approx head + exact top-256 rerank). Tensor data
copied verbatim; approx head is derived by the converter at load."""
import struct, sys
src, dst = sys.argv[1], sys.argv[2]
data = open(src, 'rb').read()
magic, ver, nt, nk = struct.unpack_from('<IIQQ', data, 0)
assert magic == 0x46554747 and ver == 3
pos = 24
def rd_str(p):
    n, = struct.unpack_from('<Q', data, p); p += 8
    return data[p:p+n].decode(), p+n
def skip(p, t):
    sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t == 8:
        _, p = rd_str(p); return p
    if t == 9:
        et, = struct.unpack_from('<I', data, p); p += 4
        n, = struct.unpack_from('<Q', data, p); p += 8
        for _ in range(n): p = skip(p, et)
        return p
    return p + sizes[t]
kv_start = pos
for _ in range(nk):
    k, pos = rd_str(pos)
    t, = struct.unpack_from('<I', data, pos); pos += 4
    if k == 'sdt.head_screen':
        assert t == 4
        out = bytearray(data)
        struct.pack_into('<I', out, pos, 1)
        open(dst, 'wb').write(out)
        print(f'{src} -> {dst}: sdt.head_screen=1 (in place), {len(out)} bytes')
        sys.exit(0)
    pos = skip(pos, t)
kv = data[kv_start:pos]
infos_start = pos
align = 32
for _ in range(nt):
    _, pos = rd_str(pos)
    nd, = struct.unpack_from('<I', data, pos); pos += 4 + 8*nd + 4 + 8
infos = data[infos_start:pos]
data_start = (pos + align - 1) // align * align
new_kv = kv + struct.pack('<Q', 15) + b'sdt.head_screen' + struct.pack('<II', 4, 1)
header = struct.pack('<IIQQ', magic, ver, nt, nk + 1)
head = header + new_kv + infos
head += b'\x00' * ((len(head) + align - 1) // align * align - len(head))
open(dst, 'wb').write(head + data[data_start:])
print(f'{src} -> {dst}: sdt.head_screen=1, {len(head)+len(data)-data_start} bytes')
