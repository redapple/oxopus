#!/usr/bin/env python3
"""Extracts Opus packets from an Ogg file into the length-prefixed .pkts format
(u32le length + payload) that tools/refdec.c and `decode --raw` read.
The OpusHead and OpusTags packets are dropped."""
import struct, sys

def packets(data):
    pos, cur = 0, b""
    while pos + 27 <= len(data):
        assert data[pos:pos+4] == b"OggS"
        nseg = data[pos+26]
        lacing = data[pos+27:pos+27+nseg]
        body = pos + 27 + nseg
        for l in lacing:
            cur += data[body:body+l]
            body += l
            if l < 255:
                yield cur
                cur = b""
        pos = body

def main():
    src, dst = sys.argv[1], sys.argv[2]
    pk = list(packets(open(src, "rb").read()))[2:]
    with open(dst, "wb") as f:
        for p in pk:
            f.write(struct.pack("<I", len(p)) + p)
    print(f"{len(pk)} packets")

main()
