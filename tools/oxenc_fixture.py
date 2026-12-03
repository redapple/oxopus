#!/usr/bin/env python3
"""Expected values for tests/oxenc.rs: the same integer-generated input as
the test, encoded by references/bin/opusenc. Run from the repo root."""
import struct, subprocess, sys
def gen(rate, ch, secs=3):
    n = rate*secs; st = 1; out = []
    for i in range(n):
        st = (st*1103515245 + 12345) & 0xffffffff
        noise = ((st >> 16) & 0x3fff) - 8192
        t = (i*37) % 4000; tri = (t if t < 2000 else 4000 - t) - 1000
        t2 = (i*53) % 3000; tri2 = (t2 if t2 < 1500 else 3000 - t2) - 750
        gate = 0 if (i // (rate//4)) % 5 == 3 else 1          # 250 ms gaps
        l = gate*(tri*8 + noise//4); r = gate*(tri2*10 - noise//8)
        out.append(l)
        if ch == 2: out.append(r)
    return out
def wav(path, rate, ch):
    s = gen(rate, ch); data = struct.pack('<%dh' % len(s), *s)
    fmt = struct.pack('<HHIIHH', 1, ch, rate, rate*ch*2, ch*2, 16)
    open(path,'wb').write(b'RIFF'+struct.pack('<I',36+len(data))+b'WAVEfmt '+struct.pack('<I',16)+fmt+b'data'+struct.pack('<I',len(data))+data)
def pages(d):
    o=[];i=0
    while i<len(d):
        ns=d[i+26];n=27+ns+sum(d[i+27:i+27+ns]);o.append(d[i:i+n]);i+=n
    return o
def fnv(b):
    h=0xcbf29ce484222325
    for x in b: h=((h^x)*0x100000001b3)&0xffffffffffffffff
    return h
cases=[(44100,2,96,'--vbr',10),(44100,1,64,'--hard-cbr',5),(48000,2,128,'--cvbr',10),(48000,1,32,'--vbr',0)]
for rate,ch,br,mode,cx in cases:
    w=f'/tmp/oxenc_fx_{rate}_{ch}.wav'; wav(w,rate,ch)
    subprocess.run(['references/bin/opusenc','--quiet','--serial','1','--bitrate',str(br),mode,'--comp',str(cx),w,'/tmp/oxenc_fx.opus'],check=True)
    p=pages(open('/tmp/oxenc_fx.opus','rb').read())
    h=fnv(b''.join(pg for k,pg in enumerate(p) if k!=1))
    print(f"({rate}, {ch}, {br*1000}, RateMode::{ {'--vbr':'Vbr','--hard-cbr':'Cbr','--cvbr':'Cvbr'}[mode]}, {cx}, {len(p)}, 0x{h:016x}),")
