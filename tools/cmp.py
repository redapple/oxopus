import sys, numpy as np
a=np.fromfile(sys.argv[1],dtype='<f4'); b=np.fromfile(sys.argv[2],dtype='<f4')
n=min(len(a),len(b))
if len(a)!=len(b): print(f"  length differs: {len(a)} vs {len(b)}")
d=a[:n]-b[:n]; exact=np.array_equal(a[:n].view('<u4'),b[:n].view('<u4'))
nz=np.flatnonzero(a[:n].view('<u4')!=b[:n].view('<u4'))
snr=10*np.log10(np.sum(b[:n].astype(np.float64)**2)/max(np.sum(d.astype(np.float64)**2),1e-300))
first = f" first diff at sample {nz[0]//2} (frame {nz[0]//2//960})" if len(nz) else ""
print(f"  bitexact={exact} diffs={len(nz)} maxabs={np.max(np.abs(d)):.3g} snr={snr:.1f}dB{first}")
