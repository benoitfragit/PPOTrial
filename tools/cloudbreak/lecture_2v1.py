import struct, sys, math, collections, statistics as S
def unpack(p, size):
    out = bytearray(size); r = w = 0
    while r < len(p):
        z, l = struct.unpack_from('<II', p, r); r += 8; w += z
        out[w:w+l] = p[r:r+l]; w += l; r += l
    return bytes(out)
def frames(path):
    d = open(path,'rb').read(); pos = 8
    while pos < len(d):
        ep, st, size, packed = struct.unpack_from('<IIII', d, pos); pos += 16
        f = unpack(d[pos:pos+packed], size); pos += packed
        ver, res, seq, agents, ports = struct.unpack_from('<HHQII', f, 4); q = 24
        out = {}
        for _ in range(ports):
            n, = struct.unpack_from('<H', f, q); q += 2
            name = f[q:q+n].decode(); q += n
            s, = struct.unpack_from('<I', f, q); q += 4
            out[name] = struct.unpack_from('<%df' % s, f, q); q += 4*s*agents
        yield ep, st, out
def wrap(a): return (a+math.pi)%(2*math.pi)-math.pi
eps=collections.OrderedDict()
for ep,st,o in frames(sys.argv[1]):
    a=o['aircraft']; eps.setdefault(ep,[]).append((a[0:13],a[13:26],a[117:130]))
DT=0.2; tot=[]
print('LECTURE 2v1: %d episodes'%len(eps))
for n,(ep,fr) in enumerate(eps.items()):
    rec=[]
    for b in (0,1):
        d=[];v=[];nose=[];alt=[];away=[]
        for i in range(1,len(fr)):
            B=fr[i][b];B0=fr[i-1][b];R=fr[i][2]
            if not(B[1] and B0[1] and R[1]): continue
            d.append(math.dist(B[3:6],R[3:6])); v.append(math.dist(B[3:6],B0[3:6])/DT)
            off=abs(wrap(math.atan2(R[4]-B[4],R[3]-B[3])-B[8])); nose.append(off<math.radians(45)); away.append(off>math.radians(135)); alt.append(B[5]-R[5])
        rec.append((d[0],min(d),S.mean(d),d[-1],S.mean(v),S.mean(nose),S.mean(away),S.mean(alt)) if d else None)
    vr=[math.dist(fr[i][2][3:6],fr[i-1][2][3:6])/DT for i in range(1,len(fr)) if fr[i][2][1] and fr[i-1][2][1]]
    bb=[math.dist(f[0][3:6],f[1][3:6]) for f in fr if f[0][1] and f[1][1]]
    tot.append((len(fr)*DT,rec,S.mean(vr) if vr else 0,S.mean(bb) if bb else 0))
    if n<4:
        print('episode %d (x y z cap vitesse) toutes les 30 s'%ep)
        for i in range(0,len(fr),150):
            row=[]
            for u in fr[i]:
                j=max(i,1); sp=math.dist(fr[j][fr[i].index(u)][3:6],fr[j-1][fr[i].index(u)][3:6])/DT
                row.append('%6.0f %6.0f %5.0f %4.0f %3.0f'%(u[3],u[4],u[5],math.degrees(u[8]),sp))
            print('  t=%3.0f  B0 %s | B1 %s | R %s'%(i*DT,row[0],row[1],row[2]))
def m(sel,b,k):
    x=[t[1][b][k] for t in sel if t[1][b]]; return S.mean(x) if x else float('nan')
for name,sel in (('victoires',[t for t in tot if t[0]<299]),('nuls',[t for t in tot if t[0]>=299])):
    if not sel: continue
    print(name,len(sel),'duree %.0f vRouge %.0f bleu-bleu %.0f'%(S.mean(t[0] for t in sel),S.mean(t[2] for t in sel),S.mean(t[3] for t in sel)))
    for b in (0,1): print('  bleu%d d0 %.0f dmin %.0f dmoy %.0f dfin %.0f v %.0f nez<45 %.2f dos>135 %.2f dAlt %.0f'%((b,)+tuple(m(sel,b,k) for k in range(8))))
near=[min(t[1][b][1] for b in (0,1) if t[1][b]) for t in tot]
print('approche minimale du bleu le plus proche: mediane %.0f, <1200 m dans %d/%d'%(S.median(near),sum(x<1200 for x in near),len(near)))
