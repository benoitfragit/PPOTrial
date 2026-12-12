"""Reads a 2v1 replay: every Blue missile launch (geometry at launch) and its outcome."""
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
DT = 0.2
eps = collections.OrderedDict()
for ep, st, o in frames(sys.argv[1]):
    a = o['aircraft']; m = o['missiles']
    blues = [a[0:13], a[13:26]]; red = a[117:130]
    mis = [m[i*5:i*5+5] for i in range(len(m)//5)]
    eps.setdefault(ep, []).append((blues, red, mis))
launches = []; per_episode = []
for ep, fr in eps.items():
    won = len(fr)*DT < 299; count = 0
    for i in range(1, len(fr)):
        blues, red, mis = fr[i]; _, redBefore, misBefore = fr[i-1]
        for s, x in enumerate(mis):
            if not (x[0] and x[4] == 0 and not misBefore[s][0]): continue
            count += 1
            alive = [b for b in blues if b[1]]
            if not alive or not red[1]: continue
            b = min(alive, key=lambda u: math.dist(u[3:6], x[1:4]))
            d = math.dist(b[3:6], red[3:6])
            off = abs(wrap(math.atan2(red[4]-b[4], red[3]-b[3]) - b[8]))
            rv = [(red[k]-redBefore[k])/DT for k in (3, 4)]
            los = [red[3]-b[3], red[4]-b[4]]
            n1 = math.hypot(*rv); n2 = math.hypot(*los)
            aspect = math.degrees(math.acos(max(-1, min(1, (rv[0]*los[0]+rv[1]*los[1])/(n1*n2))))) if n1 > 0 and n2 > 0 else float('nan')
            # Outcome: follow the missile until it is gone; a hit when the Red dies within a second of that.
            j = i; near = 1e9
            while j < len(fr) and fr[j][2][s][0]:
                if fr[j][1][1]: near = min(near, math.dist(fr[j][2][s][1:4], fr[j][1][3:6]))
                j += 1
            hit = any(not fr[k][1][1] for k in range(j, min(j+5, len(fr)))) or (j >= len(fr) and won)
            launches.append((ep, i*DT, d, math.degrees(off), red[5]-b[5], aspect, (j-i)*DT, near, hit))
    per_episode.append((won, count))
print('LECTURE TIRS: %d episodes, %d tirs bleus, %d touches' % (len(eps), len(launches), sum(l[8] for l in launches)))
for name, sel in (('victoires', [c for w, c in per_episode if w]), ('nuls', [c for w, c in per_episode if not w])):
    if sel: print('  %s: %d episodes, tirs par episode %.2f, episodes sans tir %d, episodes a 4 tirs %d' % (name, len(sel), S.mean(sel), sum(c == 0 for c in sel), sum(c >= 4 for c in sel)))
def row(name, sel):
    if not sel: print('  %s: aucun' % name); return
    print('  %s: n %d | distance %.0f | ecart au nez %.0f deg | dAlt rouge-bleu %.0f | aspect %.0f deg (0 = le rouge fuit, 90 = travers, 180 = face) | vol %.1f s | passage mini %.0f m'
          % (name, len(sel), S.mean(l[2] for l in sel), S.mean(l[3] for l in sel), S.mean(l[4] for l in sel), S.mean(l[5] for l in sel), S.mean(l[6] for l in sel), S.median(l[7] for l in sel)))
row('touches', [l for l in launches if l[8]]); row('rates  ', [l for l in launches if not l[8]])
for lo, hi in ((0, 15), (15, 30), (30, 46)):
    sel = [l for l in launches if lo <= l[3] < hi]
    if sel: print('  ecart au nez %d-%d deg: %d tirs, %d touches' % (lo, hi, len(sel), sum(l[8] for l in sel)))
for lo, hi in ((0, 45), (45, 135), (135, 181)):
    sel = [l for l in launches if lo <= l[5] < hi]
    if sel: print('  aspect %d-%d deg: %d tirs, %d touches' % (lo, hi, len(sel), sum(l[8] for l in sel)))
for lo, hi in ((0, 100), (100, 250), (250, 5000)):
    sel = [l for l in launches if lo <= abs(l[4]) < hi]
    if sel: print('  ecart d altitude %d-%d m: %d tirs, %d touches' % (lo, hi, len(sel), sum(l[8] for l in sel)))
print('  detail (episode t distance ecart_nez dAlt aspect vol passage touche):')
for l in launches: print('   %4d %5.0f %5.0f %4.0f %5.0f %4.0f %4.1f %5.0f %s' % (l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7], 'TOUCHE' if l[8] else 'rate'))
