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
import json, os, glob
# AUDIT (trial branch only): tables from the per-episode reward traces and replays of the recalls.
work, project = sys.argv[1], sys.argv[2]
names = list(json.load(open(os.path.join(project, 'task.json')))['rewards'].keys())
SUCCESS = (1, 2)
def load(model, stage):
    path = os.path.join(work, 'trace-%s-%s.txt' % (model, stage))
    eps = collections.OrderedDict()
    if not os.path.exists(path): return eps
    for line in open(path):
        f = line.split()
        if not f or f[0] != 'TRACE': continue
        seed, slot, leader, patrol, outcome, decisions = int(f[1]), int(f[3]), int(f[4]), int(f[5]), int(f[6]), int(f[7])
        seconds, raw, disc = float(f[8]), float(f[9]), float(f[10])
        ch = [float(x) for x in f[11:]]
        eps.setdefault(seed, []).append(dict(slot=slot, leader=leader, patrol=patrol, outcome=outcome, decisions=decisions,
            seconds=seconds, raw=raw, disc=disc, rawc=ch[0::2], discc=ch[1::2]))
    return eps
def team(ep, key): return S.mean(a[key] for a in ep)
def mean(x):
    x = list(x); return S.mean(x) if x else float('nan')
stages = sorted({os.path.basename(p).split('-', 2)[2][:-4] for p in glob.glob(os.path.join(work, 'trace-*-*.txt'))})
models = ('BEST', 'LATEST')
data = {(m, s): load(m, s) for m in models for s in stages}
print('AUDIT OBJECTIF: per agent and per episode; raw = undiscounted sum, disc = discounted per decision from the first decision')
print('\n== 1. Per stage and model')
print('stage model n success length_s raw disc raw/s | leader raw disc | wingman raw disc | success: raw disc | failure: raw disc')
for s in stages:
    for m in models:
        eps = data[(m, s)]
        if not eps: continue
        ok = [e for e in eps.values() if e[0]['outcome'] in SUCCESS]; ko = [e for e in eps.values() if e[0]['outcome'] not in SUCCESS]
        lead = [a for e in eps.values() for a in e if a['leader']]; wing = [a for e in eps.values() for a in e if not a['leader']]
        print('%s %s %d %d/%d %.1f %.2f %.2f %.3f | %.2f %.2f | %.2f %.2f | %.2f %.2f | %.2f %.2f' % (s, m, len(eps), len(ok), len(eps),
            mean(e[0]['seconds'] for e in eps.values()), mean(team(e, 'raw') for e in eps.values()), mean(team(e, 'disc') for e in eps.values()),
            mean(team(e, 'raw') / e[0]['seconds'] for e in eps.values()),
            mean(a['raw'] for a in lead), mean(a['disc'] for a in lead), mean(a['raw'] for a in wing), mean(a['disc'] for a in wing),
            mean(team(e, 'raw') for e in ok), mean(team(e, 'disc') for e in ok), mean(team(e, 'raw') for e in ko), mean(team(e, 'disc') for e in ko)))
print('\n== 2. Channels per stage and model (per agent and episode, raw / disc), non-zero only')
for s in stages:
    for m in models:
        eps = data[(m, s)]
        if not eps: continue
        row = []
        for c, name in enumerate(names):
            r = mean(S.mean(a['rawc'][c] for a in e) for e in eps.values()); d = mean(S.mean(a['discc'][c] for a in e) for e in eps.values())
            if abs(r) > 1e-9: row.append('%s %.2f/%.2f' % (name, r, d))
        print(s, m, '; '.join(row))
print('\n== 3. Same seeds: BEST success then LATEST failure (regressions)')
print('stage regressions failure_raw>success_raw failure_disc>success_disc mean_raw_gain mean_disc_gain | improvements')
tot = [0, 0, 0]
for s in stages:
    b, l = data[('BEST', s)], data[('LATEST', s)]
    reg = [k for k in b if k in l and b[k][0]['outcome'] in SUCCESS and l[k][0]['outcome'] not in SUCCESS]
    imp = [k for k in b if k in l and b[k][0]['outcome'] not in SUCCESS and l[k][0]['outcome'] in SUCCESS]
    more_raw = [k for k in reg if team(l[k], 'raw') > team(b[k], 'raw')]; more_disc = [k for k in reg if team(l[k], 'disc') > team(b[k], 'disc')]
    tot = [tot[0] + len(reg), tot[1] + len(more_raw), tot[2] + len(more_disc)]
    print('%s %d %d %d %.2f %.2f | %d' % (s, len(reg), len(more_raw), len(more_disc), mean(team(l[k], 'raw') - team(b[k], 'raw') for k in reg),
        mean(team(l[k], 'disc') - team(b[k], 'disc') for k in reg), len(imp)))
print('total %d %d %d' % tuple(tot))
print('\n== 4. Every episode (stage model seed outcome seconds raw disc leader_raw leader_disc)')
for s in stages:
    for m in models:
        for seed, e in data[(m, s)].items():
            lead = [a for a in e if a['leader']]
            print(s, m, seed, e[0]['outcome'], '%.1f %.2f %.2f %.2f %.2f' % (e[0]['seconds'], team(e, 'raw'), team(e, 'disc'), mean(a['raw'] for a in lead), mean(a['disc'] for a in lead)))
# Trajectories of the leaders against their racetrack, from the replays.
def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
def track_error(p, x, y):
    c, s = math.cos(p[4]), math.sin(p[4]); dx, dy = x - p[1], y - p[2]
    along, across = dx * c + dy * s, -dx * s + dy * c
    over = max(abs(along) - p[5] / 2, 0.0)
    return math.hypot(over, across) - p[6]
print('\n== 5. Leader of patrol 0 against its racetrack (replays); lateral = distance to the track line, + outside')
print('stage model episode seconds mean|lat| max|lat| mean_dz max|dz| speed turns')
for path in sorted(glob.glob(os.path.join(work, 'replay-*-*.ppkr'))):
    m, s = os.path.basename(path)[:-5].split('-', 2)[1:]
    eps = collections.OrderedDict()
    for ep, st, o in frames(path):
        a = o['aircraft']; eps.setdefault(ep, []).append((a[0:13], o['patrols'][0:7]))
    for ep, fr in eps.items():
        B = [f[0] for f in fr if f[0][1]]; P = fr[0][1]
        if len(B) < 3: continue
        lat = [track_error(P, b[3], b[4]) for b in B]; dz = [b[5] - P[3] for b in B]
        sp = mean(math.dist(B[i][3:6], B[i - 1][3:6]) / 0.2 for i in range(1, len(B)))
        turns = sum(wrap(B[i][8] - B[i - 1][8]) for i in range(1, len(B))) / (2 * math.pi)
        print('%s %s %d %.0f %.0f %.0f %.0f %.0f %.0f %.2f' % (s, m, ep, len(fr) * 0.2, mean(abs(v) for v in lat), max(abs(v) for v in lat), mean(dz), max(abs(v) for v in dz), sp, turns))
        if s == '1v0' and ep == 4:
            print('  seed 940005 every 10 s: t x y z heading_deg speed lateral dz')
            for i in range(0, len(B), 50):
                j = max(i, 1); v = math.dist(B[j][3:6], B[j - 1][3:6]) / 0.2
                print('  %3.0f %6.0f %6.0f %5.0f %4.0f %3.0f %5.0f %5.0f' % (i * 0.2, B[i][3], B[i][4], B[i][5], math.degrees(B[i][8]), v, lat[i], dz[i]))
