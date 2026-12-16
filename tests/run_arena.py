"""Final exam: the AIs play each other on all CPU cores. Writes weights/results.json. Run: python3 tests/run_arena.py"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKERS = 8                                    # fewer than the cores, so timed moves are not starved

def part(a, b, pairs, seed):
    out = subprocess.run(['deno', 'run', '--quiet', '--no-config', '--allow-read=' + ROOT, ROOT + '/tests/arena.js', a, b, str(pairs),
                          '--seed', str(seed), '--json', '1'], check=True, capture_output=True, text=True).stdout
    return json.loads(out)

def match(a, b, pairs):
    with ThreadPoolExecutor(WORKERS) as ex:
        r = list(ex.map(lambda i: part(a, b, max(1, pairs // WORKERS), 1000 + 7919 * i), range(WORKERS)))
    w, d, l = (sum(x[k] for x in r) for k in 'wdl'); n = w + d + l; p = (w + d / 2) / n
    err = 196 * (p * (1 - p) / n) ** 0.5
    dep = ' '.join(f'{k}: depth {sum(x["depths"][k][0] for x in r) / sum(x["depths"][k][1] for x in r):.1f}' for k in r[0]['depths'])
    print(f'{a:>10} vs {b:<10} {w:4d} won {d:3d} drawn {l:4d} lost  = {100 * p:5.1f}% (+-{err:.1f})  {dep}', flush=True)
    return dict(a=a, b=b, won=w, drawn=d, lost=l, percent=round(100 * p, 1))

if __name__ == '__main__':
    info = json.load(open(ROOT + '/weights/value.json'))['info']
    M = [match('old', 'random', 400), match('net@100', 'random', 48), match('net@100', 'old', 48), match('net@100', 'simple@100', 160)]
    M += [match('net:1', 'simple:1', 400), match('net:4', 'simple:4', 160)]
    M += [match('level:1', 'random', 200)] + [match(f'level:{i + 1}', f'level:{i}', 200 if i < 3 else 80 if i == 3 else 24) for i in range(1, 5)]
    json.dump(dict(minutes=round(info['minutes']), games=info['games'], bars=[round(m['percent']) for m in M[:4]], matches=M),
              open(ROOT + '/weights/results.json', 'w'), indent=1)
