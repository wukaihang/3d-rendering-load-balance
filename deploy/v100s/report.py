"""Show pilot measurements. Never export CPU times as GPU performance data."""
import csv
from math import ceil
from pathlib import Path
import sys

root = Path(sys.argv[1])
files = sorted(root.glob('*.csv'))
if not files:
    raise SystemExit('No rendered methods. Check PART and VARIANTS.')
for p in files:
    with p.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or 'wrong_pixels' not in rows[0]:
        raise SystemExit('Expected renderer CSV in '+str(p))
    r = rows[0]
    print(p.stem, r['backend'], r['mode'], len(rows), 'frames', end=' ')
    if r['mode'] == 'check':
        errs = [int(x['wrong_pixels']) for x in rows if x['wrong_pixels'] != 'NA']
        if errs:
            print('wrong_pixels', sum(errs))
            if len(errs)!=len(rows) or sum(errs)!=0:
                raise SystemExit('Incomplete or failed verification')
        else:
            print('single-device reference')
    elif 'payload_B' in r and r['backend']=='cuda':
        ms=sorted(float(x['draw_to_ready_ms']) for x in rows)
        logical=sum(int(x['payload_B'])+int(x['control_B']) for x in rows)
        print('P95_ms',ms[ceil(len(ms)*.95)-1],'remote_B',logical,
              'root_metadata_B',sum(int(x['root_metadata_B']) for x in rows),
              'build_ms',sum(float(x['build_ms']) for x in rows))
    elif r['backend'] == 'cuda':
        ms = sorted(float(x['draw_to_ready_ms']) for x in rows)
        print('P50_ms',ms[ceil(len(ms)*.5)-1], 'P95_ms',ms[ceil(len(ms)*.95)-1],
              'remote_bytes/frame',r['planned_remote_bytes'])
    else:
        print('host only')
