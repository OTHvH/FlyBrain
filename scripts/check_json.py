import json, sys

path = 'data/fly_elo_measured.json'
try:
    with open(path) as f:
        d = json.load(f)
except FileNotFoundError:
    print('FAIL: file not found:', path)
    sys.exit(1)
except json.JSONDecodeError as ex:
    print('FAIL: invalid JSON:', ex)
    sys.exit(1)

required = [
    'measured_elo', 'games_played', 'timestamp',
    'checkpoint_path', 'per_opponent', 'is_estimate'
]
missing = [k for k in required if k not in d]
if missing:
    print('FAIL: missing keys:', missing)
    sys.exit(1)
if d['measured_elo'] is None:
    print('FAIL: measured_elo is None')
    sys.exit(1)

print('PASS: measured_elo =', d['measured_elo'],
      '| is_estimate =', d['is_estimate'],
      '| games =', d['games_played'])
for o in d['per_opponent']:
    print(' ', o['name'],
          'W=%d D=%d L=%d' % (o['wins'], o['draws'], o['losses']))
