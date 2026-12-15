"""Check the GPUI worker using an isolated workspace and synthetic inputs."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
ops = [('health_check', {}), ('rpc', {'method': 'info'})]
if '--demo' in sys.argv:
    ops += [('predict_demo_case', {'id': i}) for i in (1, 2, 3)]
ops.append(('shutdown', {}))
with tempfile.TemporaryDirectory() as temp:
    env = dict(os.environ, ESUR_GPUI_WORKSPACE=temp, ESUR_ELECTRON_PRIVATE=temp,
               ESUR_WORKBENCH_ROOT=str(root), PYTHONUTF8='1', PYTHONPATH='',
               ESUR_WORKBENCH_OFFLINE='1', NKUST_IAI_API_KEY='')
    lines = [json.dumps(dict(protocolVersion='1.0', requestId=str(i),
                             operation=name, params=args)) for i,(name,args) in enumerate(ops)]
    p = subprocess.run([sys.executable, '-B', str(root/'desktop-gpui/python/esur_gpui_worker.py')],
                       input='\n'.join(lines)+'\n', cwd=temp, env=env, capture_output=True,
                       encoding='utf8', timeout=180, check=True)
    msgs = [json.loads(s) for s in p.stdout.splitlines()]
    assert msgs[0]['type'] == 'ready'
    replies = {m['requestId']:m for m in msgs if 'ok' in m}
    for i,(name, args) in enumerate(ops):
        m = replies[str(i)]
        if not m['ok']:
            raise RuntimeError((name, m.get('errorCode'), m.get('error')))
        print(name, 'OK')
        if name == 'predict_demo_case':
            pred = m['result']['prediction']
            expected = [0.9526630907933296, 0.9989934337154612, 0.014748806950285576][args['id'] - 1]
            print(args['id'], pred['score'], pred['threshold'], pred['positive'])
            assert abs(pred['score'] - expected) < 1e-7
            assert pred['threshold'] == 0.55 and pred['positive'] == (expected >= 0.55)
