#!/usr/bin/env python3
"""Every linked-ring device-kit ANEC passes libane's bind-overrun rule.

Usage: test_h13_ring_kit_bind.py [COMPILER]
"""
import json
import importlib.util
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from timeouts import scaled_timeout

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(sys.argv[1] if len(sys.argv) > 1 else
                ROOT / 'build/mil-hwxc').resolve()


def main():
    if importlib.util.find_spec('numpy') is None:
        print('SKIP linked-ring kit bind test (NumPy unavailable)')
        return
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / 'ring-kit'
        env = dict(os.environ, MILC=str(COMPILER))
        subprocess.run(
            [sys.executable, str(ROOT / 'tools/h13-mobilenet/ring_kit.py'),
             str(out), '--refs', '0'],
            check=True, env=env, timeout=scaled_timeout(600))
        manifest = json.loads((out / 'kit.json').read_text())
        if manifest.get('libaneBindOverrunProgramsChecked') != 34:
            raise SystemExit('ring kit did not check all 34 ANEC programs')
        programs = list(out.rglob('program-0.anec'))
        assert len(programs) == 34
        for path in programs:
            manifest = json.loads(path.with_name('manifest.json').read_text())
            record = manifest['programs'][0]
            with path.open('rb') as binary:
                header = binary.read(0x1000)
            for binding in record['inputs'] + record['outputs']:
                tiles, = struct.unpack_from('<I', header, 0x28 + binding['index'] * 4)
                expected = tiles * 0x4000
                assert binding['allocationBytes'] == expected, (path, binding, expected)

    print('PASS linked-ring kit: all 34 ANEC programs fit libane bind extents')


if __name__ == '__main__':
    main()
