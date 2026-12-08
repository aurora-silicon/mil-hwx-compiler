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
sys.path.insert(0, str(ROOT / 'research'))
from h13_td import split_h13_tasks
from inspect_anec import HEADER_BYTES, TILE_BYTES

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
            anec = path.read_bytes()
            first_bytes, count, stream_bytes = struct.unpack_from('<IIQ', anec, 8)
            tasks = split_h13_tasks(anec[HEADER_BYTES:HEADER_BYTES + stream_bytes],
                                    first_bytes // 4 - 1, count)
            source = struct.unpack_from('<I', tasks[0], 32)[0] & 31
            result = (struct.unpack_from('<I', tasks[-1], 32)[0] >> 12) & 31
            assert source == record['inputs'][0]['index'], (path, source)
            assert result == record['outputs'][0]['index'], (path, result)
            for binding in record['inputs'] + record['outputs']:
                tiles, = struct.unpack_from('<I', anec, 0x28 + binding['index'] * 4)
                expected = tiles * TILE_BYTES
                assert binding['allocationBytes'] == expected, (path, binding, expected)

    print('PASS linked-ring kit: all 34 ANEC programs fit libane bind extents')


if __name__ == '__main__':
    main()
