#!/usr/bin/env python3
"""The MIL program attribute ANEBinaryPoint on H17: the value reaches bits 8:13 of 0x4904 in the matmul compute task and
nothing else, a program without it keeps its bytes, and a request that has no encoding is refused by name.

Usage: tests/test_h17_binary_point_cli.py path-to-mil-hwxc
"""
import hashlib
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile

from timeouts import scaled_timeout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research'))
import mint_oracles as mint  # noqa: E402
from h13_td import diff_tasks  # noqa: E402

COMPILER = str(Path(sys.argv[1]).resolve())
SHAPES = [(m, k, n) for m in (1, 2, 8, 64) for k in (256, 512, 1024) for n in (256, 512, 1024)]
# SHA-256 over the programs of SHAPES without the attribute, as the compiler emitted them before it read the attribute.
DEFAULT_SHA256 = 'fa2860f476a9b153b96a4fc3a5e4e06a35052445018553072b5618f850db70b4'
DEFAULT_WORD = 0x103c00  # binary point 16
H17 = ('--target', 'H17', '--format', 'hwx')
MATMUL = mint.matmul(256, 256, 1, True)['mil']
CHAIN = MATMUL.replace('  } -> (product);', '''\
    tensor<fp16, [1, 256]> last = matmul(transpose_x = f, transpose_y = ty, x = product, y = w)[name = string("last")];
  } -> (last);''')

INVALID = ('int32(3)', 'int32(32)', 'int32(-1)', 'int32(4294967312)', 'int32(18446744073709551620)', 'int32(0x10)',
           'int32(16.0)', 'int32(x = 16)', 'int32(16, 16)', 'int32()', '16', 'fp16(16)', 'string("16")',
           'tensor<int32, []>(16)', 'int32(16), ANEBinaryPoint = int32(16)')
UNNAMED = ('ANEBinaryPoint(int32(24))', 'ANEBinaryPoint')
UNSUPPORTED = (  # each program compiles without the attribute
    ('h17', H17, mint.convolution(1, 64, 128, 112, False)['mil']),
    ('h17', H17, mint.binary_runtime('add', (1, 64, 1, 1))['mil']),    # decoded template
    ('h17', H17, mint.binary_runtime('add', (1, 64, 28, 28))['mil']),  # formula PE task
    ('h17', H17, mint.unary('relu', 64)['mil']),
    ('h14', ('--target', 'H14'), MATMUL),
    ('h18', ('--target', 'H18', '--format', 'hwx'), mint.unary('relu', 64)['mil']),
    ('mil.import', ('--target', 'H13'), MATMUL),
    ('mil.import', ('--target', 'H16G'), (ROOT / 'tests/fixtures/conv_relu.mil').read_text().replace('/weights/weight', '/weights')),
    ('mil.import', ('--target', 'H16G', '--format', 'hwx'), mint.convolution(1, 64, 128, 112, False)['mil']),
    ('mil.import', ('--target', 'H14', '--schedule', 'spatial'), mint.convolution(1, 64, 128, 112, False)['mil']),
)


def compile_mil(root, mil, weights, flags=H17):
    output = root / 'package'
    shutil.rmtree(output, ignore_errors=True)
    # mint.blob leaves the type out of the chunk header, which moves the payload to file offset 0.
    header = struct.pack('<II56xIIQQ40x', 1, 2, 0xDEADBEEF, 1, len(weights), 128)
    (root / 'weights.bin').write_bytes(header + weights)
    (root / 'model.mil').write_text(mil)
    result = subprocess.run([COMPILER, '--mil', str(root / 'model.mil'), '--model-root', str(root), '--output', str(output),
                             *flags], capture_output=True, text=True, timeout=scaled_timeout(120))
    if result.returncode == 0:
        assert list(output.iterdir()), 'success without a package'
        return [path.read_bytes() for path in sorted(output.glob('program-*.hwx'))]
    assert result.returncode == 65 and not output.exists(), (result.returncode, result.stderr)
    return result.stderr


def requesting(mil, value):
    assert mil.count('[buildInfo = ') == 1
    return mil.replace('[buildInfo = ', f'[ANEBinaryPoint = {value}, buildInfo = ')


def check_program(data, default, b):
    word = 0x100000 | (((b - 20) & 63) << 8)
    at = default.index(struct.pack('<I', DEFAULT_WORD))
    assert data == default[:at] + struct.pack('<I', word) + default[at + 4:], f'B={b} moves other bytes'
    staging, compute = (diff_tasks(*pair) for pair in zip(*(
        mint.parse_hwx(program, 'h17')['task_descriptors'] for program in (default, data)), strict=True))
    assert not staging, staging
    assert compute == ([] if b == 16 else [{'kind': 'register', 'address': '0x04904', 'left': f'0x{DEFAULT_WORD:08x}',
                                            'right': f'0x{word:08x}'}]), compute


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        digest = hashlib.sha256()
        for m, k, n in SHAPES:
            weights = random.Random(m * k * n).randbytes(2 * k * n)
            mil = mint.matmul(k, n, m, True)['mil']
            default, = compile_mil(root, mil, weights)
            digest.update(default)
            for b in range(4, 32) if (m, k, n) == SHAPES[0] else (20,):
                data, = compile_mil(root, requesting(mil, f'int32({b})'), weights)
                check_program(data, default, b)
        assert digest.hexdigest() == DEFAULT_SHA256, digest.hexdigest()

        weights = random.Random(1).randbytes(2 * 256 * 256)
        programs = [compile_mil(root, mil, weights) for mil in (CHAIN, requesting(CHAIN, 'int32(24)'))]
        assert [len(files) for files in programs] == [2, 2]
        for default, data in zip(*programs):
            check_program(data, default, 24)

        # Leading zeros are still decimal.
        assert compile_mil(root, requesting(MATMUL, 'int32(004)'), weights) == \
            compile_mil(root, requesting(MATMUL, 'int32(4)'), weights)
        for value in INVALID:
            assert 'error [mil.import.invalid-binary-point]' in compile_mil(root, requesting(MATMUL, value), weights), value
        for attribute in UNNAMED:
            mil = MATMUL.replace('[buildInfo = ', f'[{attribute}, buildInfo = ')
            assert 'error [mil.import.invalid-binary-point]' in compile_mil(root, mil, weights), attribute
        operation = MATMUL.replace('[name = string("product")]', '[name = string("product"), ANEBinaryPoint = int32(16)]')
        assert 'error [mil.import.invalid-binary-point]' in compile_mil(root, operation, weights)
        for prefix, flags, mil in UNSUPPORTED:
            uniform = mint.half_payload(256 * 256)
            assert isinstance(compile_mil(root, mil, uniform, flags), list), (flags, mil)
            refusal = compile_mil(root, requesting(mil, 'int32(20)'), uniform, flags)
            assert f'error [{prefix}.unsupported-binary-point]' in refusal, (flags, mil, refusal)
    print(f'H17 binary point: PASS ({len(SHAPES)} shapes, B 4-31, {len(INVALID) + len(UNNAMED) + 1} invalid and '
          f'{len(UNSUPPORTED)} unsupported requests refused)')


if __name__ == '__main__':
    main()
