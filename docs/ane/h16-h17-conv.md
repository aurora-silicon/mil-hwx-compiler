# Formula-built H16G and H17 convolutions

**MobileNetV1 224 runs on the H17 ANE as one linked program.** On the J700
(Neo, A18 Pro, T8140) the 28-task program compiled by
`tools/h16-mobilenet/mobilenet.py --target H17` with real weights gave top-1
16/16 against the float64 reference, at a host p50 of 1.744 ms per inference
(200 runs, one submit, research harness). See "Device evidence" below. H16G
emits the same network; it has not executed on a J616s yet.

What the backend covers:

- every MobileNetV1 224 convolution: 1x1 at 32..1024 channels, 3x3 depthwise
  at stride 1 and 2, the 3->32 stride-2 stem, all with bias and fused ReLU;
- stride 2 in Apple's zero-skipping sparse kernel form
  ([stride-2 facts](h16-h17-stride2-sparse-kernel-facts.md)); dense stride-2
  kernels hang the H17 engine and are never emitted;
- `--schedule linked`: all layers in one program, intermediates in DRAM
  scratch (slot 3, two ping-pong regions) with the DependencyMode edge;
- `--schedule linked-strip` (H17): chains of dense 1x1 convolutions in
  horizontal strips, intermediates in the L2 and no DRAM scratch
  ([strip chains](#strip-chains-h17-l2-intermediates)).

Descriptor parity holds for all 38 single-task and two-chain oracles per
target and every kernel section, dense and sparse, matches Apple's SHA-256.

The source facts are the sanitized `research/oracles/{h13,h16,h17}/conv_desc_*.json`
from `research/h16g-h17-conv-oracles`. They contain decoded fields, source MIL,
metadata and hashes, never Apple-produced binary payloads. Implementation uses
our existing MIT-licensed stride-1 packer. Public register names and packed
record grammar are documented by
[coreml_to_ane_hwx](https://github.com/freedomtan/coreml_to_ane_hwx/blob/ce54664e787976b646c450ceabed1731b506a4cd/hwx_dump/h16_register_map.md)
(BSD-3-Clause). No code from unlicensed sources was copied.

## Reproduce

```
make test-h16g test-h17
make test-h13 test-h13-parity test-h17-parity
python3 tools/h16-mobilenet/emit_measured.py build/measured-h16-h17
python3 tools/h16-mobilenet/mobilenet.py build/mn-h17 --target H17 --weights mobilenet_v1_1_224_quant.tflite
build/mil-hwxc --target H16G --format hwx --mil model.mil --model-root model --output out
build/mil-hwxc --target H17 --format hwx --mil model.mil --model-root model --output out
```

H16G's existing default staged path remains available; `--format hwx`
selects the new measured conv backend. H17 routes conv graphs to this backend
and preserves its existing elementwise parity path. The new manifest states
`deviceValidated: false`. Output contains a `program-0.hwx` and its surface
layout in `manifest.json`; weights reside in `__KERN_0`, and the relocation
points there as a 64-bit operand. `__TEXT/__const` contains zeros. The H17
convolution path uses H16-style resource metadata with the H17 architecture
and ISA tags, rather than routing its weight section to elementwise constants.
Legacy corpus-based size caps have been replaced with checks against the
32-bit HWX file-offset representation; no macOS software size cap is imposed.

## Shape formulas and measured schedule

External fp16 NCHW rows are `align64(2*W)`, planes are `row*H`, and allocations
are rounded to 16 KiB. Internal L2 rows are distinct: pointwise uses
`2*min(W,64)`; regular/depthwise 3x3 uses `2*W`. Source stride is
`Cin*internalRow + schedule.sourceSkew`. Result base is input rows times this
stride for standalone forms; resident chains use the measured ping-pong
allocation and cumulative kernel bases. Result stride uses the measured
result-row mode plus skew. In particular a resident depthwise result has a
measured `0x80` skew, not the standalone width-56 skew of `0x40`.

| Geometry (Cin→Cout, square input) | TileHeight | Source skew | Common 0x3c | Executable |
| --- | ---: | ---: | ---: | --- |
| 1x1 64→64 @64 | 64 | 0 | 0x210000 | yes |
| 1x1 32→64 @112 | 112 | 0x50 | 0x231100 | yes |
| 1x1 64→128 @112 | 80 | 0x50 | 0x231100 | yes |
| 1x1 64→128 @56 | 56 | 0x50 | 0x240000 | yes |
| dense 3x3 64→64 @112 | 112 | 0 | 0x200000 | yes |
| depthwise 3x3 C32 @112 | 112 | 0x50 | 0x230000 | yes |
| dense 3x3/s2 3→32 @224 | 112 | 0 | 0x230000 | yes (sparse) |
| depthwise 3x3/s2 C64 @112 | 56 | 0 | 0x210000 | yes (sparse) |
| depthwise 3x3/s2 C128 @56 | 28 | 0x30 | 0x220000 | yes (sparse) |

The round-2 and round-3 rows (MobileNetV1 widths 128..1024 at 56/28/14/7,
stride-2 depthwise C256/C512, bias) are in the table in
`plugins/H16G/Encoding/H16ConvProgram.cpp`. A biased layer without its own
measured row takes the plain row's schedule; the measured bias rows show the
same Common value except 512->1024 @7.

Only square batch-one SAME, unit dilation, dense or depthwise groups are
covered. Bias sets NE `0x4904` bit `0x10` and adds one bias row per lane. ReLU sets NE MAC bit 16. Dense stride-1 chunks are
`align64(2*Cin*k*k*Cout/16)`; depthwise substitutes one for Cin. Sixteen local
chunk offsets follow the cumulative sizes. Reset-default size 64 is omitted.

H17 applies the explicit generation delta: Common `0x4c=0x200000`, mandatory
NE `0x4900=0x10000082` plus sparse bit `0x100`, destination low byte `0x21`,
bit 27 of Common `0x3c` on measured dense 3x3, and the measured middle-task
header flag. H16G uses `0x100000`, omits the dense NE baseline, and writes
destination `0x31`. Packed-record selection recomputes task sizes after the
H17 NE write.

Two resident schedules are descriptor-tested: depthwise C64/s2→pointwise
C128, and pointwise C64→depthwise C64/s2→pointwise C128. External DMA appears
at the endpoints only; task IDs, local chunk offsets, cumulative kernel bases,
L2 bases and chain flags are rebuilt. These two L2 forms stay a descriptor
API. Executable chains use the DRAM edges or, for 1x1 chains on H17, the strip
encoder, both described below.

## Wide surfaces: the denoise grid (H16G)

A 2x2 space-to-depth grid of a 1080p luma frame is 960x540. Five standalone
biased layers at that size have measured rows: 1x1 4->32, depthwise 3x3 C32,
1x1 32->32, dense 3x3 32->32 and 1x1 32->16. Wide surfaces add four named
schedule facts:

- Source tile width (`tileWidth`): the source row holds this many pixels
  (128, 104, 256, 104 and 64 for the five rows) instead of the full width.
  Source stride, plane and result base follow from it with the existing
  formulas.
- Outputs per kernel chunk (`chunkOutputs`): the 32-output dense layers put
  4 outputs in each chunk and the 16-output layer 8, so each group of outputs
  repeats over 16*G/Cout consecutive chunks. Inside a chunk the bias row comes
  first, then one row per input channel and tap holding the group's outputs.
  The 4->32 layer keeps Cout/16 = 2.
- Result rows (`resultRows`): the depthwise row places its result base after
  TileHeight+1 input rows (273), not TileHeight+k-1.
- Header window (`headerWindow`): only the dense 3x3 row sets the 0xfff800
  bits of header word 4.

Output channel count 16 is the reset value of `0x1c` and is not written.
`tests/test_h16g_denoise_grid_parity.py` checks every register, the header
(except ExeCycles), the tensors and the kernel section hash of all six layers
against `research/oracles/h16/denoise_grid_*.json`, decoded from the macOS
compiler's output for the same MIL and weights. On a J616s with Linux, each
layer matches a CPU fp16 reference (relL2 8e-5 to 2e-4) and the six-layer
DRAM chain runs a 960x540 frame in 3.8 ms of firmware time (relL2 6e-4).

## Parity and report corrections

Every register (including omitted/default fields), packed record, task size,
ID and known header word is checked against all 38 single-task and two-chain
oracles for each target. **Only header[1] ExeCycles is excluded**; the encoder
writes zero and makes no runtime claim about that unknown hint. All 36
single-task kernel sections, dense and sparse, plain and biased, must match
Apple's SHA-256, and nonuniform input weights must change the kernel section.

The campaign uses the legacy `mint_oracles.blob` header layout. As already
explained by `research/mint_conv_probes.py:blob_view`, its resolved constant
starts at file offset zero and includes the synthetic file header before the
0.5 payload. Hash tests reconstruct that source-owned input view, rather than
assuming a flat array of 0.5 values or changing production packing to fit an
incorrect test input. Ordinary correctly formed BLOBFILE inputs are supported;
the nonuniform-weight package test checks that their real payload is used.

The field report counts seventeen tasks; the twelve decoded programs actually
contain fifteen (ten singles, one pair and one triple).

The field report says no CacheDMA words are written. The decoded JSON instead
contains `0x5900`, `0x5904`, `0x5918`, `0x5928`, `0x592c` on final tasks and
stage-tagged `0x5908` on final resident-chain tasks. The encoder preserves
these decoded facts and tests them. The resident depthwise result skew above
is another schedule-specific fact which must not be extrapolated from the
standalone result-skew formula.

## Unknowns and refusals

- Sparse H16/H17 byte grammar. The stride-2 section hashes differ from H13;
  neither H13 sparse bytes nor a zero placeholder can substitute for weights.
  Descriptor-only chunk sizes describe the campaign BLOBFILE view.
- Bias packing/epilogue, later MobileNet channel counts/spatial widths,
  output-channel splitting, general tiling/skew/result-mode selection, VALID,
  custom padding, dilation, rectangular kernels and non-depthwise groups.
- DRAM dependency synchronization. The H13 linker retains its tested producer
  TSE+TSR and consumer TileDMASrc DependencyMode behavior. H16/H17 have a
  different header: header[6] is not H13's control word. The public map places
  source DependencyMode at bits 28–29 and exposes CacheDMA TaskSync, but the
  focused conv corpus has no DRAM producer/consumer edge. Copying H13 control
  bits or enabling a guessed H16 handshake would not be a validated port.
- General L2 capacity and allocator policy outside the 1x1 strip chains, and
  the meanings of generation bits, destination modes, and cost hints beyond the
  recorded forms.
- Harness/kernel ABI execution. A readable HWX package and field parity do not
  establish ABI compatibility or numerical correctness on a device.

The existing lane-a graph has 28 bias-enabled convolutions, starts with the
space-to-depth 16→32 stem at 112, and uses later 256/512/1024 widths plus
stride-2 pointwise layers. Those are outside the supplied H16/H17 facts.
Reproduce the exact attempt and a layer-by-layer descriptor coverage report:

```
python3 tools/h16-mobilenet/coverage.py build/mobilenet-h16-h17
```

The tool saves the same random-weight graph and parameters as
`tools/h13-mobilenet`, attempts `--schedule linked` on both targets, writes
`coverage.json`, and exits 2 on refusal. It never labels a refusal or an
H13-relabelled object as an H16/H17 package. Wider decoded schedule/bias/sparse
and DRAM-edge evidence is needed before full-model loadable packages can be
emitted.

## Linked programs (DRAM edges)

`--schedule linked` keeps every layer's measured standalone task and links the
tasks through DRAM scratch. Measured fields (round-2 DRAM chain):

- producer (every non-final task): TileDMADst `0x5100` low byte `0xe1` (H17)
  or `0xf1` (H16G), task index in bits 16..23, destination relocated on BAR
  slot 3; no CacheDMA block;
- consumer (every non-first task): TileDMASrc `0x4d00 = 0x20000021 | index<<16`
  (DependencyMode bit 29), source relocated on BAR slot 3;
- headers: first `0x68`/`0x00fff868`, middle `0x00fff800` (H17) or
  `0x00fff820` (H16G), last `0x04000000`/`0x00fff860`; word 7 `0x1fffffff`
  on every non-final task;
- kernel bases are the running sum of the per-layer sections, which are
  packed back to back; scratch holds two regions, each the largest
  intermediate allocation; the program descriptor is the scratch-backed
  `0x8c0` form.

On the J700 the round-2 consumer form (low byte `0x41`, `0x4d08 = 0x4e`) and
this DependencyMode-only form gave identical, deterministic results; without
the dependency fields the chain races. The two measured L2-resident chains
remain descriptor parity only.

## Strip chains (H17, L2 intermediates)

`--schedule linked-strip` runs a chain of dense 1x1 fp16 convolutions without
DRAM scratch. The surfaces are cut into horizontal strips, and one strip
passes through every layer before the next one loads: task `s * layers + l` is
layer `l` of strip `s`. Only the first layer reads DRAM and only the last one
writes it. Each intermediate strip stays in the 2 MiB L2 until the next task
has used it.

`H17ResidentStrip.cpp` builds the tasks from the shapes. Its tiling, L2
layout, kernel order and synchronization follow
[aurora-silicon/vane](https://github.com/aurora-silicon/vane) at 3176eeb (MIT,
Copyright (c) 2026 Bartosz Nitka), which compiles such chains for H17 from
ONNX.

Covered layers: kernel 1x1, stride 1, one group, two or more input channels,
output channels a multiple of 16 up to 512, sides of 1 to 16384 pixels, at most
64 KiB of kernel per engine, optional bias and optional ReLU. The input, the
output and the DRAM scratch take at most 256 MiB each and the whole program at
most 512 MiB, because the Linux loader maps no more. Quantized weights, clip,
PE operations, pools and the sliced classifier are refused by name. The kernel
limit is the one vane uses. 1024 to 512 channels without a bias take exactly 64
KiB, and that has run on a device in this form. A bias adds one row to the
kernel, so the same layer with a bias is refused. With a bias, kernels up to 2
KiB per engine have run so far. Kernels just above 64 KiB are known to be
unsafe: an M5 Pro engine hung on biased 512 to 1024 layers that need 65,664
bytes.

- Strip height: the fewest strips that fit. The last strip may be shorter.
- L2 placement: the source stage, the intermediates and the result stage are
  each live together with their direct neighbours only. They alternate between
  offset 0 and the space above the larger neighbour. A result whose tiles are
  at least 32 pixels wide, or as wide as the row, leaves through a ring of
  `8 KiB << ocg` instead of a stage.
- Ordering: every task after the first waits for all earlier results (`0x4104`
  bit 5). The source DMA of every later strip also waits for the task before
  it (`0x4d00 = 0x10000021 | index<<16`: dependency kind 1, distance 0).
- Header word 7 names the 64 KiB L2 blocks that hold the intermediates a task
  reads or writes. It is zero when they are in DRAM.

`planStrips` falls back to the DRAM form when not even a one-row strip fits,
when the strips need more than 255 tasks, or when reading the kernels once per
strip costs more bytes than the DMAs of the intermediates request (row padding
is not counted). The manifest's `strips` record has the reason in `fallback`,
next to the strip count and height, the L2 peak and the bytes the DMA
descriptors request.

`proveStrips` then decodes the finished task stream, checks every register
against the shapes and follows every row from the input surface to the output
surface. A program is written only if all spans lie inside the 2 MiB, no span
is reused before its last use is ordered behind the reuse, each read sees
exactly the rows its producer wrote, every output row is written once, and the
input and output allocations hold every byte the DMAs address.

`--schedule linked-strip-dram` is the control: the same encoder with
whole-height tasks and the intermediates in DRAM scratch, two ping-pong
regions or one for a two-layer chain.

### Device evidence (M5 Pro, 2026-12-24)

Runs went through the Linux driver (`/dev/accel/accel0`) on a Mac17,9: 21
chains of 2 to 8 layers in the L2 form and in the DRAM form, 20 of them also
as one program per layer. 472 checks with 2,222 executions ended without an
ANE kernel warning or an engine restart. The L2 form gave the same bytes as the
DRAM form in every chain, and the same values at every other strip height
tried. The 15 integer chains, among them the Hadamard control `H² = 32I`,
equal the exact product, and the six random-weight chains equal vane's
simulator bit for bit.

Latency is the host clock around one in-place execute call, 200 to 500 calls
per form in shuffled blocks. The driver sleeps between its completion checks,
so calls land on steps. p10 is closer to the engine's own time, p50 is what a
caller sees.

| Chain | Strips | Scratch, DRAM → L2 | p10, DRAM → L2 | p50, DRAM → L2 |
| --- | --- | --- | --- | --- |
| 32→32→32 @256 (Hadamard) | 3 of 86 rows | 4 MiB → 0 | 176 → 177 us | 260 → 256 us |
| 32→32→32 @512 (Hadamard) | 9 of 57 | 16 MiB → 0 | 582 → 563 us | 603 → 613 us |
| 4 layers, 32 channels @256 | 4 of 64 | 8 MiB → 0 | 307 → 216 us | 394 → 295 us |
| 4 layers, 32 channels @512 | 16 of 32 | 32 MiB → 0 | 1124 → 754 us | 1152 → 772 us |
| 8 layers, 32 channels @256 | 4 of 64 | 8 MiB → 0 | 564 → 291 us | 650 → 372 us |
| 128→512→128 with ReLU @64 | 3 of 22 | 4 MiB → 0 | 178 → 87 us | 263 → 178 us |
| 128→512→128 with ReLU @128 | 9 of 15 | 16 MiB → 0 | 562 → 204 us | 602 → 288 us |
| 256→512→256 with ReLU @128 | 9 of 15 | 16 MiB → 0 | 591 → 368 us | 603 → 389 us |
| 3 layers, 512 channels @64 | 4 of 16 | 8 MiB → 0 | 262 → 263 us | 295 → 281 us |

The other chains gain 2 to 24 % at p50, except two 32-channel layers at
64x1024, which lost 6 % in this run and gained 2 % in an earlier one.

The DRAM form of 256→512→256 ran with tiles of 13 rows in its first layer. The
encoder now makes them 15 rows, which fill the L2 exactly. That program has not
run on a device. The other 41 programs of the 21 chains, one per form, are the
same bytes as the ones that ran.

A simple model fits these times. A task moves its DRAM reads and its DRAM
writes at the same time, at 57 to 60 GB/s each way, and the tasks run one
after another. In L2 the first layer only reads DRAM and the last one only
writes it, so two layers with equal surfaces take as long as through DRAM.
Every further layer costs only its compute time, 19 to 25 us instead of 64 to
73 us for 32 channels at 256x256. Letting a strip load while the one before it
still runs did not help (median 1.00x over 36 programs).

## Device evidence (J700, 2026-11-01)

All runs used a research harness that loads the HWX sections directly; the
clean kernel driver path is separate work. Mismatch counts are against the
float64 per-layer fp16 chain; the engine's accumulator is narrower than fp32,
so 1-ulp differences of a few percent per layer are expected.

| Run | Result |
| --- | --- |
| 23 stride-1 layers, real weights, standalone | all outputs written; 2.5-11 % of values 1 ulp off (estimated rel-L2 ~1e-4) |
| 5 stride-2 layers, sparse kernels, standalone | stem 1.8 %, depthwise 1.7-5.3 % 1-ulp mismatches, deterministic |
| 5 linked stride-1 segments (2-12 tasks) | dependency forms identical and deterministic; 11 layers linked take 54 % of their standalone engine time |
| full network, one 28-task program, 16 images | top-1 16/16 vs float64; host p50 1.744 ms, p90 1.747 ms, p99 2.204 ms; engine p50 38251 ticks at 24 MHz |

The scratch regions in the device run were 2 MiB each; the compiler sizes them
to the largest intermediate (1.75 MiB). The emitted object is otherwise
identical: same descriptors, same kernel bytes.

## H16G MobileNetV1 linked-L2 policies

H16G exposes three deliberately workload-specific schedules for the exact
biased 28-convolution MobileNetV1 1.0/224 graph:

- `linked-l2`: 26 internal edges in the 2 MiB circular L2 and edge 1 in one
  channel-3 `0xc4000` spill region;
- `linked-l2-schedule`: the same placement plus the measured 28 Common
  schedule words;
- `linked-l2-header`: the same placement and Common words plus the measured
  cost hints, dispatch limits and task masks.

All three omit TileDMA blocks for resident edges.  The only TileDMA endpoints
are external input, spill write, spill read and external output.  The graph
gate checks every shape, bias and ReLU position; the policies refuse H17 and
every non-prefix H16G graph instead of extrapolating the measured tables.
For diagnosis it also accepts exact 2..28-task leading prefixes, preserving
the original ReLU choice and making the last included task write the external
output.

For device diagnosis, `linked-l2-prefix-{1,2,4,8,26}` keeps only the first
named number of eligible edges resident (edge 0, then edges 2 through 26) and
leaves every other edge in DRAM.  A return from a resident run to DRAM is not
the ordinary standalone `ResultCfg=0x500172` form: that hybrid left the
source TileDMA/BAR state live and prefix-1's second execution used the raw
source selector `0x21` as a DVA high word.  Each such boundary now uses the
decoded spill pair (`ResultCfg=0x84a`, `SourceCfg=0x842`, destination/source
formats `0x08302031`/`0x08002031`) with complete task-local staging fields.
Edge 1 is byte-field identical to the measured Apple transition; a prefix
ending before edge 26 may add one shape-derived bridge at the end of its
resident run.

The offline bisection proof resolves every slot-3/6/7/8 BAR record twice from
the immutable descriptor addends, treats each low/high pair as one
little-endian u64, checks that addend against its mapping and
rejects the resident-source/standalone-result hybrid.  This proves that a
second execution does not depend on a ring or BAR cursor consumed by the
first.  Device qualification still runs prefix-1 twice before any larger
prefix because a firmware quarantine costs a reboot.

A truncated graph also keeps the terminal task's own result class.  The full
28-task graph ends in a direct 1x1 classifier (`ResultCfg=0x14a`), but the
two- and three-task prefixes end in staged schedules (`ResultCfg=0x142`).
Forcing the classifier's direct bit onto those prefix terminals can return a
plausible first result while leaving result state armed for the next EXECUTE.
The `linked-l2-hybrid-{legacy-terminal,linear-kernel,sentinel-geometry}`
two-task schedules isolate that bit, the linear KernelDMA group, and the
passing sentinel's first-edge base/row geometry respectively; they are qualification
artifacts, not general placement policies.

The DRAM ping-pong base is a 64-bit relocation operand.  A nonzero
`0x1c0000` region therefore encodes as low/high `(0x1c0000, 0)`.  Copying the
offset into both words produces `0x001c0000001c0000`; zero-offset two-task
sentinels cannot detect that error.  In prefix-1, task 3's edge-3 destination
is the first nonzero record and task 4 is its first consumer.
`linked-l2-baseline-spill` keeps all 26 resident edges while retaining the old
DRAM encoding for edge 1.  These are bisection-only schedules; they do not
generalize placement beyond this exact graph.

The implementation contains decoded field values and allocation rules, not a
captured object or payload.  Register names and record grammar come from the
BSD-3-Clause `coreml_to_ane_hwx` H16 map at revision `ce54664e`; model weights
remain caller-supplied.  `tests/test_h16g_mobilenet_l2.py` proves the task
count, complete source/result tuples, ring wrap, spill formats, four DMA
endpoints, schedule words and headers from decoded compiler output.
