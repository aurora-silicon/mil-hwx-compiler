#include "H14Program.h"

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace ane::h14 {
namespace {

enum class ElementwiseKind : std::uint8_t { BinaryRuntime, BinaryScalar, Unary };

/// One nonzero fp16 halfword run of a decoded constant section.
struct ConstantRun {
    std::uint32_t index;
    std::uint16_t bits;
    std::uint32_t count;
};

struct OracleTaskTemplate {
    ElementwiseKind kind;
    std::uint8_t operation;
    ElementwiseShape shape;
    /// The second runtime operand's surface, which the decoded broadcast
    /// forms let differ from the result surface; equal to `shape` otherwise.
    ElementwiseShape operand;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    const ConstantRun *constants;
    std::size_t constantRuns;
    std::size_t constantBytes;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    /// H17 and H18 keep the 128-byte kernel table (LUT and scalar operands)
    /// that H14 keeps in its constant section in a __KERN_0 segment instead.
    const ConstantRun *kernel = nullptr;
    std::size_t kernelRuns = 0;
    std::size_t kernelBytes = 0;
};

/// One decoded Apple program for the scaled exp chain: exp, mul, add, mul, mul as one MIL program, three tasks. The constant section is the
/// exponential table; the scalar constants of the MIL sit in the task words.
struct OracleExpChainTemplate {
    std::uint32_t channels;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    std::size_t constantBytes;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    std::uint32_t scratchDescriptorWord;
};

struct OracleMatvecTemplate {
    std::uint32_t rows;
    std::uint32_t reduction;
    std::uint32_t columns;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
};

/// Which LUT layout a decoded normalization program's constant section holds.
/// The generator derives this from the recorded section hash, so the encoder
/// rebuilds the same bytes instead of guessing them from the operation.
enum class NormConstants : std::uint8_t {
    Zero,
    Exponential,
    ExponentialReciprocal,
};

struct OracleNormTemplate {
    NormOperation operation;
    ElementwiseShape input;
    ElementwiseShape output;
    std::uint32_t axisMask;
    bool keepDims;
    NormConstants constants;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    std::size_t constantBytes;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    std::uint32_t scratchDescriptorWord;
};


/// One decoded Apple convolution program, keyed by everything the compiler
/// knows before it picks one: the kernel, stride, group count, whether a bias
/// is folded in, and the two CHW surfaces.
struct OracleConvTemplate {
    std::uint32_t kernel;
    std::uint32_t kernelWidth;
    std::uint32_t stride;
    std::uint32_t groups;
    bool bias;
    ElementwiseShape input;
    ElementwiseShape output;
    const std::uint32_t *text;
    std::size_t textWords;
    std::uint32_t taskCount;
    std::size_t constantBytes;
    std::uint32_t programRecordCount;
    std::uint32_t unresolvedDescriptorWord;
    std::uint32_t scratchDescriptorWord;
};

#include "H14ElementwiseTemplates.inc"
#include "H17ElementwiseTemplates.inc"
#include "H18ElementwiseTemplates.inc"
#include "H14MatvecTemplates.inc"
#include "H14ExpChainTemplates.inc"
#include "H14NormTemplates.inc"
#include "H14ConvTemplates.inc"
// H14's exponential and reciprocal sections are the H13 tables byte-for-byte:
// research/mint_h14_norm_probes.py resolves every decoded H14 section against
// these words by SHA-256 before it emits a NormConstants kind.
#include "H13ElementwiseConstants.inc"

bool sameShape(ElementwiseShape left, ElementwiseShape right) {
    return left.channels == right.channels && left.height == right.height &&
           left.width == right.width;
}

const char *generationName(Generation generation) {
    switch (generation) {
        case Generation::H14: return "H14";
        case Generation::H17: return "H17";
        case Generation::H18: return "H18";
    }
    throw std::logic_error("unknown parity generation");
}

template <std::size_t N>
const OracleTaskTemplate *findElementwise(const OracleTaskTemplate (&table)[N],
                                          ElementwiseKind kind,
                                          std::uint8_t operation,
                                          ElementwiseShape shape,
                                          ElementwiseShape operand) {
    for (const auto &candidate : table)
        if (candidate.kind == kind && candidate.operation == operation &&
            sameShape(candidate.shape, shape) &&
            sameShape(candidate.operand, operand)) return &candidate;
    return nullptr;
}

const OracleTaskTemplate *elementwiseTemplate(Generation generation,
                                              ElementwiseKind kind,
                                              std::uint8_t operation,
                                              ElementwiseShape shape,
                                              ElementwiseShape operand) {
    switch (generation) {
        case Generation::H14:
            return findElementwise(kH14ElementwiseTasks, kind, operation, shape, operand);
        case Generation::H17:
            return findElementwise(kH17ElementwiseTasks, kind, operation, shape, operand);
        case Generation::H18:
            return findElementwise(kH18ElementwiseTasks, kind, operation, shape, operand);
    }
    throw std::logic_error("unknown parity generation");
}

const OracleExpChainTemplate *expChainTemplate(std::uint32_t channels) {
    for (const auto &candidate : kExpChainTasks)
        if (candidate.channels == channels) return &candidate;
    return nullptr;
}

const OracleMatvecTemplate *matvecTemplate(MatvecShape shape) {
    for (const auto &candidate : kMatvecTasks)
        if (candidate.rows == shape.rows &&
            candidate.reduction == shape.reduction &&
            candidate.columns == shape.columns) return &candidate;
    return nullptr;
}

const OracleNormTemplate *normTemplate(NormOperation operation,
                                       NormShape shape) {
    for (const auto &candidate : kH14NormTasks)
        if (candidate.operation == operation &&
            candidate.axisMask == shape.axisMask &&
            candidate.keepDims == shape.keepDims &&
            sameShape(candidate.input, shape.input) &&
            sameShape(candidate.output, shape.output)) return &candidate;
    return nullptr;
}

template <std::size_t N>
void putWords(std::vector<std::uint8_t> &bytes, std::size_t offset,
              const std::uint32_t (&words)[N]) {
    if (offset + N * sizeof(std::uint32_t) > bytes.size())
        throw std::logic_error("H14 constant table exceeds its decoded section");
    for (std::size_t index = 0; index != N; ++index)
        for (std::size_t byte = 0; byte != sizeof(std::uint32_t); ++byte)
            bytes[offset + index * sizeof(std::uint32_t) + byte] =
                static_cast<std::uint8_t>(words[index] >> (byte * 8));
}

/// Apple's H14 softmax sections hold the exponential table at offset 0 and,
/// when the reduced axis is not the last one, the reciprocal table in the
/// final 128 bytes; layer_norm and every reduction leave the section zero.
std::vector<std::uint8_t> normConstants(NormConstants kind, std::size_t size) {
    std::vector<std::uint8_t> bytes(size, 0);
    if (kind == NormConstants::Zero) return bytes;
    putWords(bytes, 0, kExpKERNWords);
    if (kind == NormConstants::ExponentialReciprocal)
        putWords(bytes, size - sizeof(kRecipKERNWords), kRecipKERNWords);
    return bytes;
}

std::vector<std::uint8_t> streamBytes(const std::uint32_t *text,
                                      std::size_t textWords) {
    std::vector<std::uint8_t> bytes(textWords * sizeof(std::uint32_t));
    for (std::size_t index = 0; index != textWords; ++index) {
        const auto value = text[index];
        for (std::size_t byte = 0; byte != sizeof(value); ++byte)
            bytes[index * sizeof(value) + byte] =
                static_cast<std::uint8_t>(value >> (byte * 8));
    }
    return bytes;
}

std::vector<std::uint8_t> runBytes(const ConstantRun *runs, std::size_t count,
                                   std::size_t size) {
    std::vector<std::uint8_t> bytes(size, 0);
    for (std::size_t run = 0; run != count; ++run) {
        const auto &entry = runs[run];
        for (std::uint32_t offset = 0; offset != entry.count; ++offset) {
            const std::size_t index = (entry.index + offset) * 2;
            if (index + 1 >= bytes.size())
                throw std::logic_error("H14 constant run leaves its section");
            bytes[index] = static_cast<std::uint8_t>(entry.bits);
            bytes[index + 1] = static_cast<std::uint8_t>(entry.bits >> 8);
        }
    }
    return bytes;
}

std::uint64_t alignTile(std::uint64_t value) {
    return (value + tileBytes - 1) & ~(static_cast<std::uint64_t>(tileBytes) - 1);
}

TensorLayout elementwiseTensor(std::uint32_t index, ElementwiseShape shape) {
    const std::uint64_t row = std::max<std::uint64_t>(64, shape.width * 2);
    const std::uint64_t plane = row * shape.height;
    const std::uint64_t bytes = plane * shape.channels;
    return {index, {1, shape.channels, shape.height, shape.width, plane, row},
            alignTile(bytes)};
}

/// Apple's matvec surface: one dense [1, 1, rows, width] fp16 plane whose row
/// stride is the logical row, without the 64-byte elementwise row padding.
TensorLayout matvecTensor(std::uint32_t index, std::uint32_t rows,
                          std::uint32_t width) {
    const std::uint64_t row = static_cast<std::uint64_t>(width) * 2;
    const std::uint64_t plane = row * rows;
    return {index, {1, 1, rows, width, plane, row}, alignTile(plane)};
}

/// The task stream and descriptor metadata every oracle template carries; the
/// caller supplies the constants and the surfaces.
Program streamProgram(const std::uint32_t *text, std::size_t textWords,
                      std::uint32_t taskCount,
                      std::uint32_t programRecordCount,
                      std::uint32_t unresolvedDescriptorWord) {
    Program program;
    program.taskStream = streamBytes(text, textWords);
    const auto sizes = taskSizes(program.taskStream);
    if (sizes.size() != taskCount)
        throw std::logic_error("H14 task stream task count differs from the oracle");
    program.firstTaskBytes = sizes.front();
    program.taskCount = taskCount;
    program.constantOffsetBytes =
        (program.taskStream.size() + 0x3f) & ~std::size_t(0x3f);
    program.programRecordCount = programRecordCount;
    program.unresolvedDescriptorWord = unresolvedDescriptorWord;
    return program;
}

Program oracleProgram(const OracleTaskTemplate &source, std::size_t inputCount) {
    if (inputCount != 1 && inputCount != 2)
        throw std::logic_error("H14 elementwise programs take one or two inputs");
    Program program = streamProgram(source.text, source.textWords,
                                    source.taskCount, source.programRecordCount,
                                    source.unresolvedDescriptorWord);
    program.constants = runBytes(source.constants, source.constantRuns,
                                 source.constantBytes);
    program.kernelTable = runBytes(source.kernel, source.kernelRuns,
                                   source.kernelBytes);
    program.inputs.reserve(inputCount);
    program.inputs.push_back(elementwiseTensor(5, source.shape));
    if (inputCount == 2)
        program.inputs.push_back(elementwiseTensor(6, source.operand));
    program.output = elementwiseTensor(4, source.shape);
    return program;
}

/// H17 constant-weight matmul with transpose_y = true, built from the shape
/// alone. Task 0 stages x [M, K] from DRAM into L2 as K rows of M halfwords;
/// task 1 streams the packed [N, K] weight through the sixteen KernelDMA
/// lanes and writes product [M, N] back to DRAM. Every field below is a rule
/// of (M, K, N); `supportsMatvecParity` limits the encoder to the shapes whose
/// Apple objects confirm those rules.
namespace h17matmul {
using U32 = std::uint32_t;
using Registers = std::map<U32, U32>;

/// One packed task: the nine H17 header words, the ordinary register writes
/// and the relocation operands (DMA bases and enables), which the record
/// grammar emits last with their BAR slot.
struct Task {
    std::array<U32, 9> header{};
    Registers registers;
    Registers relocations;
};

constexpr U32 kTileValues = 16;            // fp16 values per execution lane
constexpr U32 kL2WordBytes = 16;           // smallest L2 row and row skew
constexpr U32 kKernelLanes = 16;           // KernelDMA lanes 0x5520..0x555c
constexpr U32 kStagingTileValues = 128;    // staged source tile width
constexpr U32 kKernelLaneBankBytes = 64 * 1024;
constexpr std::uint64_t kL2BankBytes = 64 * 1024;
/// Header word 1 is the scheduler's cost: the task's DRAM bytes in units of
/// 51,200 bytes, rounded down. The program descriptor repeats the compute
/// task's cost in its unresolved word.
constexpr std::uint64_t kCostUnitBytes = 51200;
constexpr U32 kProgramRecordCount = 0x12;
/// The weight lives in __KERN_0; __TEXT/__const stays a 16 KiB zero section.
constexpr std::size_t kConstantBytes = 16 * 1024;

// BAR slots: the output surface first, then the input, then __KERN_0; the
// DMA enable words carry slot 4, as in the H16/H17 convolution tasks.
constexpr U32 kOutputSlot = 6;
constexpr U32 kInputSlot = 7;
constexpr U32 kKernelSlot = 8;
constexpr U32 kEnableSlot = 4;

/// NE 0x4904 bits 8:13 place the accumulator's binary point: a signed offset
/// from 20. The default word holds -4, binary point 16.
constexpr fields::Field kMacBinaryPoint{8, 6};
constexpr U32 kMacBinaryPointOrigin = 20;

// Header words shared with the H16/H17 convolution tasks.
constexpr U32 kHeaderFirstTask = 0x68;          // words 2 and 4 of task 0
constexpr U32 kHeaderLastTask = 0x04000000;     // word 2 of the final task
constexpr U32 kDispatchLimitFinal = 0x00fff860; // word 4 of the final task
constexpr U32 kHeaderLinkMiddle = 0x00050001;   // word 8, more tasks follow
constexpr U32 kHeaderLinkFinal = 0x00050009;    // word 8, program ends

U32 align64(U32 value) { return (value + 63) & ~U32(63); }

U32 log2Floor(U32 value) {
    U32 result = 0;
    while (value > 1) { value >>= 1; ++result; }
    return result;
}

U32 cost(std::uint64_t dramBytes) {
    return static_cast<U32>(dramBytes / kCostUnitBytes);
}

/// Bytes of one L2 row of the staged x: M halfwords, padded to the 16-byte
/// L2 word; a row wider than one word is padded to 64 bytes and skewed by
/// one more word.
U32 stagedRowBytes(U32 rows) {
    const U32 bytes = rows * 2;
    return bytes <= kL2WordBytes ? kL2WordBytes : align64(bytes) + kL2WordBytes;
}

/// Header word 7 of the staging task lists the 64 KiB L2 banks its result
/// occupies, which the compute task waits on.
U32 l2BankMask(std::uint64_t bytes) {
    const std::uint64_t banks = (bytes + kL2BankBytes - 1) / kL2BankBytes;
    if (banks == 0 || banks > 31)
        throw std::logic_error("H17 matmul staging exceeds the L2 bank mask");
    return (U32(1) << banks) - 1;
}

/// Writes the registers of `source` in [first, last] as one packed record:
/// dense when the addresses are consecutive, else a scatter record whose
/// mask names each later word relative to the first.
void appendRecord(std::vector<U32> &words, const Registers &source, U32 first,
                  U32 last, U32 slot = 0) {
    std::vector<U32> addresses;
    for (auto entry = source.lower_bound(first);
         entry != source.end() && entry->first <= last; ++entry)
        addresses.push_back(entry->first);
    if (addresses.empty()) return;
    const U32 base = addresses.front();
    U32 header = fields::recordAddress.value(base / 4);
    if (slot)
        header |= fields::barPresent.value(1) | fields::barSlot.value(slot);
    if (addresses.back() - base == 4 * (addresses.size() - 1)) {
        if (addresses.size() > 64)
            throw std::logic_error("H17 matmul dense record is too long");
        header |= fields::denseCountMinusOne.value(
            static_cast<U32>(addresses.size() - 1));
    } else {
        U32 mask = 0;
        for (std::size_t index = 1; index != addresses.size(); ++index) {
            const U32 delta = (addresses[index] - base) / 4;
            if (delta > 16)
                throw std::logic_error("H17 matmul scatter record is too wide");
            mask |= U32(1) << (delta - 1);
        }
        header |= fields::scatterPresent.value(1) |
                  fields::scatterMask.value(mask);
    }
    words.push_back(header);
    for (U32 address : addresses) words.push_back(source.at(address));
}

/// The record order of Apple's H16/H17 task grammar. The staging task splits
/// its L2 block after the two role words; the compute task splits it after
/// the source window.
std::vector<U32> pack(Task task, U32 index, bool staging) {
    std::vector<U32> words(task.header.begin(), task.header.end());
    const auto &r = task.registers;
    appendRecord(words, r, 0x5500, 0x5540);
    appendRecord(words, r, 0x5544, 0x555c);
    appendRecord(words, r, 0x5564, 0x55dc);
    appendRecord(words, r, 0x0004, 0x000c);
    appendRecord(words, r, 0x0014, 0x004c);
    appendRecord(words, r, 0x4d08, 0x4d1c);
    appendRecord(words, r, 0x4d68, 0x4d68);
    if (staging) {
        appendRecord(words, r, 0x4104, 0x4108);
        appendRecord(words, r, 0x4110, 0x415c);
    } else {
        appendRecord(words, r, 0x4104, 0x4120);
        appendRecord(words, r, 0x4148, 0x415c);
    }
    appendRecord(words, r, 0x4900, 0x4910);
    appendRecord(words, r, 0x5110, 0x5150);
    appendRecord(words, r, 0x5900, 0x592c);
    const auto &d = task.relocations;
    appendRecord(words, d, 0x5510, 0x5514, kKernelSlot);
    appendRecord(words, d, 0x4d10, 0x4d14, kInputSlot);
    appendRecord(words, d, 0x5108, 0x510c, kOutputSlot);
    appendRecord(words, d, 0x4d00, 0x4d00, kEnableSlot);
    appendRecord(words, d, 0x5100, 0x5100, kEnableSlot);
    if (words.size() > fields::taskWordCount.mask() >> fields::taskWordCount.lsb)
        throw std::logic_error("H17 matmul task exceeds its word count field");
    words[0] = fields::taskWordCount.value(static_cast<U32>(words.size())) |
               fields::taskIdentifier.value(index);
    return words;
}

/// Task 0: DMA x [M, K] in, pass it through the NE as M channels of a
/// K-wide surface, and leave it in L2 as K rows of `row` bytes from 0.
Task stagingTask(MatvecShape shape) {
    const U32 m = shape.rows, k = shape.reduction;
    const U32 row = stagedRowBytes(m);
    const U32 staged = k * row;
    const U32 outputGroups = log2Floor(std::max<U32>(1, m / kTileValues));
    Task task;
    task.header = {0, cost(std::uint64_t(2) * m * k), kHeaderFirstTask, 0,
                   kHeaderFirstTask, 0, 0, l2BankMask(staged),
                   kHeaderLinkMiddle};
    auto &r = task.registers;
    // Always write the staging input/output widths explicitly; omitting them
    // at k=256 leaves both zero in the task descriptor, which the Linux ANE
    // loader rejects at LOAD (-ENOEXEC).
    r[0x0004] = r[0x0014] = k;
    r[0x0008] = r[0x0018] = 1;
    r[0x000c] = r[0x001c] = m;
    // Bit 14 selects the per-channel pass (as in depthwise convolution);
    // bits 16 up count the 16-channel output groups.
    r[0x0030] = 0x4000 | (U32(1) << outputGroups) << 16;
    r[0x0034] = 1;
    // Common schedule: family and H17 bits always; one row issues no
    // repeats, up to one lane of rows issue class 3, wider tiles class 2
    // with bit 29.
    U32 common = 0x10000000 | fields::scheduleFamily.value(1);
    if (m > kTileValues)
        common |= 0x20000000 | fields::scheduleIssueClass.value(2) |
                  fields::scheduleInnerRepeat.value(2);
    else if (m > 1)
        common |= fields::scheduleIssueClass.value(3) |
                  fields::scheduleInnerRepeat.value(3);
    r[0x003c] = common;
    r[0x0040] = outputGroups;
    r[0x004c] = 0x200000;
    // L2: x lands after the staged region; the source tile is 128 values
    // wide with one tile row per channel.
    const U32 sourceRow = 2 * std::min(k, kStagingTileValues);
    r[0x4104] = 0x500172;
    r[0x4108] = 0x500130;
    r[0x4110] = staged;
    r[0x4114] = sourceRow;
    r[0x4118] = r[0x411c] = r[0x4120] = m * sourceRow;
    r[0x4148] = 0x500170;
    r[0x4150] = row;
    r[0x4904] = 0x103c0c;
    r[0x4910] = 0x3c00;
    // TileDMA source: x is one row per channel, so only the channel stride
    // is written, and only when there is more than one row.
    r[0x4d08] = 0xce;
    if (m > 1) r[0x4d1c] = 2 * k;
    r[0x4d68] = 0x1002031;
    task.relocations = {{0x4d00, 0x21}, {0x4d10, 0}, {0x4d14, 0}};
    return task;
}

/// Task 1: read the staged rows from L2, multiply by the kernel lanes and
/// write product [M, N] to DRAM.
Task computeTask(MatvecShape shape, std::optional<U32> binaryPoint) {
    const U32 m = shape.rows, k = shape.reduction, n = shape.columns;
    const U32 stage = 1;
    const std::uint64_t weightBytes = std::uint64_t(2) * k * n;
    const U32 laneBytes = static_cast<U32>(weightBytes / kKernelLanes);
    Task task;
    task.header = {0, cost(weightBytes + std::uint64_t(2) * m * n),
                   kHeaderLastTask, 0, kDispatchLimitFinal, 0, 0, 0,
                   kHeaderLinkFinal};
    auto &r = task.registers;
    r[0x0004] = r[0x0014] = m;
    r[0x0008] = r[0x0018] = 1;
    r[0x000c] = k;
    r[0x001c] = n;
    r[0x0034] = 1;
    // Bit 2 is set while each kernel lane holds at most one 64 KiB bank.
    r[0x003c] = 0x10000000 | fields::scheduleFamily.value(1) |
                fields::scheduleLowWidthTail.value(
                    laneBytes <= kKernelLaneBankBytes);
    r[0x0040] = log2Floor(kKernelLanes);
    r[0x004c] = 0x200000;
    r[0x4104] = 0x120;
    r[0x4114] = stagedRowBytes(m);
    r[0x4148] = 0x14a;
    r[0x414c] = k * stagedRowBytes(m);
    r[0x4900] = 0x10000082;
    r[0x4904] = 0x103c00;
    if (binaryPoint)
        r[0x4904] = (r[0x4904] & ~kMacBinaryPoint.mask()) |
                    kMacBinaryPoint.value(*binaryPoint - kMacBinaryPointOrigin);
    r[0x4910] = 0x3c00;
    if (m > 1) r[0x5114] = 2 * n;
    r[0x5138] = 0x1302031;
    r[0x5500] = (stage + 1) << 16 | 0x2c0;
    for (U32 lane = 0; lane != kKernelLanes; ++lane) {
        r[0x5520 + 4 * lane] = stage << 16 | 0x21;
        if (lane) r[0x5560 + 4 * lane] = lane * laneBytes;
        r[0x55a0 + 4 * lane] = laneBytes;
    }
    r[0x5900] = 0x12;
    r[0x5904] = 0xa000a0;
    r[0x5908] = stage << 16 | 0xe0;
    r[0x5918] = 0;
    r[0x5928] = 0x7f0000;
    r[0x592c] = 0x20010701;
    task.relocations = {{0x5100, 0x21 | stage << 16 | U32(1) << 24},
                        {0x5108, 0}, {0x510c, 0}, {0x5510, 0}, {0x5514, 0}};
    return task;
}

bool supported(MatvecShape shape) {
    const auto side = [](U32 value) {
        return value == 256 || value == 512 || value == 1024;
    };
    return (shape.rows == 1 || shape.rows == 2 || shape.rows == 8 ||
            shape.rows == 64) && side(shape.reduction) && side(shape.columns);
}

Program encode(MatvecShape shape, const std::uint8_t *weights,
               std::size_t weightBytes, std::optional<U32> binaryPoint) {
    const Task compute = computeTask(shape, binaryPoint);
    // Sixteen zero bytes open the H17 stream; tasks start on 16 bytes.
    std::vector<U32> text(4, 0);
    const auto staging = pack(stagingTask(shape), 0, true);
    text.insert(text.end(), staging.begin(), staging.end());
    text.resize((text.size() + 3) & ~std::size_t(3), 0);
    const auto computeWords = pack(compute, 1, false);
    text.insert(text.end(), computeWords.begin(), computeWords.end());
    Program program = streamProgram(text.data(), text.size(), 2,
                                    kProgramRecordCount, compute.header[1]);
    program.constants.assign(kConstantBytes, 0);
    // The kernel table holds H14's constant-section permutation unchanged.
    program.kernelTable = packMatvecWeights(shape, weights, weightBytes);
    return program;
}
} // namespace h17matmul

std::uint32_t loadLE32(const std::vector<std::uint8_t> &bytes, std::size_t offset) {
    std::uint32_t value = 0;
    for (std::size_t index = 0; index != 4; ++index)
        value |= static_cast<std::uint32_t>(bytes[offset + index]) << (index * 8);
    return value;
}

void storeLE32(std::vector<std::uint8_t> &bytes, std::size_t offset,
               std::uint32_t value) {
    for (std::size_t index = 0; index != 4; ++index)
        bytes[offset + index] = static_cast<std::uint8_t>(value >> (index * 8));
}

/// Byte offset of one 32-bit register word inside one H14 task image: eight
/// header words, one extra word when header[7] bit 1 is set, then register
/// records. A dense record (bit 31 clear) holds a base word index in bits
/// 0:14 and a word count minus one in bits 15:20. A scatter record (bit 31
/// set) holds the same base and a 16-bit following-word mask in bits 15:30;
/// its payload is the base word followed by every masked word, ascending.
std::size_t h14RegisterOffset(const std::vector<std::uint8_t> &stream,
                              std::size_t offset, std::size_t bytes,
                              std::uint32_t address) {
    if (offset + 32 > stream.size() || bytes < 32 || offset + bytes > stream.size())
        throw std::invalid_argument("h14.chain-unrepresentable-edge: task image is truncated");
    if (address % sizeof(std::uint32_t))
        throw std::invalid_argument("h14.chain-unrepresentable-edge: register address is not word-aligned");
    const std::size_t extra =
        (loadLE32(stream, offset + 28) & 3) == 3 ? sizeof(std::uint32_t) : 0;
    std::size_t cursor = offset + 32 + extra;
    const std::size_t end = offset + bytes;
    while (cursor + sizeof(std::uint32_t) <= end) {
        const auto header = loadLE32(stream, cursor);
        const auto base = header & 0x7fff;
        if (header & 0x80000000u) {
            const auto mask = static_cast<std::uint16_t>((header >> 15) & 0xffff);
            if (address == base * sizeof(std::uint32_t))
                return cursor + sizeof(std::uint32_t);
            if (address > base * sizeof(std::uint32_t)) {
                const auto bit = address / sizeof(std::uint32_t) - base - 1;
                if (bit < 16 && (mask >> bit) & 1) {
                    std::size_t preceding = 1;
                    for (std::size_t lower = 0; lower != bit; ++lower)
                        preceding += (mask >> lower) & 1;
                    return cursor + sizeof(std::uint32_t) +
                           preceding * sizeof(std::uint32_t);
                }
            }
            std::size_t payload = 1;
            for (std::size_t bit = 0; bit != 16; ++bit) payload += (mask >> bit) & 1;
            cursor += sizeof(std::uint32_t) + payload * sizeof(std::uint32_t);
        } else {
            const auto count = ((header >> 15) & 0x3f) + 1;
            if (address >= base * sizeof(std::uint32_t) &&
                address < (base + count) * sizeof(std::uint32_t))
                return cursor + sizeof(std::uint32_t) + address -
                       base * sizeof(std::uint32_t);
            cursor += sizeof(std::uint32_t) + count * sizeof(std::uint32_t);
        }
    }
    throw std::invalid_argument(
        "h14.chain-unrepresentable-edge: task image does not carry the decoded "
        "register record");
}

/// Byte span of one task inside the stream: H14 pads every task to 16 bytes
/// and starts the stream with a zero-size prefix frame.
std::pair<std::size_t, std::size_t> h14TaskSpan(
    const std::vector<std::uint8_t> &stream, std::size_t index) {
    std::size_t offset = 0, seen = 0;
    while (offset != stream.size()) {
        const auto words = (loadLE32(stream, offset) >> 16) & 0x7ff;
        if (!words) {
            offset = std::min(offset + taskAlignment, stream.size());
            continue;
        }
        const std::size_t bytes = words * sizeof(std::uint32_t);
        if (seen == index) return {offset, bytes};
        ++seen;
        offset = std::min((offset + bytes + taskAlignment - 1) &
                              ~(taskAlignment - 1), stream.size());
    }
    throw std::invalid_argument("h14.chain-unrepresentable-edge: task index is out of range");
}

void appendLE(std::vector<std::uint8_t> &bytes, std::uint64_t value,
              std::size_t width) {
    for (std::size_t index = 0; index != width; ++index)
        bytes.push_back(static_cast<std::uint8_t>(value >> (index * 8)));
}

std::uint64_t checkedAdd(std::uint64_t left, std::uint64_t right,
                         const char *what) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left)
        throw std::invalid_argument(what);
    return left + right;
}

std::uint64_t checkedMultiply(std::uint64_t left, std::uint64_t right,
                              const char *what) {
    if (left && right > std::numeric_limits<std::uint64_t>::max() / left)
        throw std::invalid_argument(what);
    return left * right;
}

std::uint32_t tileCount(std::uint64_t bytes, const char *what) {
    if (!bytes) throw std::invalid_argument(what);
    const auto tiles = checkedAdd(bytes, tileBytes - 1, what) / tileBytes;
    if (tiles > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument(what);
    return static_cast<std::uint32_t>(tiles);
}

void validateTensor(const TensorLayout &tensor, std::uint32_t expectedIndex,
                    const char *kind) {
    if (tensor.index != expectedIndex)
        throw std::invalid_argument("unsupported ANEC channel index");
    const auto &nchw = tensor.nchw;
    if (!nchw[0] || !nchw[1] || !nchw[2] || !nchw[3] || !nchw[4] || !nchw[5])
        throw std::invalid_argument("tensor layout has a zero dimension or stride");
    if ((nchw[5] % 2) || (nchw[4] % nchw[5]) || nchw[5] / 2 < nchw[3])
        throw std::invalid_argument("unsupported tensor tiling layout");
    const auto minimumPlane = checkedMultiply(nchw[2], nchw[5],
                                              "tensor row span overflows");
    if (nchw[4] < minimumPlane)
        throw std::invalid_argument("unsupported tensor plane stride");
    const auto physicalSpan = checkedMultiply(
        checkedMultiply(nchw[0], nchw[1], "tensor channel span overflows"),
        nchw[4], "tensor physical span overflows");
    if (tensor.allocationBytes < physicalSpan)
        throw std::invalid_argument(kind);
}

constexpr std::size_t headerBytes = 0x1000;
constexpr std::size_t headerFieldsBytes = 0x6a8;
constexpr std::size_t channelCount = 32;
constexpr std::size_t tensorFields = 6;

} // namespace

std::vector<std::size_t> taskSizes(const std::vector<std::uint8_t> &stream) {
    if (stream.empty() || stream.size() % sizeof(std::uint32_t))
        throw std::invalid_argument("H14 task stream must be nonempty and word-aligned");
    std::vector<std::size_t> sizes;
    std::size_t offset = 0;
    while (offset != stream.size()) {
        if (stream.size() - offset < sizeof(std::uint32_t))
            throw std::invalid_argument("H14 task stream ends inside a task header");
        const auto words = (loadLE32(stream, offset) >> 16) & 0x7ff;
        if (!words) {
            // A zero-size frame consumes one 16-byte slot, as Apple's prefix does.
            const auto next = std::min(offset + taskAlignment, stream.size());
            for (std::size_t index = offset; index != next; ++index)
                if (stream[index])
                    throw std::invalid_argument("H14 zero-size task frame is nonzero");
            offset = next;
            continue;
        }
        if (words < taskHeaderWords)
            throw std::invalid_argument("H14 task declares fewer words than its header");
        const std::size_t bytes = words * sizeof(std::uint32_t);
        if (bytes > stream.size() - offset)
            throw std::invalid_argument("H14 task extends beyond its task stream");
        sizes.push_back(bytes);
        const auto next = std::min((offset + bytes + taskAlignment - 1) &
                                       ~(taskAlignment - 1), stream.size());
        for (std::size_t index = offset + bytes; index != next; ++index)
            if (stream[index])
                throw std::invalid_argument("H14 task alignment padding is nonzero");
        offset = next;
    }
    if (sizes.empty())
        throw std::invalid_argument("H14 task stream carries no tasks");
    return sizes;
}

bool supportsElementwise(Generation generation, BinaryOperation operation,
                         ElementwiseShape shape, ElementwiseShape operand,
                         bool scalarConstant) {
    const auto kind = scalarConstant ? ElementwiseKind::BinaryScalar
                                     : ElementwiseKind::BinaryRuntime;
    return elementwiseTemplate(generation, kind,
                               static_cast<std::uint8_t>(operation), shape,
                               operand);
}

bool supportsElementwise(Generation generation, UnaryOperation operation,
                         ElementwiseShape shape) {
    return elementwiseTemplate(generation, ElementwiseKind::Unary,
                               static_cast<std::uint8_t>(operation), shape, shape);
}

Program encodeElementwise(Generation generation, BinaryOperation operation,
                          ElementwiseShape shape, ElementwiseShape operand,
                          bool scalarConstant, std::uint16_t scalarBits) {
    const auto kind = scalarConstant ? ElementwiseKind::BinaryScalar
                                     : ElementwiseKind::BinaryRuntime;
    const auto *source = elementwiseTemplate(
        generation, kind, static_cast<std::uint8_t>(operation), shape, operand);
    if (!source)
        throw std::invalid_argument(std::string(generationName(generation)) +
            " binary operation is outside the decoded parity envelope");
    if (scalarConstant && scalarBits != 0x3800)
        throw std::invalid_argument(std::string(generationName(generation)) +
            " scalar operation requires the decoded fp16 0.5 operand");
    return oracleProgram(*source, scalarConstant ? 1 : 2);
}

Program encodeElementwise(Generation generation, UnaryOperation operation,
                          ElementwiseShape shape) {
    const auto *source = elementwiseTemplate(
        generation, ElementwiseKind::Unary, static_cast<std::uint8_t>(operation),
        shape, shape);
    if (!source)
        throw std::invalid_argument(std::string(generationName(generation)) +
            " unary operation is outside the decoded parity envelope");
    return oracleProgram(*source, 1);
}

bool supportsMatvecParity(MatvecShape shape, Generation generation) {
    switch (generation) {
        case Generation::H14: return matvecTemplate(shape);
        case Generation::H17: return h17matmul::supported(shape);
        case Generation::H18: return false;
    }
    throw std::logic_error("unknown parity generation");
}

std::vector<std::uint8_t> packMatvecWeights(MatvecShape shape,
                                            const std::uint8_t *weights,
                                            std::size_t weightBytes) {
    if (!weights)
        throw std::invalid_argument("H14 matvec weights must not be null");
    if (!shape.reduction || shape.columns < 16 || shape.columns % 16 ||
        (shape.columns > 256 && shape.columns % 256))
        throw std::invalid_argument(
            "H14 matvec packing needs a positive reduction and 16 columns per "
            "row group, 256 per plane group above 256 columns");
    if (weightBytes !=
        static_cast<std::size_t>(shape.reduction) * shape.columns * 2)
        throw std::invalid_argument(
            "H14 matvec requires columns * reduction fp16 weights");
    // Apple interleaves `group` weight rows at halfword granularity, packs
    // each group of rows as one contiguous reduction-major plane, and orders
    // the planes by the low four bits of the group index. Identical to the
    // H13 permutation: research/mint_h14_matvec_probes.py rebuilds all 125
    // known-weight H14 probe sections byte-for-byte from this rule.
    const std::uint32_t group = std::min<std::uint32_t>(16, shape.columns / 16);
    const std::uint32_t groups = shape.columns / group;
    std::vector<std::uint8_t> packed(weightBytes);
    for (std::uint32_t column = 0; column != shape.columns; ++column) {
        const std::uint32_t plane = column / group;
        const std::uint32_t destinationPlane =
            (plane % 16) * (groups / 16) + plane / 16;
        std::size_t destination =
            (static_cast<std::size_t>(destinationPlane) * shape.reduction *
                 group + column % group) * 2;
        std::size_t source = static_cast<std::size_t>(column) * shape.reduction * 2;
        for (std::uint32_t index = 0; index != shape.reduction; ++index) {
            packed[destination] = weights[source];
            packed[destination + 1] = weights[source + 1];
            destination += static_cast<std::size_t>(group) * 2;
            source += 2;
        }
    }
    return packed;
}

Program encodeMatvecParity(MatvecShape shape, const std::uint8_t *weights,
                           std::size_t weightBytes, Generation generation,
                           std::optional<std::uint32_t> binaryPoint) {
    if (!supportsMatvecParity(shape, generation))
        throw std::invalid_argument(std::string(generationName(generation)) +
            " matmul geometry is outside the decoded parity envelope");
    if (binaryPoint && (generation != Generation::H17 || *binaryPoint < 4 ||
                        *binaryPoint > 31))
        throw std::invalid_argument(std::string(generationName(generation)) +
            " matmul cannot encode this accumulator binary point");
    Program program;
    if (generation == Generation::H17) {
        program = h17matmul::encode(shape, weights, weightBytes, binaryPoint);
    } else {
        const auto *source = matvecTemplate(shape);
        program = streamProgram(source->text, source->textWords,
                                source->taskCount, source->programRecordCount,
                                source->unresolvedDescriptorWord);
        program.constants = packMatvecWeights(shape, weights, weightBytes);
    }
    program.inputs = {matvecTensor(5, shape.rows, shape.reduction)};
    program.output = matvecTensor(4, shape.rows, shape.columns);
    return program;
}

bool supportsExpScaledChainParity(std::uint32_t channels) {
    return expChainTemplate(channels);
}

Program encodeExpScaledChainParity(std::uint32_t channels) {
    const auto *source = expChainTemplate(channels);
    if (!source)
        throw std::invalid_argument(
            "H14 scaled exp chain is outside the decoded parity envelope");
    Program program = streamProgram(source->text, source->textWords,
                                    source->taskCount,
                                    source->programRecordCount,
                                    source->unresolvedDescriptorWord);
    program.constants = normConstants(NormConstants::Exponential, source->constantBytes);
    program.scratchDescriptorWord = source->scratchDescriptorWord;
    const ElementwiseShape surface{source->channels, 1, 1};
    program.inputs = {elementwiseTensor(5, surface)};
    program.output = elementwiseTensor(4, surface);
    return program;
}

bool supportsNormParity(NormOperation operation, NormShape shape) {
    return normTemplate(operation, shape);
}

Program encodeNormParity(NormOperation operation, NormShape shape) {
    const auto *source = normTemplate(operation, shape);
    if (!source)
        throw std::invalid_argument(
            "H14 normalization geometry is outside the decoded parity envelope");
    Program program = streamProgram(source->text, source->textWords,
                                    source->taskCount,
                                    source->programRecordCount,
                                    source->unresolvedDescriptorWord);
    program.constants = normConstants(source->constants, source->constantBytes);
    program.scratchDescriptorWord = source->scratchDescriptorWord;
    program.inputs = {elementwiseTensor(5, source->input)};
    program.output = elementwiseTensor(4, source->output);
    return program;
}

void setFormulaDescriptorWords(Program &program) {
    if (!program.formulaBuilt || !program.taskCount)
        throw std::invalid_argument("H14 descriptor words are derived only for formula-built programs");
    if (program.taskCount > (std::numeric_limits<std::uint32_t>::max() - 6) / 14)
        throw std::invalid_argument("H14 task count exceeds the descriptor record field");
    program.programRecordCount = program.taskCount == 1 ? 17 : 14 * program.taskCount + 6;
    program.unresolvedDescriptorWord = 0;
    program.scratchDescriptorWord = 0;
}

std::vector<std::uint8_t> encodeANEC(const Program &program) {
    const auto sizes = taskSizes(program.taskStream);
    if (sizes.size() != program.taskCount || sizes.front() != program.firstTaskBytes)
        throw std::invalid_argument("H14 ANEC task metadata does not match its stream");
    if (program.constantOffsetBytes < program.taskStream.size() ||
        program.constantOffsetBytes % 0x40)
        throw std::invalid_argument("H14 ANEC constant offset is invalid");
    if (program.inputs.empty() || program.inputs.size() > 2)
        throw std::invalid_argument("H14 ANEC requires one or two input tensors");

    validateTensor(program.output, 4, "output allocation does not cover its physical span");
    for (std::size_t index = 0; index != program.inputs.size(); ++index)
        validateTensor(program.inputs[index], static_cast<std::uint32_t>(5 + index),
                       "input allocation does not cover its physical span");

    const auto constantsSize = static_cast<std::uint64_t>(program.constants.size());
    const auto contentSize = checkedAdd(program.constantOffsetBytes, constantsSize,
                                        "ANEC content size overflows");
    if (contentSize > std::numeric_limits<std::size_t>::max() - headerBytes)
        throw std::invalid_argument("ANEC output size overflows");

    std::array<std::uint32_t, channelCount> tiles{};
    tiles[0] = tileCount(contentSize, "ANEC content tile count overflows");
    if (program.scratchAllocationBytes)
        tiles[3] = tileCount(program.scratchAllocationBytes, "scratch tile count overflows");
    tiles[4] = tileCount(program.output.allocationBytes,
                         "output tile count overflows");
    for (std::size_t index = 0; index != program.inputs.size(); ++index)
        tiles[5 + index] = tileCount(program.inputs[index].allocationBytes,
                                     "input tile count overflows");

    std::array<std::uint64_t, channelCount * tensorFields> layouts{};
    std::copy(program.output.nchw.begin(), program.output.nchw.end(),
              layouts.begin() + 4 * tensorFields);
    for (std::size_t index = 0; index != program.inputs.size(); ++index)
        std::copy(program.inputs[index].nchw.begin(),
                  program.inputs[index].nchw.end(),
                  layouts.begin() + (5 + index) * tensorFields);

    std::vector<std::uint8_t> anec;
    anec.reserve(headerBytes + static_cast<std::size_t>(contentSize));
    appendLE(anec, contentSize, 8);
    appendLE(anec, program.firstTaskBytes, 4);
    appendLE(anec, program.taskCount, 4);
    appendLE(anec, program.taskStream.size(), 8);
    appendLE(anec, constantsSize, 8);
    appendLE(anec, program.inputs.size(), 4);
    appendLE(anec, 1, 4);
    for (const auto tile : tiles) appendLE(anec, tile, 4);
    for (const auto field : layouts) appendLE(anec, field, 8);
    if (anec.size() != headerFieldsBytes)
        throw std::logic_error("ANEC header layout changed");
    anec.resize(headerBytes, 0);
    anec.insert(anec.end(), program.taskStream.begin(), program.taskStream.end());
    anec.resize(headerBytes + program.constantOffsetBytes, 0);
    anec.insert(anec.end(), program.constants.begin(), program.constants.end());
    return anec;
}

namespace {

const OracleConvTemplate *convTemplate(ConvShape shape) {
    for (const auto &candidate : kConvTasks)
        if (candidate.kernel == shape.kernel &&
            candidate.kernelWidth == shape.kernelWidth &&
            candidate.stride == shape.stride &&
            candidate.groups == shape.groups && candidate.bias == shape.bias &&
            sameShape(candidate.input, shape.input) &&
            sameShape(candidate.output, shape.output)) return &candidate;
    return nullptr;
}

std::uint64_t alignUp(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

/// Apple's convolution surface. The row is the width padded to 64 bytes, not
/// merely floored at it: a `pad_type="valid"` result 62 columns wide takes a
/// 128-byte row, which is what the decoded oracles record.
TensorLayout convTensor(std::uint32_t index, ElementwiseShape shape) {
    const std::uint64_t row =
        alignUp(static_cast<std::uint64_t>(shape.width) * 2, 64);
    const std::uint64_t plane = row * shape.height;
    const std::uint64_t element = plane * shape.channels;
    return {index, {1, shape.channels, shape.height, shape.width, plane, row},
            alignTile(element)};
}

/// How Apple splits the output channels into halfword interleave widths.
///
/// Every plane group holds 16 planes, so the channels are consumed in chunks
/// of `16 * lanes`, where `lanes` is the largest power of two at or below
/// `outputs / 16` and at most the cap: 32 for an input surface of 8 or fewer
/// pixels per side and 16 above it. 768 outputs at cap 32 is the case that
/// proves the split -- 512 channels interleave 32 wide, the remaining 256
/// interleave 16 wide -- and known-weight probes pin the cap's boundary
/// between 8 and 9 pixels.
std::vector<std::uint32_t> laneChunks(std::uint32_t outputs, std::uint32_t cap) {
    std::vector<std::uint32_t> chunks;
    std::uint32_t remaining = outputs;
    while (remaining) {
        std::uint32_t lanes = 1;
        if (remaining >= 16) {
            lanes = cap;
            while (lanes > remaining / 16) lanes /= 2;
        }
        chunks.push_back(lanes);
        remaining -= 16 * lanes;
    }
    return chunks;
}

std::uint32_t laneCap(ElementwiseShape input) {
    return std::max(input.height, input.width) <= 8 ? 32 : 16;
}

void putHalfword(std::vector<std::uint8_t> &bytes, std::size_t offset,
                 const std::uint8_t *source) {
    bytes[offset] = source[0];
    bytes[offset + 1] = source[1];
}

/// Apple's dense convolution section. A plane interleaves `lanes` output
/// channels at halfword granularity over `reduction` rows, preceded by one
/// bias row when the convolution has a bias; 16 plane groups follow, each
/// holding one plane per chunk. A grouped convolution pads every plane to 64
/// bytes and a groups-1 convolution pads only the plane group.
std::vector<std::uint8_t> packConvDense(std::uint32_t reduction,
                                        const std::vector<std::uint32_t> &chunks,
                                        const std::uint8_t *weights,
                                        const std::uint8_t *bias,
                                        bool planePadding) {
    const std::uint64_t rows = reduction + (bias ? 1 : 0);
    std::vector<std::uint64_t> planeBytes;
    planeBytes.reserve(chunks.size());
    for (const auto lanes : chunks) {
        const std::uint64_t span = rows * lanes * 2;
        planeBytes.push_back(planePadding ? alignUp(span, 64) : span);
    }
    std::uint64_t total = 0;
    for (const auto span : planeBytes) total += span;
    const std::uint64_t groupBytes = alignUp(total, 64);
    std::vector<std::uint8_t> packed(groupBytes * 16, 0);
    std::uint32_t start = 0;
    for (std::size_t chunk = 0; chunk != chunks.size(); ++chunk) {
        const std::uint32_t lanes = chunks[chunk];
        std::uint64_t offset = 0;
        for (std::size_t earlier = 0; earlier != chunk; ++earlier)
            offset += planeBytes[earlier];
        for (std::uint32_t group = 0; group != 16; ++group) {
            for (std::uint32_t lane = 0; lane != lanes; ++lane) {
                const std::uint32_t column = start + group * lanes + lane;
                std::size_t cursor = static_cast<std::size_t>(
                    group * groupBytes + offset + lane * 2);
                if (bias) {
                    putHalfword(packed, cursor, bias + column * 2);
                    cursor += lanes * 2;
                }
                const std::uint8_t *source =
                    weights + static_cast<std::size_t>(column) * reduction * 2;
                for (std::uint32_t row = 0; row != reduction; ++row) {
                    putHalfword(packed, cursor, source);
                    cursor += lanes * 2;
                    source += 2;
                }
            }
        }
        start += 16 * lanes;
    }
    return packed;
}

/// Apple's depthwise section: 16 lanes, each holding `outputs / 16` channels
/// back to back with no padding between them and the lane padded to 64 bytes.
/// A bias precedes each channel's taps.
std::vector<std::uint8_t> packConvDepthwise(std::uint32_t taps,
                                            std::uint32_t outputs,
                                            const std::uint8_t *weights,
                                            const std::uint8_t *bias) {
    const std::uint32_t lanes = std::min<std::uint32_t>(16, outputs);
    const std::uint32_t slots = outputs / lanes;
    const std::uint64_t rows = taps + (bias ? 1 : 0);
    const std::uint64_t laneBytes = alignUp(slots * rows * 2, 64);
    std::vector<std::uint8_t> packed(laneBytes * lanes, 0);
    for (std::uint32_t column = 0; column != outputs; ++column) {
        std::size_t cursor = static_cast<std::size_t>(
            (column % lanes) * laneBytes + (column / lanes) * rows * 2);
        if (bias) {
            putHalfword(packed, cursor, bias + column * 2);
            cursor += 2;
        }
        const std::uint8_t *source =
            weights + static_cast<std::size_t>(column) * taps * 2;
        for (std::uint32_t tap = 0; tap != taps; ++tap)
            putHalfword(packed, cursor + tap * 2, source + tap * 2);
    }
    return packed;
}

/// Apple's stride-2 section, which skips zero weights.
///
/// A plane holds the plane's `lanes` bias halfwords when the convolution has
/// a bias, a 16-bit count of the body bytes, one zero lead byte, then one row
/// per reduction step. A row carries, per group of eight lanes, a mask byte
/// whose bit `l` marks a lane whose weight is not zero, a zero byte, and the
/// marked lanes' halfwords, and closes with `lanes / 2 - 2` zero bytes -- the
/// H13 body with the lead byte hoisted and the mask byte padded, which counts
/// the same. Both signed zeros count as zero, so the section's size depends on
/// the weight values.
std::vector<std::uint8_t> packConvStrided(std::uint32_t reduction,
                                          const std::vector<std::uint32_t> &chunks,
                                          const std::uint8_t *weights,
                                          const std::uint8_t *bias) {
    std::vector<std::uint8_t> packed;
    std::uint32_t start = 0;
    for (const auto lanes : chunks) {
        const std::uint32_t padding = lanes >= 4 ? lanes / 2 - 2 : 0;
        for (std::uint32_t group = 0; group != 16; ++group) {
            const std::uint32_t first = start + group * lanes;
            std::vector<std::uint8_t> body;
            std::size_t count = 0;
            body.push_back(0);
            for (std::uint32_t row = 0; row != reduction; ++row) {
                ++count;
                for (std::uint32_t base = 0; base < lanes; base += 8) {
                    const std::uint32_t end = std::min(base + 8, lanes);
                    std::uint8_t mask = 0;
                    std::vector<std::uint8_t> values;
                    for (std::uint32_t lane = base; lane != end; ++lane) {
                        const std::uint8_t *value = weights +
                            (static_cast<std::size_t>(first + lane) * reduction +
                             row) * 2;
                        if (value[0] || (value[1] & 0x7f)) {
                            mask |= static_cast<std::uint8_t>(1u << (lane - base));
                            values.push_back(value[0]);
                            values.push_back(value[1]);
                        }
                    }
                    body.push_back(mask);
                    body.push_back(0);
                    count += 1 + values.size();
                    body.insert(body.end(), values.begin(), values.end());
                }
                body.insert(body.end(), padding, 0);
                count += padding;
            }
            if (count > 0xffff)
                throw std::invalid_argument(
                    "H14 strided convolution plane exceeds a 16-bit body count");
            std::vector<std::uint8_t> plane;
            if (bias)
                plane.insert(plane.end(), bias + first * 2,
                             bias + (first + lanes) * 2);
            plane.push_back(static_cast<std::uint8_t>(count));
            plane.push_back(static_cast<std::uint8_t>(count >> 8));
            plane.insert(plane.end(), body.begin(), body.end());
            plane.resize(alignUp(plane.size(), 64), 0);
            packed.insert(packed.end(), plane.begin(), plane.end());
        }
        start += 16 * lanes;
    }
    return packed;
}

} // namespace

bool supportsConvParity(ConvShape shape) { return convTemplate(shape); }

std::vector<std::uint8_t> packConvWeights(ConvShape shape,
                                          const std::uint8_t *weights,
                                          std::size_t weightBytes,
                                          const std::uint8_t *bias,
                                          std::size_t biasBytes) {
    const std::uint32_t taps = shape.kernel * shape.kernelWidth;
    if (!shape.groups || shape.input.channels % shape.groups ||
        shape.output.channels % shape.groups)
        throw std::invalid_argument(
            "H14 convolution groups must divide both channel counts");
    const std::uint32_t reduction = shape.input.channels / shape.groups * taps;
    if (!weights || weightBytes !=
            static_cast<std::size_t>(shape.output.channels) * reduction * 2)
        throw std::invalid_argument(
            "H14 convolution requires Cout * Cin / groups * kh * kw fp16 weights");
    if (shape.bias != (bias != nullptr) ||
        (bias && biasBytes != static_cast<std::size_t>(shape.output.channels) * 2))
        throw std::invalid_argument(
            "H14 convolution bias must hold one fp16 value per output channel");
    if (shape.groups == shape.input.channels &&
        shape.groups == shape.output.channels)
        return packConvDepthwise(taps, shape.output.channels, weights, bias);
    const auto chunks = laneChunks(shape.output.channels, laneCap(shape.input));
    if (shape.stride > 1) {
        if (shape.groups != 1 || taps != 1 ||
            *std::max_element(chunks.begin(), chunks.end()) > 8)
            throw std::invalid_argument(
                "H14 has no derived strided packing for grouped, multi-tap, or "
                "16-lane convolutions");
        return packConvStrided(reduction, chunks, weights, bias);
    }
    if (shape.groups > 1) {
        const std::uint32_t lanes =
            std::max<std::uint32_t>(1, shape.output.channels / 64);
        return packConvDense(reduction,
                             std::vector<std::uint32_t>(
                                 shape.output.channels / lanes / 16, lanes),
                             weights, bias, true);
    }
    return packConvDense(reduction, chunks, weights, bias, false);
}

Program encodeConvParity(ConvShape shape, const std::uint8_t *weights,
                         std::size_t weightBytes, const std::uint8_t *bias,
                         std::size_t biasBytes) {
    const auto *source = convTemplate(shape);
    if (!source)
        throw std::invalid_argument(
            "H14 convolution geometry is outside the decoded parity envelope");
    Program program = streamProgram(source->text, source->textWords,
                                    source->taskCount,
                                    source->programRecordCount,
                                    source->unresolvedDescriptorWord);
    program.constants =
        packConvWeights(shape, weights, weightBytes, bias, biasBytes);
    if (program.constants.size() != source->constantBytes)
        throw std::logic_error(
            "H14 packed convolution section differs from the decoded size");
    program.inputs = {convTensor(5, shape.input)};
    program.output = convTensor(4, shape.output);
    program.scratchDescriptorWord = source->scratchDescriptorWord;
    return program;
}

#include "H14ConvGeneric.inc"

Program composePrograms(const std::vector<Program> &programs) {
    if (programs.empty())
        throw std::invalid_argument("H14 chain requires at least one program");
    if (programs.size() == 1) return programs.front();
    throw std::invalid_argument(
        "h14.chain-unrepresentable-edge: relinking standalone programs keeps "
        "every task's own surface routing; the decoded corpus wires task DMA to "
        "the fixed boundary channels (reads through Src1/Src2, writes through "
        "Dst to the output channel or L2) and provides no addressing for "
        "declared intermediate surfaces, so no multi-program relink can be "
        "emitted correctly");
}

void fuseElementwisePostOperation(Program &program, PostOperation operation) {
    if (operation != PostOperation::Relu)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: only the relu post-operation has a "
            "decoded elementwise epilogue");
    if (program.taskCount != 1)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: elementwise post-operation fusion "
            "is decoded only for one-task programs");
    const auto span = h14TaskSpan(program.taskStream, 0);
    const auto word = h14RegisterOffset(program.taskStream, span.first,
                                        span.second, 0x900);
    const auto value = loadLE32(program.taskStream, word);
    if (value != 0x00080000)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: elementwise PE word is not the "
            "decoded no-post-operation form 0x00080000");
    storeLE32(program.taskStream, word, value | 0x20u);
}

void fuseMatmulPostOperation(Program &program, PostOperation operation) {
    if (operation != PostOperation::Relu)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: only the relu post-operation has a "
            "decoded matmul epilogue; lookup-table and bias epilogues extend the "
            "per-lane kernel-DMA layout with section bytes the decoded records "
            "do not retain");
    if (program.taskCount != 2)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: matmul post-operation fusion is "
            "decoded only for the two-task parity form");
    const auto span = h14TaskSpan(program.taskStream, 1);
    const auto word = h14RegisterOffset(program.taskStream, span.first,
                                        span.second, 0xd04);
    const auto value = loadLE32(program.taskStream, word);
    if (value != 0x00101c00)
        throw std::invalid_argument(
            "h14.chain-unrepresentable-edge: matmul compute task is not the "
            "decoded no-post-operation form 0x00101c00");
    storeLE32(program.taskStream, word, value | 0x00010000u);
}


} // namespace ane::h14
