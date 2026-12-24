#pragma once

#include "H16ConvProgram.h"

// H17 chains of dense 1x1 fp16 convolutions, cut into horizontal strips. One
// strip runs through every layer before the next strip loads, so each
// intermediate stays in the 2 MiB L2 and the program needs no DRAM scratch.
// A chain that does not fit keeps its intermediates in DRAM scratch (slot 3).
//
// The tiling, L2 layout, kernel order and synchronization rules follow
// aurora-silicon/vane 3176eeb (Vane/Conv.lean, Vane/Register.lean,
// Vane/Backend/SyncAndEmit.lean, Vane/Spec/ConcurrentMachine.lean):
//   MIT License, Copyright (c) 2026 Bartosz Nitka
namespace ane::h16 {
struct StripOptions {
    bool resident = true;    // false keeps the intermediates in DRAM scratch
    std::uint32_t rows = 0;  // rows per strip; 0 picks the fewest strips that fit
};
struct StripPlan {
    bool resident = false;
    std::uint32_t rows = 0;  // rows of every strip; the last one may be shorter
    std::uint32_t count = 0;
    std::string fallback;    // why a requested resident chain uses DRAM scratch
};
/// What an emitted strip program does, read back from its bytes.
struct StripProof {
    std::uint32_t tasks = 0;
    std::uint32_t strips = 0;
    std::uint64_t l2PeakBytes = 0;      // end of the highest L2 span of any task
    std::uint64_t scratchBytes = 0;     // DRAM scratch the tasks address
    std::uint64_t tensorReadBytes = 0;  // tensor bytes the source DMAs request
    std::uint64_t tensorWriteBytes = 0; // tensor bytes the result DMAs request
    std::uint64_t kernelReadBytes = 0;  // kernel bytes over all tasks
};

/// Empty when the strip encoder covers the layer: H17, dense 1x1 stride 1,
/// Cout a multiple of 16 up to 512, at most 64 KiB of kernel per engine with
/// the bias row counted, one row in the L2.
std::string stripConvRefusal(Generation generation, ConvShape shape);
/// Picks strips for a chain from its shapes alone. Throws for a chain outside
/// stripConvRefusal; a chain that does not fit in L2 gets a DRAM plan and the
/// reason in `fallback`.
StripPlan planStrips(Generation generation, const std::vector<ConvShape> &chain,
                     StripOptions options = {});
/// One layer as a standalone one-task program: the kernel section linkStrips
/// takes, and the unlinked form of the layer. Its surfaces may be larger than
/// the loader maps, because an intermediate need not reach DRAM.
h13::Program encodeStripConv(Generation generation, ConvShape shape,
                             const std::uint8_t *weights, std::size_t weightBytes,
                             const std::uint8_t *bias = nullptr, std::size_t biasBytes = 0,
                             Layer *layerOut = nullptr);
/// Links the layers in strip order: task `strip*layers + layer`. Every result
/// has passed proveStrips and fits the Linux loader: input, output and scratch
/// of at most 256 MiB each, 512 MiB for the whole program.
h13::Program linkStrips(Generation generation, const std::vector<Layer> &layers,
                        const std::vector<h13::Program> &programs, const StripPlan &plan,
                        StripProof *proof = nullptr);
/// Decodes the task stream and follows every row from the input surface
/// through L2 or scratch to the output surface. Throws std::logic_error unless
/// each L2 span is inside the 2 MiB L2, no span is reused before its last use
/// is ordered behind the reuse, no task writes the scratch it reads, each read
/// sees exactly the rows its producer wrote, every output row is written once,
/// and the input and output bindings have the strides the DMAs use and hold
/// every byte they address.
StripProof proveStrips(const h13::Program &program, const std::vector<Layer> &layers);
}
