#include "H17ResidentStrip.h"

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>
#include <utility>

namespace ane::h16 {
namespace {
using U32 = std::uint32_t;
using U64 = std::uint64_t;
constexpr U32 kL2Bytes = 2u << 20;
constexpr U32 kMaxTasks = 255;           // the 8-bit task field of the DMA words
constexpr U32 kMaxGroupBytes = 64u << 10; // kernel limit per engine, bias row included (as in vane)
constexpr U64 kMaxSegmentBytes = 256u << 20; // the Linux loader's limit for one segment
constexpr U64 kMaxProgramBytes = 512u << 20; // and for all segments of a program
constexpr U32 kTileWidth = 128;
constexpr U32 kEngines = 16;
constexpr U32 kScratchSlot = 3, kCustomSlot = 4, kInputSlot = 6, kOutputSlot = 7, kKernelSlot = 8;
constexpr U32 barFlags(U32 slot) { return 0x20000000u | slot<<23; }
U64 alignUp(U64 n, U64 to) { return (n+to-1)/to*to; }

// How one layer runs: 16 engines, tiles of 128 pixels, one kernel load.
struct Tiling {
    U32 shMax, ocg;
    bool direct;        // DRAM results leave through a small ring, not a stage
    U32 sourceChannel;  // stage bytes of one input channel row
    U32 resultChannel;  // stage bytes of one output channel row (not direct)
    U32 ring;           // bytes of the direct ring
};
Tiling tiling(const ConvShape &s) {
    const U32 width=U32(alignUp(s.input.width,8));
    Tiling t{};
    // The narrowest tile is the widest power of two that divides the row.
    while (width%(kTileWidth>>t.shMax)) ++t.shMax;
    while ((kEngines<<t.ocg)<s.output.channels && t.ocg<4) ++t.ocg;
    t.direct=(kTileWidth>>t.shMax)>=std::min(32u,s.output.width);
    t.sourceChannel=t.resultChannel=2*std::min(width,kTileWidth);
    t.ring=(512u*kEngines)<<t.ocg;
    return t;
}
U32 groupBytes(const ConvShape &s) {
    return U32(alignUp(2*U64(s.input.channels+(s.bias ? 1 : 0))*(s.output.channels/kEngines),64));
}
U64 surfaceRow(U32 width) { return alignUp(2*U64(width),64); }
U64 surfaceSize(const h13::ElementwiseShape &s) {
    return alignUp(surfaceRow(s.width)*s.height*s.channels,0x4000);
}
U64 residentChannel(U32 width) { return 2*alignUp(width,8); }

struct Span { U64 base=0, bytes=0; };
bool overlap(Span a, Span b) {
    return a.bytes && b.bytes && a.base<b.base+b.bytes && b.base<a.base+a.bytes;
}
// L2 use of one layer in a strip of `rows` rows.
struct Placement {
    U32 tileHeight=0;
    Span source, result;
};
// The widest equal tiles of at most `most` rows.
U32 balanced(U32 rows, U64 most) {
    if (most>=rows) return rows;
    const U32 tiles=U32((rows+most-1)/most);
    return (rows+tiles-1)/tiles;
}
// Neighbouring spans of a strip (source stage, intermediate 0, ...,
// intermediate N-2, result stage) are live together; every other pair is
// ordered by the consumer's wait. So the spans alternate between offset 0 and
// the space above the larger neighbour. Empty when the strip does not fit.
std::vector<Placement> placeResident(const std::vector<ConvShape> &chain, U32 rows) {
    const std::size_t n=chain.size();
    const Tiling first=tiling(chain.front()), last=tiling(chain.back());
    const U64 sourceRow=U64(chain.front().input.channels)*first.sourceChannel;
    const U64 resultRow=U64(chain.back().output.channels)*last.resultChannel;
    std::vector<U64> bytes(n);
    for (std::size_t i=0;i+1<n;++i) {
        const auto &out=chain[i].output;
        bytes[i]=U64(rows)*out.channels*residentChannel(out.width);
        if (bytes[i]>=kL2Bytes || (i && bytes[i-1]+bytes[i]>kL2Bytes)) return {};
    }
    const U64 sourceRoom=(kL2Bytes-bytes.front())/sourceRow;
    const U64 resultRoom=kL2Bytes-bytes[n-2];
    if (!sourceRoom || resultRoom<(last.direct ? last.ring : resultRow)) return {};
    std::vector<Placement> out(n);
    for (auto &p:out) p.tileHeight=rows;
    out.front().tileHeight=balanced(rows,sourceRoom);
    if (!last.direct) out.back().tileHeight=balanced(rows,resultRoom/resultRow);
    bytes.back()=last.direct ? last.ring : U64(out.back().tileHeight)*resultRow;
    for (std::size_t i=0;i<n;++i) {
        const U64 above=std::max(i ? bytes[i-1] : 0, i+1<n ? bytes[i+1] : 0);
        out[i].result={i%2 ? above : 0,bytes[i]};
        if (i) out[i].source=out[i-1].result;
    }
    // The stage takes the odd place in front of intermediate 0.
    out.front().source={bytes.front(),U64(out.front().tileHeight)*sourceRow};
    return out;
}
// A task with both ends in DRAM: the source stage, then the result, which is a
// ring or a stage. The most rows a tile can have, 0 if not even one fits. The
// result starts at the next multiple of 64 behind the source. L2, the ring and
// every result row are such multiples too, so that gap never costs a row.
U64 dramRows(const ConvShape &s, const Tiling &t) {
    const U64 row=U64(s.input.channels)*t.sourceChannel+(t.direct ? 0 : U64(s.output.channels)*t.resultChannel);
    return (kL2Bytes-(t.direct ? t.ring : 0))/row;
}
Placement placeDram(const ConvShape &s, U32 rows) {
    const Tiling t=tiling(s);
    const U64 sourceRow=U64(s.input.channels)*t.sourceChannel;
    const U64 resultRow=U64(s.output.channels)*t.resultChannel;
    Placement p;
    p.tileHeight=balanced(rows,dramRows(s,t));
    p.source={0,p.tileHeight*sourceRow};
    p.result={alignUp(p.source.bytes,64),t.direct ? t.ring : p.tileHeight*resultRow};
    return p;
}
// Intermediates alternate between two scratch regions; a single one needs one.
U32 scratchRegions(std::size_t layers) { return layers>2 ? 2 : 1; }
U64 scratchRegion(const std::vector<ConvShape> &chain) {
    U64 region=0;
    for (std::size_t i=0;i+1<chain.size();++i) region=std::max(region,surfaceSize(chain[i].output));
    return region;
}
void requireChain(Generation gen, const std::vector<ConvShape> &chain) {
    if (chain.empty()) throw std::invalid_argument("a strip chain needs at least one convolution");
    for (std::size_t i=0;i<chain.size();++i) {
        if (auto why=stripConvRefusal(gen,chain[i]); !why.empty()) throw std::invalid_argument(why);
        if (i && (chain[i].input.channels!=chain[i-1].output.channels ||
                  chain[i].input.height!=chain[i-1].output.height ||
                  chain[i].input.width!=chain[i-1].output.width))
            throw std::invalid_argument("a strip chain layer does not read the previous result");
    }
}
// Refuses a program the Linux loader would not map. Kernels stay below 256 MiB
// by themselves: 255 layers of 16 times 64 KiB.
void requireLoadable(const h13::Program &p, const std::string &fallback) {
    const U64 input=p.inputs.front().allocationBytes, output=p.output.allocationBytes;
    const U64 scratch=p.scratchAllocationBytes;
    if (std::max(input,output)>kMaxSegmentBytes)
        throw std::invalid_argument("strip chains need an input and an output surface of at most 256 MiB each");
    if (scratch>kMaxSegmentBytes)
        throw std::invalid_argument("the intermediates need "+std::to_string(scratch)+
            " bytes of DRAM scratch, the loader maps at most 256 MiB"+(fallback.empty() ? "" : " ("+fallback+")"));
    // The object writer puts 16 KiB of constants behind the tasks.
    const U64 text=std::max<U64>(0x8000,alignUp(alignUp(p.task.size(),64)+0x4000,0x4000));
    if (input+output+scratch+text+alignUp(p.constants.size(),0x4000)>kMaxProgramBytes)
        throw std::invalid_argument("the strip program needs more than the 512 MiB the loader maps");
}

// 64 KiB blocks of L2 that hold an intermediate, the header's keep-alive mask.
U32 blockMask(Span s) {
    U32 mask=0;
    for (U64 block=s.base>>16; s.bytes && block<=(s.base+s.bytes-1)>>16; ++block) mask|=1u<<block;
    return mask;
}
struct Dma { bool on=false; U32 slot=0; U64 base=0; };
Task stripTask(const Layer &layer, const Placement &place, U32 rows, U32 id, U32 total,
               U32 kernelBase, Dma source, Dma result, U32 liveMask) {
    const ConvShape &s=layer.shape;
    const Tiling t=tiling(s);
    const bool first=id==0, last=id+1==total;
    const U32 tag=id<<16;
    Task task;
    task.header={id,0,(first ? 0x68u : 0u) | (last ? 0x04000000u : 0u),0,
                 first ? 0x00fff868u : last ? 0x00fff860u : 0x00fff800u,0,0,
                 last ? 0u : liveMask,last ? 0x00050009u : 0x00050001u};
    auto &r=task.registers;
    r[0x0004]=s.input.width;  r[0x0008]=rows; r[0x000c]=s.input.channels;
    r[0x0014]=s.output.width; r[0x0018]=rows; r[0x001c]=s.output.channels;
    r[0x0034]=std::min(place.tileHeight,rows);
    r[0x003c]=0x200000 | t.shMax<<16; r[0x0040]=t.ocg; r[0x004c]=0x200000;
    // Wait for every earlier result (bit 5) unless this is the first task.
    r[0x4104]=first ? 0x500172 : source.on ? 0x162 : 0x120;
    if (first) r[0x4108]=0x500130;
    const U32 sourceChannel=source.on ? t.sourceChannel : U32(residentChannel(s.input.width));
    r[0x4110]=U32(place.source.base);
    r[0x4114]=sourceChannel; r[0x4118]=s.input.channels*sourceChannel;
    if (source.on) {
        r[0x411c]=r[0x4120]=r[0x4118];
        r[0x4d08]=0xce; r[0x4d68]=0x1002031;
        r[0x4d18]=U32(surfaceRow(s.input.width)); r[0x4d1c]=r[0x4d18]*s.input.height;
        r[0x4d10]=U32(source.base); r[0x4d14]=0;
        // Later loads start behind the previous task's result (dependency 1).
        r[0x4d00]=(first ? 0u : 0x10000000u) | tag | 0x21;
        task.sourceSlotFlags=barFlags(source.slot);
    }
    r[0x4148]=(first ? 0x500170 : 0x140) | (!result.on ? 0 : t.direct ? 0xa : 2);
    r[0x414c]=U32(place.result.base);
    if (!result.on || !t.direct) {
        const U32 resultChannel=result.on ? t.resultChannel : U32(residentChannel(s.output.width));
        r[0x4150]=resultChannel; r[0x4154]=s.output.channels*resultChannel;
        if (result.on) r[0x4158]=r[0x415c]=r[0x4154];
    }
    if (result.on) {
        r[0x5138]=0x1302031;
        r[0x5110]=U32(surfaceRow(s.output.width)); r[0x5114]=r[0x5110]*s.output.height;
        r[0x5108]=U32(result.base); r[0x510c]=0;
        r[0x5100]=(t.direct ? 0x1000000u : 0u) | tag | (result.slot==kScratchSlot ? 0xe1 : 0x21);
        task.resultSlotFlags=barFlags(result.slot);
    }
    r[0x4900]=0x10000082;
    r[0x4904]=0x103c00 | (layer.relu ? 0x10000 : 0) | (s.bias ? 0x10 : 0);
    r[0x4910]=0x3c00;
    r[0x5500]=(id+1)<<16 | (last ? 0x2c0 : 0x240);
    r[0x5510]=kernelBase; r[0x5514]=0;
    for (U32 g=0;g<kEngines;++g) {
        r[0x5520+4*g]=tag | 0x21; r[0x5560+4*g]=g*groupBytes(s); r[0x55a0+4*g]=groupBytes(s);
    }
    if (last) {
        r[0x5900]=0x12; r[0x5904]=0xa000a0; r[0x5918]=0; r[0x5928]=0x7f0000; r[0x592c]=0x20010701;
        if (!first) r[0x5908]=tag | 0xe0; // a lone task leaves it at reset
    }
    packRelocatedTask(task);
    return task;
}
h13::TensorLayout surface(h13::ElementwiseShape s, U32 index) {
    const U64 row=surfaceRow(s.width);
    return {index,{1,s.channels,s.height,s.width,row*s.height,row},surfaceSize(s)};
}
h13::Program emit(const std::vector<Layer> &layers, const StripPlan &plan,
                  std::vector<std::uint8_t> kernels) {
    std::vector<ConvShape> chain;
    for (const auto &l:layers) chain.push_back(l.shape);
    const U32 n=U32(chain.size()), height=chain.front().input.height, total=n*plan.count;
    std::vector<Placement> places;
    if (plan.resident) places=placeResident(chain,plan.rows);
    else for (const auto &s:chain) places.push_back(placeDram(s,plan.rows));
    if (places.empty()) throw std::logic_error("the strip plan does not fit in L2");
    std::vector<U32> kernelBase(n);
    for (U32 i=1;i<n;++i) kernelBase[i]=kernelBase[i-1]+kEngines*groupBytes(chain[i-1]);
    const U64 region=scratchRegion(chain);
    h13::Program out;
    out.task.assign(16,0);
    for (U32 id=0;id<total;++id) {
        const U32 i=id%n, y=id/n*plan.rows, rows=std::min(plan.rows,height-y);
        const auto dram=[&](bool on, U32 slot, U32 width, U64 at) {
            return Dma{on,slot,at+y*surfaceRow(width)};
        };
        const Dma source=i ? dram(!plan.resident,kScratchSlot,chain[i].input.width,(i-1)%2*region)
                           : dram(true,kInputSlot,chain[i].input.width,0);
        const Dma result=i+1<n ? dram(!plan.resident,kScratchSlot,chain[i].output.width,i%2*region)
                               : dram(true,kOutputSlot,chain[i].output.width,0);
        // The last strip may be shorter; its spans keep the full strip's bases.
        const auto live=[&](std::size_t k) {
            const auto &s=chain[k].output;
            return blockMask({places[k].result.base,U64(rows)*s.channels*residentChannel(s.width)});
        };
        const U32 mask=plan.resident ? (i ? live(i-1) : 0) | (i+1<n ? live(i) : 0) : 0;
        const Task task=stripTask(layers[i],places[i],rows,id,total,kernelBase[i],source,result,mask);
        out.task.resize(alignUp(out.task.size(),16),0);
        out.kernelRelocations.push_back(out.task.size()+task.kernelRelocation);
        out.task.insert(out.task.end(),task.bytes.begin(),task.bytes.end());
    }
    out.constants=std::move(kernels);
    out.firstTaskBytes=out.task.size(); out.taskCount=total;
    out.constantOffsetBytes=alignUp(out.task.size(),64);
    out.scratchAllocationBytes=plan.resident ? 0 : scratchRegions(n)*region;
    out.inputs={surface(chain.front().input,5)}; out.output=surface(chain.back().output,4);
    out.formulaBuilt=true;
    return out;
}
}

std::string stripConvRefusal(Generation gen, ConvShape s) {
    if (gen!=Generation::H17) return "strip chains are encoded for H17 only";
    if (s.kernel!=1 || s.kernelWidth!=1 || s.stride!=1 || s.groups!=1 || s.input.channels<2 ||
        s.output.height!=s.input.height || s.output.width!=s.input.width)
        return "strip chains cover dense 1x1 stride-1 convolutions only";
    if (!s.output.channels || s.output.channels%kEngines || s.output.channels>512)
        return "strip chains need a multiple of 16 output channels, at most 512";
    if (!s.input.height || !s.input.width || s.input.height>16384 || s.input.width>16384)
        return "strip chains need a surface of 1 to 16384 pixels per side";
    if (groupBytes(s)>kMaxGroupBytes) return "strip chains need at most 64 KiB of kernel per engine";
    if (!dramRows(s,tiling(s)))
        return "one row of the layer does not fit in the 2 MiB L2";
    return {};
}
StripPlan planStrips(Generation gen, const std::vector<ConvShape> &chain, StripOptions options) {
    requireChain(gen,chain);
    const U32 n=U32(chain.size()), height=chain.front().input.height;
    if (options.rows>height) throw std::invalid_argument("a strip is taller than the surface");
    const auto strips=[&](U32 rows) { return (height+rows-1)/rows; };
    StripPlan plan;
    if (options.resident && n>1) {
        U32 rows=options.rows ? options.rows : height;
        if (!options.rows)
            for (U32 count=1; rows>1 && placeResident(chain,rows).empty(); ++count)
                rows=(height+count)/(count+1);
        // The DMAs request the pixels of a row, not its padding. Each
        // intermediate would be written once and read once.
        U64 kernels=0, spilled=0;
        for (std::size_t i=0;i<n;++i) {
            kernels+=U64(kEngines)*groupBytes(chain[i]);
            if (i+1<n) spilled+=2*2*U64(chain[i].output.width)*height*chain[i].output.channels;
        }
        if (placeResident(chain,rows).empty())
            plan.fallback="a "+std::to_string(rows)+"-row strip does not fit in the 2 MiB L2";
        else if (U64(n)*strips(rows)>kMaxTasks)
            plan.fallback="the strips need more than 255 tasks";
        else if ((strips(rows)-1)*kernels>=spilled)
            plan.fallback="reading the kernels for every strip costs more than the intermediates";
        else {
            plan.resident=true; plan.rows=rows; plan.count=strips(rows);
            return plan;
        }
    }
    plan.rows=options.rows ? options.rows : height;
    if (U64(n)*strips(plan.rows)>kMaxTasks) plan.rows=height;
    plan.count=strips(plan.rows);
    if (U64(n)*plan.count>kMaxTasks) throw std::invalid_argument("a strip chain has at most 255 layers");
    return plan;
}
h13::Program encodeStripConv(Generation gen, ConvShape s, const std::uint8_t *weights,
                             std::size_t weightBytes, const std::uint8_t *bias,
                             std::size_t biasBytes, Layer *layerOut) {
    if (auto why=stripConvRefusal(gen,s); !why.empty()) throw std::invalid_argument(why);
    const U32 cin=s.input.channels, cout=s.output.channels, group=groupBytes(s);
    if (!weights || weightBytes!=std::size_t(cout)*cin*2 || s.bias!=(bias!=nullptr) ||
        (bias && biasBytes!=std::size_t(cout)*2))
        throw std::invalid_argument("strip conv needs Cout*Cin fp16 weights (and Cout bias halfwords)");
    // Engine g holds its outputs in blocks of up to 2^ocg: the block's bias
    // row, then one row of weights per input channel.
    std::vector<std::uint8_t> kernels(kEngines*std::size_t(group),0);
    const U32 most=kEngines<<tiling(s).ocg;
    for (U32 g=0;g<kEngines;++g) {
        std::size_t at=std::size_t(g)*group;
        const auto put=[&](const std::uint8_t *half) { kernels[at++]=half[0]; kernels[at++]=half[1]; };
        for (U32 start=0;start<cout;start+=most) {
            const U32 lanes=std::min(most,cout-start)/kEngines, output=start+g*lanes;
            if (bias) for (U32 o=0;o<lanes;++o) put(bias+2*(output+o));
            for (U32 c=0;c<cin;++c)
                for (U32 o=0;o<lanes;++o) put(weights+2*(std::size_t(output+o)*cin+c));
        }
    }
    const std::vector<Layer> layer{{s,false}};
    if (layerOut) *layerOut=layer.front();
    h13::Program out=emit(layer,StripPlan{false,s.input.height,1,{}},std::move(kernels));
    proveStrips(out,layer);
    return out;
}
h13::Program linkStrips(Generation gen, const std::vector<Layer> &layers,
                        const std::vector<h13::Program> &programs, const StripPlan &plan,
                        StripProof *proof) {
    if (layers.size()!=programs.size())
        throw std::invalid_argument("a strip chain needs one encoded program per layer");
    std::vector<ConvShape> chain;
    for (const Layer &l:layers) {
        if (l.quant.enabled || l.lut || l.pe.enabled || l.pool.enabled || l.classifier)
            throw std::invalid_argument("strip chains cover fp16 convolutions with an optional ReLU");
        chain.push_back(l.shape);
    }
    requireChain(gen,chain);
    // Each layer's kernel base follows from the shapes before it, so a length
    // that is only right in total would shift the kernels of later layers.
    std::vector<std::uint8_t> kernels;
    for (std::size_t i=0;i<chain.size();++i) {
        const auto &constants=programs[i].constants;
        if (constants.size()!=std::size_t(kEngines)*groupBytes(chain[i]))
            throw std::invalid_argument("the kernels of strip layer "+std::to_string(i)+" have the wrong size");
        kernels.insert(kernels.end(),constants.begin(),constants.end());
    }
    const U32 height=chain.front().input.height;
    if (!plan.rows || plan.rows>height || plan.count!=(height+plan.rows-1)/plan.rows ||
        chain.size()*plan.count>kMaxTasks || (plan.resident && chain.size()<2))
        throw std::invalid_argument("the strip plan does not cover this chain");
    h13::Program out=emit(layers,plan,std::move(kernels));
    requireLoadable(out,plan.fallback);
    const StripProof result=proveStrips(out,layers);
    if (result.strips!=plan.count || result.scratchBytes!=out.scratchAllocationBytes)
        throw std::logic_error("the strip program does not match its plan");
    if (proof) *proof=result;
    return out;
}

namespace {
[[noreturn]] void refute(U32 task, const std::string &why) {
    throw std::logic_error("strip proof, task "+std::to_string(task)+": "+why);
}
struct Decoded {
    std::array<U32,9> header{};
    std::map<U32,U32> words, slots;  // register values; BAR slots of relocated ones
};
// The stream grammar: 16 zero bytes, then per task nine header words and
// records that fill the declared size exactly, zero-padded to 16 bytes.
std::vector<Decoded> decode(const h13::Program &p) {
    const auto &bytes=p.task;
    const auto word=[&](std::size_t at) {
        U32 v=0;
        for (unsigned b=0;b<4;++b) v|=U32(bytes[at+b])<<(8*b);
        return v;
    };
    const auto zero=[&](std::size_t from, std::size_t to) {
        return to<=bytes.size() && std::all_of(bytes.begin()+from,bytes.begin()+to,
                                               [](std::uint8_t b) { return !b; });
    };
    if (!zero(0,16)) refute(0,"the stream does not start with 16 zero bytes");
    std::vector<Decoded> tasks;
    for (std::size_t at=16;at<bytes.size();) {
        const U32 id=U32(tasks.size());
        const std::size_t start=alignUp(at,16);
        if (!zero(at,start) || bytes.size()-start<36) refute(id,"stray bytes after the previous task");
        const std::size_t end=start+4*std::size_t(word(start)>>16);
        if (end<start+36 || end>bytes.size()) refute(id,"the task size is outside the stream");
        Decoded task;
        for (unsigned i=0;i<9;++i) task.header[i]=word(start+4*i);
        for (at=start+36;at<end;) {
            const U32 h=word(at), base=(h&0x7fff)*4;
            std::vector<U32> addresses{base};
            U32 slot=0;
            if (h>>31) {
                for (U32 bit=0;bit<16;++bit) if (h>>(15+bit)&1) addresses.push_back(base+4*(bit+1));
            } else {
                for (U32 i=1;i<=((h>>15)&0x3f);++i) addresses.push_back(base+4*i);
                if (h>>21) slot=(h>>23)&0x1f;
                if (h>>21 && (!slot || (h&0xffe00000u)!=barFlags(slot))) refute(id,"unknown record flags");
            }
            // The loader relocates a DMA address only as one record of its two
            // words, and a dependency only as a record of its own.
            const bool address=base==0x4d10 || base==0x5108 || base==0x5510, dependency=base==0x4d00 || base==0x5100;
            if (slot && addresses.size()!=(address ? 2u : dependency ? 1u : 0u))
                refute(id,"a relocated record is not one DMA address or dependency");
            if (end-at<4*(addresses.size()+1)) refute(id,"a record runs past the task");
            for (U32 a:addresses) {
                at+=4;
                if (!task.words.emplace(a,word(at)).second) refute(id,"a register is written twice");
                if (slot) task.slots[a]=slot;
                if (a==0x5510 && (id>=p.kernelRelocations.size() || p.kernelRelocations[id]!=at))
                    refute(id,"the kernel base has no object relocation");
            }
            at+=4;
        }
        tasks.push_back(std::move(task));
    }
    if (tasks.size()!=p.taskCount || p.kernelRelocations.size()!=tasks.size())
        refute(U32(tasks.size()),"the task count does not match the stream");
    return tasks;
}
struct End {
    bool dram=false;
    U32 slot=0;       // BAR slot of the DRAM window
    U64 address=0;    // its offset in that slot
    Span l2;          // the stage, ring or intermediate in L2
    U64 channel=0;    // bytes of one channel row there
};
struct Meaning {
    U32 layer=0, rows=0;
    bool waits=false;    // the compute waits for the results of all earlier tasks
    bool barrier=false;  // the source DMA waits for the previous task's result
    End source, result;
};
// Reads one task back. Every word is either checked against the layer's shape
// or returned; a register outside this list is refused.
Meaning interpret(const Decoded &t, U32 id, U32 total, const std::vector<Layer> &layers,
                  const std::vector<U64> &kernelBase) {
    std::map<U32,U32> left=t.words;
    const auto take=[&](U32 a) {
        const auto it=left.find(a);
        if (it==left.end()) refute(id,"a register is missing");
        const U32 v=it->second;
        left.erase(it);
        return v;
    };
    const auto expect=[&](U32 a, U64 want, const char *what) {
        if (take(a)!=want) refute(id,std::string("wrong ")+what);
    };
    std::map<U32,U32> slots=t.slots;
    const auto slotOf=[&](U32 a) {
        const auto it=slots.find(a);
        if (it==slots.end()) refute(id,"a DMA word without a BAR slot");
        const U32 slot=it->second;
        slots.erase(it);
        return slot;
    };
    const auto window=[&](U32 a, End &end) {
        end.address=take(a); end.slot=slotOf(a);
        if (take(a+4) || slotOf(a+4)!=end.slot) refute(id,"a DMA address above 4 GiB");
    };
    const bool first=id==0, last=id+1==total;
    const U32 tag=id<<16;
    Meaning m;

    // The kernel a task loads says which layer it runs.
    End kernel;
    window(0x5510,kernel);
    while (m.layer<layers.size() && kernelBase[m.layer]!=kernel.address) ++m.layer;
    if (kernel.slot!=kKernelSlot || m.layer==layers.size()) refute(id,"the kernel base is not a layer's");
    const ConvShape &s=layers[m.layer].shape;
    const U32 cin=s.input.channels, cout=s.output.channels, width=s.input.width, group=groupBytes(s);
    for (U32 g=0;g<kEngines;++g) {
        expect(0x5520+4*g,tag|0x21,"engine enable");
        expect(0x5560+4*g,U64(g)*group,"engine kernel offset");
        expect(0x55a0+4*g,group,"engine kernel size");
    }
    m.rows=take(0x0008);
    const U32 tileHeight=take(0x0034);
    if (!m.rows || m.rows>s.input.height || !tileHeight || tileHeight>m.rows) refute(id,"wrong tile height");
    expect(0x0004,width,"input width");   expect(0x000c,cin,"input channels");
    expect(0x0014,width,"output width");  expect(0x0018,m.rows,"output height");
    expect(0x001c,cout,"output channels");
    const U32 common=take(0x003c), shMax=common>>16&7, ocg=take(0x0040), narrowest=kTileWidth>>shMax;
    if ((common&~0x70000u)!=0x200000 || shMax>4 || alignUp(width,8)%narrowest)
        refute(id,"the tiles do not cover the row");
    if (ocg>4 || cout>(kEngines<<ocg)*(ocg==4 ? 2 : 1) || (ocg && cout<=(kEngines<<(ocg-1))))
        refute(id,"wrong output grouping");
    expect(0x004c,0x200000,"target configuration");
    expect(0x4900,0x10000082,"kernel format"); expect(0x4910,0x3c00,"result scale");
    expect(0x4904,0x103c00 | (layers[m.layer].relu ? 0x10000 : 0) | (s.bias ? 0x10 : 0),"operation");
    expect(0x5500,(id+1)<<16 | (last ? 0x2c0 : 0x240),"kernel stage");

    const U64 stage=2*std::min<U64>(alignUp(width,8),kTileWidth), resident=residentChannel(width);
    const U64 surfaceBytes=surfaceRow(width), planeBytes=surfaceBytes*s.input.height;
    m.source.dram=t.words.count(0x4d00);
    const U32 port=take(0x4104);
    if (port!=(!m.source.dram ? 0x120u : first ? 0x500172u : 0x162u)) refute(id,"wrong source port");
    m.waits=port>>5&1;
    if (first) expect(0x4108,0x500130,"second source port");
    m.source.l2.base=take(0x4110); m.source.channel=take(0x4114);
    const U64 sourceRow=take(0x4118);
    if (m.source.l2.base%64 || m.source.channel!=(m.source.dram ? stage : resident) ||
        sourceRow!=cin*m.source.channel) refute(id,"wrong L2 source layout");
    m.source.l2.bytes=(m.source.dram ? tileHeight : m.rows)*sourceRow;
    if (m.source.dram) {
        window(0x4d10,m.source);
        const U32 dependency=take(0x4d00);
        m.barrier=dependency>>28;
        if ((dependency&~0x10000000u)!=(tag | 0x21) || (first && m.barrier) || slotOf(0x4d00)!=kCustomSlot)
            refute(id,"wrong source dependency");
        expect(0x411c,sourceRow,"source stage row"); expect(0x4120,sourceRow,"source stage row");
        expect(0x4d08,0xce,"source DMA mode");       expect(0x4d68,0x1002031,"source format");
        expect(0x4d18,surfaceBytes,"source row stride"); expect(0x4d1c,planeBytes,"source plane stride");
    }

    m.result.dram=t.words.count(0x5100);
    const bool direct=m.result.dram && narrowest>=std::min(32u,width);
    expect(0x4148,(first ? 0x500170 : 0x140) | (!m.result.dram ? 0 : direct ? 0xa : 2),"result port");
    m.result.l2.base=take(0x414c);
    if (direct) m.result.l2.bytes=U64(512*kEngines)<<ocg;
    else {
        m.result.channel=take(0x4150);
        const U64 resultRow=take(0x4154);
        if (m.result.channel!=(m.result.dram ? stage : resident) || resultRow!=cout*m.result.channel)
            refute(id,"wrong L2 result layout");
        m.result.l2.bytes=(m.result.dram ? tileHeight : m.rows)*resultRow;
        if (m.result.dram) {
            expect(0x4158,resultRow,"result stage row"); expect(0x415c,resultRow,"result stage row");
        }
    }
    if (m.result.l2.base%64) refute(id,"wrong L2 result layout");
    if (m.result.dram) {
        window(0x5108,m.result);
        if (slotOf(0x5100)!=kCustomSlot) refute(id,"wrong result dependency");
        expect(0x5100,(direct ? 0x1000000u : 0u) | tag | (m.result.slot==kScratchSlot ? 0xe1 : 0x21),
               "result dependency");
        expect(0x5110,surfaceBytes,"result row stride"); expect(0x5114,planeBytes,"result plane stride");
        expect(0x5138,0x1302031,"result format");
    }
    if (last) {
        expect(0x5900,0x12,"cache control");      expect(0x5904,0xa000a0,"cache control");
        expect(0x5918,0,"cache control");         expect(0x5928,0x7f0000,"cache control");
        expect(0x592c,0x20010701,"cache control");
        if (!first) expect(0x5908,tag | 0xe0,"cache control");
    }
    if (!left.empty() || !slots.empty()) refute(id,"an unexpected register or relocation");
    return m;
}
// Rows [y, y+count) after `level` layers.
struct Rows { U32 level=0, y=0, count=0; };
struct Intermediate { Span span; U64 channel; Rows rows; U32 writer, reader; };
struct ScratchRow { U32 level=0; bool unread=false; };
}

StripProof proveStrips(const h13::Program &p, const std::vector<Layer> &layers) {
    if (layers.empty()) refute(0,"no layers");
    const auto tasks=decode(p);
    const U32 total=U32(tasks.size()), n=U32(layers.size());
    if (!total || total>kMaxTasks) refute(total,"a program has 1 to 255 tasks");
    std::vector<U64> kernelBase{0};
    for (const auto &l:layers) kernelBase.push_back(kernelBase.back()+U64(kEngines)*groupBytes(l.shape));
    if (p.constants.size()!=kernelBase.back()) refute(0,"the kernel section has the wrong size");
    const U32 height=layers.front().shape.input.height;
    const U64 rowBytes=surfaceRow(layers.front().shape.input.width);
    const U64 region=p.scratchAllocationBytes/scratchRegions(n);

    // interpret() holds the DMA strides to the same row and plane bytes.
    const auto requireBinding=[&](const h13::TensorLayout &t, const h13::ElementwiseShape &s, const char *name) {
        if (t.nchw!=surface(s,t.index).nchw || t.elementSize!=2)
            refute(0,std::string("the ")+name+" binding does not have the layout the DMAs use");
    };
    if (p.inputs.size()!=1) refute(0,"a strip program has one input binding");
    requireBinding(p.inputs.front(),layers.front().shape.input,"input");
    requireBinding(p.output,layers.back().shape.output,"output");

    StripProof proof;
    proof.tasks=total;
    std::vector<Meaning> earlier;
    std::vector<Intermediate> intermediates;
    std::array<std::vector<ScratchRow>,2> scratch;
    scratch.fill(std::vector<ScratchRow>(height));
    std::vector<U32> read(height), written(height);
    for (U32 id=0;id<total;++id) {
        const Meaning m=interpret(tasks[id],id,total,layers,kernelBase);
        const ConvShape &s=layers[m.layer].shape;
        // The source DMA starts after every earlier task has finished.
        const bool held=!id || (m.barrier && (id==1 || earlier.back().waits));
        const auto firstRow=[&](U64 address) {
            if (address%rowBytes || address/rowBytes+m.rows>height) refute(id,"a DMA window leaves its surface");
            return U32(address/rowBytes);
        };
        const auto scratchRows=[&](const End &end, U32 channels) {
            if (!region || end.address/region>=scratchRegions(n) || rowBytes*height*channels>region)
                refute(id,"a DMA window leaves the scratch section");
            return scratch[end.address/region].begin()+firstRow(end.address%region);
        };

        // The source and the result DMA of a task can run at the same time.
        const auto window=[&](const End &end, U32 channels) {
            return Span{end.address,((channels-1)*U64(height)+m.rows)*rowBytes};
        };
        if (m.source.dram && m.result.dram && m.source.slot==m.result.slot &&
            overlap(window(m.source,s.input.channels),window(m.result,s.output.channels)))
            refute(id,"the source and result windows overlap in scratch");
        const auto requireBound=[&](const End &end, U32 channels, const h13::TensorLayout &t, const char *name) {
            const Span w=window(end,channels);
            if (w.base+w.bytes>t.allocationBytes)
                refute(id,std::string("a DMA window leaves the ")+name+" allocation");
        };
        if (m.source.dram && m.source.slot==kInputSlot)
            requireBound(m.source,s.input.channels,p.inputs.front(),"input");
        if (m.result.dram && m.result.slot==kOutputSlot)
            requireBound(m.result,s.output.channels,p.output,"output");

        Rows in{0,0,m.rows};
        if (!m.source.dram) {
            const auto it=std::find_if(intermediates.rbegin(),intermediates.rend(),
                [&](const Intermediate &i) { return overlap(i.span,m.source.l2); });
            if (it==intermediates.rend() || it->span.base!=m.source.l2.base ||
                it->span.bytes!=m.source.l2.bytes || it->channel!=m.source.channel || !m.waits)
                refute(id,"an L2 read does not match its producer");
            for (U32 k=it->writer+1;k<id;++k)
                if (overlap(earlier[k].result.l2,it->span) ||
                    (earlier[k].source.dram && overlap(earlier[k].source.l2,it->span)))
                    refute(id,"an intermediate is overwritten before it is read");
            it->reader=id;
            in=it->rows;
        } else if (m.source.slot==kInputSlot) {
            in.y=firstRow(m.source.address);
            for (U32 y=in.y;y<in.y+m.rows;++y) ++read[y];
        } else if (m.source.slot==kScratchSlot && m.layer && held) {
            const auto rows=scratchRows(m.source,s.input.channels);
            for (auto r=rows;r!=rows+m.rows;++r) {
                if (r->level!=m.layer) refute(id,"a scratch read does not match its producer");
                r->unread=false;
            }
            in={m.layer,U32(rows-scratch[m.source.address/region].begin()),m.rows};
        } else refute(id,"the source is neither the input nor finished scratch rows");
        if (in.level!=m.layer || in.count!=m.rows) refute(id,"the source is not this layer's input");

        if (!m.result.dram) {
            intermediates.push_back({m.result.l2,m.result.channel,{m.layer+1,in.y,m.rows},id,0});
        } else if (m.result.slot==kOutputSlot) {
            if (m.layer+1!=n || firstRow(m.result.address)!=in.y)
                refute(id,"an output window does not hold the rows it was computed from");
            for (U32 y=in.y;y<in.y+m.rows;++y) ++written[y];
        } else if (m.result.slot==kScratchSlot) {
            const auto rows=scratchRows(m.result,s.output.channels);
            if (rows!=scratch[m.result.address/region].begin()+in.y)
                refute(id,"a scratch window does not hold the rows it was computed from");
            for (auto r=rows;r!=rows+m.rows;++r) {
                if (r->unread || !m.waits) refute(id,"scratch rows are overwritten before they are read");
                *r={m.layer+1,true};
            }
            proof.scratchBytes=p.scratchAllocationBytes;
        } else refute(id,"the result is neither the output nor scratch");

        // Inside the L2, disjoint inside the task, and never reused while an
        // earlier task may still use it. A source stage fills when its DMA
        // starts; the rest moves with the compute.
        if (overlap(m.source.l2,m.result.l2)) refute(id,"the source and result overlap in L2");
        const std::pair<Span,bool> uses[]={{m.source.l2,m.source.dram ? held : m.waits},{m.result.l2,m.waits}};
        for (const auto &[span,ordered]:uses) {
            if (span.base+span.bytes>kL2Bytes) refute(id,"a span leaves the 2 MiB L2");
            proof.l2PeakBytes=std::max(proof.l2PeakBytes,span.base+span.bytes);
            for (const Meaning &e:earlier)
                if (!ordered && (overlap(span,e.source.l2) || overlap(span,e.result.l2)))
                    refute(id,"an L2 span is reused while an earlier task may use it");
        }
        proof.strips+=m.layer==0;
        proof.kernelReadBytes+=U64(kEngines)*groupBytes(s);
        const U64 pixels=2*U64(m.rows)*s.input.width;
        if (m.source.dram) proof.tensorReadBytes+=pixels*s.input.channels;
        if (m.result.dram) proof.tensorWriteBytes+=pixels*s.output.channels;
        earlier.push_back(m);
    }
    for (U32 y=0;y<height;++y)
        if (read[y]!=1 || written[y]!=1 || scratch[0][y].unread || scratch[1][y].unread)
            refute(total,"a row is not read and written exactly once");
    std::vector<U32> live(total);
    for (const Intermediate &i:intermediates) {
        if (!i.reader) refute(i.writer,"an intermediate is never read");
        for (U32 id=i.writer;id<=i.reader;++id) live[id]|=blockMask(i.span);
    }
    for (U32 id=0;id<total;++id) {
        const bool first=id==0, last=id+1==total;
        const auto &h=tasks[id].header;
        if (h!=std::array<U32,9>{(h[0]&0xffff0000u) | id,0,(first ? 0x68u : 0u) | (last ? 0x04000000u : 0u),0,
                first ? 0x00fff868u : last ? 0x00fff860u : 0x00fff800u,0,0,
                last ? 0u : live[id],last ? 0x00050009u : 0x00050001u})
            refute(id,"the task header does not match the live intermediates");
    }
    if (proof.scratchBytes!=p.scratchAllocationBytes) refute(total,"the scratch section is not used");
    return proof;
}
}
