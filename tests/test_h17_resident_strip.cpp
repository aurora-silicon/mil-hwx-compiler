#include "../plugins/H16G/Encoding/H17ResidentStrip.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ane::h16;
using U32 = std::uint32_t;
using Bytes = std::vector<std::uint8_t>;

static int failures = 0;
static void expect(bool ok, const std::string &what) {
    if (!ok) { ++failures; std::cerr << "FAIL: " << what << '\n'; }
}
// The message `run` throws, or "accepted".
template <class Run> static std::string refusal(Run run) {
    try { run(); } catch (const std::exception &e) { return e.what(); }
    return "accepted";
}
static void expectRefusal(const std::string &got, const std::string &want, const std::string &what) {
    expect(got.find(want)!=std::string::npos,what+": "+got);
}

// The chain's channels at one surface size, with all-zero weights.
struct Chain {
    std::vector<ConvShape> shapes;
    std::vector<Layer> layers;
    std::vector<ane::h13::Program> parts;
    Chain(const std::vector<U32> &channels, U32 height, U32 width) {
        for (std::size_t i=0;i+1<channels.size();++i) {
            shapes.push_back({1,1,1,1,false,{channels[i],height,width},{channels[i+1],height,width}});
            const Bytes weights(2*std::size_t(channels[i])*channels[i+1]);
            layers.emplace_back();
            parts.push_back(encodeStripConv(Generation::H17,shapes.back(),weights.data(),weights.size(),
                                            nullptr,0,&layers.back()));
        }
    }
    ane::h13::Program link(bool resident, StripPlan *planOut=nullptr) const {
        const StripPlan plan=planStrips(Generation::H17,shapes,{resident,0});
        if (planOut) *planOut=plan;
        return linkStrips(Generation::H17,layers,parts,plan);
    }
};

static U32 word(const Bytes &b, std::size_t at) {
    return b[at] | U32(b[at+1])<<8 | U32(b[at+2])<<16 | U32(b[at+3])<<24;
}
static void store(Bytes &b, std::size_t at, U32 v) {
    for (unsigned i=0;i<4;++i) b[at+i]=std::uint8_t(v>>(8*i));
}
// Offset of the header of the `nth` relocated two-word record at `address`.
static std::size_t dmaRecord(const Bytes &b, U32 address, U32 slot, unsigned nth=0) {
    const U32 header=0x20000000u | slot<<23 | 1u<<15 | address/4;
    for (std::size_t at=16;at+12<=b.size();at+=4)
        if (word(b,at)==header && !nth--) return at;
    throw std::logic_error("the program has no such DMA record");
}

// Source and result DMA run at the same time, so a task must not write the
// scratch rows it reads.
static void scratchOverlap() {
    const Chain chain({32,32,32,32},16,64);
    ane::h13::Program p=chain.link(false);
    const std::size_t result=dmaRecord(p.task,0x5108,3,1), source=dmaRecord(p.task,0x4d10,3,1);
    expect(word(p.task,result+4)==p.scratchAllocationBytes/2,"task 1 writes the second scratch region");
    // Task 1 overwrites the region it reads, and task 2 reads the result there.
    store(p.task,result+4,0);
    store(p.task,source+4,0);
    expectRefusal(refusal([&] { proveStrips(p,chain.layers); }),"windows overlap in scratch","scratch overlap");
}

// The loader relocates a DMA address only as one two-word record.
static void relocationRecords() {
    const Chain chain({32,32},16,64);
    const auto &whole=chain.parts.front();
    for (const auto &[address,slot]:{std::pair<U32,U32>{0x4d10,6},{0x5108,7},{0x5510,8}}) {
        ane::h13::Program p=whole;
        const std::size_t at=dmaRecord(p.task,address,slot);
        const U32 flags=0x20000000u | slot<<23;
        store(p.task,at,flags | address/4);
        const U32 second=flags | (address+4)/4;
        Bytes header(4);
        store(header,0,second);
        p.task.insert(p.task.begin()+std::ptrdiff_t(at)+8,header.begin(),header.end());
        store(p.task,16,word(p.task,16)+(1u<<16));
        expectRefusal(refusal([&] { proveStrips(p,chain.layers); }),"not one DMA address","split DMA address");
    }
}

// Kernels of the right total length but the wrong length per layer.
static void kernelLengths() {
    Chain chain({32,32,32},16,64);
    Bytes &a=chain.parts[0].constants, &b=chain.parts[1].constants;
    b.insert(b.begin(),a.end()-64,a.end());
    a.resize(a.size()-64);
    expectRefusal(refusal([&] { chain.link(true); }),"kernels of strip layer 0","kernel lengths");
}

// One segment holds at most 256 MiB, a whole program at most 512 MiB.
static void loaderLimits() {
    const auto link=[](const std::vector<U32> &channels, U32 h, U32 w, bool resident) {
        return refusal([&] { Chain(channels,h,w).link(resident); });
    };
    const std::string surface="at most 256 MiB each", scratch="bytes of DRAM scratch", total="512 MiB";
    expect(link({128,16,16},1024,1024,true)=="accepted","a 256 MiB input is accepted");
    expectRefusal(link({129,16,16},1024,1024,true),surface,"input above 256 MiB");
    expectRefusal(link({16,16,144},1024,1024,true),surface,"output above 256 MiB");
    expectRefusal(link({128,16,128},1024,1024,true),total,"program above 512 MiB");
    // 8 pixels take 64 bytes of a surface row but 16 in L2. So this 512 MiB
    // intermediate stays resident, and only its DRAM form is too large.
    StripPlan plan;
    const Chain tall({128,512,128},16384,8);
    expect(tall.link(true,&plan).scratchAllocationBytes==0 && plan.resident,"a large intermediate stays in L2");
    expectRefusal(refusal([&] { tall.link(false); }),scratch,"scratch above 256 MiB");
    // One row of 64 channels takes all of the L2, so this chain needs scratch.
    expectRefusal(link({16,64,16},130,16384,true),"does not fit in the 2 MiB L2","fallback above 256 MiB");
}

// The one-row check uses the layout of the DRAM form: a ring or a stage.
static void oneRow() {
    const auto fits=[](U32 cin, U32 width) {
        const ConvShape s{1,1,1,1,false,{cin,1,width},{16,1,width}};
        const std::string why=stripConvRefusal(Generation::H17,s);
        if (why.empty()) Chain({cin,16},1,width);
        else expectRefusal(why,"one row of the layer","one-row check");
        return why.empty();
    };
    expect(fits(8159,128) && fits(8160,128) && !fits(8161,128),"a direct result takes the ring only");
    expect(fits(8175,136) && fits(8176,136) && !fits(8177,136),"a staged result takes its row only");
    // 32 bytes of padding behind the source row, then the result fills the L2.
    expect(fits(26198,40) && !fits(26199,40),"a source row ends off a multiple of 64");
}

// A surface row of one pixel takes 64 bytes, but the DMAs request 2. In two
// strips this chain reads its kernels (1 MiB) a second time to keep 512,000
// tensor bytes out of DRAM.
static const StripPlan kNarrowStrips{true,125,2,{}};
static void kernelCost() {
    const Chain chain({512,512,512},250,1);
    StripPlan plan;
    chain.link(true,&plan);
    expect(!plan.resident,"padding does not pay for a second kernel read");
    expectRefusal(plan.fallback,"reading the kernels for every strip","kernel cost");
    const auto requested=[&](const StripPlan &with) {
        StripProof proof;
        linkStrips(Generation::H17,chain.layers,chain.parts,with,&proof);
        return proof.tensorReadBytes+proof.tensorWriteBytes+proof.kernelReadBytes;
    };
    expect(requested(kNarrowStrips)==requested({false,250,1,{}})+(1u<<20)-512000,"bytes of both forms");
}

// The input and output bindings hold what the DMAs address, at their strides.
static void bindings() {
    const Chain chain({512,512,512},250,1);
    for (const StripPlan &plan:{kNarrowStrips,StripPlan{false,250,1,{}}}) {
        const ane::h13::Program whole=linkStrips(Generation::H17,chain.layers,chain.parts,plan);
        for (const bool output:{false,true}) {
            const std::string name=output ? "output" : "input";
            const auto prove=[&](auto change) {
                ane::h13::Program p=whole;
                change(output ? p.output : p.inputs.front());
                return refusal([&] { proveStrips(p,chain.layers); });
            };
            using Layout=ane::h13::TensorLayout;
            expect(prove([](Layout &t) { t.allocationBytes=8192000; })=="accepted",name+" of the exact size");
            for (const U32 bytes:{16384u,8191999u})
                expectRefusal(prove([&](Layout &t) { t.allocationBytes=bytes; }),
                              "leaves the "+name+" allocation","small "+name);
            for (const unsigned stride:{4u,5u})
                expectRefusal(prove([&](Layout &t) { t.nchw[stride]*=2; }),name+" binding",name+" stride");
        }
    }
}

int main() {
    try {
        scratchOverlap(); relocationRecords(); kernelLengths(); loaderLimits(); oneRow();
        kernelCost(); bindings();
    } catch (const std::exception &e) { expect(false,e.what()); }
    if (!failures) std::cout << "H17 resident strip: PASS\n";
    return failures!=0;
}
