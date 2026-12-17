// A token's MoE routing where the experts are streamed: the kernels of metal.metal's `moe_topk`
// for experts that may not be in memory. The CPU serves the missing ones while the GPU waits in
// the kernel, since ending the command buffer at each layer took as long again as the layers.
//
// Compiled apart from metal.metal: it needs `coherent(system)` memory, without which the GPU
// may read what it cached of a buffer before the CPU wrote to it, shared storage or not. The
// CPU writes only words and staging read through such pointers; the slab the other kernels read
// is written by the GPU (`moe_land`).
#pragma METAL internals : enable
#include <metal_stdlib>
using namespace metal;

#define SYSTEM volatile coherent(system) device

// The scope of every processor that shares the memory (`thread_scope_system`, not declared
// by every version of the library).
constant thread_scope SYSTEM_SCOPE = static_cast<thread_scope>(3);

inline void system_fence() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, SYSTEM_SCOPE);
}

constant uint NONE = 0xffffffff;
// Looks at the answer before giving up: some 9 s on an M4, so only a CPU that won't answer.
constant uint PATIENCE = 1u << 25;

struct RouteParams { uint n_expert; uint k; uint norm; uint shared; uint layer; uint seq; };

// `mail`: the request's number, the answer's, whether a wait was given up, the layer, then k
// words each of the request (experts) and the answer (their slots, and each one's place in
// staging or NONE).
kernel void moe_topk_held(device const float* logits [[buffer(0)]],
                          device const float* shared_gate [[buffer(1)]],
                          device uint* slots [[buffer(2)]], device float* w [[buffer(3)]],
                          constant RouteParams& p [[buffer(4)]],
                          SYSTEM const uint* map [[buffer(5)]], SYSTEM uint* mail [[buffer(6)]],
                          device uint* staged [[buffer(7)]], device uint* log [[buffer(8)]],
                          uint lane [[thread_index_in_simdgroup]]) {
    float mx = -INFINITY;
    for (uint e = lane; e < p.n_expert; e += 32) mx = max(mx, logits[e]);
    mx = simd_max(mx);
    float sum = 0;
    for (uint e = lane; e < p.n_expert; e += 32) sum += exp(logits[e] - mx);
    sum = simd_sum(sum);
    ulong taken = 0;
    float chosen = 0;
    device uint* ids = log + p.layer * p.k;
    for (uint i = 0; i < p.k; i++) {
        float bv = -INFINITY;
        uint be = UINT_MAX;
        for (uint e = lane, j = 0; e < p.n_expert; e += 32, j++) {
            if (!((taken >> j) & 1) && logits[e] > bv) {
                bv = logits[e];
                be = e;
            }
        }
        float best = simd_max(bv);
        uint win = simd_min(bv == best ? be : UINT_MAX);
        if (win == be && win < p.n_expert) taken |= 1ul << (win / 32);
        float wi = exp(best - mx) / sum;
        chosen += wi;
        if (lane == 0) {
            ids[i] = win < p.n_expert ? win : i;  // no winner (NaN logits): any k experts
            w[i] = wi;
        }
    }
    if (lane != 0) return;
    if (p.norm) for (uint i = 0; i < p.k; i++) w[i] /= chosen;
    if (p.shared) w[p.k] = 1.0f / (1.0f + exp(-shared_gate[0]));

    system_fence();
    bool all = true;
    for (uint i = 0; i < p.k; i++) {
        uint s = map[p.layer * p.n_expert + ids[i]];
        slots[i] = s;
        staged[i] = NONE;
        all = all && s != NONE;
    }
    if (all) return;
    mail[3] = p.layer;
    for (uint i = 0; i < p.k; i++) mail[4 + i] = ids[i];
    system_fence();
    mail[0] = p.seq;
    bool answered = false;
    for (uint spin = 0; spin < PATIENCE && !answered && mail[2] == 0; spin++) {
        system_fence();
        answered = mail[1] == p.seq;
    }
    system_fence();
    if (!answered) mail[2] = 1;
    for (uint i = 0; i < p.k; i++) {
        slots[i] = answered ? mail[4 + p.k + i] : 0;
        staged[i] = answered ? mail[4 + 2 * p.k + i] : NONE;
    }
}

// Does nothing until `ended` reaches its number, `seq`, while the GPU would be idle: a pass that
// waits for the CPU at each layer leaves it so many times, for which the system slows it down to
// less than half its speed.
constant uint AWAKE = 1u << 18;  // some 60 ms on an M4

kernel void stay_awake(SYSTEM const uint* ended [[buffer(0)]], constant uint& seq [[buffer(1)]],
                       device uint* spins [[buffer(2)]]) {
    uint spin = 0;
    for (; spin < AWAKE && int(ended[0] - seq) < 0; spin++) system_fence();
    spins[0] = spin;  // so that the loop isn't compiled away, and for the test
}

struct LandParams { ulong base; ulong stride; };

// Copies the experts the CPU read into staging to their slots, 64 KB a threadgroup: group
// (i, j) is part i of the j-th chosen expert, if that one was staged.
constant uint LAND_THREADS = 256;
constant uint LAND_UNITS = 16;

kernel void moe_land(SYSTEM const uint4* staging [[buffer(0)]], device uint4* slab [[buffer(1)]],
                     device const uint* slots [[buffer(2)]], device const uint* staged [[buffer(3)]],
                     constant LandParams& p [[buffer(4)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]]) {
    if (staged[group.y] == NONE) return;
    ulong units = p.stride / 16;
    ulong from = staged[group.y] * units, to = p.base / 16 + slots[group.y] * units;
    ulong first = ulong(group.x) * LAND_THREADS * LAND_UNITS;
    for (uint i = 0; i < LAND_UNITS; i++) {
        ulong at = first + i * LAND_THREADS + t;
        if (at < units) slab[to + at] = staging[from + at];
    }
}
