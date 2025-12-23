#include <metal_stdlib>
using namespace metal;

struct Params {
    uint  count;
    uint  countPadded;
    uint  numBlocks;
    uint  sampleBlocks;

    float dt;
    float width;
    float height;
    float softening;

    float G;
    float mouseX;
    float mouseY;
    float mouseMass;

    uint  mouseDown;
    uint  frame;
    uint  seed;
    uint  pad0;
};

static inline uint hash_u32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

kernel void nbody_step(
    device const float4* posIn   [[buffer(0)]], // (x,y,mass,_)
    device const float4* velIn   [[buffer(1)]], // (vx,vy,_,_)
    device       float4* posOut  [[buffer(2)]],
    device       float4* velOut  [[buffer(3)]],
    constant Params& p           [[buffer(4)]],
    uint tid                     [[thread_position_in_grid]],
    uint lid                     [[thread_index_in_threadgroup]]
) {
    if (tid >= p.count) return;

    float2 pi = posIn[tid].xy;
    float  mi = posIn[tid].z;
    float2 vi = velIn[tid].xy;

    float2 acc = float2(0.0);

    threadgroup float4 tilePos[256];

    uint selfBlock = tid >> 8; // /256
    uint baseSeed  = hash_u32(tid ^ p.seed ^ (p.frame * 0x9e3779b9u));

    // We ALWAYS sample:
    //   b==0 : self block (stability)
    //   b==1 : block 0 (so any heavy bodies you overwrite into indices [0..255] affect everyone)
    //   b>=2 : random blocks (approx long-range)
    for (uint b = 0; b < p.sampleBlocks; ++b) {
        uint block;
        if (b == 0) {
            block = selfBlock;
        } else if (b == 1) {
            if (selfBlock == 0) continue; // don't double-sample block 0
            block = 0;
        } else {
            block = hash_u32(baseSeed + b * 0x85ebca6bu) % p.numBlocks;
        }

        uint base = block << 8; // *256

        tilePos[lid] = posIn[base + lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < 256; ++k) {
            uint jj = base + k;

            float4 pj4 = tilePos[k];
            float  mj  = pj4.z;
            if (mj == 0.0f) continue;
            if (jj == tid)  continue;

            float2 r = pj4.xy - pi;
            float dist2 = dot(r, r) + p.softening;

            float invDist  = fast::rsqrt(dist2);
            float invDist3 = invDist * invDist * invDist;

            acc += (p.G * mj) * r * invDist3;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Left mouse gravity well (point mass)
    if (p.mouseDown != 0u) {
        float2 mp = float2(p.mouseX, p.mouseY);
        float2 r = mp - pi;
        float dist2 = dot(r, r) + p.softening;
        float invDist = fast::rsqrt(dist2);
        float invDist3 = invDist * invDist * invDist;
        acc += (p.G * p.mouseMass) * r * invDist3;
    }

    vi += acc * p.dt;
    pi += vi * p.dt;

    if (pi.x < 0.0f)      { pi.x = 0.0f;      vi.x = fabs(vi.x); }
    if (pi.x > p.width)   { pi.x = p.width;   vi.x = -fabs(vi.x); }
    if (pi.y < 0.0f)      { pi.y = 0.0f;      vi.y = fabs(vi.y); }
    if (pi.y > p.height)  { pi.y = p.height;  vi.y = -fabs(vi.y); }

    posOut[tid] = float4(pi, mi, 0.0);
    velOut[tid] = float4(vi, 0.0, 0.0);
}

// ---- Rendering ----

static inline float3 hsv2rgb(float3 c) {
    float4 K = float4(1.0, 2.0/3.0, 1.0/3.0, 3.0);
    float3 p = abs(fract(c.xxx + K.yzw) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

struct VSOut {
    float4 position [[position]];
    float  psize    [[point_size]];
    float  speed;
    float  mass;
};

struct RenderParams {
    float2 res;
    float  dpiScale;
    float  pad;
};

vertex VSOut vs_points(
    uint vid [[vertex_id]],
    device const float4* pos [[buffer(0)]],
    device const float4* vel [[buffer(1)]],
    constant RenderParams& rp [[buffer(2)]]
) {
    VSOut o;
    float2 p = pos[vid].xy;

    float2 ndc = (p / rp.res) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    o.position = float4(ndc, 0.0, 1.0);

    float2 v = vel[vid].xy;
    o.speed = length(v);
    o.mass  = pos[vid].z;

    o.psize = 6.0 * rp.dpiScale;
    return o;
}

static inline float speed_to_t(float speed) {
    constexpr float k = 0.01;
    constexpr float floor = 0.02;
    float t = 1.0 - exp(-speed * k);
    t = floor + (1.0 - floor) * t;
    return clamp(t, 0.0, 1.0);
}

fragment float4 fs_points(
    VSOut in [[stage_in]],
    float2 pc [[point_coord]]
) {
    float2 dxy = pc - 0.5;
    float  d   = length(dxy) * 2.0;

    float core = smoothstep(0.55, 0.0, d);
    float halo = smoothstep(1.15, 0.0, d);
    halo = halo * halo;

    float t = speed_to_t(in.speed);
    t = smoothstep(0.0, 1.0, t);

    float hue = mix(0.66, 0.02, t);
    float sat = mix(0.95, 0.85, t);
    float val = mix(0.65, 0.90, t);

    float3 rgb = hsv2rgb(float3(hue, sat, val));

    float intensity = core * 1.0 + halo * 0.18;
    float alpha = (core * 0.22) + (halo * 0.06);

    float massDamp = 1.0 / (1.0 + 0.02 * max(in.mass - 1.0, 0.0));
    alpha *= massDamp;

    if (d > 1.15) discard_fragment();
    return float4(rgb * intensity, alpha);
}
