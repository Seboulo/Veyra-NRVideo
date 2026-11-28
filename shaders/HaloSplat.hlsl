// SPDX-License-Identifier: GPL-3.0-only
// Halo fix (VEYRA_TEST_HALO): where the character stands at the middle time. mode 0 clears; mode 1
// moves each current-frame character pixel (half-size grid) by half its vector: the flow-grid vector,
// or twice HaloLocal's shift for the parts it found.
#include "Halo.hlsli"

cbuffer Constants : register(b0)
{
    uint width;          // half size
    uint height;
    uint flowWidth;
    uint flowHeight;
    uint mode;
    uint pad0;
    uint pad1;
    uint pad2;
};

Texture2D<float4> objects : register(t0);    // HaloObject
Texture2D<float4> shift : register(t1);      // HaloLocal, half pixels
Texture2D<float4> vectors : register(t2);    // HaloVectors, flow grid, work pixels
RWTexture2D<float4> middle : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height) return;
    if (mode == 0) { middle[id.xy] = float4(0, 0, 0, 0); return; }
    const float4 o = objects.Load(int3(id.xy, 0));
    if (o.x < 0.5) return;
    const float2 mv = o.w > 0.5 ? shift.Load(int3(id.xy, 0)).xy * 2
                                : HaloBilinear(vectors, HaloCoarse(float2(id.xy), 2.0), uint2(flowWidth, flowHeight)).xy;
    const int2 t = clamp(int2(round(float2(id.xy) + mv * 0.25)), int2(0, 0), int2(width, height) - 1);
    middle[uint2(t)] = float4(1, 0, 0, 0);
}
