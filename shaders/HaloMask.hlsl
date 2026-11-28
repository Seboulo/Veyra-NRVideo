// SPDX-License-Identifier: GPL-3.0-only
// Halo fix (VEYRA_TEST_HALO): which half-size pixels of the generated frame to replace.
// At a middle-time background position x, the two fetches are P = previous(x + g/2) and
// C = current(x - g/2) with g the local background vector. XeSS blends them; where C lands on the
// character (covered side) its blend shows a translucent copy of it: take P. Where P lands on it
// (uncovered side): take C. Not where the character itself stands at the middle time, nor next to a
// limb (HaloObject z), nor in the HUD bands. x = covered, y = uncovered.
#include "Halo.hlsli"

cbuffer Constants : register(b0)
{
    uint width;          // half size
    uint height;
    uint rowBegin;
    uint rowEnd;
    uint fieldWidth;
    uint fieldHeight;
    uint flowWidth;
    uint flowHeight;
};

Texture2D<float4> grown : register(t0);      // HaloObject dilated 7: x current, y previous
Texture2D<float4> middle : register(t1);     // HaloSplat closed and dilated
Texture2D<float4> limbs : register(t2);      // flow grid: z = limbs grown
Texture2D<float4> field : register(t3);      // 1/8 grid: xy background vector
Texture2D<float4> camera : register(t4);
RWTexture2D<float4> mask : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height) return;
    const bool band = id.y >= rowBegin && id.y < rowEnd && camera.Load(int3(0, 0, 0)).w > 0.5;
    if (!band) { mask[id.xy] = float4(0, 0, 0, 0); return; }
    const float2 h = float2(id.xy);
    const float2 g = HaloBilinear(field, HaloCoarse(h, 4.0), uint2(fieldWidth, fieldHeight)).xy * 0.25;   // half pixels, half vector
    const uint2 size = uint2(width, height);
    const bool onCurrent = HaloBilinear(grown, h - g, size).x > 0.5;
    const bool onPrevious = HaloBilinear(grown, h + g, size).y > 0.5;
    const bool limb = HaloBilinear(limbs, HaloCoarse(h - g, 2.0), uint2(flowWidth, flowHeight)).z > 0.5;
    const bool character = middle.Load(int3(id.xy, 0)).x > 0.5;
    const bool covered = onCurrent && !onPrevious && !character && !limb;
    const bool uncovered = onPrevious && !onCurrent && !character;
    mask[id.xy] = float4(covered ? 1 : 0, uncovered ? 1 : 0, 0, 0);
}
