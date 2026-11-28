// SPDX-License-Identifier: GPL-3.0-only
// Halo fix (VEYRA_TEST_HALO), step 1: current-grid and previous-grid vectors on RIFE's flow grid.
// v = F_t->0 - F_t->1 is the previous-minus-current displacement at a middle-grid point (see
// RifeFlowToMotion.hlsl). A current pixel x sits at x + mv/2 on that grid: mv(x) = v(x + mv/2); a
// previous pixel y at y + fw/2 with fw = -v: fw(y) = -v(y + fw/2) (fw points from previous to
// current). Fixed-point iteration from v(x), bilinear, clamped to the tensor content.
// Output in work pixels: xy = mv, zw = fw.

cbuffer Constants : register(b0)
{
    uint flowWidth;
    uint flowHeight;
    uint paddedWidth;
    uint paddedHeight;
    float scaleX;       // work pixels per flow pixel
    float scaleY;
    uint iterations;
    uint pad0;
};

RWByteAddressBuffer flow : register(u0);   // [1, 4, paddedHeight, paddedWidth] fp32, stays in UNORDERED_ACCESS
RWTexture2D<float4> vectors : register(u1);

float2 displacement(uint2 p)
{
    const uint plane = paddedWidth * paddedHeight;
    const uint index = p.y * paddedWidth + p.x;
    const float2 toPrevious = float2(asfloat(flow.Load((0 * plane + index) * 4)), asfloat(flow.Load((1 * plane + index) * 4)));
    const float2 toCurrent = float2(asfloat(flow.Load((2 * plane + index) * 4)), asfloat(flow.Load((3 * plane + index) * 4)));
    return toPrevious - toCurrent;
}

float2 sampleDisplacement(float2 p)
{
    const float2 last = float2(flowWidth - 1, flowHeight - 1);
    p = clamp(p, 0, last);
    const uint2 p0 = uint2(p);
    const uint2 p1 = min(p0 + 1, uint2(last));
    const float2 f = p - float2(p0);
    return lerp(lerp(displacement(p0), displacement(uint2(p1.x, p0.y)), f.x),
                lerp(displacement(uint2(p0.x, p1.y)), displacement(p1), f.x), f.y);
}

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= flowWidth || id.y >= flowHeight) return;
    const float2 p = float2(id.xy);
    float2 mv = sampleDisplacement(p);
    float2 fw = -mv;
    for (uint i = 0; i < iterations; ++i) {
        mv = sampleDisplacement(p + mv * 0.5);
        fw = -sampleDisplacement(p + fw * 0.5);
    }
    const float2 scale = float2(scaleX, scaleY);
    vectors[id.xy] = float4(mv * scale, fw * scale);
}
