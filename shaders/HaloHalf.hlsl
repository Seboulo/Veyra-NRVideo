// SPDX-License-Identifier: GPL-3.0-only
// Halo fix (VEYRA_TEST_HALO): current and previous flow-input frames at half size (2x2 means).

cbuffer Constants : register(b0)
{
    uint width;      // half size
    uint height;
    uint inWidth;
    uint inHeight;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
};

Texture2D<float4> current : register(t0);
Texture2D<float4> previous : register(t1);
RWTexture2D<float4> currentHalf : register(u0);
RWTexture2D<float4> previousHalf : register(u1);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height) return;
    float3 c = 0, p = 0;
    for (uint b = 0; b < 4; ++b) {
        const int2 q = min(int2(id.xy) * 2 + int2(b % 2, b / 2), int2(inWidth, inHeight) - 1);
        c += current.Load(int3(q, 0)).rgb;
        p += previous.Load(int3(q, 0)).rgb;
    }
    currentHalf[id.xy] = float4(c / 4, 1);
    previousHalf[id.xy] = float4(p / 4, 1);
}
