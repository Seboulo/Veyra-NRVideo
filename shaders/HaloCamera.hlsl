// SPDX-License-Identifier: GPL-3.0-only
// Halo fix (VEYRA_TEST_HALO), step 2: camera vector = per-axis lower median of the current-grid
// vectors (rounded to whole work pixels, +-512) over the rows between the HUD bands. A third-person
// camera turn moves most of the picture by it; the character stays almost still. One group.
// Output (1x1): xy = camera vector, z = its length, w = 1 when the turn is fast enough to correct.

cbuffer Constants : register(b0)
{
    uint width;
    uint rowBegin;
    uint rowEnd;
    float minimumLength;   // work pixels
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
};

Texture2D<float4> vectors : register(t0);
RWTexture2D<float4> camera : register(u0);

groupshared uint histogramX[1024];
groupshared uint histogramY[1024];

[numthreads(1024, 1, 1)]
void main(uint3 thread : SV_GroupThreadID)
{
    const uint t = thread.x;
    histogramX[t] = 0;
    histogramY[t] = 0;
    GroupMemoryBarrierWithGroupSync();
    const uint count = width * (rowEnd - rowBegin);
    for (uint i = t; i < count; i += 1024) {
        const float2 v = vectors.Load(int3(i % width, rowBegin + i / width, 0)).xy;
        const int2 bin = clamp(int2(round(v)), -512, 511) + 512;
        InterlockedAdd(histogramX[bin.x], 1);
        InterlockedAdd(histogramY[bin.y], 1);
    }
    GroupMemoryBarrierWithGroupSync();
    if (t != 0) return;
    const uint half = (count + 1) / 2;
    uint sumX = 0, sumY = 0;
    int medianX = -1, medianY = -1;
    for (uint k = 0; k < 1024; ++k) {
        sumX += histogramX[k];
        sumY += histogramY[k];
        if (medianX < 0 && sumX >= half) medianX = int(k);
        if (medianY < 0 && sumY >= half) medianY = int(k);
    }
    const float2 g = float2(medianX - 512, medianY - 512);
    const float l = length(g);
    camera[uint2(0, 0)] = float4(g, l, count > 0 && l >= minimumLength ? 1.0 : 0.0);
}
