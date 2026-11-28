// SPDX-License-Identifier: GPL-3.0-only
// Halo fix (VEYRA_TEST_HALO): background vector field on a grid of 1/8 work size, and the area near
// the character. mode 0: 2x2 flow-grid blocks -> mean of the moving (not still) current-grid vectors
// weighted, their weight, and whether the block holds any still pixel. mode 1 / 2: 31-wide box mean
// along x / y (max for the still flag); mode 2 then divides (parallax-aware local background vector)
// and falls back to the camera vector where under 5 % of the box moves.
// Output: mode 0 / 1: (sum x, sum y, weight, near); mode 2: (background x, y in work pixels, near, 0).

cbuffer Constants : register(b0)
{
    uint width;      // output
    uint height;
    uint inWidth;
    uint inHeight;
    uint mode;
    uint radius;
    float minimumWeight;
    uint pad0;
};

Texture2D<float4> input : register(t0);   // mode 0: HaloVectors; 1, 2: the previous stage
Texture2D<float4> extra : register(t1);   // mode 0: still mask (flow grid); mode 2: camera
RWTexture2D<float4> output : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height) return;
    if (mode == 0) {
        float3 sum = 0;
        float near = 0;
        for (uint b = 0; b < 4; ++b) {
            const int2 p = min(int2(id.xy) * 2 + int2(b % 2, b / 2), int2(inWidth, inHeight) - 1);
            const float2 v = input.Load(int3(p, 0)).xy;
            const float2 s = extra.Load(int3(p, 0)).xy;
            const float w = 1 - s.x;
            sum += float3(v * w, w);
            near = max(near, max(s.x, s.y));
        }
        output[id.xy] = float4(sum / 4, near);
        return;
    }
    float3 sum = 0;
    float near = 0;
    const int r = int(radius);
    for (int d = -r; d <= r; ++d) {
        const int2 p = clamp(int2(id.xy) + (mode == 1 ? int2(d, 0) : int2(0, d)), int2(0, 0), int2(inWidth, inHeight) - 1);
        const float4 v = input.Load(int3(p, 0));
        sum += v.xyz;
        near = max(near, v.w);
    }
    sum /= float(2 * r + 1);
    if (mode == 1) { output[id.xy] = float4(sum, near); return; }
    const float2 g = extra.Load(int3(0, 0, 0)).xy;
    const float2 background = sum.z >= minimumWeight ? sum.xy / sum.z : g;
    output[id.xy] = float4(background, near, 0);
}
