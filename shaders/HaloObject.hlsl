// SPDX-License-Identifier: GPL-3.0-only
// Halo fix (VEYRA_TEST_HALO): object masks on the half-size grid.
// x = character on the current frame (still on the flow grid, or found by HaloLocal),
// y = character on the previous frame (still on the flow grid),
// z = a limb: found only by HaloLocal and away from the still body (more than ~16 half pixels; a thin
//     strip along the body is the flow's blurred edge, e.g. the face profile, and stays corrected),
// w = found by HaloLocal.

cbuffer Constants : register(b0)
{
    uint width;          // half size
    uint height;
    uint stillWidth;     // flow grid
    uint stillHeight;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
};

Texture2D<float4> local : register(t0);      // HaloLocal picked, opened
Texture2D<float4> still : register(t1);      // flow grid, opened
Texture2D<float4> stillNear : register(t2);  // flow grid, x dilated by 8
RWTexture2D<float4> objects : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height) return;
    const int3 s = int3(min(int2(id.xy) / 2, int2(stillWidth, stillHeight) - 1), 0);
    const float2 st = still.Load(s).xy;
    const float x = local.Load(int3(id.xy, 0)).x > 0.5 ? 1 : 0;
    const float limb = x > 0.5 && stillNear.Load(s).x < 0.5 ? 1 : 0;
    objects[id.xy] = float4(max(st.x, x), st.y, limb, x);
}
