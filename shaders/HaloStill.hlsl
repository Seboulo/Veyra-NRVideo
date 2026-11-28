// SPDX-License-Identifier: GPL-3.0-only
// Halo fix (VEYRA_TEST_HALO), step 3: screen-still pixels (the third-person character or car) on the
// flow grid: x = current grid, y = previous grid. Still = vector shorter than a fraction of the camera
// vector. Nothing is still when the turn is too slow to correct (camera.w = 0).

cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    float stillFraction;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
    uint pad4;
};

Texture2D<float4> vectors : register(t0);
Texture2D<float4> camera : register(t1);
RWTexture2D<float4> still : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height) return;
    const float4 v = vectors.Load(int3(id.xy, 0));
    const float4 c = camera.Load(int3(0, 0, 0));
    const float limit = stillFraction * c.z;
    still[id.xy] = c.w > 0.5 ? float4(length(v.xy) < limit ? 1 : 0, length(v.zw) < limit ? 1 : 0, 0, 0) : float4(0, 0, 0, 0);
}
