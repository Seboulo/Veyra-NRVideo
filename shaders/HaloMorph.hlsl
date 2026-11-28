// SPDX-License-Identifier: GPL-3.0-only
// Halo fix (VEYRA_TEST_HALO): square erosion (min), dilation (max) or box mean of masks, per channel,
// separable or 2-D, optionally over 2x2 blocks of a twice larger input (down = 2: the output grid is
// the input grid halved). Borders are clamped on the output grid.

cbuffer Constants : register(b0)
{
    uint width;      // output
    uint height;
    uint inWidth;
    uint inHeight;
    int radiusX;
    int radiusY;
    uint op;         // 0 min, 1 max, 2 mean
    uint down;       // 1 or 2
};

Texture2D<float4> input : register(t0);
RWTexture2D<float4> output : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height) return;
    const int2 lastOut = int2(inWidth / down, inHeight / down) - 1;
    const int2 lastIn = int2(inWidth, inHeight) - 1;
    float4 acc = op == 0 ? float4(1e30, 1e30, 1e30, 1e30) : (op == 1 ? float4(-1e30, -1e30, -1e30, -1e30) : float4(0, 0, 0, 0));
    for (int dy = -radiusY; dy <= radiusY; ++dy) {
        for (int dx = -radiusX; dx <= radiusX; ++dx) {
            const int2 q = clamp(int2(id.xy) + int2(dx, dy), int2(0, 0), lastOut);
            for (uint b = 0; b < down * down; ++b) {
                const int2 p = min(q * int(down) + int2(b % down, b / down), lastIn);
                const float4 v = input.Load(int3(p, 0));
                if (op == 0) acc = min(acc, v);
                else if (op == 1) acc = max(acc, v);
                else acc += v;
            }
        }
    }
    if (op == 2) acc /= float((2 * radiusX + 1) * (2 * radiusY + 1) * int(down * down));
    output[id.xy] = acc;
}
