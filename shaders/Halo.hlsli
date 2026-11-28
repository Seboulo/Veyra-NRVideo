// SPDX-License-Identifier: GPL-3.0-only
// Shared helpers of the halo fix (VEYRA_TEST_HALO, Halo*.hlsl). Bilinear reads are written out with
// Load so that the shaders run unchanged on the Slang CPU target used to check them against the
// offline reference (fb/h3_gpu2.py, 2026-11-28): positions have pixel centres at integers and are
// clamped to the texture like OpenCV's BORDER_REPLICATE.
#ifndef VEYRA_HALO_HLSLI
#define VEYRA_HALO_HLSLI

int2 HaloClamp(int2 p, uint2 size) { return clamp(p, int2(0, 0), int2(size) - 1); }

float4 HaloBilinear(Texture2D<float4> t, float2 p, uint2 size)
{
    const int2 last = int2(size) - 1;
    const float2 f0 = floor(p);
    const float2 f = p - f0;
    const int2 a = clamp(int2(f0), int2(0, 0), last);
    const int2 b = clamp(int2(f0) + 1, int2(0, 0), last);
    return lerp(lerp(t.Load(int3(a, 0)), t.Load(int3(b.x, a.y, 0)), f.x),
                lerp(t.Load(int3(a.x, b.y, 0)), t.Load(int3(b, 0)), f.x), f.y);
}

// Position on a grid `scale` times coarser (pixel centres): (p + .5) / scale - .5.
float2 HaloCoarse(float2 p, float scale) { return (p + 0.5) / scale - 0.5; }

#endif
