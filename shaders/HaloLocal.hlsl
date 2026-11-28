// SPDX-License-Identifier: GPL-3.0-only
// Halo fix (VEYRA_TEST_HALO): parts of the character that the quarter-size RIFE flow misses. A hand or
// forearm that moves a few pixels while the camera turns fast gets the background vector there, so the
// fix would paint the background over it. On the half-size frames, near the still body, every pixel
// tries each shift up to 8 half pixels (5x5 mean absolute RGB difference against the previous frame)
// and the local background vector +-2: it belongs to the character when its best small shift explains
// it at most `ratio` times as badly as the background motion does, and under `errorLimit`.
// Offline on Sebastien's 28/11 OBS frames (XeSS, version finale): keeps the swinging arm while the
// face ghost is still removed. HALO_CPU: plain texture reads (Slang CPU check, no group sync there).
#include "Halo.hlsli"

cbuffer Constants : register(b0)
{
    uint width;          // half size
    uint height;
    uint rowBegin;       // rows between the HUD bands (half size)
    uint rowEnd;
    float ratio;
    float errorLimit;
    uint fieldWidth;     // HaloBackground grid (1/8)
    uint fieldHeight;
    uint stillWidth;     // flow grid (1/4)
    uint stillHeight;
    uint pad0;
    uint pad1;
};

Texture2D<float4> currentHalf : register(t0);
Texture2D<float4> previousHalf : register(t1);
Texture2D<float4> still : register(t2);      // flow grid: x = still on the current grid
Texture2D<float4> field : register(t3);      // 1/8 grid: xy background vector (work pixels), z near the character
Texture2D<float4> camera : register(t4);     // w = 1: correction active
RWTexture2D<float4> picked : register(u0);   // x = 1: part of the character
RWTexture2D<float4> shift : register(u1);    // xy: best small shift (half pixels)
#ifndef HALO_CPU
SamplerState linearClamp : register(s1);
#endif

#define TILE 16
#define RADIUS 8
#define BOX 2
#define APRON (RADIUS + BOX)
#define PREV_TILE (TILE + 2 * APRON)
#define CUR_TILE (TILE + 2 * BOX)

#ifndef HALO_CPU
groupshared uint previousTile[PREV_TILE * PREV_TILE];
groupshared uint currentTile[CUR_TILE * CUR_TILE];
groupshared uint anyCandidate;
uint packColour(float3 c) { const uint3 u = uint3(round(saturate(c) * 255)); return u.r | (u.g << 8) | (u.b << 16); }
float3 unpackColour(uint v) { return float3(v & 255, (v >> 8) & 255, (v >> 16) & 255) / 255.0; }
#endif

bool candidate(int2 h)
{
    if (h.x >= int(width) || h.y >= int(height) || h.y < int(rowBegin) || h.y >= int(rowEnd)) return false;
    if (camera.Load(int3(0, 0, 0)).w < 0.5) return false;
    if (field.Load(int3(min(h / 4, int2(fieldWidth, fieldHeight) - 1), 0)).z < 0.5) return false;
    return still.Load(int3(min(h / 2, int2(stillWidth, stillHeight) - 1), 0)).x < 0.5;
}

float3 previousBilinear(float2 p)
{
#ifdef HALO_CPU
    return HaloBilinear(previousHalf, p, uint2(width, height)).rgb;
#else
    return previousHalf.SampleLevel(linearClamp, (p + 0.5) / float2(width, height), 0).rgb;
#endif
}

[numthreads(TILE, TILE, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    const int2 h = int2(id.xy);
    const bool mine = candidate(h);
    const uint2 size = uint2(width, height);
#ifndef HALO_CPU
    // Most tiles hold no candidate: leave before filling the tiles.
    if (index == 0) anyCandidate = 0;
    GroupMemoryBarrierWithGroupSync();
    if (mine) InterlockedOr(anyCandidate, 1u);
    GroupMemoryBarrierWithGroupSync();
    if (anyCandidate == 0) {
        if (h.x < int(width) && h.y < int(height)) { picked[id.xy] = float4(0, 0, 0, 0); shift[id.xy] = float4(0, 0, 0, 0); }
        return;
    }
    const int2 origin = int2(group.xy) * TILE;
    for (uint i = index; i < PREV_TILE * PREV_TILE; i += TILE * TILE)
        previousTile[i] = packColour(previousHalf.Load(int3(HaloClamp(origin - APRON + int2(i % PREV_TILE, i / PREV_TILE), size), 0)).rgb);
    for (uint j = index; j < CUR_TILE * CUR_TILE; j += TILE * TILE)
        currentTile[j] = packColour(currentHalf.Load(int3(HaloClamp(origin - BOX + int2(j % CUR_TILE, j / CUR_TILE), size), 0)).rgb);
    GroupMemoryBarrierWithGroupSync();
#endif
    if (!mine) {
        if (h.x < int(width) && h.y < int(height)) { picked[id.xy] = float4(0, 0, 0, 0); shift[id.xy] = float4(0, 0, 0, 0); }
        return;
    }
    // 5x5 patch, clamped to the picture (as the offline reference's replicated border).
    float3 c[(2 * BOX + 1) * (2 * BOX + 1)];
    int2 q[(2 * BOX + 1) * (2 * BOX + 1)];
    [unroll] for (int k = 0; k < (2 * BOX + 1) * (2 * BOX + 1); ++k) {
        q[k] = HaloClamp(h + int2(k % (2 * BOX + 1) - BOX, k / (2 * BOX + 1) - BOX), size);
#ifdef HALO_CPU
        c[k] = currentHalf.Load(int3(q[k], 0)).rgb;
#else
        const int2 t = q[k] - (origin - BOX);
        c[k] = unpackColour(currentTile[t.y * CUR_TILE + t.x]);
#endif
    }
    const float norm = 1.0 / (3.0 * (2 * BOX + 1) * (2 * BOX + 1));
    float best = 9;
    int2 bestShift = int2(0, 0);
    for (int dy = -RADIUS; dy <= RADIUS; ++dy) {
        for (int dx = -RADIUS; dx <= RADIUS; ++dx) {
            if (dx * dx + dy * dy > RADIUS * RADIUS) continue;
            float d = 0;
            [unroll] for (int k = 0; k < (2 * BOX + 1) * (2 * BOX + 1); ++k) {
#ifdef HALO_CPU
                const float3 p = previousHalf.Load(int3(HaloClamp(q[k] + int2(dx, dy), size), 0)).rgb;
#else
                const int2 t = q[k] + int2(dx, dy) - (origin - APRON);
                const float3 p = unpackColour(previousTile[t.y * PREV_TILE + t.x]);
#endif
                const float3 e = abs(c[k] - p);
                d += e.x + e.y + e.z;
            }
            d *= norm;
            if (d < best) { best = d; bestShift = int2(dx, dy); }
        }
    }
    // The background hypothesis: each patch pixel moved by its own local background vector.
    float2 v[(2 * BOX + 1) * (2 * BOX + 1)];
    [unroll] for (int k2 = 0; k2 < (2 * BOX + 1) * (2 * BOX + 1); ++k2)
        v[k2] = float2(q[k2]) + HaloBilinear(field, HaloCoarse(float2(q[k2]), 4.0), uint2(fieldWidth, fieldHeight)).xy * 0.5;
    float background = 9;
    for (int ty = -2; ty <= 2; ++ty) {
        for (int tx = -2; tx <= 2; ++tx) {
            float d = 0;
            [unroll] for (int k = 0; k < (2 * BOX + 1) * (2 * BOX + 1); ++k) {
                const float3 e = abs(c[k] - previousBilinear(v[k] + float2(tx, ty)));
                d += e.x + e.y + e.z;
            }
            background = min(background, d * norm);
        }
    }
    const bool part = best < ratio * background && best < errorLimit;
    picked[id.xy] = float4(part ? 1 : 0, 0, 0, 0);
    shift[id.xy] = float4(float2(bestShift), 0, 0);
}
