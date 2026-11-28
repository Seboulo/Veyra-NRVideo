# RIFE frame generation (ONNX Runtime DirectML)

`FrameGenerationBackend::Rife` interpolates with RIFE (Practical-RIFE, MIT) through
ONNX Runtime's DirectML provider on the graph's own D3D12 queue. It is meant for
GPUs without NVIDIA VFG (AMD, Intel): it estimates motion from the two pictures
only, like VFG and AMD FRC, and offers 2X and 3X.

## Runtime (not bundled)

The menu entry is available when `runtime/rife` next to `veyra_qml_ui.exe` holds:

| file | source |
|---|---|
| `onnxruntime.dll`, `onnxruntime_providers_shared.dll` | NuGet Microsoft.ML.OnnxRuntime.DirectML 1.24.4, `runtimes/win-x64/native` |
| `DirectML.dll` | NuGet Microsoft.AI.DirectML 1.15.4, `bin/x64-win` |
| `rife_v4.26_fp16.onnx`, `rife_v4.22_lite_fp16.onnx` | `tools/rife_models/make_rife_models.py` from vs-mlrt's external-models `rife_v4.26.7z` and `rife_v4.22_lite.7z` |

`DirectML.dll` is loaded from that folder before ONNX Runtime, so the older copy in
System32 is never used. Building needs only the headers: `VEYRA_ORT_DML_ROOT`
points at the two extracted NuGet packages (`ort/build/native/include`,
`dml/include`); without them the backend compiles to an unavailable stub.

### Half-resolution flow and other test models

`tools/rife_models/make_rife_scale_models.py` builds `<model>_s05_fp16.onnx`: every
IFBlock of the flow network runs at twice its scale, like Practical-RIFE's
`--scale 0.5`, while the final warp and merge stay at full resolution (RIFE 4.26 at
2560x1472: 30 instead of 84 GMAC). It also converts models that
`make_rife_models.py` does not build (for example `rife_v4.25_lite`). Select one with
`VEYRA_TEST_RIFE_MODEL`; the tensor padding follows the model (64; 128 for `_s05` and
4.25 lite; 256 for 4.25 lite `_s05`), `VEYRA_TEST_RIFE_PAD` overrides it.

On held-out real frames of a 1440p GTA capture (2026-11-27) the half-resolution flow
helped very large motion but doubled the slats of a lattice fence that full-resolution
4.26 kept clean, so it is a cost fallback, not the default.

Both scripts need onnxruntime 1.24.x for the float16 tool: the 1.29 tool writes
duplicate node and tensor names and ONNX Runtime then refuses the model.

### RIFE flow as XeSS frame generation motion (test switch)

`VEYRA_TEST_FLOW_RIFE=1` (XeSS frame generation, motion source optical flow, AMD
FidelityFX flow, Edge Aegis on): `gfx::RifeFlow` replaces FlowRefine..FlowFill.
A flow-only model (`tools/rife_models/make_rife_flow_models.py`: the graph stops at
the last IFBlock's flow and mask, no warp) runs on the previous and current
optical-flow input frames at a quarter of the work size (2560x1440 -> 640x360,
tensor 640x384) with t = 0.5. `RifeFlowToMotion.hlsl` turns its flows from the
middle picture to each frame into current->previous motion per work pixel
(mv = v(x + mv/2), v = F_t->0 - F_t->1, three fixed-point steps) written to the
motion XeSS reads. The FidelityFX flow still runs for NR/SR, the camera motion of
the pseudo-depth and scene changes. `VEYRA_TEST_FLOW_RIFE=2`: half size.
`VEYRA_TEST_FLOW_RIFE_MODEL`: `rife_v4.25_lite` or `rife_v4.22_lite` (files
`<name>_flow_fp16.onnx`). If the model or runtime is missing, the log says
"RIFE flow unavailable" and the refined FidelityFX motion stays in use.

Offline (2026-11-27, real frames of 1440p OBS captures, one real frame rebuilt from
its neighbours two frames away with a plain motion-compensated average, luma PSNR):

| motion | lattice (29 frames) | fast camera orbit, head (16) |
|---|---|---|
| zero | 21.6 | 17.2 |
| 8x8 integer block matching (FidelityFX class) | 23.2 | 18.7 |
| OpenCV DIS, half size | 26.1 | 21.6 |
| RIFE 4.26 flow, quarter size (this path, fp16, emulated) | 26.3 | 22.7 |
| RIFE 4.26 flow, half size | 26.3 | 22.6 |
| RIFE 4.25 lite / 4.22 lite flow, quarter size | 26.4 / 26.3 | 22.4 / 22.8 |

Both shaders were run on the Slang CPU target against the Python emulation used for
these numbers (identical packing, motion within 6e-5 px). GPU cost on the target
card is to be measured: about 5.5 GMAC for 4.26 at 640x384 (2.6 for 4.25 lite);
`gpuFlowP95Ms` includes the network.

#### Full-size motion edges (`VEYRA_TEST_FLOW_RIFE_EDGE=1`)

At a quarter of the work size the flow's motion edges are about ten flow pixels wide
once upsampled. Around a character that stays still while the camera turns, the
character's vector leaks 30 to 40 work pixels into the background and the camera's
vector into the top of the head, and XeSS moves the hair with the background (a rare
artifact at the very top of the head, seen live on 2026-11-27). With
`VEYRA_TEST_FLOW_RIFE_EDGE=1` two passes run after `RifeFlowToMotion.hlsl`:

- `RifeMotionEdge.hlsl`: where the vectors 40 pixels away on opposite sides differ
  (by more than 6 px + 8 % of the pixel's vector), the pixel tries those eight
  vectors, the camera vector (`VEYRA_TEST_FLOW_GLOBAL=1`) and zero against the
  previous frame (3x3 mean absolute RGB difference) and switches only on a clear
  win (60 % of its own cost minus .005, below .05).
- `RifeMotionEdgeFilter.hlsl`: a switch whose vector lands, in the chosen field, on
  something that moves differently is uncovered background and is undone (the
  side of the character that gets uncovered keeps RIFE's vector); a switch stays
  when 15 of the 25 pixels around it switched; a hole with 10 good switches around
  it takes the one closest to their mean.

Offline (2026-11-27), composites of a real still character over a real background
panned by a known vector (exact answer), RIFE 4.26 quarter, mean end-point error:

| pixels | 145 px/frame pan: RIFE / with edges | 60 px/frame pan: RIFE / with edges |
|---|---|---|
| top of the head, within 24 px of its edge | 49.2 / 3.7 | 10.7 / 1.5 |
| background within 48 px of the character | 55.0 / 9.6 | 11.0 / 6.3 |
| uncovered background | 103.6 / 107.4 | 37.8 / 40.6 |
| far from any edge | 4.5 / 4.6 | 1.8 / 1.8 |

On 12 real frame pairs with the trellis the passes changed about 1 % of the pixels,
none on the trellis itself. Both shaders were run on the Slang CPU target against
the emulation (identical output but one pixel, a floating-point tie). Their GPU
time is part of `gpuFlowP95Ms`.

#### Halo fix in XeSS's UI layer (`VEYRA_TEST_HALO=1`)

During a fast third-person camera turn (30 fps source, 120-160 work pixels per
frame), XeSS's generated frame shows a translucent second face / shoulder beside
the still character. XeSS blends the previous frame fetched along `+g/2` and the
current frame fetched along `-g/2` (`g` the background motion). On the side where
the background goes behind the character, the current fetch hits the character.
XeSS generates and presents the frame itself, so no pass can run after it. The fix
goes through the UI layer: XeSS composites the premultiplied UI texture onto its
generated frames only, `final = ui.rgb + (1 - ui.a) * generated` ([XeSS-FG
developer guide](https://github.com/intel/xess/blob/main/doc/xess_fg_developer_guide_english.md)).
`EffectExclusion.hlsl` writes there:

- the previous frame alone (`+g/2`) in the covered band;
- the current frame alone (`-g/2`) in the uncovered band.

The guide does not say whether the UI of frame N goes on the generated frame
before or after N. This switch assumes before, like `VEYRA_TEST_FG_MASK`. If the
fix shows up one frame late in game, that assumption is wrong.

The masks come from RIFE's flow and both flow-input frames: 28 dispatches,
`RifeFlow::enableHalo` / `runHalo`, `Halo*.hlsl`.

1. Grids. Vectors on RIFE's flow grid (1/4). Camera vector = lower median over
   the rows between the HUD bands; the fix is off below 40 px/frame at 2560 wide.
   Still pixels (< 35 % of it), opened 3x3.
2. Background field. A 31x31 mean of the moving vectors on a 1/8 grid: the local
   background vector with parallax.
3. Local search (`HaloLocal.hlsl`). On half-size frames, near the still body: the
   parts the quarter-size flow misses, such as a swinging forearm. Each pixel tries
   every shift up to 8 half pixels (5x5 mean absolute RGB difference). The pixel
   counts as character if its best shift explains it half as well as the local
   background vector (+-2) does, and the error is under .04.
4. Masks.
   - Objects are grown by 7.
   - The character at the middle time is splatted, closed and grown by 8.
   - Limbs: parts found only by the local search, more than ~16 half pixels from
     the still body. They are never painted over.
   - Covered = current object at `-g/4` but not the previous one at `+g/4`;
     uncovered is the reverse. Neither applies on the middle-time character or in
     the HUD bands. Feathered 3x3.

Tuned offline (2026-11-28) on OBS captures of the 28/11 « version finale »
(XeSS 2X, RIFE flow, lean path): 5 character frames during a 160 px/frame turn
and 3 car frames. On the character frames, the ghost face, shoulder and back are
gone and the swinging arm and hand stay intact. The car frames are unchanged: the
car's defect is inside the body. 0.3-0.7 % of the picture changes. The HLSL chain
(`HALO_CPU`, plain loads instead of the group-shared tiles) was run on the Slang CPU
target with this exact step list and texture formats. It matches the offline
reference on all 8 frames (see the commit message). GPU time is part of
`gpuFlowP95Ms`. It is heavy only during fast turns: elsewhere every tile of the
local search exits at once. It is not measured yet. With this switch the UI layer
is also on, even without exclusions.

### RIFE light (test switch)

`VEYRA_TEST_RIFE_LIGHT=4` (or 2..8; frame generation = RIFE): the backend runs the
flow-only model of the selected model (`<model>_flow_fp16.onnx`, the files built for
the XeSS switch above) on area-averaged frames at 1/d of the working size
(`RifeLightPack.hlsl`), then `RifeLightWarp.hlsl` does what the network's last step
does, at the working size: flows and mask upsampled bilinearly, the previous frame
read at x + F_t->0 and the current one at x + F_t->1, blended by the mask. Packing,
shot-change test, subframe times and the queue order are those of the full network;
only the tensors are smaller. Network cost at 2560x1440 for 4.26: about 5.5 GMAC at
d = 4 and 22 at d = 2 (counted on the fp16 flow models), against 84 for the full network.

Offline (same held-out frames as above, two real frames apart, final picture luma
PSNR; the warp and blend emulated exactly as the shader does them):

| | lattice (29) | worst 5 % blocks | fast camera orbit, head (16) |
|---|---|---|---|
| RIFE 4.26, full network | 27.0 | 20.7 | 23.1 |
| RIFE 4.26 `_s05` (internal half scale) | 24.4 | | 24.9 |
| RIFE light d = 2 | 26.9 | 20.8 | 25.4 |
| RIFE light d = 4 | 26.5 | 20.4 | 25.3 |
| RIFE light d = 4, 4.22 lite | 26.3 | 20.2 | 25.7 |

At live motion (neighbouring real frames) on the same scenes, all three keep the
lattice and the character's head intact where the XeSS frames tear (no live
measurement yet: GPU cost and latency are to be read from `gpuFgBatchP95Ms` and the
frame trace). Both shaders were run on the Slang CPU target against that emulation
(packing identical, picture within 5e-5).

## Behaviour

- Per real frame: copy of the enhanced colour frame, conversion to the model's
  planar fp32 input (padded to a multiple of 64), shot-change test; per subframe
  one network run with timestep k/n and a conversion back. All on one queue in
  submission order; ONNX Runtime only records and submits (0.3 ms of CPU per run),
  no CPU fence waits.
- 2X runs RIFE 4.26; 3X runs 4.22 lite, which leaves room in a 30 fps pair.
  `VEYRA_TEST_RIFE_MODEL` overrides the model for tests.
- Shot changes: a motion-compensated block match on a 128x72 luma picture
  (median best-match error > 0.07). Across a cut the subframes show the new frame.
  The histogram/SAD test of VFG did not separate cuts inside one game location
  from fast camera turns on console capture.
- SDR output only (R8G8B8A8); other formats fail initialization and turn FG off.

## Measurements (RX 9070 XT, Adrenalin, PS5 1080p through Elgato 4K S, 2026-11-22)

Quality: a 30 fps GTA capture with every other frame dropped (15 fps in), each
generated frame compared with the real frame it replaces (960x540 luma PSNR).

| | PSNR mean | worst 5 % | top-25 % motion | 50/50 blend frames in motion |
|---|---|---|---|---|
| AMD FRC (SUPER profile) | 31.9 | 23.8 | 25.9 | 4.7 % |
| RIFE 4.26 through Veyra export | 33.4 | 25.8 | 29.3 | 0 % |

Model choice (same test, fp16 DirectML, one frame at 1920x1088): 4.26 10.5 ms,
4.22 lite 9.5 ms; 4.22, 4.23, 4.24, 4.25, 4.25 lite/heavy and 4.26 heavy were not
better on the worst 5 % and top-25 % motion, and 4.26 heavy (16.9 ms) does not fit
3X. 4.26 at 3X live: 7.3 % of pairs rejected by admission; 4.22 lite: none.

Live, capture arrival to Present of the real frame, per-frame logs:

| | p50 | p95 | generated frames shown per real frame |
|---|---|---|---|
| AMD FRC 2X | 21.8 ms | 41.3 ms | 0.95 |
| RIFE 2X | 37-40 ms | 39-43 ms | 0.97-0.99 |
| RIFE 3X | 40.3 ms | 50.4 ms | 1.98 |

RIFE costs about 18 ms more than FRC: the real frame waits for the network and
then one output interval. 3X costs no more than 2X. GPU time of the FG batch at 3X:
p95 25 ms of the 33 ms pair. 4X needs about 36 ms per pair in the live graph and is
not offered.

Not evaluated: NVIDIA (VFG is the better choice there: 2026-11-05 WORKLOG measured
RIFE at +32 ms per source frame at 4K against +13 ms for VFG high), Intel, 4K and
HDR. At 4K the network alone would take about 40 ms per frame on this GPU.
