# Water Lilies • Unity scene and experiment settings

This guide covers the fixed-stimulus VR experiment in thesis Sections 3.1–3.3 and 4.3, Table 3.3 and Appendix A. It also identifies the settings used only by the later adaptive controller.

[Scene](#scene-and-xr) · [Stimulus](#stimulus-and-motion) · [Timing](#trial-timing) · [Operator controls](#operator-controls) · [Recording](#recording-and-synchronization) · [Adaptive control](#adaptive-control) · [Checks](#verification-checklist)

## Start here

Use the [Unity project at commit `6390087`][project] on branch `data-collection/water-lilies-calm-v2`. The values below come from the serialized assets at that revision and the code that consumes them. The project includes several experiments. These settings apply to the single-painting *Water Lilies* protocol.

| What to do | Where to do it | What matters |
| --- | --- | --- |
| Open the experiment | [`Assets/Scenes/Meditation.unity`][scene] | The checked-in [build list][build] enables only `SampleScene.unity`. For a player build, add and enable `Meditation.unity` as the first scene. |
| Set the study protocol | [`Assets/Resources/WaterLiliesExperimentConfig.asset`][config] | Set a study code, mode, condition order and private output root before Play. The asset retains the last operator’s choices. |
| Set scene behaviour | `Water Lilies Experiment` → [`WaterLiliesExperimentManager`][manager] | Controls preparation, cues, keys, logging overrides and recording. |
| Check the stimulus | `5_Water_Lilies` → [`WaterLiliesVfxController`][controller] | Controls the active VFX graph. Its preview values change when the manager initializes. |
| Run a preflight | **Tools → Water Lilies Experiment → Validate Open Scene** | Checks the root, components, graph properties, condition list and formal requirements. Device readiness needs a separate check. |
| Operate the session | **Window → Water Lilies → Operator Panel** | Use Play Mode. Check the displayed phase and next action before advancing. |

**Three settings that are easy to misread**

- **70 seconds** is the formal viewing interval. The older 90-second fields are inactive in this configuration.
- **0.23 / 0.46** is the configured study reference, in intensity / frequency order. **0.01 / 0** is the scene’s initial pair and the separate adaptive controller’s fallback.
- **C1–C9** identify motion settings. Their numerical order says nothing about when a participant saw them.

## Scene and XR

### Project and rendering

| Setting | Saved value | Interpretation |
| --- | --- | --- |
| Editor | Unity `2022.3.62f3` | Use the [pinned editor][version] and [package manifest][packages] when opening the project. |
| Rendering | HDRP `14.0.12`, Visual Effect Graph `14.0.12`, linear colour | The artwork consists of animated particles. Changing the render pipeline can change the material and apparent motion. |
| Standalone XR | OpenXR `1.14.3`, Meta XR SDK `201.0.0`, XR Interaction Toolkit `2.6.5` | Standalone initializes XR on startup. Confirm the PCVR runtime and headset connection before Play. |
| Input | Input System `1.14.0`, Active Input Handling **Both**, Run In Background on | The operator shortcuts use Unity’s keyboard input. Keep the Game view focused for shortcuts. |
| Quality | Standalone preset **Medium** (index 3), VSync count 1, MSAA off | The headset runtime determines display timing. The video recorder’s 10 fps setting controls saved frames only. |
| Simulation clocks | Unity fixed step 0.02 s, maximum 0.1 s. VFX fixed step 1/60 s, maximum delta 0.05 s | The experiment manager times phases with `Time.realtimeSinceStartupAsDouble`. A phase ends on a frame boundary. |
| HDRP volumes | [Global Volume][sky] and [Post Process Volume][post], both global, priority 0, weight 1 | Verify both profiles when comparing brightness or the visibility of moving points. |
| Environment | Gradient sky exposure 11.44, volumetric clouds off. `northen lights` active. Ocean, both red directional lights and reflection probe inactive | These are scene settings shared across conditions. |
| Post-processing | Automatic exposure, upper limit 11.1, white-balance temperature 6.6, vignette 0.25, chromatic aberration 0.133, motion blur intensity 0 | The profile also stores fixed exposure 5.42. Automatic mode determines exposure here. |
| Audio | `Background Music - White Forest` inactive | Its stored loop and 0.35 volume have no effect while inactive. The start tone uses a separate audio source. |

### Placement and viewing geometry

Positions are Unity coordinates in `(x, y, z)` order. Rotation is in degrees. A **local** transform is relative to its parent. Head tracking adds the wearer’s pose at runtime.

| Object | Position | Orientation and scale |
| --- | --- | --- |
| `furnitures` root | `(39.9, 27.62, 49.7)` | Identity rotation, unit scale |
| `[BuildingBlock] Camera Rig` under `furnitures` | Local `(0.263, −6.555, −1.566)` | Yaw 90°, unit scale |
| `TrackingSpace/CenterEyeAnchor` | Local origin before tracking | Main XR view, tracking supplies the pose |
| `5_Water_Lilies` scene root | `(72.84851, 21.181217, 48.533306)` | Yaw 90°, uniform scale 7.62 |
| `Water Lilies Experiment` scene root | `(0, 0, 0)` | Houses the session manager, logger and tracking sampler |

- **Camera.** Center-eye rendering is enabled. Per-eye cameras, fixed-update tracking and dynamic resolution are off. Position, rotation and IPD tracking are on. The camera stores near/far clipping planes of 0.1/1000 and a 90° field of view. The headset supplies the actual stereo projection.
- **Placement.** `_placePaintingInFrontOfViewer` is off. Moving the painting to 4 m in front of the viewer, applying a zero vertical offset and matching viewer yaw are conditional options. The saved transform governs this scene.
- **Isolation.** The manager prepares the painting on Play, disables legacy rotation and automatic animation scripts, and enables the target. `_isolateTargetPainting` only disables siblings under a common parent. The target is a scene root, so check other root objects explicitly. Keep the `2d_paintings` and `water lilies` gallery groups inactive.
- **Tracking.** The rig uses Floor Level as its tracking origin. Calibrate the seated view with the runtime floor height set correctly. Eye and face permission requests are enabled. The left gaze object is active and the right gaze object is inactive in the saved scene. Inspect live validity and both eyes before assuming binocular coverage.

## Stimulus and motion

### The nine conditions

**Intensity** sets the amplitude of point displacement. **Frequency** controls how quickly the displacement field evolves. Both are renderer parameters. A frequency of 0.41 does not mean 0.41 Hz. The technical pilot chose levels that kept movement visible while preserving a recognizable painting.

| Intensity ↓ / Frequency → | Low · 0.12 | Medium · 0.26 | High · 0.41 |
| --- | --- | --- | --- |
| Low · 0.08 | C1 | C2 | C3 |
| Medium · 0.16 | C4 | C5 | C6 |
| High · 0.25 | C7 | C8 | C9 |

The [config resolver][resolver] reads `_conditionOrder`, looks up each `conditionId` in `_conditions` and resolves its two levels through `_intensityValues` and `_frequencyValues`. Array position is irrelevant. The saved definitions even list C6 before C5.

For example, C6 at position 2 means intensity 0.16 and frequency 0.41 in the second trial.

Use the participant’s assigned randomized sequence. Unity consumes the supplied order directly. An empty order falls back to C1 through C9. **Reset Condition Order to C1-C9** restores that order. For formal collection, verify that each ID appears exactly once. Log `condition_order_index` as the one-based presentation position and join ratings by participant and `condition_id`.

### VFX graph and parameter ownership

The target uses [`2d_paintings/5_Water_Lilies.vfx`][graph]. Keep the exposed property names intact. The saved graph instance starts on `OnPlay` with start seed 0 and reset-on-play enabled. The motion modulator has its own seed.

| Exposed graph property | Saved value | Runtime meaning |
| --- | --- | --- |
| `System Spawn - rate` | 778500 | Particle emission rate. It does not specify the number of visible points per frame. |
| `System update particle - drag` | 0.2 | Damping applied to particle motion. Keep fixed across conditions. |
| `System update particle - intensity` | 0.01 | The experiment replaces this with the phase target and its modulation. |
| `System update particle - frequency` | 0 | The experiment writes the phase frequency. Finish and abort request a freeze at zero frequency. |
| `System hdrp lit cube - smoothness` | 0 | Surface smoothness of the rendered particles. |
| `System hdrp lit cube - metallic` | 0 | Nonmetallic particle material. |

The manager binds the target’s controller at runtime. The controller can drive the existing `MonaLisaVfxController` on this object. That class name reflects shared code. The graph reference identifies the actual painting. Leave legacy random animation disabled to prevent a second writer from changing the study parameters.

### Natural motion around a fixed target

The [natural vortex modulator][mod] is enabled. The **base** pair identifies the condition. The **applied** pair changes continuously. A moving trace within a condition is expected.

| Parameter | Value | Effect |
| --- | --- | --- |
| Seed | 1439 | Repeats the noise template at the start of each designated phase. |
| Large, medium, fine scales | 17, 7, 2.5 seconds | Combine slower drift and finer texture. The respective weights are 0.56, 0.30 and 0.14. |
| Intensity / frequency depth | 0.12 / 0.08 | Relative modulation limits of ±12% and ±8%. The code caps each depth at 0.35. |
| Frequency envelope | Time +11 s, seed +37, phase offset 5, scale multipliers 1.19 / 0.91 / 1.07 | Gives frequency a different noise trajectory from intensity. |
| Smoothing | 1.2 s | Between resets the interpolation weight is `1 − exp(−Δt / 1.2)`. A reset applies the initial target immediately. |
| Reset points | Session reference, each pre-condition reference and each formal viewing onset | Each reset restarts template time. Adaptation, recentering and questionnaires do not start a new template. |

For a positive base frequency, each target is `max(0, base × (1 + depth × envelope))` with a weighted Perlin envelope clipped to [−1, 1]. For example, C5 has a base pair of 0.16 / 0.26. Its target ranges are 0.1408–0.1792 and 0.2392–0.2808. Zero base frequency bypasses modulation.

**Historical reference check.** Table 3.3 and the current asset specify 0.23 / 0.46. Some historical reference traces are instead consistent with a base frequency near 0.36. This is an inference from applied values. At template time zero, divide the applied reference frequency by the ratio of applied to nominal frequency at a matched viewing onset. Check that the seed, depths and reset phase agree first. During reference phases, `frequency_value` can already describe the upcoming condition. Use `applied_frequency_value` to audit what the renderer received.

## Trial timing

The asset selects **Formal** (`_mode = 1`). **Pilot** (`0`) is a short equipment test. The active duration profile takes precedence over the old top-level timing fields. All nine `overrideDurationSeconds` flags are off. Enabling one substitutes that condition’s own `durationSeconds` for the active profile’s viewing duration.

| Stage, in execution order | Formal | Pilot | Screen and markers |
| --- | ---: | ---: | --- |
| Setup and manual start | Operator | Operator | Fit sensors, calibrate eyes, start external recording and confirm the preview. Unity opens the session log, requests video and emits `experiment_start`. |
| Session reference, once | 45 s | 5 s | Reference pair. `baseline_start` → `baseline_end` |
| Adaptation, once | 10 s | 6 s | Low intensity and low frequency, 0.08 / 0.12. `adaptation_start` → `adaptation_end` |
| Prepare each trial | Immediate | Immediate | Select the next ID, apply the reference and emit `condition_prepare`. |
| Recenter | 1 s | 7 s | Viewer-centred cross. `recenter_start` → `recenter_end` |
| Pre-condition reference | 20 s | 2 s | Reference pair. `pre_condition_baseline_start` → `pre_condition_baseline_end`. The final **15 s / 1 s** form the reference summary window. |
| Audible cue | 0.35 s | 0.35 s | `condition_start_cue` occurs before applying the viewing condition. |
| Viewing | **70 s** | **9 s** | Apply the selected pair. `condition_start` → `condition_end`. Only this interval carries the exposure rating. |
| Painting Reflection | Manual | Manual | Restore reference. `questionnaire_break_start` → removal and return of headset → `questionnaire_break_end`. Minimum wait is zero in both profiles. |
| Scheduled rest | 10 s every 10 | 3 s every 3 | `rest_start` → `rest_end` only when more trials remain. No scheduled rest in nine formal trials. Pilot rests after trials 3 and 6. |
| Finish | Once | Once | Freeze frequency at zero, emit `experiment_end`, drain video writes and close logs. Collect the open response separately. |

The end marker also fires if an abort interrupts a timed phase. Check elapsed time and abort status before accepting an interval.

**Time budget.** Formal viewing totals 630 s. The nominal timed sequence is `45 + 10 + 9 × (1 + 20 + 0.35 + 70) = 877.15 s`, about 14 min 37 s before questionnaires, setup and closing. The last 15 seconds of each reference are part of the 20 seconds already counted.

**Rating alignment.** After each exposure, record pleasantness, arousal, relaxation, monotony and visual discomfort on the 1–7 scale, plus the motion adjustment preference. Normalized calmness is `(7 − arousal) / 6`. The two prediction targets are relaxation and discomfort. Join the external questionnaire to the completed viewing interval. Exclude the cue, reference, breaks and post-session response. A complete formal interval provides seven non-overlapping ten-second windows before quality filtering.

## Operator controls

Auto-start is off. Enter Play Mode, select the manager in the [Operator Panel][panel] and run **Check Eye Tracking** and **Check Face Tracking** as appropriate. Confirm the condition plan, log folder and external recorder before starting. The manager’s runtime UI is enabled at 560 × 360.

| Key | Panel action | Behaviour |
| --- | --- | --- |
| `S` | Start | Resolves the order, validates the plan and starts the session. |
| `H` | Removed | Records `headset_removed` if automatic presence detection missed an actual removal. |
| `J` | Worn | Records `headset_worn` when the headset is back on. |
| `Space` | Continue | Advances a questionnaire break once all gates pass. |
| `K` | Skip | Ends a skippable timed phase in Pilot when the shortcut is enabled. Formal ignores it. |
| `Esc` | Abort Experiment | Requests termination. Check `experiment_aborted`, `experiment_end` and the video stop status. |

**Continue gate.** Automatic presence detection, manual continuation, the removal/return cycle and the worn check are all enabled. The manager must have observed removal, then return, and currently see the headset as worn. A zero minimum wait only removes the time restriction. Check presence markers before using manual overrides.

**Cues.** The [fixation cross][cross] appears only during recentering. It sits 2 m in front of the viewer, spans 0.16 m and uses a 0.014 m white line with a 2.1× black outline. The cue is a visual alignment aid. The manager has no assigned audio clip, so it synthesizes a 0.24 s, 880 Hz tone at 48 kHz mono with volume 0.55. The wait is the longer of the clip duration and the 0.35 s lead-in. Replacing the clip can change trial timing.

## Recording and synchronization

### Streams and validity

| Stream | Settings | What to verify |
| --- | --- | --- |
| Session events | [LSL outlet][lsl] `WaterLiliesExperimentMarkers`, type `Markers`, one irregular string channel | Each event is a JSON row timestamped with the LSL local clock. Start the external XDF recorder before `S`. Confirm that it sees this outlet and the physiological streams. Local logging can continue if LSL publishing fails. |
| Head and renderer state | [Tracking sampler][tracking], 0.1 s target interval, 0.02 s minimum | Check position, rotation, velocity, angular speed, presence and applied VFX values. Logging runs on Unity updates. Use timestamps to detect gaps. Angular speed is the quaternion angle between successive poses divided by elapsed seconds, in degrees per second. |
| Eye gaze | XR fixation first, gaze transforms second, head-forward fallback last | The transform path prefers a centre gaze transform or combines available left/right directions. A valid direction can come from head pose. The study exports cannot recover the source of every sample. |
| Painting hit | 12 m maximum, all layers, triggers ignored in the physics query | The sampler checks a bound collider, renderer bounds and a physics ray. Bounds approximate the painting and can include empty space between particles. |
| Eye diagnostics | `EyeTrackingDiagnostics` requests permission, retries startup every 2 s, samples every 0.1 s and logs to the console every 1 s | Session CSV enabled, standalone CSV off. Check eye validity and motion separately from the head-forward ray. |
| Face diagnostics | [Face sampler][face] requests permission and can create `OVRFaceExpressions` | Closed/open thresholds 0.65/0.25, minimum upper-face confidence 0.5, responsive range threshold 0.2. Look-down correction and responsive-signal gating are enabled. Treat unavailable labels as missing. |
| External physiology | Study acquisition used 500 Hz EEG in M2, TP9, TP10, M1 order and 500 Hz bipolar wrist ECG (LA−RA) | These rates belong to the acquisition devices. Unity supplies the event timeline. Verify the channel order, clock alignment and recording coverage separately. |

**Clock choice.** Use LSL timestamps to align the external streams. The local tables also include UTC, Unix milliseconds, Unity realtime and session elapsed seconds. Compare durations within one clock domain. Use the actual `condition_start` and `condition_end` pair for each exposure. A frame index or a questionnaire submission time cannot substitute for either marker.

### First-person video

The manager enables recording and auto-creates the [video recorder][video] when needed. It captures the rendered headset view. The study video contains no participant camera footage or microphone audio.

| Control | Value | Effect |
| --- | --- | --- |
| Capture source | XR render pass, view index 0, submit command buffer on | Camera bridge fallback off. Verify the manifest after a headset test. |
| Frame geometry | 1280 × 720, preserve aspect on, crop to fill on, match eye texture aspect off, vertical flip on | Source texture dimensions depend on the runtime. Inspect the saved frame for framing and orientation. |
| Storage | 10 fps target, JPEG quality 70 | A full 70 s exposure nominally spans 700 frames. Recording also covers other session phases. |
| GPU and encoder | Up to 4 pending readbacks, background encoding, queue capacity 8, drop when full | Inspect capture, encoding and write failures. Missing frames can change usable window counts. |
| Shutdown | Up to 8 completions logged per update, worker wait 1500 ms, manager flush timeout 5 s | Wait for the stop event and inspect the manifest before leaving Play Mode. |

### File locations and interpretation

The [logger][logger] creates one session subfolder under the first applicable root.

1. Manager `_dataRootPath` when `_overrideConfigLogRoot` is enabled and the path is nonempty. This override is off in the saved scene.
2. Config `_externalLogRootPath` when `_useExternalLogRoot` is on. **This is the saved selection.** Replace the machine-specific value with a writable private folder.
3. Otherwise, `Application.persistentDataPath/water_lilies_vfx_experiment/`.

CSV and JSON Lines are both enabled. The logger flushes each write. CSV files can begin with `sep=,` before the header. Each table below has `.csv` and `.jsonl` forms.

| File stem or path | Use |
| --- | --- |
| `events` | Phase boundaries, trial IDs, nominal and applied values, headset events, abort and recording status. |
| `samples` | Timestamped pose, gaze, presence, phase and natural motion parameters. |
| `eye_tracking` and `face_tracking` | Eye validity and device diagnostics. Face fields depend on device support and permission. |
| `video_frames` | Frame timing and capture diagnostics for alignment with the viewing period. |
| `video_frames/` and `video_manifest.json` | Rendered JPEG sequence and recording settings, frame counts and drop diagnostics. |

Keep recordings, questionnaire exports, local paths and session identifiers outside Git. Store the resolved order and the actual configuration privately with each session.

## Adaptive control

Use this section only for the separate live controller. **Starting adaptive control disables the formal experiment manager.** Keep it off during fixed-condition collection. The [Shadow protocol](../integrations/unity/PROTOCOL.md) logs recommendations without applying them. The adaptive controller can change the stimulus.

| Setting | Effective value |
| --- | --- |
| Scene controls | **Adaptive Control → Control Panel**. Auto-start off, initial condition C5, runtime dashboard hidden. |
| [Unity profile][profile] | `Assets/StreamingAssets/AdaptiveControl/adaptive-control-v1.json`, schema 1. Same nine condition pairs, separate fallback 0.01 / 0. |
| [Python settings](../configs/adaptive-control.yaml) | Set `MAC_UNITY_PROFILE` to the same exported JSON or use a local control config. Check the bundle and EEG feature compatibility before connecting. |
| Transport | UDP loopback `127.0.0.1`. Unity sends to 5055 and receives on 5056. Sensor publisher 10 Hz, Python status 1 Hz. |
| [Readiness][adaptive] | Request timeout 2.5 s. The scene stores 15 s freshness. `ReadinessFreshSeconds()` enforces a 60 s minimum, so the effective window is 60 s. |
| Commands | Default transition 2 s. Python command expiry 9500 ms. After more than 25 s without a valid command the active controller enters failsafe and requests the profile baseline. |

## Verification checklist

- **Before Play** — confirm `Meditation.unity`, the active target, the assigned sequence, the mode, both timing profiles and the local output root. Run the [scene validator][validator].
- **During Pilot** — check headset tracking, LSL receipt, rendered frames, the fixation cross and tone, then test removal, return and manual continuation. Pilot data cannot supply a full formal window.
- **Before Formal** — switch back to Formal, confirm 70 s per condition with no per-condition overrides, and verify that the adaptive controller is idle.
- **After recording** — check each C1–C9 appears once with one matched start/end pair, the expected nominal pair and approximately 70 s of viewing. Reconcile aborts, missing closure markers, frame drops and tracking gaps before treating a session as complete.
- **Before analysis** — match the grid to `conditions.intensities` and `conditions.frequencies` in [the Python configuration](../configs/project.yaml), check [the input contract](../data/contracts/input_tables.md), preserve quality masks and follow the [thesis replay instructions](../README.md#run-the-experiments).

[project]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/tree/6390087002c4a708588d5052bb81548d2881a9f9
[scene]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Scenes/Meditation.unity
[build]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/ProjectSettings/EditorBuildSettings.asset
[config]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Resources/WaterLiliesExperimentConfig.asset
[manager]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/WaterLiliesExperiment/WaterLiliesExperimentManager.cs
[controller]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/WaterLiliesExperiment/WaterLiliesVfxController.cs
[version]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/ProjectSettings/ProjectVersion.txt
[packages]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Packages/manifest.json
[sky]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Scenes/Meditation/Global%20Volume%20Profile.asset
[post]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Settings/SampleScenePostProcessingSettings.asset
[resolver]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/WaterLiliesExperiment/WaterLiliesExperimentConfig.cs
[graph]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/2d_paintings/5_Water_Lilies.vfx
[mod]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/WaterLiliesExperiment/WaterLiliesNaturalVortexModulator.cs
[panel]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Editor/WaterLiliesExperimentOperatorWindow.cs
[cross]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/WaterLiliesExperiment/WaterLiliesRecenterFixationCue.cs
[lsl]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/WaterLiliesExperiment/WaterLiliesLslMarkerOutlet.cs
[tracking]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/WaterLiliesExperiment/WaterLiliesTrackingSampler.cs
[face]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/WaterLiliesExperiment/WaterLiliesFaceTrackingSampler.cs
[video]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/ExperimentVideoRecorder.cs
[logger]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/WaterLiliesExperiment/WaterLiliesExperimentLogger.cs
[profile]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/StreamingAssets/AdaptiveControl/adaptive-control-v1.json
[adaptive]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Point%20Cloud%20Experiment/script/WaterLiliesExperiment/AdaptiveControlController.cs
[validator]: https://github.com/Linkbreathe/Meditation-hdrp-pointcloud-vfxgraph/blob/6390087002c4a708588d5052bb81548d2881a9f9/Assets/Editor/WaterLiliesExperimentValidator.cs
