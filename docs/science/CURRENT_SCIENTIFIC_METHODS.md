# Current scientific methods (1.2.0)

This is the researcher/developer snapshot of **what ActinTrackCV currently
measures**. Phase documents remain the historical record; this page describes
the current 1.2.0 researcher source tree.

Do not treat these quantities as validated biological conclusions. They are
reproducible image measurements under stated definitions and calibration.

## Domain

Scientific computation uses **CellRegion ∩ area above the Measurement Cutoff**.
Persisted CellRegion is reused on sample selection. Tighter/Broader change
sensitivity only; they do not replace the algorithm.

Nucleus placement is researcher-authored. Moving the cutoff after a nucleus
exists preserves the nucleus and marks results for review/staleness as
implemented. Nucleus is optional for General Movement and Optical Flow, and
required for Toward Nucleus, automatic F-actin Orientation, Video F-actin
Orientation, and Manual Filament Orientation.

## Calibration

Per-sample, persisted, and snapshotted into each analysis run:

- `acquisition_interval_s` — biological seconds between consecutive acquired frames (VIDEO)
- `microns_per_pixel` — physical scale (IMAGE and VIDEO)
- `acquisition_interval_source` / `spatial_calibration_source` — provenance

Legacy samples without an explicit CAL1 block keep **60 s/frame** and
**0.265 µm/pixel**. Those are compatibility fallbacks, not universal defaults.

Container FPS is playback provenance only. It never supplies scientific `dt`.

```
displacement_um = displacement_px * microns_per_pixel
velocity_um_per_s = displacement_px * microns_per_pixel / acquisition_interval_s
```

Changing only the acquisition interval from 60 s to 30 s doubles µm/s if pixel
motion is unchanged. 1 FPS and 3 FPS exports of the same acquisition must not
change scientific velocity.

See [`CAL1_SCIENTIFIC_CALIBRATION.md`](CAL1_SCIENTIFIC_CALIBRATION.md).

Earlier ImageJ quantification sometimes used arbitrary units. ActinTrackCV
µm/s values are not assumed to match those historical numbers.

## General Movement (VIDEO)

One **measurement** is one valid sparse-tracking step between consecutive
acquired frames (or a reacquisition gap with `dt` scaled by the frame gap).

1. Bright landmarks are chosen on the first usable frame.
2. Each later frame searches locally for the matching point
   (`brightest_local` by default; template matching remains available).
3. Pixel displacement is Euclidean in the analysis plane:
   `displacement_px = ||P_{t+1} - P_t||`.
4. Spatial conversion: `displacement_um = displacement_px * microns_per_pixel`.
5. Temporal conversion: `velocity_um_per_s = displacement_um / dt`,
   with `dt = acquisition_interval_s` for adjacent frames.

The sample scalar is the mean of valid step velocities (µm/s). Pixel-domain
`px/frame` remains the timing-invariant movement measure.

This is an ROI-level movement index, not a claim that every filament was
tracked as a unique biological object.

## Toward Nucleus (VIDEO)

Requires a researcher-placed nucleus `N`. For a tracked point `P_t`:

```
d_t = ||P_t - N||
v_toward = (d_t - d_{t+1}) / dt
```

- Positive = toward the nucleus
- Negative = away
- Zero = no radial-distance change

This is signed radial **distance change**, not motion-angle projection onto a
radial axis. General Movement is unchanged. Details:
[`R6_NUCLEUS_RELATIVE_MOVEMENT.md`](R6_NUCLEUS_RELATIVE_MOVEMENT.md).

## Optical Flow (VIDEO)

Dense OpenCV Farnebäck flow on consecutive cropped-frame pairs, aggregated over
bright pixels intersected with the scientific validity mask.

One **measurement** is one frame-pair mean magnitude (not a per-pixel table).
The sample scalar is the mean of those pair means, converted with the same
`microns_per_pixel` / `acquisition_interval_s` as sparse tracking.

Report both:

- `px/frame` — timing-invariant flow magnitude
- `µm/s` — calibrated using the run's snapshot

Sparse tracking and Optical Flow are complementary. They should not be expected
to match numerically. Details:
[`R8_OPTICAL_FLOW_DOMAIN_PARITY.md`](R8_OPTICAL_FLOW_DOMAIN_PARITY.md).

## F-actin Orientation (IMAGE)

Structural, not motion. Computed on a static IMAGE sample. No skeletonization.

Method: structure tensor on valid CellRegion/cutoff pixels, with angles
referred to the nucleus:

- **0°** = radial (aligned with the nucleus)
- **90°** = tangential
- Direction-invariant (axial; 0–90°)

**Coherence** is a 0–1 measure of how strongly the local image structure has
one dominant orientation. It is not accuracy, confidence that the angle is
correct, filament quality, or a radial/tangential score.

The sample summary currently displayed is the **median** nucleus-relative
angle. Mean coherence is reported as a companion statistic.

A confirmed nucleus is required. Metric Analysis inspects the saved result and
does not recompute it.

Details: [`R7B_STRUCTURAL_ORIENTATION_INTEGRATION.md`](R7B_STRUCTURAL_ORIENTATION_INTEGRATION.md),
[`MEDIA1_MEDIA_TYPES_AND_INSPECTION.md`](MEDIA1_MEDIA_TYPES_AND_INSPECTION.md).

## Video F-actin Orientation (VIDEO)

Structural, not motion. Each eligible source frame is measured with the same
nucleus-relative structure-tensor convention as IMAGE orientation, inside the
saved crop and scientific mask.

Eligibility is independent of motion metrics. It requires CellRegion, crop,
cutoff, and a confirmed nucleus that is not pending review. Sample Results
report:

- **equal-frame median** — median of per-frame median angles
- **pooled median** — median of accepted local angle samples across frames

Metric Analysis **F-actin Orientation** inspects the saved video snapshot. It
does not recompute orientation. Frames that cannot be measured stay explicit
failures rather than invented angles.

## Manual Filament Orientation (IMAGE and VIDEO)

Independent of automatic orientation. The researcher traces named filaments,
confirms geometry, and sets a positive spacing in px or µm. µm spacing
requires that sample's explicit µm/pixel. A confirmed nucleus is required and
must not be pending review.

Restriction to the analysis region defaults on when CellRegion and cutoff are
valid. When restriction is off, a saved run may use the unrestricted frame
with no crop.

Each accepted local sample is the confirmed curve tangent at the spacing
interval, converted to the same 0–90° nucleus-relative axial angle. Sample
Results report a **pooled median** and an **equal-filaments** median. Missing,
stale, or failed manual runs show no angle.

Metric Analysis **Manual Filament Orientation** is read-only. It uses the
current saved manual snapshot and that snapshot's own inputs, maps saved
points and tangents through the saved orientation and crop, and draws only
included samples. It does not recompute geometry, connect gaps, or borrow an
automatic nucleus or overlay. When both automatic and manual results are
current, Metric Analysis prefers the automatic mode.

Name and color changes do not stale a manual run. Trace geometry, spacing,
nucleus, restriction, crop, source identity, and calibration do.

## Limitations

- These angles are image measurements, not validated biological conclusions.
- Automatic and manual orientation are separate methods and are not expected
  to agree numerically.
- Manual inspection does not invent missing frames or samples.
- Shiny is not a parity frontend for Video F-actin Orientation or Manual
  Filament Orientation.
- 3D stack analysis remains outside this 2D product path.

## Analysis aggregation

Condition Group tables average each metric only over samples that have that
metric. Mixed VIDEO+IMAGE groups therefore have metric-specific `n`. Missing
or unsupported values are **—**, not zero.

Measurement Inspector (**Show All Measurements**) reads the persisted analysis
run. It does not recompute with later calibration edits.

## Provenance

Each run records the calibration, algorithm settings, and reference geometry
used at execution time. Editing sample calibration after a run marks results
stale; the old run remains inspectable under its original snapshot.
