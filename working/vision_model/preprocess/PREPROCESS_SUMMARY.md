# VLM preprocessing: summary

Written for: teammates who need the gist of what `run.py` does, without reading the code.

`run.py` turns 3D MRI volumes and their masks into 2D PNG crops for the VLM, plus one `metadata.csv` row per image.

## Steps

1. **Find scans.** Walk the subject/session tree and keep only scans that have a mask. A reviewed mask wins over a history mask.
2. **Label sequences.** Join each scan to the classified-sequence table on (subject, session, scan) to get its sequence, e.g. T1W_FS_CE.
3. **Read the plane.** Infer axial, coronal, or sagittal from the scan's affine. Volumes are reoriented to canonical RAS.
4. **Match features.** The feature config asks for (sequence, plane) pairs. Each request is matched to a scan acquired in that plane. Scans are never resliced into a different plane. Missing combinations are logged and skipped.
5. **Normalize intensity.** Per volume, over foreground voxels. Options via `--norm`:
   - `minmax` (default): hard clip at the 1st and 99th percentiles. Anything brighter becomes pure white.
   - `minmax_soft`: range runs to the 99.9th percentile, and values above 75% of the range are compressed with a smooth shoulder. Bright regions keep their contrast instead of saturating.
   - `zscore`: mean/std scaling, clipped at ±3 SD.
6. **Pick slices.**
   - `top_k`: the k largest-area mask slices, as independent samples.
   - `stack`: every slice from the first to the last tumour slice, in anatomical order, capped at 85. All slices share one bounding box so size and position stay comparable.
7. **Crop.** Take the mask's bounding box, expand it by a margin (px or mm), and clip or zero-pad at the image edge. `bbox` mode keeps surrounding tissue. `masked` mode zeroes everything outside the mask.
8. **Resize and save.** Images are resized bilinearly and masks with nearest-neighbour to `--out-size` (256 in the batch job). They are saved as 8-bit grayscale PNGs. Optional outputs are contour overlays and binary mask PNGs.
9. **Write metadata.** Each image gets a row in `metadata.csv` with case, feature, modality, plane, slice, path, crop box, margin, and ground-truth label. The label comes from the subject's assessment JSON, or `unknown` if missing.
10. **Merge clinical info (optional).** Per-subject fields such as skeletal location, age, and gender are joined into `metadata.csv`.

## Units and outputs

- Unit of work: the subject by default, so `case_id` equals the subject. `--unit study` keys on subject and session.
- Output: `out/{case_id}/{feature}/{modality}_{plane}_{slice}.png`, plus `out/metadata.csv` and `out/dataset_index.csv` (provenance).

## Orientation fix

Slices were previously taken straight from the RAS array, so every plane came out transposed and mirrored. `extract_slice` in `slicing.py` now returns them in the usual radiological view:

- axial and coronal: superior or anterior up, patient right on the image left
- sagittal: superior up, anterior on the left

`inplane_spacing` swaps row and column spacing to match, so mm margins still come out right. The left-right mirror is a display convention and does not change the anatomy. Crops that were already written need to be regenerated.

## Features and how each is preprocessed

Source: `feature_config_v2.yaml`. Every feature uses the same ROI and slice rule. Only the sequence, planes, and margin differ.

- **ROI:** the tumor mask, cropped to its bounding box plus a margin, keeping surrounding tissue (`bbox` mode).
- **Slices:** `top_k: 1`, so one slice per plane: the slice with the largest tumor area.
- **Output:** up to 3 PNGs per feature (one per plane), resized to 256×256, min-max normalized.

| Feature | Sequence (config alias) | Planes | Margin | Label type |
|---|---|---|---|---|
| Shape | T1W (`T1W_nFS_nCE`) | axial, coronal, sagittal | 15 mm | categorical (oval / lobulated / …) |
| T1W intensity | T1W (`T1W_nFS_nCE`) | axial, coronal, sagittal | 15 mm | — |
| Fluid-sensitive intensity | T2W_FS | axial, coronal, sagittal | 15 mm | — |
| Fluid-sensitive pattern | T2W_FS | axial, coronal, sagittal | 15 mm | — |
| T1W-FS+CE signal drop | T1W-FS+CE (`T1W_FS_CE`) | axial, coronal, sagittal | 15 mm | — |
| T1W-FS+CE enhancement pattern | T1W-FS+CE (`T1W_FS_CE`) | axial, coronal, sagittal | 15 mm | categorical (homogeneous / heterogeneous / none) |
| Soft-tissue invasion | T2W_FS | axial, coronal, sagittal | 25 mm | binary (yes / no) |
| Fibrous component | T2W_FS | axial, coronal, sagittal | 15 mm | — |
| Fluid-hemorrhage | T2W_FS | axial, coronal, sagittal | 15 mm | — |
| Perilesional edema (T1W) | T1W (`T1W_nFS_nCE`) | axial, coronal, sagittal | 25 mm | — |
| Perilesional edema (fluid-sensitive) | T2W_FS | axial, coronal, sagittal | 25 mm | — |

"—" means the label type isn't specified in the source table yet. Fluid without fluid-fluid level is listed in the source table as a binary feature, but it doesn't have a matching entry in the config; `fluid_hemorrhage` may be the same feature under a different name. Confirm before relying on it.

## Open items

- The batch job [jobs/preprocess.sh](jobs/preprocess.sh) does not pass `--norm`, so it still uses `minmax`. Add `--norm minmax_soft` to `EXTRA_ARGS` if you want the soft shoulder.
- `minmax_soft` has been checked only on synthetic data. Look at a few real crops before a full run.
