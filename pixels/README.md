# What changed when the centre of a hand was masked?

This pilot measures a frozen hand-landmark model on one short HOT3D recording. One participant places both hands near a table. Two head-mounted cameras see the same movement. The question is how much localising each landmark in the recorded images depends on pixels around the centre of the hand.

## Reproduce the experiment

The public repositories below supply the model weights, its inference code, the HOT3D reference layer, the images and the annotations. Run these commands from the directory containing the three Python scripts. To regenerate the statistics alone, run the last two commands with `results` in place of `rerun`.

```sh
git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/hot3d.git hot3d
git -C hot3d sparse-checkout set hot3d/data_loaders
git -C hot3d checkout 2aaf8d1c265feba21f2d05610188983481b13b23
git clone https://github.com/zmurez/MediaPipePyTorch.git mediapipe-pytorch
git -C mediapipe-pytorch checkout 65f2549ba35cd61dfd29f402f6c21882a32fabb1
python -m pip install numpy scipy pillow torch matplotlib
python hot3d_pixels.py --sequence hot3d/hot3d/data_loaders/tests/data_sample/Quest3/P0002_273c2819 --model mediapipe-pytorch --hot3d hot3d --output rerun
python bootstrap_landmarks.py rerun/landmark_errors.csv rerun
python plot_landmark_changes.py rerun/bootstrap_summary.csv rerun/pixel_probe_figure.pdf
```

The inference run uses two CPU threads and checks the Git blob IDs of the VRS recording and landmark weights. The crop-level output reproduced the earlier run byte for byte (SHA-256 for `scores.csv` is `6e37e0e5294e5fc0c8855a831670ee008f255e6786d4f49b4314caa83dcfef8f`). The tested environment used Python 3.14.3, PyTorch 2.10.0+cpu, NumPy 2.4.2, SciPy 1.18.0 and Pillow 12.2.0. Other environments may differ slightly. Add `--diagnostic-image` to the inference command for a local overlay of the predictions and reference on the first image set.

## Images, crop and reference

All 15 consecutive instants in fixture `P0002_273c2819` span 0.467 seconds. Two hands by two views give four crops per instant, or 60 matched crops. The runner decodes the recorded 1280 × 1024 JPEGs, matches timestamps and camera instances to the supplied annotations, poses the UmeTrack subject model and projects its 21 landmarks through the calibrated camera. All projected landmarks fell inside their supplied bounding box.

Each 256 × 256 crop is centred on the supplied box. Its unscaled side is 1.7 times the longer box dimension. The reference wrist and middle knuckle determine orientation. Crop location, scale and orientation stay fixed across the three versions of each image. This bypasses palm detection and gives the model a reference-assisted crop. Each channel receives the same grayscale intensity.

The three versions are the original, a central mask and a corner control. Each mask replaces a 64 × 64 square with the median intensity of its crop. The central square is centred on the projection of the anatomical palm centre, which can also be viewed from the back of a hand. The corner square is placed as far as possible from the projected landmarks. All 21 landmarks lie outside that patch in every crop. Some corner pixels may still contain hand surface. These perturbations test the effect of a plain square in a fixed crop. They do not simulate a moving robot wrist.

## Scores and paired uncertainty

Every model output is retained. In each crop, take the Euclidean distance in crop pixels from each predicted wrist or fingertip to its projected reference. For the six-point mean, average those six distances within the crop first. For that mean and for each individual landmark, pool all 60 crops and take a separate median in each condition. Subtract the original median from the masked median.

The primary interval takes the 2.5th and 97.5th percentiles over 20,000 paired bootstrap replicates. Each replicate draws 15 instants with replacement. Each selected instant carries both hands, both views and all three image versions together. Two sensitivity analyses draw circular blocks of three or five successive instants, retaining the first 15 sampled instants per replicate. The random seed is 20261206 plus the block length. All intervals describe variation within this one brief movement. Estimating differences across people or activities requires new recordings.

| Error (crop px) | Original median | Central mask median | Difference | 95% interval over instants |
| --- | ---: | ---: | ---: | ---: |
| Six-point mean | 10.95 | 6.73 | −4.22 | [−4.87, −3.80] |
| Wrist | 4.24 | 5.04 | +0.81 | [+0.04, +1.94] |
| Thumb tip | 6.68 | 5.64 | −1.04 | [−1.76, −0.70] |
| Index tip | 8.92 | 5.40 | −3.52 | [−4.17, −3.06] |
| Middle tip | 10.14 | 6.35 | −3.79 | [−4.79, −2.73] |
| Ring tip | 16.04 | 8.40 | −7.64 | [−8.31, −6.42] |
| Little tip | 17.55 | 4.55 | −13.00 | [−14.53, −11.19] |

The median six-point mean under the corner control was 10.97 px, a difference of +0.02 px from the original [−0.07, +0.14]. The central mask improved agreement most at the little and ring fingertips. At the wrist, the effect changed sign between hands. The median increased 5.58 px on the left and decreased 1.79 px on the right. Both camera views agreed on the direction for each hand. For the pooled wrist, the three- and five-instant block intervals were [+0.20, +2.39] and [+0.24, +2.51] px. For the six-point mean, they were [−5.01, −3.76] and [−5.08, −3.79] px.

One possible explanation is that the mask moves the predicted fingers toward a typical pose that happens to agree with this fitted reference. The experiment does not isolate that mechanism. Testing it would require more poses and participants, an explicit comparison to a typical-pose prediction and a separate reference. The current scores measure 2D agreement. They cannot resolve depth order, first contact or human response.

## Outputs

The `results` directory contains crop-level scores (`scores.csv`), the six individual errors for each of the 180 predictions (`landmark_errors.csv`), all three matched contrasts and bootstrap intervals (`bootstrap_summary.csv`), hand and camera breakdowns (`hand_view_summary.csv`) and the figure. In the CSVs, `background_mask` denotes the corner control and `unaltered` denotes the original crop. Hand IDs 0 and 1 mean left and right.

The image source and calibration are documented by [HOT3D](https://facebookresearch.github.io/hot3d/). The pose estimator uses the [MediaPipe Hands](https://arxiv.org/abs/2006.10214) landmark network through the [pinned PyTorch conversion](https://github.com/zmurez/MediaPipePyTorch/tree/65f2549ba35cd61dfd29f402f6c21882a32fabb1).
