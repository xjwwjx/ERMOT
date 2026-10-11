# ERMOT

**Efficient Object-Centric State Updating for Cross-Frame Alignment in Referring Multiple Object Tracking**

[Zhan Su](https://openreview.net/profile?id=~Zhan_Su4), [Junwei Xiong](https://openreview.net/profile?id=~Junwei_Xiong1), [Pengfei Wang](https://openreview.net/profile?id=~Pengfei_Wang7)  
Dalian University of Technology  
Corresponding author: Pengfei Wang ([wangpf@dlut.edu.cn](mailto:wangpf@dlut.edu.cn))

ERMOT uses referring multiple object tracking (RMOT) to study how persistent object states incorporate new observations while retaining correspondence with the same objects. Each state includes query embeddings, spatial references, and object-wise history. ETTL updates object features using current observations and history, QIM prepares retained queries for the next frame, and OMS establishes the main training assignments after temporal refinement.

![ERMOT architecture](artifacts/paper_20261011/figures/architecture.svg)

## Contributions

- Object-centric state updating and propagation for cross-frame object alignment through ETTL, QIM, and OMS.
- Improved tracking on the Refer-KITTI series and a 28.1% reduction in per-epoch training time through language-feature reuse and batched processing.
- A GT-grounded endpoint experiment that connects cross-frame localization and identity consistency to object-state maintenance in object-centric world modeling.

## Results

The V2-trained ERMOT checkpoint is evaluated directly on V1 and V1+ without fine-tuning. All benchmark rows below use object-confidence/referring thresholds of 0.7/0.4. Comparisons should be made within the same split.

| Split | Setting | Method | HOTA | DetA | AssA |
| --- | --- | --- | ---: | ---: | ---: |
| Refer-KITTI V2 | V2 training and testing | TempRMOT | 35.04 | 22.97 | 53.58 |
| Refer-KITTI V2 | V2 training and testing | ERMOT | **36.69** | **25.62** | 52.68 |
| Refer-KITTI V1 | Zero-shot from V2 | TempRMOT | 47.70 | 35.42 | 64.31 |
| Refer-KITTI V1 | Zero-shot from V2 | ERMOT | **50.01** | **38.11** | **65.71** |
| Refer-KITTI V1+ | Zero-shot from V2 | TempRMOT | 46.23 | 33.29 | 64.28 |
| Refer-KITTI V1+ | Zero-shot from V2 | ERMOT | **49.58** | **37.38** | **65.82** |

ERMOT achieves the highest HOTA among the one-stage trackers compared in the current manuscript on V2. Inference runs at 19.11 FPS in the reported setup. Per-epoch training time is 57 minutes for ERMOT at batch size 2, compared with 79 minutes for the baseline at batch size 1; the measured reduction is 28.1%.

### Cross-frame object correspondence

An eligible GT object must appear at both endpoints of a frame gap. Success requires a one-to-one box match at both endpoints (IoU at least 0.5) and the same predicted track ID. Missing detections count as failures; intermediate frames are not evaluated.

![Joint endpoint tracking success](artifacts/paper_20261011/figures/gt_tracking_success.png)

Across the four V2 test videos and all evaluated gaps, ERMOT exceeds the official TempRMOT baseline in this diagnostic. Pooled success is 36.98% versus 28.77% at a one-frame gap and 27.66% versus 21.43% at a 16-frame gap.

The diagnostic uses object-confidence/referring thresholds of 0.7/0.5 and a minimum box area of 100 pixels squared. It assesses localization and identity consistency jointly. The panel axes have different offsets, with a common span of 30 percentage points. These results examine object-state maintenance from observed frames.

## Checkpoints and experiment data

[Download the verified reproduction Release](https://github.com/xjwwjx/ERMOT/releases/tag/paper-artifacts-20261011).

The repository is private; an account with repository access is required to download its Release assets.

| Artifact | Contents |
| --- | --- |
| Thirteen checkpoint files | Main ERMOT, official TempRMOT V2, OMS/QIM variants, and selected layer-count and batch-size experiments |
| `endpoint_predictions_gt.tar.gz` | 6,896 prediction and GT text files for four methods across the canonical V2 expression map |
| `code_and_evaluation_records.tar.gz` | 491 files containing matching implementation snapshots, evaluation results, training records, and scripts |
| `SHA256SUMS` and JSON manifests | Exact sizes, SHA-256 checksums, source paths, and upload verification |
| [Reproduction directory](artifacts/paper_20261011) | Statistics, configurations, plotting code, figures, and environment versions |

Original videos and images are excluded. The approximately 64 GiB per-frame feature dump remains on the experiment machine. Saved prediction boxes and IDs suffice to recompute the endpoint metric; the checkpoints and dump scripts permit regeneration of features.

### Download and verify

Using an authenticated GitHub CLI:

```bash
gh release download paper-artifacts-20261011 --repo xjwwjx/ERMOT \
  --pattern ermot_main.pth --pattern SHA256SUMS --dir checkpoints

(cd checkpoints && sha256sum --check --ignore-missing SHA256SUMS)
```

For the other weights, use the names in the [checkpoint manifest](artifacts/paper_20261011/checkpoints_manifest.json). Each weight must be paired with its matching implementation. The official baseline uses the `temprmot_official` snapshot, and the QIM-attention variant uses `ermot_qim_self_attention`.

The main ERMOT checkpoint is epoch 39. Directory names are historical labels and must not be used to infer completed training epochs. The canonical V2 map contains 862 expression entries; earlier descriptions reporting 861 require reconciliation.

## Reproduction

### Environment and datasets

The recorded inference environment uses Python 3.12.12, PyTorch 2.5.1+cu121, and torchvision 0.20.1+cu121. See [the version record](artifacts/paper_20261011/environment_versions.json) for other installed dependencies.

Follow the [TempRMOT setup instructions](https://github.com/zyn213/TempRMOT) for the vision-language model and Deformable DETR operators. Obtain datasets from the [dataset guide](datasets/README.md), [RMOT](https://github.com/wudongming97/RMOT), and [TempRMOT](https://github.com/zyn213/TempRMOT). RoBERTa and detector initialization weights are separate dependencies and are not bundled in the experiment Release.

### Replot the saved endpoint statistics

Install NumPy and Matplotlib, then run from the repository root:

```bash
python artifacts/paper_20261011/scripts/plot_gt_identity.py --tracking-only
```

This reads `reports/full_v2.json` under the reproduction directory and writes the endpoint figure. It does not require downloading checkpoints or video data.

### Recompute and run model evaluation

Download and extract the prediction and code archives:

```bash
gh release download paper-artifacts-20261011 --repo xjwwjx/ERMOT \
  --pattern endpoint_predictions_gt.tar.gz \
  --pattern code_and_evaluation_records.tar.gz --dir reproduction_downloads

mkdir -p reproduction_outputs reproduction_code
tar -xzf reproduction_downloads/endpoint_predictions_gt.tar.gz -C reproduction_outputs
tar -xzf reproduction_downloads/code_and_evaluation_records.tar.gz -C reproduction_code
```

The archived scripts preserve the original experiment paths. Configure dataset roots, checkpoint locations, output locations, and the appropriate code snapshot before execution. The GT analysis script also supports feature-retrieval diagnostics; use the saved box/ID outputs for the endpoint analysis.

Historical entry points are:

```bash
bash configs/temp_rmot_train_ERMOT.sh
bash configs/temp_rmot_test_ERMOT.sh
bash TrackEval/scripts/evaluate_rmot.sh
```

Run these from the repository root after updating their paths and settings. The test script expects the historical checkpoint layout. The original inference entry point may use internal filtering defaults; exact benchmark reproduction should follow the archived inference/threshold-scan scripts and the 0.7/0.4 protocol rather than assuming CLI thresholds are honored.

## Acknowledgements

This implementation builds on [RMOT](https://github.com/wudongming97/RMOT), [TempRMOT](https://github.com/zyn213/TempRMOT), [MOTR](https://github.com/megvii-research/MOTR), [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR), and [RoBERTa](https://huggingface.co/roberta-base). The architecture diagram uses the Bootstrap Icons snow symbol under its [MIT license](artifacts/paper_20261011/figures/bootstrap_icons_LICENSE.txt).
