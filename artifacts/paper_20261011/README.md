# ERMOT paper reproduction artifacts
This package accompanies ERMOT: Efficient Object-Centric State Updating for Cross-Frame Alignment in Referring Multiple Object Tracking.

## Included
- GT-grounded endpoint analysis report for the canonical V2 expression map.
- State diagnostic reports, execution scripts, and training/evaluation configurations.
- Thirteen exact checkpoint paths, sizes and SHA-256 checksums.

## Large artifacts pending upload
Checkpoint files are stored as private Release assets (uploaded and verified).
Full raw/state dumps remain on the experiment machine and are not included in this small-file commit.
The endpoint_predictions_gt.tar.gz Release asset contains 6896 predict/GT text files. The code_and_evaluation_records.tar.gz asset contains matching implementation snapshots and benchmark/ablation records.
No original videos or images are included. Obtain Refer-KITTI and KITTI data from their original sources.

## Protocol
The endpoint diagnostic uses class/referring thresholds 0.7/0.5, minimum area 100 pixels squared, IoU 0.5, and frame gaps 1/2/4/8/16.
Benchmark results use class/referring thresholds 0.7/0.4.
The canonical V2 map contains 862 expression entries; reconcile this with the 861 count in older benchmark descriptions.
The main ERMOT checkpoint records epoch 39; do not infer the completed training length from its directory name.

## Reproduction notes
Scripts preserve original experiment paths. Replace /home/xjw and the dataset/code paths before use elsewhere.
Select the correct implementation for each checkpoint; the official baseline uses TempRMOT_base_official.
Repository names such as B_noqimsa are legacy labels, not reliable variant definitions.
Use the recorded checksums to identify exact weights.

## Sources
- Refer-KITTI / TransRMOT: https://github.com/wudongming97/RMOT
- TempRMOT: https://github.com/zyn213/TempRMOT
- GitHub Release asset requirements: https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases

## Plot the main endpoint figure
Install matplotlib and numpy in an environment compatible with environment_versions.json.
From this directory run: python scripts/plot_gt_identity.py --tracking-only
The plotted values come from reports/full_v2.json. No feature-state dump is required for this plot.
To recompute endpoint statistics, restore the saved predict/GT archive and adapt paths in the analysis script.
The 64 GiB feature dump is retained on the experiment machine; its files can be regenerated using the recorded checkpoints and dump scripts.

## Release
https://github.com/xjwwjx/ERMOT/releases/tag/paper-artifacts-20261011
This remains a private repository; no visibility change was made.
All thirteen checkpoint files and both data/code archives passed size and SHA256 verification against the GitHub asset metadata.
