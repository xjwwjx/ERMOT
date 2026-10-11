# ERMOT paper reproduction artifacts
This package accompanies ERMOT: Efficient Object-Centric State Updating for Cross-Frame Alignment in Referring Multiple Object Tracking.

## Included
- GT-grounded endpoint analysis report for the canonical V2 expression map.
- State diagnostic reports, execution scripts, and training/evaluation configurations.
- Four exact checkpoint paths, sizes and SHA-256 checksums.

## Large artifacts pending upload
Checkpoint files are not stored in ordinary Git. They require private Release assets or Git LFS.
Full raw/state dumps remain on the experiment machine and are not included in this small-file commit.
Filtered prediction files and remaining benchmark/ablation results still need a separate curated package.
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
