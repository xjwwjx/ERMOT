<div align="center">
<h1>
<b>
ERMOT: An Efficient and Stronger Baseline for Referring Multiple Object Tracking</b>
</h1>
</div>

<p align="center"><img src="./figs/arch.png" width="800"/></p>



**Abstract.**
Referring multi-object tracking (RMOT) aims at detecting and tracking multiple objects following human instruction represented by a natural language expression. Current one-stage Referring-by-Tracking (RBT) models fail to thoroughly analyze the core differences between open-vocabulary detection (OVD) and RMOT. Furthermore, existing training architecture generally adopts the multi-GPU single-batch training paradigm, which severely wastes VRAM resources and leads to low training efficiency. To address these issues, we propose Efficient RMOT (ERMOT). First, we introduce the Efficient Temporal Transformer Layer (ETTL), a  efficient module tailored for the RMOT task. Combined with the efficient One Match Strategy (OMS), it significantly enhances the prediction quality of models with negligible loss in model efficiency. Second, we implement a series of optimizations to the existing training architecture to support single-GPU multi-batch training paradigm, thereby better utilizing the massive VRAM capacity of the modern GPU. With the batch size of 2, empirical tests on a single GeForce RTX 4090D GPU demonstrate that our ERMOT improves training efficiency by approximately 23\% compared to the baseline framework. Ultimately, ERMOT achieves the state-of-the-art performance among single-stage RBT models in Refer-KITTI V2 while surpassing other models in training efficiency.


## Getting Started
### Installation

The basic environment setup is on top of [TempRMOT](https://github.com/zyn213/TempRMOT).

### Environment
The key dependencies of ERMOT are listed below:
```bash 
- Python 3.12+
- PyTorch 2.5+
- CUDA 12.1+
- torchvision 0.20+
- transformers 4.57+
- sentencepiece
- tiktoken
- pycocotools
- motmetrics
- OpenCV
- tensorboardX
```

### Dataset
Please refer to the [guide](datasets/README.md) for downloading and organization.

### Training
You can download COCO pretrained weights from [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR) ''+ iterative bounding box refinement''.
You can download the RoBERTa weights from [Hugging Face](https://huggingface.co/roberta-base/tree/main) for local using.

Then training ERMOT for Refer-KITTI-V2 as following:
```bash 
sh configs/temp_rmot_train_ERMOT.sh
```

### Testing
For testing on Refer-KITTI-V2, you can run:
```bash
sh configs/temp_rmot_test_ERMOT.sh
```

You can get the main results by runing the evaluation part.
```bash
cd TrackEval/script
sh evaluate_rmot.sh
```

## Main Results

### Ref-KITTI-V2
Comparison with state-of-the-art methods on Refer-KITTI v2. **Bold** indicates the best results.

| Method | E2E | HOTA↑ | DetA↑ | AssA↑ | DetRe↑ | DetPr↑ | AssRe↑ | AssPr↑ | LocA↑ | FPS↑ |
|:------:|:---:|:-----:|:-----:|:-----:|:------:|:------:|:------:|:------:|:-----:|:----:|
| FairMOT (ICCV21) | ✗ | 22.53 | 15.80 | 32.82 | 20.60 | 37.03 | 36.21 | 71.94 | 78.28 | -- |
| ByteTrack (ECCV22) | ✗ | 24.59 | 16.78 | 36.63 | 22.60 | 36.18 | 41.00 | 69.63 | 78.00 | -- |
| iKUN (CVPR24) | ✗ | 10.32 | 2.17 | 49.77 | 2.36 | 19.75 | 58.48 | 68.64 | -- | -- |
| ReferGPT (CVPR25) | ✗ | 30.12 | 15.69 | **59.02** | 21.55 | 34.41 | **74.59** | 68.20 | 79.76 | -- |
| TransRMOT (CVPR23) | ✓ | 31.00 | 19.40 | 49.68 | 36.41 | 28.97 | 54.59 | 82.29 | 89.82 | -- |
| TempRMOT (arXiv24) | ✓ | 35.04 | 22.97 | 53.58 | 34.23 | 40.41 | 59.50 | 81.29 | 90.07 | 17.62 |
| CDRMT (InfFus25) | ✓ | 31.99 | 20.37 | 50.35 | 26.40 | **46.26** | 53.40 | **85.90** | 90.36 | -- |
| CGATracker (TCSVT25) | ✓ | 33.19 | 22.04 | 50.15 | 38.00 | 33.88 | 54.73 | 84.90 | -- | -- |
| DKGTrack (ICCV25) | ✓ | 35.26 | 23.04 | 54.13 | 37.81 | 36.88 | 60.73 | 83.85 | **91.65** | -- |
| SKTrack (TMM25) | ✓ | 35.29 | 23.87 | 52.35 | 39.97 | 36.48 | 57.45 | 84.23 | 88.89 | -- |
| HFF-Tracker (AAAI25) | ✓ | 36.18 | 24.64 | 53.27 | 36.86 | 41.83 | 59.42 | 81.40 | 89.77 | -- |
| HETrack (AAAI26) | ✓ | 35.40 | 25.56 | 49.18 | 41.16 | 39.53 | 53.50 | 85.51 | 89.80 | -- |
| TellTrack (ICASSP26) | ✓ | 36.48 | **26.75** | 49.72 | **49.30** | 36.89 | 57.69 | 78.49 | 91.18 | 15.08 |
| **ERMOT (Ours)** | ✓ | **36.69** | 25.62 | 52.68 | 42.11 | 38.89 | 58.56 | 82.83 | 90.22 | **19.11** |


## Checkpoints
We provide the following pretrained checkpoints for ERMOT:

| **Model** | **Dataset** | **URL** |
|:---------:|:-----------:|:-------:|
| ERMOT     | Refer-KITTI-V2 | [checkpoint](https://pan.quark.cn/s/78fa8b49db9f?pwd=CZNs) |

## Acknowledgements
We thank the authors that open the following projects. 
- [RMOT](https://github.com/wudongming97/RMOT)
- [MOTR](https://github.com/megvii-research/MOTR)
- [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR)
- [RoBERTa](https://huggingface.co/roberta-base/tree/main)
- [TempRMOT](https://github.com/zyn213/TempRMOT)







