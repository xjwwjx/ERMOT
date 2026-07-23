<div align="center">
<h1>
<b>
ERMOT: An Efficient Tracker with Simplified Cross-Frame Information Extraction for Referring Multiple Object Tracking</b>
</h1>
</div>

<p align="center"><img src="./figs/arch.png" width="800"/></p>



**Abstract.**
Referring Multiple Object Tracking (RMOT) aims to detect and track multiple objects in response to human instructions expressed in natural language. Current RMOT research works face two primary issues: 1) They allocate a significant amount of computational resources to multimodal information interactions and fusion, similar to other multimodal visual tasks, thereby overlooking the unique characteristics of the RMOT task itself—namely, the model's cross-frame tracking capability, which ultimately leads to an imbalance between detection and tracking performance. 2) The redundant invocation of the language model causes significant resource waste, while the current training framework's inability to effectively leverage GPU memory for training efficiency. To address these issues, we propose ERMOT, an Efficient Tracker with Simplified Cross-Frame Information Extraction for Referring Multiple Object Tracking. First, to simplify cross-frame information extraction, we introduce the Efficient Temporal Transformer Layers (ETTL), an efficient module tailored for the RMOT task. When combined with the proposed One Match Strategy (OMS), it significantly enhances model prediction quality with negligible loss in efficiency. Second, we performed a series of optimizations to the strategies and workflows of the existing training framework, resulting in greater computational efficiency and improved VRAM utilization. Empirical experiments show that our ERMOT improves training efficiency by approximately 23% over the Baseline. Ultimately, ERMOT achieves the state-of-the-art performance among one-stage RBT models in Refer-KITTI V2 while surpassing other models in training efficiency. Due to its simplicity and extensibility, ERMOT can serve as a new baseline to facilitate further development in this field.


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







