# TempRMOT 项目环境配置完成

## ✅ 环境状态

**配置完成时间**: 2026-03-12  
**环境名称**: TempRMOT  
**Python 版本**: 3.12  
**PyTorch 版本**: 2.5.1+cu121  
**Transformers 版本**: 4.57.3  
**GPU**: NVIDIA GeForce RTX 4090 D (WSL2)  
**CUDA**: 可用

## 📦 已安装的核心依赖

- PyTorch 2.5.1+cu121
- Torchvision 0.20.1+cu121
- Transformers 4.57.3
- CUDA 扩展 (MultiScaleDeformableAttention)
- pycocotools, cython, sentencepiece, tiktoken
- 以及其他所有必需依赖

## 🚀 使用方法

### 激活环境
```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate TempRMOT
```

### 运行训练
```bash
sh ./configs/temp_rmot_train_refer_visdrone.sh
```

### 运行推理
```bash
python inference.py --config_file configs/your_config.py
```

## 📝 环境配置说明

### 1. Conda 环境
- 环境名：TempRMOT
- Python: 3.12
- 位置：/home/ad/.conda/envs/TempRMOT

### 2. CUDA 配置 (WSL2)
- 系统 CUDA: 12.6
- PyTorch CUDA: 12.1
- GPU 驱动：560.94

### 3. RoBERTa 模型
- 位置：./roberta-base
- 包含完整的 tokenizer 和模型文件

## ✅ 已解决的问题

1. ✅ CUDA 扩展编译 (PyTorch 2.5 兼容性修复)
2. ✅ Tokenizer 依赖 (sentencepiece, tiktoken)
3. ✅ RoBERTa 模型下载和加载
4. ✅ 导入错误修复
5. ✅ 依赖库安装

## 📚 项目结构

```
TempRMOT/
├── configs/           # 配置文件
├── datasets/          # 数据集处理
├── models/            # 模型定义
│   ├── ops/          # CUDA 扩展
│   └── transrmot_pro.py
├── util/              # 工具函数
├── main.py            # 主训练脚本
├── inference.py       # 推理脚本
├── engine.py          # 训练引擎
└── requirements.txt   # 依赖列表
```

## 🎯 训练提示

- 确保数据集已准备好
- 检查配置文件中的路径设置
- 使用 tensorboard 监控训练过程
- 定期保存 checkpoint

---

**状态**: ✅ 环境已就绪，可以开始训练
