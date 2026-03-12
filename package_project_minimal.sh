#!/bin/bash

# 项目打包脚本 - 只包含核心项目文件
PROJECT_NAME="TempRMOT"
PACKAGE_NAME="${PROJECT_NAME}_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/tmp/${PACKAGE_NAME}"

echo "开始打包项目: ${PROJECT_NAME}"
echo "输出目录: ${OUTPUT_DIR}"

# 创建临时输出目录
mkdir -p "${OUTPUT_DIR}"

# 复制项目核心文件，排除debug文件夹、大型数据目录和其他不需要的文件
rsync -av \
  --exclude='debug*' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.git' \
  --exclude='exp_rvs' \
  --exclude='*.pth' \
  --exclude='*.pt' \
  --exclude='*.ckpt' \
  --exclude='*.log' \
  --exclude='*.txt' \
  --exclude='*.json' \
  --exclude='*.csv' \
  --exclude='*.xml' \
  --exclude='*.jpg' \
  --exclude='*.png' \
  --exclude='*.jpeg' \
  --exclude='*.bmp' \
  --exclude='*.tiff' \
  --exclude='*.zip' \
  --exclude='*.tar.gz' \
  --exclude='*.tar' \
  --exclude='*.rar' \
  --exclude='*.gz' \
  --exclude='*.xz' \
  --exclude='*.bz2' \
  --exclude='*.zst' \
  --exclude='*/data/*' \
  --exclude='*/images/*' \
  --exclude='*/videos/*' \
  --exclude='*/results/*' \
  --exclude='*/logs/*' \
  --exclude='*/weights/*' \
  --exclude='*/checkpoints/*' \
  --exclude='*/output/*' \
  --exclude='*/runs/*' \
  --exclude='*/wandb/*' \
  --exclude='*/.ipynb_checkpoints/*' \
  --exclude='*/.vscode/*' \
  --exclude='*/.idea/*' \
  --exclude='*/build/*' \
  --exclude='*/dist/*' \
  --exclude='*.egg-info' \
  /home/xjw/TempRMOT/ "${OUTPUT_DIR}/"

# 创建压缩包
cd /tmp
tar -czf "${PACKAGE_NAME}.tar.gz" "${PACKAGE_NAME}/"

echo "项目已打包至: /tmp/${PACKAGE_NAME}.tar.gz"
echo "压缩包大小: $(du -h "/tmp/${PACKAGE_NAME}.tar.gz" | cut -f1)"

# 清理临时目录
rm -rf "${OUTPUT_DIR}"

echo "打包完成！"