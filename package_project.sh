#!/bin/bash

# 项目打包脚本
# 排除debug开头的文件夹

PROJECT_NAME="TempRMOT"
PACKAGE_NAME="${PROJECT_NAME}_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/tmp/${PACKAGE_NAME}"

echo "开始打包项目: ${PROJECT_NAME}"
echo "输出目录: ${OUTPUT_DIR}"

# 创建临时输出目录
mkdir -p "${OUTPUT_DIR}"

# 复制项目文件，排除debug开头的文件夹
rsync -av --exclude='debug*' --exclude="${PACKAGE_NAME}.tar.gz" /home/xjw/TempRMOT/ "${OUTPUT_DIR}/"

# 创建压缩包
cd /tmp
tar -czf "${PACKAGE_NAME}.tar.gz" "${PACKAGE_NAME}/"

echo "项目已打包至: /tmp/${PACKAGE_NAME}.tar.gz"
echo "压缩包大小: $(du -h "/tmp/${PACKAGE_NAME}.tar.gz" | cut -f1)"

# 清理临时目录
rm -rf "${OUTPUT_DIR}"

echo "打包完成！"