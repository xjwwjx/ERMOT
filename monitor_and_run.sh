#!/bin/bash

# 进程ID
PID=3140906

# 要运行的脚本路径
SCRIPT_PATH="/home/xjw/TempRMOT/configs/temp_rmot_test_refer_visdrone.sh"

echo "监控进程 $PID..."

# 持续检查进程是否存在
while kill -0 $PID 2>/dev/null; do
    sleep 5  # 每5秒检查一次
    echo "进程 $PID 仍在运行..."
done

echo "进程 $PID 已结束，正在运行 $SCRIPT_PATH..."

# 确保脚本具有执行权限
chmod +x "$SCRIPT_PATH"

# 运行脚本
"$SCRIPT_PATH"

echo "脚本执行完成。"