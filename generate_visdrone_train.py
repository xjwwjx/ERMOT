#!/usr/bin/env python3
import os
import glob

# 配置参数
visdrone_seq_root = "/home/xjw/datasets/VisDrone-MOT/VisDrone2019-MOT-train/sequences"
output_file = "datasets/rvd_data_path/refer-visdrone_train.txt"

train_video_list = [
    "uav0000013_00000_v",
    "uav0000013_01392_v",
    "uav0000020_00406_v",
    "uav0000072_05448_v",
    "uav0000076_00720_v",
    "uav0000079_00480_v",
    "uav0000124_00944_v",
    "uav0000138_00000_v",
    "uav0000140_01590_v",
    "uav0000143_02250_v",
    "uav0000145_00000_v",
    "uav0000150_02310_v",
    "uav0000222_03150_v",
    "uav0000239_03720_v",
    "uav0000244_01440_v",
    "uav0000264_02760_v",
    "uav0000270_00001_v",
    "uav0000273_00001_v",
    "uav0000279_00001_v",
    "uav0000289_00001_v",
    "uav0000295_02300_v",
    "uav0000307_00000_v",
    "uav0000309_00000_v",
    "uav0000323_01173_v",
    "uav0000342_04692_v",
    "uav0000352_05980_v",
    "uav0000360_00001_v",
    "uav0000361_02323_v",
    "uav0000363_00001_v",
    "uav0000366_00001_v",
]

def generate_visdrone_train_file():
    """生成 VisDrone 训练集文件，格式仿照 refer-kitti.train.txt"""
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)    
    # 只处理 train_video_list 中的序列
    valid_sequences = train_video_list
    
    print(f"将处理 {len(valid_sequences)} 个训练视频序列")
    
    # 收集所有图片路径
    image_paths = []
    
    for seq_name in valid_sequences:
        seq_path = os.path.join(visdrone_seq_root, seq_name)
        
        # 检查序列是否存在
        if not os.path.exists(seq_path):
            print(f"警告: 序列 {seq_name} 不存在，跳过")
            continue
        
        # 获取序列中的所有图片文件
        image_files = sorted([f for f in os.listdir(seq_path) if f.endswith('.jpg')])
        
        for img_file in image_files:
            # 生成路径格式：sequences/[序列名]/[图片文件名]
            # 去掉重复的根目录部分，因为ROOT_PATH已经包含了VisDrone-MOT/VisDrone2019-MOT-train
            path = f"sequences/{seq_name}/{img_file}"
            image_paths.append(path)
        
        print(f"序列 {seq_name}: 添加了 {len(image_files)} 张图片")
    
    print(f"总共生成 {len(image_paths)} 个图片路径")
    
    # 写入文件
    with open(output_file, 'w') as f:
        for path in image_paths:
            f.write(path + '\n')
    
    print(f"文件已生成: {output_file}")
    
    return len(image_paths)

if __name__ == "__main__":
    count = generate_visdrone_train_file()
    print(f"成功生成 {count} 个图片路径到 {output_file}")