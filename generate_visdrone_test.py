#!/usr/bin/env python3
import os

# 配置参数
visdrone_seq_root = "/home/xjw/datasets/VisDrone-MOT/VisDrone2019-MOT-train/sequences"
output_file = "datasets/rvd_data_path/refer-visdrone_test.txt"

test_video_list = [
    "uav0000013_01073_v",
    "uav0000072_06432_v",
    "uav0000126_00001_v",
    "uav0000239_12336_v",
    "uav0000266_04830_v",
    "uav0000278_00001_v",
    "uav0000289_06922_v",
    "uav0000308_01380_v",
]

def generate_visdrone_test_file():
    """生成 VisDrone 测试集文件，格式仿照 refer-visdrone_train.txt"""
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    print(f"测试集序列: {test_video_list}")
    
    # 收集所有图片路径
    image_paths = []
    
    for seq_name in test_video_list:
        seq_path = os.path.join(visdrone_seq_root, seq_name)
        
        # 假设每个序列有100张图片（根据训练文件的模式）
        # 在实际应用中，应该检查目录中的实际文件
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
    count = generate_visdrone_test_file()
    print(f"成功生成 {count} 个图片路径到 {output_file}")