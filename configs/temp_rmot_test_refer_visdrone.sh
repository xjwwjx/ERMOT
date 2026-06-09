# ------------------------------------------------------------------------
# Copyright (c) 2021 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
#!/bin/bash

ROOT_PATH=debug
TEST_PATH=$ROOT_PATH/checkpoint0039.pth
TRAIN_PATH=$ROOT_PATH/try
# CHECKPOINT=$TRAIN_PATH/checkpoint0029.pth
CHECKPOINT=debug_batch2_60_4_one_match_Temper_enhance/try/checkpoint0039.pth

DATAPATH_rk2=../datasets/refer-kitti-v2
DATA_TRAIN_rk2=./datasets/data_path/refer-kitti-v2.train

# DATAPATH_rk2=../datasets/VisDrone-MOT/VisDrone2019-MOT-train
# DATA_TRAIN_rk2=./datasets/rvd_data_path/refer-visdrone_train.txt
# 创建输出目录
mkdir -p $TEST_PATH

python3 inference.py \
--meta_arch temp_rmot \
--dataset_file e2e_rmot \
--rmot_path ${DATAPATH_rk2} \
--data_txt_path_train ${DATA_TRAIN_rk2} \
--epoch 200 \
--with_box_refine \
--lr_drop 100 \
--lr 2e-4 \
--lr_backbone 2e-5 \
--batch_size 1 \
--num_queries 300 \
--sample_mode random_interval \
--sample_interval 1 \
--sampler_steps 50 90 150 \
--sampler_lengths 2 3 4 5 \
--update_query_pos \
--merger_dropout 0 \
--dropout 0 \
--random_drop 0.1 \
--fp_ratio 0.3 \
--query_interaction_layer QIM \
--hist_len 8 \
--resume $CHECKPOINT \
--video_ids \
    "0005" \
    "0011" \
    "0013" \
    "0019" \
--output_dir $TEST_PATH >"$TEST_PATH/test_log.txt" & echo $! >"$TEST_PATH/test_pid.txt" \
