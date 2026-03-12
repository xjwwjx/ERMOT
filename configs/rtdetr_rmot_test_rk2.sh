ROOT_PATH=debug
TEST_PATH=$ROOT_PATH/test_try
TRAIN_PATH=$ROOT_PATH/try
CHECKPOINT=$TRAIN_PATH/checkpoint.pth
# 创建输出目录
mkdir -p $TEST_PATH

python3 inference.py \
--meta_arch temp_rmot_rtdetr \
--dataset_file e2e_rvs \
--rmot_path ../datasets/VisDrone-MOT/VisDrone2019-MOT-train \
--data_txt_path_train ./datasets/rvd_data_path/refer-visdrone_test.txt \
--epoch 200 \
--with_box_refine \
--lr_drop 100 \
--lr 2e-4 \
--lr_backbone 2e-5 \
--batch_size 1 \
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
--num_feature_levels 3 \
--enc_layers 1 \
--dec_layers 6 \
--hidden_dim 256 \
--dim_feedforward 1024 \
--nheads 8 \
--num_queries 300 \
--video_ids \
    "uav0000013_01073_v" \
    "uav0000072_06432_v" \
    "uav0000126_00001_v" \
    "uav0000239_12336_v" \
    "uav0000266_04830_v" \
    "uav0000278_00001_v" \
    "uav0000289_06922_v" \
    "uav0000308_01380_v" \
--output_dir $TEST_PATH >"$TEST_PATH/test_log.txt" 2>&1 & echo $! >"$TEST_PATH/test_pid.txt"
