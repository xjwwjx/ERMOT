EXP_DIR=try
OUT='debug'
TRAIN_LOG_FILE="$OUT/${EXP_DIR}/train_log.txt"
PID_FILE="$OUT/${EXP_DIR}/train_pid.txt"
PRETRAIN=./r50_deformable_detr_plus_iterative_bbox_refinement-checkpoint.pth
DATAPATH_rk2=../datasets/refer-kitti-v2
DATA_TRAIN_rk2=./datasets/data_path/refer-kitti-v2.train

# DATAPATH_rk2=../datasets/VisDrone-MOT/VisDrone2019-MOT-train
# DATA_TRAIN_rk2=./datasets/rvd_data_path/refer-visdrone_train.txt
mkdir -p "$OUT/${EXP_DIR}"

python3 main.py \
   --meta_arch temp_rmot \
   --pretrained ${PRETRAIN} \
   --dataset_file e2e_rmot \
   --rmot_path ${DATAPATH_rk2} \
   --data_txt_path_train ${DATA_TRAIN_rk2} \
   --epoch 30 \
   --with_box_refine \
   --training \
   --lr_drop 20 \
   --lr 1e-4 \
   --lr_backbone 1e-5 \
   --output_dir ./$OUT/${EXP_DIR} \
   --save_dir ./$OUT/${EXP_DIR} \
   --batch_size 2 \
   --sample_mode random_interval \
   --sample_interval 1 \
   --sampler_steps 10 \
   --sampler_lengths 4 4 \
   --update_query_pos \
   --merger_dropout 0 \
   --dropout 0 \
   --random_drop 0.1 \
   --fp_ratio 0.3 \
   --query_interaction_layer QIM \
   --hist_len 8 \
   --use_checkpoint \
   --num_feature_levels 4 \
   --enc_layers 6 \
   --dec_layers 6 \
   --hidden_dim 256 \
   --dim_feedforward 1024 \
   --nheads 8 \
   --num_queries 300 \
   --dec_n_points 4 \
   --enc_n_points 4 \
   --cj \
   >"$TRAIN_LOG_FILE" 2>&1 & echo $! >"$PID_FILE"
