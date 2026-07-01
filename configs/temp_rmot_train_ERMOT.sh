PRETRAIN=./r50_deformable_detr_plus_iterative_bbox_refinement-checkpoint.pth
# PRETRAIN=./debug_batch2_30_4_one_match_Temper_enhance_refer-kittiv1/try/checkpoint0019.pth
EXP_DIR=try
OUT='debug'
TRAIN_LOG_FILE="$OUT/${EXP_DIR}/train_log.txt"
PID_FILE="$OUT/${EXP_DIR}/train_pid.txt"
DATAPATH_rk2=../datasets/refer-kitti-v2
DATA_TRAIN_rk2=./datasets/data_path/refer-kitti-v2.train

# DATAPATH_rk2=../datasets/VisDrone-MOT/VisDrone2019-MOT-train
# DATA_TRAIN_rk2=./datasets/rvd_data_path/refer-visdrone_train.txt
mkdir -p "$OUT/${EXP_DIR}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 main.py \
   --meta_arch temp_rmot \
   --use_checkpoint \
   --rmot_path ${DATAPATH_rk2} \
   --dataset_file e2e_rmot \
   --epoch 30 \
   --with_box_refine \
   --lr_drop 20 \
   --lr 1e-4 \
   --lr_backbone 1e-5 \
   --pretrained ${PRETRAIN}\
   --output_dir ./$OUT/${EXP_DIR} \
   --save_dir ./$OUT/${EXP_DIR} \
   --batch_size 2 \
   --num_queries 300 \
   --sample_mode random_interval \
   --sample_interval 1 \
   --sampler_steps 10 \
   --sampler_lengths 4 4 \
   --update_query_pos \
   --merger_dropout 0 \
   --dropout 0 \
   --random_drop 0.1 \
   --fp_ratio 0.3 \
   --num_workers 4 \
   --query_interaction_layer QIM \
   --data_txt_path_train ${DATA_TRAIN_rk2} \
   --hist_len 4 \
   --refer_loss_coef 2 \
   >"$TRAIN_LOG_FILE" & echo $! >"$PID_FILE"


