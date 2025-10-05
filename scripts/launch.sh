#!/bin/bash

export DATA_DIR
export CKPT_DIR
export NSIGHT_LOG_DIR
export NSIGHT_FILE_NAME
export MODE
export LOCAL_GPU_IDS
export NUM_GPUS

###########################################################################
# Problem 0: Generate Nsight log
# Find the correct way to generate Nsight log.
###########################################################################

# Scaffold
# Nsight Systems 로그 디렉터리 생성
mkdir -p "$NSIGHT_LOG_DIR"

# Nsight Systems로 프로파일링하여 로그 생성
CUDA_VISIBLE_DEVICES=$LOCAL_GPU_IDS nsys profile \
    --force-overwrite=true \
    -o "$NSIGHT_LOG_DIR/$NSIGHT_FILE_NAME" \
    --trace=cuda,nvtx,osrt \
    python train_cifar.py \
    --num_gpu=$NUM_GPUS \
    --data="$DATA_DIR" \
    --ckpt="$CKPT_DIR" \
    --mode="$MODE" \
    --save_ckpt