#!/bin/bash

# =======================
#  Usage:
#      bash run.sh train resnet20
#      bash run.sh test lenet
# =======================

ACTION=$1       # train / test
MODEL=$2        # resnet20 / lenet / dinn30 等等
DATA_ROOT="/home/wangtianyu/dataset"

if [[ -z "$ACTION" || -z "$MODEL" ]]; then
    echo "Usage: bash run.sh [train|test] [resnet20|lenet|...]"
    exit 1
fi

# -----------------------
# Model configuration
# -----------------------

if [[ "$MODEL" == "resnet20" ]]; then
    DATASET="CIFAR10"
    MODEL_PATH="cifar10/resnet20.py"
    MODEL_NAME="ResNet20"
    MEAN="0.4914 0.4822 0.4465"
    STD="0.2023 0.1994 0.2010"
    EXTRA_ARGS="--augmentation"

elif [[ "$MODEL" == "lenet" ]]; then
    DATASET="MNIST"
    MODEL_PATH="mnist/lenet.py"
    MODEL_NAME="LeNet"
    MEAN="0.1307"
    STD="0.3081"
    EXTRA_ARGS=""

elif [[ "$MODEL" == "dinn30" ]]; then
    DATASET="MNIST"
    MODEL_PATH="mnist/dinn-30n.py"
    MODEL_NAME="DINN_30Neuron"
    MEAN="0.1307"
    STD="0.3081"
    EXTRA_ARGS=""

else
    echo "Unknown model: $MODEL"
    exit 1
fi

# -----------------------
# TRAIN
# -----------------------
if [[ "$ACTION" == "train" ]]; then

echo ">>> Training $MODEL_NAME on $DATASET"

python train.py \
    --dataset $DATASET \
    --data-path $DATA_ROOT \
    --model-path $MODEL_PATH \
    --model-name $MODEL_NAME \
    --epochs 200 \
    --batch-size 128 \
    --lr 0.1 \
    --optimizer sgd \
    --scheduler multistep \
    --milestones 60,120,160 \
    --mean $MEAN \
    --std $STD \
    $EXTRA_ARGS

exit 0
fi

# -----------------------
# TEST
# -----------------------
if [[ "$ACTION" == "test" ]]; then

CHECKPOINT_DIR="/home/wangtianyu/ann/output/${MODEL_NAME}_*/best.pth"
CHECKPOINT=$(ls -t $CHECKPOINT_DIR 2>/dev/null | head -n 1)

if [[ ! -f "$CHECKPOINT" ]]; then
    echo "Error: checkpoint not found in $CHECKPOINT_DIR"
    exit 1
fi

echo ">>> Testing $MODEL_NAME with checkpoint:"
echo "    $CHECKPOINT"

python test.py \
    --dataset $DATASET \
    --data-path $DATA_ROOT \
    --num-classes 10 \
    --model-path $MODEL_PATH \
    --model-name $MODEL_NAME \
    --batch-size 128 \
    --mean $MEAN \
    --std $STD \
    --checkpoint "$CHECKPOINT"

exit 0
fi

# -----------------------
echo "Unknown action: $ACTION"
exit 1
