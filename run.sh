# python train.py \
#     --dataset MNIST \
#     --data-path /home/wangtianyu/dataset \
#     --model-path mnist/dinn-30n.py \
#     --model-name DINN_30Neuron \
#     --epochs 200 \
#     --batch-size 128 \
#     --lr 0.1 \
#     --optimizer sgd \
#     --scheduler multistep \
#     --milestones 60,120,160 \
#     --mean "0.1307" \
#     --std "0.3081"

# python train.py \
#     --dataset MNIST \
#     --data-path /home/wangtianyu/dataset \
#     --model-path mnist/lenet.py \
#     --model-name LeNet \
#     --epochs 200 \
#     --batch-size 128 \
#     --lr 0.1 \
#     --optimizer sgd \
#     --scheduler multistep \
#     --milestones 60,120,160 \
#     --mean "0.1307" \
#     --std "0.3081"

python test.py \
    --dataset MNIST \
    --data-path /home/wangtianyu/dataset \
    --num-classes 10 \
    --model-path mnist/lenet.py \
    --model-name LeNet \
    --batch-size 128 \
    --mean "0.1307" \
    --std "0.3081" \
    --checkpoint "/home/wangtianyu/ann/output/LeNet_2511211035/best.pth"