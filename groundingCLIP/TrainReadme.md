# For Multi GPU training
bash tools/dist_train.sh configs/groundingCLIP/swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200.py 4

# For Single GPU training
python tools/train.py configs/groundingCLIP/swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200.py