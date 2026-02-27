# This file is used to configure the training parameters for each task

# =============================== MedicalPretrain ===============================

class Config_MedicalPretrain:

    data_path = "/scratch/xl5874/TransUNet/data/MEDICAL_SAM_PRETRAIN_SAMUS/"

    save_path = "./checkpoints/MedicalPretrain/"
    result_path = "./result/MedicalPretrain/"
    tensorboard_path = "./tensorboard/MedicalPretrain/"

    load_path = None
    save_path_code = "_"

    workers = 1
    epochs = 200
    batch_size = 8
    learning_rate = 0.0005
    momentum = 0.9
    classes = 2
    img_size = 256

    train_split = "train"
    val_split = "val"
    test_split = "val"

    crop = None
    eval_freq = 1
    save_freq = 2000

    device = "cuda"
    cuda = "on"
    gray = "yes"
    img_channel = 1
    eval_mode = "mask_slice"

    pre_trained = False
    mode = "train"
    visual = False
    modelname = "AutoSAMUS"


# =============================== AllBreast ===============================

class Config_AllBreast:

    data_path = "./SAMUS_DATA/"
    save_path = "./checkpoints/AllBreast/"
    result_path = "./result/AllBreast/"
    tensorboard_path = "./tensorboard/AllBreast/"
    load_path = "./checkpoints/samus_pretrained.pth"
    save_path_code = "_"

    workers = 1
    epochs = 400
    batch_size = 8
    learning_rate = 0.0005
    momentum = 0.9
    classes = 2
    img_size = 256

    train_split = "train-AllBreast"
    val_split = "val-AllBreast"
    test_split = "val-AllBreast"

    crop = None
    eval_freq = 1
    save_freq = 2000

    device = "cuda"
    cuda = "on"
    gray = "yes"
    img_channel = 1
    eval_mode = "mask_slice"

    pre_trained = False
    mode = "train"
    visual = False
    modelname = "AutoSAMUS"


# =============================== US30K ===============================

class Config_US30K:

    data_path = "/scratch/xl5874/US30K/US30K/"

    save_path = "./checkpoints/US30K/"
    result_path = "./result/US30K/"
    tensorboard_path = "./tensorboard/US30K/"

    load_path = None
    save_path_code = "_"

    workers = 2
    epochs = 200
    batch_size = 8
    learning_rate = 0.0005
    momentum = 0.9
    classes = 2
    img_size = 256

    train_split = "train"
    val_split = "val"
    test_split = "test"

    crop = None
    eval_freq = 1
    save_freq = 2000

    device = "cuda"
    cuda = "on"
    gray = "yes"
    img_channel = 1
    eval_mode = "mask_slice"

    pre_trained = False
    mode = "train"
    visual = False
    modelname = "AutoSAMUS"


# =============================== get_config ===============================

def get_config(task="MedicalPretrain"):

    if task == "MedicalPretrain":
        return Config_MedicalPretrain()

    if task == "AllBreast":
        return Config_AllBreast()

    if task == "US30K":
        return Config_US30K()

    raise ValueError("We do not have the related dataset, please choose another task.")

