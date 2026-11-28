# AutoSAMUS UDA

> Unsupervised domain adaptation for **breast ultrasound segmentation**, combining a TransUNet student, an EMA teacher, and a prompt free Segment Anything model (AutoSAMUS) as a pseudo label source.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/Task-Medical%20Image%20Segmentation-0A9EDC?style=flat-square)
![Domain](https://img.shields.io/badge/Domain-Breast%20Ultrasound-ff69b4?style=flat-square)

## Overview

Segmentation models trained on one ultrasound dataset often fail on another because scanners, hospitals and imaging settings differ. This repo adapts a model trained on a **labeled source dataset** to an **unlabeled target dataset** without any target labels.

The training loop in `train.py` brings together several ideas:

| Component | What it does | Key flags |
| :--- | :--- | :--- |
| **Mean teacher** | An EMA copy of the student gives stable predictions on target images | `--ema_momentum` |
| **AutoSAMUS pseudo labels** | A prompt free SAM model for ultrasound produces confidence filtered masks on target images | `--pseudo_autosamus_enable`, `--autosamus_ckpt`, `--pseudo_conf_thr` |
| **Fourier Domain Adaptation** | Swaps low frequency amplitude between source and target so source images look like target images | `--enable_fda`, `--fda_band_high`, `--fda_prob` |
| **Frequency noise augmentation** | Randomly perturbs mid and high frequency bands to improve robustness | `--enable_freq_noise`, `--freq_noise_std` |
| **DLaST module** | Disentangles anatomy (content) from style, with spatial and frequency views fused by cross attention | `--enable_dlast`, `--dlast_content_dim`, `--dlast_style_dim` |
| **Signed distance head** | A dual task head that regresses a signed distance map for sharper boundaries | `--lambda_sdf` |
| **Adversarial alignment** | Gradient reversal with image level and output level discriminators | `--lambda_adv_img`, `--lambda_adv_out` |
| **Edge and reconstruction losses** | Sobel edge alignment and an image reconstruction head | `--lambda_edge`, `--lambda_rec` |

## Datasets

Experiments use five public breast ultrasound datasets: **BUSI, BUSBRA, BUS, BUS_UC, BUS_UCLM**. Please download them from their original sources and follow each dataset's license.

Each domain folder passed to `--source_root` or `--target_root` should look like this:

```
<domain_root>/
├── images/          # ultrasound images
├── masks/           # binary masks (only needed for the source domain and evaluation)
└── lists/
    ├── train.txt    # one image file name per line
    └── val.txt
```

## Installation

```bash
git clone https://github.com/eve123xy/autosamus-uda.git
cd autosamus-uda

conda create -n autosamus python=3.9 -y
conda activate autosamus

# install PyTorch first, for example CUDA 11.8:
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

**Pretrained weights**

* TransUNet ImageNet weights `R50+ViT-B_16.npz`, from the [TransUNet repo](https://github.com/Beckschen/TransUNet)
* SAMUS / AutoSAMUS checkpoint, from the [SAMUS repo](https://github.com/xianlin7/SAMUS)

## Training

**Source only baseline**

```bash
python train.py \
    --source_root data/BUSI \
    --target_root data/BUSBRA \
    --pretrained_path weights/R50+ViT-B_16.npz \
    --output_dir runs/busi_to_busbra_baseline
```

**Full adaptation**

```bash
python train.py \
    --source_root data/BUSI \
    --target_root data/BUSBRA \
    --pretrained_path weights/R50+ViT-B_16.npz \
    --output_dir runs/busi_to_busbra_full \
    --pseudo_autosamus_enable --autosamus_ckpt weights/autosamus.pth \
    --enable_fda --enable_freq_noise --enable_dlast \
    --use_amp
```

Run `python train.py --help` to see every option, including all loss weights.

**Evaluation metrics:** Dice, IoU, precision, recall, specificity and accuracy on the target validation split, reported every `--eval_every` steps.

## Repository Structure

```
.
├── train.py               # main UDA training script
├── dlast_models.py        # DLaST content and style disentanglement module
├── fda.py                 # Fourier Domain Adaptation utilities
├── losses.py              # segmentation losses
├── datasets/              # dataset loaders
├── networks/              # TransUNet (ViT + ResNet hybrid) backbone
├── models/                # SAM, SAMUS and AutoSAMUS model code
├── utils/                 # config, metrics, evaluation, visualization
└── requirements.txt
```

## Acknowledgements

This project builds on the following open source work. Their code keeps its original licenses.

* [Segment Anything](https://github.com/facebookresearch/segment-anything) by Meta AI
* [SAMUS](https://github.com/xianlin7/SAMUS) by Lin et al.
* [TransUNet](https://github.com/Beckschen/TransUNet) by Chen et al.
* [FDA: Fourier Domain Adaptation](https://github.com/YanchaoYang/FDA) by Yang and Soatto

## Author

**Eve Li**, New York University · [GitHub](https://github.com/eve123xy) · [Website](https://eve123xy.github.io/eveli-website/)
