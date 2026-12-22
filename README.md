# PVPanelSeg

Code for the paper

> B. Sarica. *Learning from drone and aerial labels to map photovoltaic panels in satellite imagery with ground
> sampling distance simulation.* Submitted to Applied Energy.

Segmentation networks learn from drone (0.1 m) and aerial (0.3 m) images and are tested on satellite (0.8 m) images
they never see. During training, image crops are made coarser and slightly changed in colour (`utils/gsd_sim.py`).

## Setup

Python 3.10 with a CUDA GPU. Install [PyTorch](https://pytorch.org/get-started/locally/), then:

```bash
pip install -r requirements.txt
```

**Data.** Download `PV01`, `PV03` and `PV08` from https://doi.org/10.5281/zenodo.5171712 (Jiang et al., 2021;
about 7 GB) into `datasets_raw/` and unzip them:

```bash
cd datasets_raw
unzip PV01.zip
zip -s 0 PV03.zip --out PV03_full.zip && unzip PV03_full.zip
zip -s 0 PV08.zip --out PV08_full.zip && unzip PV08_full.zip
cd ..
```

The location-grouped split of the paper is included (`splits/`, `datasets_prepared/`).

**Pretrained weights.**

```bash
mkdir -p weights
for m in convnext_tiny.fb_in22k_ft_in1k resnet50.a1_in1k hrnet_w18.ms_aug_in1k \
         vit_small_patch14_reg4_dinov2.lvd142m vit_small_plus_patch16_dinov3.lvd1689m; do
  curl -fL -o weights/$m.safetensors https://huggingface.co/timm/$m/resolve/main/model.safetensors
done
```

DINOv3 needs its licence accepted on Hugging Face; then add `-H "Authorization: Bearer <token>"` to `curl`.

## Train and test

```bash
python train.py --model dino_v3sp --tag S --sim_p 0.5 --config L08 --seed 0
```

This trains on aerial and drone tiles, tests on all three resolutions and writes `results/pv_dino_v3sp_S_L08_s0/`.

- `--config`: `L08`, `L03`, `L01` hold out one resolution; `T08`, `T03`, `T01` use one; `ALL` uses all three.
- `--model`: `unet_r34`, `dlv3p_r50`, `hrnet_w18`, `segformer_b2`, `upernet_cnxt`, `dino_v2s`, `dino_v3sp`, `gsdnet`.
- `--seed`: 0, 1, 2.

| Variant in the paper | Extra arguments |
|---|---|
| without simulation | none |
| + sim | `--tag S --sim_p 0.5` |
| detail loss only / colour changes only | `--tag Sdeg --sim_p 0.5 --sim_part degrade` / `--tag Spho --sim_p 0.5 --sim_part photo` |
| wider random scale | `--tag wide --scale_min 0.3` |
| 0.3 m grid | add `--canon_gsd 0.3` (control: `--tag R --canon_gsd 0.3`) |
| consistency loss | `--tag SC --canon_gsd 0.3 --sim_p 1.0 --lambda_cons 1.0` |
| GSDNet | `--model gsdnet --tag a2 --canon_gsd 0.3`; + sim: `--tag a2S --canon_gsd 0.3 --sim_p 0.5`; final: `--tag a2Snat --sim_p 0.5` |
| GSDNet ablations | `--model gsdnet --canon_gsd 0.3` with `--tag a1 --model_opts stem=0,boundary=0`, `--tag a2nf --model_opts film=0` or `--tag a2t4 --model_opts tune=4` |

## Trained models

All 361 trained models: https://doi.org/10.5281/zenodo.25394439. Put a run folder into `results/` and repeat its
command with `--eval_only` to test it.

## Licence

Code: MIT. Dataset: CC BY 4.0 (Jiang et al., 2021). DINOv3 and models built on it: DINOv3 License.
