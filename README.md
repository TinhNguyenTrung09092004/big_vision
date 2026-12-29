# Big Vision: ViT only

A trimmed-down fork of
[google-research/big_vision](https://github.com/google-research/big_vision)
that keeps only the code needed to train, fine-tune and evaluate plain
[Vision Transformers (ViT)](https://arxiv.org/abs/2010.11929) for image
classification. It is written in [JAX](https://github.com/jax-ml/jax) and
[Flax](https://github.com/google/flax), and reads data with
[TensorFlow Datasets](https://www.tensorflow.org/datasets) (TFDS).

All other models (BiT, MLP-Mixer, SigLIP, PaliGemma, FlexiViT, UViM, GIVT,
JetFormer, ...) were removed, together with their configs, trainers, evaluators
and datasets. Use the original repository if you need them.

This is not an official Google product.

## Repository layout

| Path | Contents |
|------|----------|
| [`big_vision/train.py`](big_vision/train.py) | Main training and evaluation loop |
| [`big_vision/models/vit.py`](big_vision/models/vit.py) | The ViT model, checkpoint loading and the list of pre-trained checkpoints |
| [`big_vision/configs/`](big_vision/configs) | Experiment configs |
| [`big_vision/evaluators/`](big_vision/evaluators) | Classification, few-shot linear probe, mean of metrics, saving predictions |
| [`big_vision/pp/`](big_vision/pp) | Preprocessing ops, such as `decode`, `resize` and `flip_lr` |
| [`big_vision/datasets/`](big_vision/datasets), [`input_pipeline.py`](big_vision/input_pipeline.py) | Data sources (TFDS, JSONL) and batching |
| [`big_vision/optax.py`](big_vision/optax.py), [`sharding.py`](big_vision/sharding.py), [`utils.py`](big_vision/utils.py) | Optimizers, multi-device sharding, losses, checkpointing and logging |
| [`big_vision/trainers/proj/`](big_vision/trainers/proj) | Extra trainers: distillation and GSAM (see [below](#extra-trainers)) |

Experiments are driven by configs. A config names the model, the preprocessing
string, the optimizer and the evaluators, and `train.py` loads the matching
modules.

## Setup

Linux is recommended; on Windows, use WSL2. Install the dependencies in a
[virtual environment](https://docs.python.org/3/library/venv.html):

```
git clone -b vit-only https://github.com/TinhNguyenTrung09092004/big_vision.git
cd big_vision/
pip3 install --upgrade pip
pip3 install -r big_vision/requirements.txt
```

JAX is not in `requirements.txt`, because the right package depends on your
hardware. Follow the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## Preparing data

Datasets must be prepared before the first run. Most can be downloaded
automatically:

```
python3 -m big_vision.tools.download_tfds_datasets cifar10 cifar100 oxford_iiit_pet oxford_flowers102 imagenet_v2
```

`imagenet2012` and `imagenet2012_real` need a manual download. Place
`ILSVRC2012_img_train.tar` and `ILSVRC2012_img_val.tar` in
`$TFDS_DATA_DIR/downloads/manual/` (by default
`~/tensorflow_datasets/downloads/manual/`), then run:

```
python3 -m big_vision.tools.download_tfds_datasets imagenet2012 imagenet2012_real
```

## Pre-trained checkpoints

These names can be used as `model_init`. The full list is `VANITY_NAMES` in
[`vit.py`](big_vision/models/vit.py).

| Names | Training data | Source |
|-------|---------------|--------|
| `howto-i21k-{Ti/16, S/32, S/16, B/32, B/16, B/8, L/16}` | ImageNet-21k | [How to train your ViT?](https://arxiv.org/abs/2106.10270) |
| `i1k-s16-{90ep, 150ep, 300ep}` | ImageNet-1k | [Better plain ViT baselines](https://arxiv.org/abs/2205.01580) |
| `deit3_{S, B, L}_{224, 384}_{1k, 21k}` | ImageNet-1k, or ImageNet-21k pre-training | [DeiT III](https://github.com/facebookresearch/deit/blob/main/README_revenge.md) |

## Using the model in Python

```python
import jax.numpy as jnp
from big_vision.models import vit

cfg = dict(variant="S/16", pool_type="gap", posemb="sincos2d", rep_size=True)
model = vit.Model(num_classes=1000, **cfg)
params = vit.load(None, "i1k-s16-300ep", cfg)

images = jnp.zeros((1, 224, 224, 3))  # Replace with RGB images in [-1, 1].
logits, out = model.apply({"params": params}, images)
```

Besides the logits, the model returns a dictionary of intermediate values:

| Key | Contents |
|-----|----------|
| `out["with_posemb"]` | Patch embeddings with position embeddings added |
| `out["encoder"]["block00"]`, ... | Per-block outputs: `sa` and `mlp` (attention and MLP outputs), `+sa` and `+mlp` (after the residual connection) |
| `out["encoded"]` | Final token representations |
| `out["pre_logits"]`, `out["pre_logits_2d"]` | Features before the classification head: pooled, and per patch |
| `out["logits_2d"]` | The classification head applied to each patch |

Attention weights are not returned.

## Training and evaluation

| Config | Purpose |
|--------|---------|
| [`vit_s16_i1k.py`](big_vision/configs/vit_s16_i1k.py) | ViT-S/16 baseline on ImageNet-1k |
| [`vit_i1k.py`](big_vision/configs/vit_i1k.py) | Other ViT sizes and augmentation levels on ImageNet-1k |
| [`vit_i21k.py`](big_vision/configs/vit_i21k.py) | ImageNet-21k pre-training; you must provide the TFDS dataset |
| [`transfer.py`](big_vision/configs/transfer.py) | Fine-tuning a pre-trained ViT |
| [`load_and_eval.py`](big_vision/configs/load_and_eval.py) | Evaluating a checkpoint without training |
| [`train_vit_g.py`](big_vision/configs/proj/scaling_laws/train_vit_g.py) | ViT-g reference config; its JFT-3B dataset is not public |

If a run is interrupted, start it again with the same `--workdir` to resume from
the last checkpoint.

**Fine-tune** ViT-B/32 on CIFAR-10. `model` can be `vit-i21k-augreg-b/32`,
`vit-i21k-augreg-l/16` or `vit-s16`; `dataset` can be `cifar10`, `cifar100`,
`imagenet2012`, `oxford_iiit_pet` or `oxford_flowers102`. The default batch size
is 512; lower it if you run out of memory, and adjust the learning rate to match.

```
python3 -m big_vision.train --config big_vision/configs/transfer.py:model=vit-i21k-augreg-b/32,dataset=cifar10,crop=resmall_crop,batch_size=128 --workdir workdirs/cifar10_b32 --config.lr=0.003
```

**Evaluate** a checkpoint on ImageNet-1k. This config also runs the few-shot
evaluation, which needs the datasets listed in
[`common_fewshot.py`](big_vision/configs/common_fewshot.py). Always set
`model_init`; otherwise the weights are random.

```
python3 -m big_vision.train --config big_vision/configs/load_and_eval.py:name=vit_i1k,batch_size=8 --config.model_init i1k-s16-300ep
```

**Train from scratch** on ImageNet-1k:

```
python3 -m big_vision.train --config big_vision/configs/vit_s16_i1k.py --workdir workdirs/vit_s16_i1k
```

The authors report 76.5% validation accuracy after 90 epochs, in 6-7 hours on a
TPU v3-8. The config uses a batch size of 1024 and up to 120 GB of RAM to cache
data; set `--config.input.cache_raw=False` to turn the cache off.

For Cloud TPUs, [`run_tpu.sh`](big_vision/run_tpu.sh) sets up the environment and
runs a module. See the
[original README](https://github.com/google-research/big_vision#cloud-tpu-vm-setup)
for the full instructions.

## Extra trainers

These come from the original repository and are not kept in sync with the core
code:

- **[Distillation](big_vision/trainers/proj/distill/distill.py)**
  ([paper](https://arxiv.org/abs/2106.05237)): trains a student to match one or
  more teachers. It works with any model in `models/`, but no example config is
  included. It uses older JAX functions, such as `jax.tree_map`, that recent JAX
  versions have removed.
- **[GSAM](big_vision/trainers/proj/gsam/train.py)**
  ([paper](https://arxiv.org/abs/2203.08065)): **does not run as is**, because it
  calls helper functions that are no longer in the core code.

## Citation

Please cite the original codebase:

```
@misc{big_vision,
  author = {Beyer, Lucas and Zhai, Xiaohua and Kolesnikov, Alexander},
  title = {Big Vision},
  year = {2022},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/google-research/big_vision}}
}
```

If you use the ViT-S/16 baseline, also cite:

```
@article{vit_baseline,
  url = {https://arxiv.org/abs/2205.01580},
  author = {Beyer, Lucas and Zhai, Xiaohua and Kolesnikov, Alexander},
  title = {Better plain ViT baselines for ImageNet-1k},
  journal={arXiv preprint arXiv:2205.01580},
  year = {2022},
}
```

## License

The original code is released by the Big Vision authors under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
