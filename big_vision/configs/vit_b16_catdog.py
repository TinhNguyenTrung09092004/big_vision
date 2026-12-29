# pylint: disable=line-too-long
r"""Training the original ViT-B/16 from scratch on cats and dogs.

The model follows https://arxiv.org/abs/2010.11929: [cls] token, learned
position embeddings, dropout 0.1, and a tanh layer before the head.

First create the .jsonl files with big_vision.tools.make_catdog_jsonl, then:

big_vision.train \
    --config big_vision/configs/vit_b16_catdog.py:data_dir=/kaggle/input/.../PetImages,jsonl_dir=/kaggle/working/catdog \
    --workdir /kaggle/working/vit_b16_catdog

Other options, to be added after the colon: variant=S/16, batch_size=32, epochs=10, res=224
"""

import big_vision.configs.common as bvcc
import ml_collections as mlc


def get_config(arg=None):
  """Config for training."""
  arg = bvcc.parse_arg(
      arg, data_dir='', jsonl_dir='', variant='B/16', res=224,
      batch_size=64, epochs=30)
  config = mlc.ConfigDict()

  config.seed = 0
  config.total_epochs = arg.epochs
  config.num_classes = 2  # 0 = Cat, 1 = Dog
  config.loss = 'softmax_xent'

  def get_data(split):
    return dict(
        name='bv:jsonl',
        fname=f'{arg.jsonl_dir}/{split}.jsonl',
        fopen_keys={'image': arg.data_dir},
    )

  pp_common = (
      '|value_range(-1, 1)'
      '|onehot(2, key="label", key_result="labels")'
      '|keep("image", "labels")'
  )

  config.input = {}
  config.input.data = get_data('train')
  config.input.batch_size = arg.batch_size  # Total, across all GPUs.
  config.input.cache_raw = True  # Keeps the encoded image files in RAM.
  config.input.shuffle_buffer_size = 5_000
  config.input.num_parallel_calls = 4
  config.input.pp = f'decode|inception_crop({arg.res})|flip_lr' + pp_common
  pp_eval = f'decode|resize({arg.res})' + pp_common

  # The text ops are not needed, and would require more dependencies.
  config.pp_modules = ['ops_general', 'ops_image']

  config.log_training_steps = 50
  config.ckpt_epochs = 1

  # Model section
  config.model_name = 'vit'
  config.model = dict(
      variant=arg.variant,
      pool_type='tok',
      posemb='learn',
      rep_size=True,
      dropout=0.1,
  )

  # Optimizer section. As in the paper: Adam, warmup, cosine, clipping at 1.
  # The learning-rate is lower because the batch-size is much smaller.
  config.grad_clip_norm = 1.0
  config.optax_name = 'scale_by_adam'
  config.lr = 1e-4
  config.wd = 1e-5  # Not multiplied by lr, so this is 0.1 in AdamW terms.
  config.schedule = dict(warmup_percent=0.1, decay_type='cosine')

  # Eval section
  def get_eval(split, **kw):
    return dict(
        type='classification',
        data=get_data(split),
        pp_fn=pp_eval,
        loss_name=config.loss,
        **kw,
    )
  config.evals = {}
  config.evals.val = get_eval('val', log_epochs=1)
  # Only at the end of training.
  config.evals.test = get_eval('test', log_percent=1.0, skip_first=True)

  return config
