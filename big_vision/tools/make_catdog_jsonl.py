import json
from multiprocessing.pool import ThreadPool
import os
import random

from absl import app
from absl import flags
import tensorflow as tf

FLAGS = flags.FLAGS

flags.DEFINE_string("data_dir", None, "Folder that contains Cat/ and Dog/.",
                    required=True)
flags.DEFINE_string("out_dir", None, "Where to write the .jsonl files.",
                    required=True)
flags.DEFINE_float("percent", 100.0, "Percentage of the data to use, (0, 100].",
                   lower_bound=0.0, upper_bound=100.0)
flags.DEFINE_float("val_percent", 10.0, "Percentage of used data for val.",
                   lower_bound=0.0, upper_bound=100.0)
flags.DEFINE_float("test_percent", 10.0, "Percentage of used data for test.",
                   lower_bound=0.0, upper_bound=100.0)
flags.DEFINE_integer("seed", 0, "Seed for selecting and splitting the data.")

CLASSES = ("Cat", "Dog")
EXTENSIONS = (".jpg", ".jpeg", ".png")


def is_readable(path):
  try:
    image = tf.io.decode_image(
        tf.io.read_file(path), channels=3, expand_animations=False)
    return min(image.shape[:2]) > 0
  except tf.errors.OpError:
    return False


def split_class(names, rng):
  names = sorted(names)
  rng.shuffle(names)
  names = names[:round(len(names) * FLAGS.percent / 100)]
  n_val = round(len(names) * FLAGS.val_percent / 100)
  n_test = round(len(names) * FLAGS.test_percent / 100)
  return {
      "val": names[:n_val],
      "test": names[n_val:n_val + n_test],
      "train": names[n_val + n_test:],
  }


def main(argv):
  del argv
  if FLAGS.val_percent + FLAGS.test_percent >= 100:
    raise ValueError("val_percent + test_percent must be below 100.")

  tf.config.set_visible_devices([], "GPU")

  rng = random.Random(FLAGS.seed)
  splits = {"train": [], "val": [], "test": []}
  bad = []

  for label, cls in enumerate(CLASSES):
    names = [f"{cls}/{f}" for f in os.listdir(os.path.join(FLAGS.data_dir, cls))
             if f.lower().endswith(EXTENSIONS)]
    with ThreadPool(16) as pool:
      ok = pool.map(
          lambda n: is_readable(os.path.join(FLAGS.data_dir, n)), names)
    good = [n for n, o in zip(names, ok) if o]
    bad += [n for n, o in zip(names, ok) if not o]
    print(f"{cls} (label {label}): {len(names)} images, "
          f"{len(names) - len(good)} unreadable")

    for split, selected in split_class(good, rng).items():
      splits[split] += [{"image": n, "label": label} for n in selected]

  for split, rows in splits.items():
    if not rows:
      raise ValueError(f"The {split} split is empty, please increase --percent "
                       f"or --{split}_percent.")

  os.makedirs(FLAGS.out_dir, exist_ok=True)
  for split, rows in splits.items():
    rng.shuffle(rows)
    with open(os.path.join(FLAGS.out_dir, f"{split}.jsonl"), "w") as f:
      f.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"{split}: {len(rows)} images")
  with open(os.path.join(FLAGS.out_dir, "bad_files.txt"), "w") as f:
    f.writelines(n + "\n" for n in sorted(bad))


if __name__ == "__main__":
  app.run(main)
