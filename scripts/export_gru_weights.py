"""Export the official TensorFlow checkpoint to pickle-free NumPy tensors."""
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, default=Path("weights/hit-gru/weights.npz"))
    args = parser.parse_args()
    reader = tf.train.load_checkpoint(args.checkpoint)
    names = {
        "embedding_kernel": "layer_with_weights-0/kernel",
        "embedding_bias": "layer_with_weights-0/bias",
        "head_kernel": "layer_with_weights-3/kernel",
        "head_bias": "layer_with_weights-3/bias",
    }
    for index in (1, 2):
        for key in ("kernel", "recurrent_kernel", "bias"):
            names[f"gru{index}_{key}"] = f"layer_with_weights-{index}/cell/{key}"
    tensors = {key: reader.get_tensor(name + "/.ATTRIBUTES/VARIABLE_VALUE") for key, name in names.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **tensors)
    print(args.output)
