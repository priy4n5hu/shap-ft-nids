"""Size of a trained model as a TensorFlow Lite file, float32 and int8.

    python tflite_size.py --dataset nsl    --weights weights/baseline_model_seed47.weights.h5
    python tflite_size.py --dataset nfunsw --weights weights/nf_unsw_baseline_model_seed46.weights.h5

"int8" is TensorFlow Lite's dynamic-range quantization: weights are stored as 8-bit
integers and no calibration data is used. Only the file size is measured; the
converted model is not evaluated. Needs the prepared dataset in data/, because the
input widths come from the preprocessing.

Writes results/model_size/tflite_size_<dataset>.json (1 KB = 1024 bytes).
"""
import argparse
import json
import os

import tensorflow as tf

from framework.enumerations import EvaluationDatasetSampling
from revision_eval_fo import DATASETS, dataset_spec
from shap_utils import build_flow_transformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", default="results/model_size")
    a = ap.parse_args()

    d = DATASETS[a.dataset]
    ft = build_flow_transformer()
    ft.load_dataset(d["name"], d["path"], dataset_spec(a.dataset),
                    evaluation_dataset_sampling=EvaluationDatasetSampling.FilterColumn)
    m = ft.build_model()
    m.load_weights(a.weights)

    out = dict(dataset=d["name"], weights=os.path.basename(a.weights), params=int(m.count_params()),
               tensorflow=tf.__version__)
    for name, quantize in (("float32", False), ("int8", True)):
        conv = tf.lite.TFLiteConverter.from_keras_model(m)
        if quantize:
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        out[f"{name}_bytes"] = len(conv.convert())
        out[f"{name}_kb"] = round(out[f"{name}_bytes"] / 1024, 1)

    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"tflite_size_{a.dataset}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
