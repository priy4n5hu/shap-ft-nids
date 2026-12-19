"""Quick check that loading, training and evaluation run on NSL-KDD.

Trains for 10 steps only, so the scores it prints are not meaningful.
"""
import os
import time
import pandas as pd

from framework.dataset_specification import NamedDatasetSpecifications
from framework.enumerations import EvaluationDatasetSampling
from framework.flow_transformer import FlowTransformer
from framework.flow_transformer_parameters import FlowTransformerParameters
from implementations.classification_heads import LastTokenClassificationHead
from implementations.input_encodings import NoInputEncoder
from implementations.pre_processings import StandardPreProcessing
from implementations.transformers.basic_transformers import BasicTransformer

t0 = time.time()

pre_processing = StandardPreProcessing(n_categorical_levels=32)

# Same model as in baseline_train.py
ft = FlowTransformer(
    pre_processing=pre_processing,
    input_encoding=NoInputEncoder(),
    sequential_model=BasicTransformer(2, 128, n_heads=2),
    classification_head=LastTokenClassificationHead(),
    params=FlowTransformerParameters(window_size=8, mlp_layer_sizes=[128], mlp_dropout=0.1)
)

ft.load_dataset(
    "NSL-KDD",
    os.path.join("data", "NSL-KDD.csv"),
    NamedDatasetSpecifications.nsl_kdd,
    evaluation_dataset_sampling=EvaluationDatasetSampling.RandomRows,
    evaluation_percent=0.05,
)
print(f"[{time.time()-t0:.1f}s] Dataset loaded")

m = ft.build_model()
m.summary()
print(f"[{time.time()-t0:.1f}s] Model built. Param count: {m.count_params():,}")

m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["binary_accuracy"])
print(f"[{time.time()-t0:.1f}s] Model compiled")

# One epoch of 10 steps
train_results, eval_results, final_epoch = ft.evaluate(
    m, batch_size=128, epochs=1, steps_per_epoch=10, early_stopping_patience=1
)
print(f"[{time.time()-t0:.1f}s] Smoke test evaluate() completed")
print("\n--- eval_results ---")
print(eval_results)
print(f"\nTotal smoke test time: {time.time()-t0:.1f}s")
