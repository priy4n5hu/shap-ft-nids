"""Model loading and the wrapper used to explain single flows with SHAP.

FlowTransformer classifies a flow from a window of 8 flows: the flow itself and the
7 before it. To explain one flow, the 7 context flows keep their real values and only
the features of the last flow in the window are changed.

The inputs are built in the same shape and order as in FlowTransformer's evaluate().
"""
import numpy as np
import pandas as pd

from framework.dataset_specification import NamedDatasetSpecifications
from framework.enumerations import EvaluationDatasetSampling
from framework.flow_transformer import FlowTransformer
from framework.flow_transformer_parameters import FlowTransformerParameters
from framework.enumerations import CategoricalFormat
from implementations.classification_heads import LastTokenClassificationHead
from implementations.input_encodings import NoInputEncoder
from implementations.pre_processings import StandardPreProcessing
from implementations.transformers.basic_transformers import BasicTransformer


def build_flow_transformer():
    """Untrained model setup, same as in baseline_train.py."""
    pre_processing = StandardPreProcessing(n_categorical_levels=32)
    ft = FlowTransformer(
        pre_processing=pre_processing,
        input_encoding=NoInputEncoder(),
        sequential_model=BasicTransformer(2, 128, n_heads=2),
        classification_head=LastTokenClassificationHead(),
        params=FlowTransformerParameters(window_size=8, mlp_layer_sizes=[128], mlp_dropout=0.1),
    )
    return ft


def load_trained(seed: int, data_path: str = "data/NSL-KDD.csv",
                  dataset_name: str = "NSL-KDD", dataset_spec=None,
                  weights_path: str = None):
    """Load the dataset, build the model and load trained weights.

    The defaults are for NSL-KDD. For NF-UNSW-NB15-v2, also pass data_path,
    dataset_name, dataset_spec and weights_path.
    """
    if dataset_spec is None:
        dataset_spec = NamedDatasetSpecifications.nsl_kdd
    if weights_path is None:
        weights_path = f"baseline_model_seed{seed}.weights.h5"

    ft = build_flow_transformer()
    ft.load_dataset(
        dataset_name, data_path, dataset_spec,
        evaluation_dataset_sampling=EvaluationDatasetSampling.FilterColumn,
    )
    m = ft.build_model()
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["binary_accuracy"])
    m.load_weights(weights_path)
    return ft, m


def build_feature_columns_map(ft):
    """Map each feature to its columns in ft.X (one for numeric features, one per
    level for categorical ones). Returns the mapping by name, the mapping by index,
    and the list of all columns.
    """
    spec = ft.model_input_spec
    feature_columns_map = {}
    for feature in spec.feature_names:
        if feature in spec.numeric_feature_names or spec.categorical_format == CategoricalFormat.Integers:
            feature_columns_map[feature] = [feature]
        else:
            feature_columns_map[feature] = [c for c in ft.X.columns if str(c).startswith(feature)]

    all_columns = list(ft.X.columns)
    feature_col_idx_map = {
        feature: [all_columns.index(c) for c in cols]
        for feature, cols in feature_columns_map.items()
    }
    return feature_columns_map, feature_col_idx_map, all_columns


class WindowedInstanceExplainer:
    """Gives SHAP a function predict_fn(Z) -> P(attack) for one flow.

    Each row of Z holds feature values for that flow, in the column order of ft.X.
    The 7 preceding flows stay fixed.
    """

    def __init__(self, ft, model, feature_col_idx_map, all_columns):
        self.ft = ft
        self.model = model
        self.feature_col_idx_map = feature_col_idx_map
        self.all_columns = all_columns
        self.feature_names = ft.model_input_spec.feature_names
        self.window_size = ft.parameters.window_size
        self.numeric_feature_names = list(ft.model_input_spec.numeric_feature_names)

    def numeric_column_indices(self) -> np.ndarray:
        """Indices of the numeric columns. The stability test adds noise only to
        these, since one-hot columns must stay 0 or 1."""
        idx = []
        for f in self.numeric_feature_names:
            idx.extend(self.feature_col_idx_map[f])
        return np.array(sorted(idx))

    def background_mean_vector(self, background: np.ndarray) -> np.ndarray:
        """Mean of the background flows, used as the value of a masked feature.
        For categorical features this is the average of the one-hot columns."""
        return background.mean(axis=0)

    def flat_vector_for_index(self, i1: int) -> np.ndarray:
        """Feature vector of flow i1."""
        return self.ft.X.iloc[i1][self.all_columns].values.astype("float32")

    def context_for_index(self, i1: int) -> dict:
        """The window_size-1 flows before flow i1, as one array per feature."""
        context_df = self.ft.X.iloc[(i1 - self.window_size) + 1: i1]
        assert len(context_df) == self.window_size - 1, "index too close to start of dataframe"
        context = {}
        for feature in self.feature_names:
            cols = [self.all_columns[j] for j in self.feature_col_idx_map[feature]]
            context[feature] = context_df[cols].values.astype("float32")  # (window_size-1, k)
        return context

    def make_predict_fn(self, i1: int):
        context = self.context_for_index(i1)
        model = self.model
        feature_names = self.feature_names
        feature_col_idx_map = self.feature_col_idx_map

        def predict_fn(Z: np.ndarray) -> np.ndarray:
            n = Z.shape[0]
            inputs = []
            for feature in feature_names:
                idx = feature_col_idx_map[feature]
                target_vals = Z[:, idx].astype("float32")            # (n, k)
                ctx = context[feature]                                 # (window_size-1, k)
                ctx_tiled = np.broadcast_to(ctx, (n,) + ctx.shape).copy()  # (n, ws-1, k)
                target_vals = target_vals.reshape(n, 1, -1)             # (n, 1, k)
                full_window = np.concatenate([ctx_tiled, target_vals], axis=1)  # (n, ws, k)
                inputs.append(full_window)
            preds = model.predict(inputs, verbose=0, batch_size=256)
            return preds.reshape(-1)

        return predict_fn
