# shap-ft-nids

Faithfulness and stability of SHAP explanations for a lightweight transformer-based network intrusion detector, measured across retrained models.

The detector is [FlowTransformer](https://github.com/liamdm/FlowTransformer) (2 encoder layers, Last Token head), trained 9 times on NSL-KDD and 7 times on NF-UNSW-NB15-v2. All models are explained with KernelSHAP on the same 80 test flows per dataset.

## Setup

Tested with Python 3.12 on Ubuntu, CPU only.

```bash
git clone https://github.com/priy4n5hu/shap-ft-nids.git
cd shap-ft-nids
pip install -r requirements.txt
mkdir data
```

- **Weights**: unzip `weights.zip` from [Releases](../../releases) in this folder.
- **NSL-KDD**: put `KDDTrain+.txt` and `KDDTest+.txt` ([source](https://www.unb.ca/cic/datasets/nsl.html)) in `data/` and run `python prepare_nsl_kdd.py`.
- **NF-UNSW-NB15-v2**: run `python prepare_nf_unsw.py path/to/NF-UNSW-NB15-V2.parquet` on the cleaned export ([Kaggle](https://www.kaggle.com/datasets/dhoogla/nfunswnb15v2), should have 1,986,745 rows).

## Usage

```bash
# Summary tables from the stored results (no TensorFlow or datasets needed)
python make_tables_ieee.py

# Explain and evaluate one model (add --verify-only to only check that it loads correctly)
python revision_eval_fo.py --dataset nsl --label lap47 \
    --weights weights/baseline_model_seed47.weights.h5 \
    --expect results/detection/baseline_results_seed47.json \
    --feature-order feature_orders/nsl_laptop.json --out-dir my_results

# Train a new model
python baseline_train.py SEED
```

Each script describes its options at the top. Stored results are in `results/` and run logs in `logs/`.

## Column order

FlowTransformer's numeric column order can change between runs, and a model loaded with the wrong order gives wrong predictions without an error. Always pass `--feature-order` and `--expect` with the released weights. The `dev` models have their own files in `feature_orders/`; all others use `nsl_laptop.json` or `nfunsw_laptop.json`.

Three early models (NSL-KDD seeds 42 and 43, NF-UNSW-NB15-v2 seed 42, all `dev`) are excluded from the results because their column order was not recovered.

## License

AGPL-3.0, inherited from FlowTransformer. The code in `framework/` and `implementations/` is by its authors, with two compatibility patches. If you use this code, please cite:

> L. D. Manocchio et al., "FlowTransformer: A transformer framework for flow-based network intrusion detection systems," *Expert Systems with Applications*, vol. 241, Art. no. 122564, 2024.
