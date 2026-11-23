# RF Modulation Classification with CNNs

Classifying the modulation type of a radio signal (11 classes) directly from raw I/Q samples, using convolutional neural networks in TensorFlow/Keras.

## Data

[RadioML 2016.10a](https://www.deepsig.ai/datasets) (DeepSig):

- 220,000 signals, each a 2 × 128 array of in-phase (I) and quadrature (Q) samples
- 11 modulations: 8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM
- 20 SNR levels from −20 dB to +18 dB (balanced: 1,000 signals per modulation per SNR)

The dataset is not included in this repository. Download `RML2016.10a_dict.pkl` and place it in `data/`.

## Approach

1. **Exploration** (`1_explore_data.ipynb`): dataset structure, class balance, I/Q waveforms per modulation.
2. **Preprocessing** (`src/dataset_tools.py`): per-signal energy normalization, label encoding, stratified train/test split.
3. **Model A** (`src/model.py: create_model`): 5-block 2D CNN on the 2 × 128 I/Q "image", followed by a dense layer with dropout (≈338k parameters).
4. **Model B** (`src/model.py: create_model_with_snr`): the same CNN branch, plus the SNR as a second scalar input concatenated before the dense layers (≈395k parameters).
5. **Evaluation** (`evaluate_model_b.ipynb`, `src/evaluate_model_wsnr.py`): test accuracy and confusion matrix.

## Results

| Model | Test accuracy (all 20 SNR levels) |
|---|---|
| Model B (I/Q + SNR input) | **58.1%** (22,000 held-out signals) |

The accuracy is averaged over every SNR level, including very low SNRs where the signal is buried in noise and no classifier can do much better than chance. Run `python -m src.accuracy_vs_snr` to plot accuracy as a function of SNR.

## Limitations and next steps

- **Overfitting:** training accuracy reached ≈89%, against 58% on the test set. Next: early stopping, stronger regularization and data augmentation.
- **SNR as an input:** Model B receives the true SNR label. In a real receiver the SNR must be estimated, so the next step is either an SNR-estimation head or dropping the SNR input.
- **Per-SNR analysis:** report the accuracy-vs-SNR curve and the confusion matrix at high SNR, where the remaining errors are physically meaningful (for example QAM16 vs QAM64).

## Repository structure

```
├── 1_explore_data.ipynb       # dataset exploration
├── 2_train_model.ipynb        # training Model B (I/Q + SNR)
├── 2b_train_analysis.ipynb    # training Model A (I/Q only)
├── 3_evaluate_model.ipynb     # evaluation of Model A
├── evaluate_model_b.ipynb     # evaluation of Model B
├── main.py                    # train + evaluate from the command line
├── models/                    # saved Keras models
└── src/
    ├── dataset_tools.py       # loading, normalization, encoding
    ├── model.py               # CNN architectures
    ├── train_model*.py        # training scripts
    ├── evaluate_model*.py     # evaluation scripts
    └── accuracy_vs_snr.py     # accuracy-vs-SNR plot
```

## How to run

```bash
pip install -r requirements.txt
python main.py                       # train and evaluate Model B
python -m src.accuracy_vs_snr        # plot accuracy vs SNR for a saved model
```
