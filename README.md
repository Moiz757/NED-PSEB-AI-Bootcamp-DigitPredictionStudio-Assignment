# Digit Prediction Studio

A small PyTorch neural network (MLP) that recognises handwritten digits, with a Streamlit app for trying it out. Assignment 4, **small neural network** route.

| | Accuracy | Images |
|---|---:|---:|
| Majority-class baseline (validation) | 10.0% | 270 |
| Logistic regression baseline (validation) | 95.6% | 270 |
| **Selected MLP (validation)** | **98.5%** | 270 |
| **Selected MLP (held-out test, evaluated once)** | **98.9%** | 270 |

These results are for clean digits from the same source as the training data. Photos and typed digits do worse: see [Known failure cases](#known-failure-cases).

## Setup and run

You need Python 3.12 or newer. The dataset ships inside scikit-learn, so there is nothing else to download.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
source .venv/bin/activate           # macOS or Linux
pip install -r requirements.txt

python train.py                     # split, baselines, training, checkpoint (about 1 minute)
python evaluate.py                  # held-out test set; refuses to run a second time
streamlit run app.py                # opens http://localhost:8501
```

The checkpoint is not committed, so run `train.py` before the app.

Optional extras:

```bash
python inference.py sample_images/digit_3.png   # predict from the command line
python probe_uploads.py                         # robustness check on drawn digits
python -m pytest -q                             # 10 tests, no checkpoint needed
uvicorn api:app                                 # FastAPI: http://127.0.0.1:8000/docs
```

| File | Purpose |
|---|---|
| `data_utils.py` | Loads the dataset and makes the fixed split |
| `model.py` | The MLP and the input scaling |
| `train.py` | Baselines, training, model selection, checkpoint |
| `evaluate.py` | One-time test evaluation, error analysis, sample images |
| `inference.py` | Loads the checkpoint, preprocesses an image, returns a prediction |
| `app.py`, `api.py` | Streamlit app and optional FastAPI endpoint |
| `probe_uploads.py` | Tests images that differ from the training data |
| `docs/` | Committed copies of the figures and metrics shown here |

`data/` and `artifacts/` are created by the scripts and are ignored by Git.

## Task

- **Prediction:** which digit an image shows.
- **One input:** an 8 × 8 greyscale image, flattened to 64 numbers. Each number from 0 to 16 counts the ink pixels in one 4 × 4 block of a 32 × 32 scan.
- **Output labels:** ten classes, where label `0` means the handwritten digit 0, and so on up to `9`.

## Dataset and preprocessing

- **Source:** [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), E. Alpaydin and C. Kaynak, UCI Machine Learning Repository, 1998, [doi:10.24432/C50P49](https://doi.org/10.24432/C50P49). Loaded with `sklearn.datasets.load_digits`, which contains 1,797 images: the original UCI test portion, written by 13 people.
- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The PNG files in `sample_images/` and the digits shown in `docs/` are converted from this dataset.
- **Privacy:** the data has no names or other personal details.
- **Scaling:** divide by 16, giving values from 0 to 1. This is a constant, so no statistics leak from validation or test data.
- **Augmentation (training batches only):** random rotation up to ±10°, scaling up to ±8% and shifts up to ±0.6 pixel.

**Uploaded images** follow the dataset's own recipe in `preprocess_image`: separate ink from paper with an automatic (Otsu) threshold, remove small specks, crop to the digit, fit it into 32 × 32, then count the ink in each 4 × 4 block. Scaling is the same `to_tensor` function that training uses.

## Data split

| Split | Images | Used for |
|---|---:|---|
| Train | 1,257 (70%) | Fitting weights |
| Validation | 270 (15%) | Early stopping and choosing the model |
| Test | 270 (15%) | One final evaluation |

The split is stratified, so each digit has a similar share in every part, and uses the fixed seed 42. A test checks that the parts are disjoint and that no identical image appears in two of them. `train.py` never loads the test rows, and `evaluate.py` stops if test results already exist.

## Baselines

Both were scored on validation data.

- **Majority class** always predicts the most common training digit: 10.0% accuracy, macro-F1 0.018. This is the floor.
- **Logistic regression** reaches 95.6%. It is the more useful comparison because it shows how much of the task needs no hidden layers at all.

## Architecture

```text
64 inputs → Linear 128 → ReLU → Dropout 0.2 → Linear 64 → ReLU → Dropout 0.2 → Linear 10
```

The network has 17,226 trainable parameters.

- **Linear layers** compute weighted sums of the pixels, and **ReLU** lets the network combine them in non-linear ways, such as "ink here but not there". Without it, the stack would be no more powerful than logistic regression.
- **Dropout** switches off a random 20% of hidden units at each training step, so the network cannot depend on a few of them. It is off during prediction.
- **The last layer** gives ten raw scores. `CrossEntropyLoss` works on these directly, and softmax turns them into percentages for display.
- **Why an MLP?** The images are only 8 × 8 and already centred, so a small dense network is enough. A convolutional network would cope better with larger or shifted images.

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.01 |
| Batch size | 32 |
| Epochs | Up to 150, stopping after 20 without a better validation loss |
| Device | CPU, one thread |
| Seed | 42 |

## Model selection and checkpoint

Four candidates were compared using validation data only:

| Candidate | Hidden layers | Dropout / weight decay | Augmentation | Best epoch | Train loss | Val loss | Val accuracy |
|---|---|---|---|---:|---:|---:|---:|
| `small` | 64 | none | no | 106 | 0.012 | 0.108 | 96.7% |
| `wide` | 128, 64 | none | no | 45 | 0.007 | 0.115 | 97.0% |
| `wide_regularized` | 128, 64 | 0.2 / 0.01 | no | 42 | 0.013 | 0.097 | 97.0% |
| **`wide_augmented`** | 128, 64 | 0.2 / 0.01 | yes | **129** | 0.006 | **0.027** | **98.5%** |

![Validation loss by candidate](docs/candidate_comparison.png)

**Why this checkpoint?** `wide_augmented` at epoch 129 has the lowest validation loss of any candidate at any epoch. I selected on loss rather than accuracy because one validation image is worth 0.37 percentage points, so accuracy moves in coarse steps, while loss also reflects how sure the model is.

The first three candidates differ by at most one validation image, so their order means little. Augmentation is the one change with a clear effect, cutting validation loss by about 70%.

`artifacts/best_model.pt` holds the weights, full configuration, class names, best epoch, validation metrics and library versions.

## Is it underfitting or overfitting?

![Learning curves](docs/learning_curves.png)

Both curves are measured without dropout or augmentation, so they can be compared directly.

- **Not underfitting:** training accuracy reaches 99.9%.
- **Learning usefully:** validation loss keeps falling along with training loss, from about 2 to 0.027, instead of turning upward.
- **Mildly overfitting:** at the saved epoch, training loss (0.006) is lower than validation loss (0.027), and accuracy is 99.9% against 98.5%.
- **Without augmentation, overfitting is stronger:** `wide` reaches 100% training accuracy, but its validation loss levels off near 0.115.

The saved epoch is also a slightly lucky dip. Nearby epochs have a validation loss around 0.04, so 0.027 is a little optimistic.

## Held-out test results

The test set was evaluated once, after all choices were fixed.

- **Accuracy:** 98.9% (267 of 270), with a 95% interval of 96.8% to 99.6%.
- **Macro-F1:** 0.989.

| Digit | Precision | Recall | F1 | Images |
|---|---:|---:|---:|---:|
| 0 | 1.000 | 1.000 | 1.000 | 27 |
| 1 | 0.964 | 0.964 | 0.964 | 28 |
| 2 | 1.000 | 1.000 | 1.000 | 26 |
| 3 | 1.000 | 1.000 | 1.000 | 28 |
| 4 | 1.000 | 1.000 | 1.000 | 27 |
| 5 | 0.964 | 1.000 | 0.982 | 27 |
| 6 | 1.000 | 1.000 | 1.000 | 27 |
| 7 | 1.000 | 1.000 | 1.000 | 27 |
| 8 | 0.960 | 0.923 | 0.941 | 26 |
| 9 | 1.000 | 1.000 | 1.000 | 27 |

![Confusion matrix](docs/confusion_matrix.png)

**What the metrics mean**

- **Accuracy** is the share of images labelled correctly. It is fair here because the classes are nearly equal in size.
- **Precision** for 8: of the images called 8, how many really were.
- **Recall** for 8: of the real 8s, how many were found.
- **F1** combines precision and recall, and **macro-F1** averages it over the ten digits so that each counts equally.
- **The interval** shows the uncertainty from testing on only 270 images. A perfect score for a digit rests on fewer than 30 examples, so it does not mean the digit is solved.

## Example predictions

| Image | True | Predicted | Score |
|---|---:|---:|---:|
| `sample_images/digit_3.png` | 3 | 3 | 100.0% |
| `sample_images/digit_2.png` | 2 | 2 | 99.4% |
| `sample_images/digit_7.png` | 7 | 7 | 99.6% |
| `sample_images/hard_1_row818.png` | 1 | **8** | 61.6% |
| `sample_images/hard_8_row1210.png` | 8 | **5** | 56.4% |
| `sample_images/hard_8_row1553.png` | 8 | **1** | 31.5% |

![Correct test predictions](docs/test_correct.png)

## Known failure cases

### Errors on the test set

![Test errors](docs/test_errors.png)

All three mistakes involve a 1 or an 8:

- **1 read as 8 (62%):** a very thick 1. The strokes fill the area where an 8 would be, so width is misleading.
- **8 read as 5 (56%):** the lower loop is squeezed into almost a single stroke, so the 8 loses its closed shape.
- **8 read as 1 (31%):** a narrow, slanted 8 whose loops have closed up at this resolution.

The common cause is that 8 × 8 pixels cannot show small holes, and the hole is what makes an 8 an 8. All three scores are below 70%, so the app shows its low-score warning for each of them.

### Images unlike the training data

`probe_uploads.py` draws the digits 0 to 9 in three computer fonts and disturbs them. These are synthetic images, not test results, and they were not used to choose the model.

| Condition | Correct | Mistakes scored 70% or higher |
|---|---:|---:|
| Clean | 26 / 30 | 3 |
| Small and off-centre | 26 / 30 | 3 |
| White on black | 26 / 30 | 3 |
| Stray speck in a corner | 26 / 30 | 3 |
| Rotated 15° | 21 / 30 | 9 |
| Rotated 45° | 10 / 30 | 12 |

- **Typed digits are harder than handwriting.** Even when clean, 7 is read as 3 in two of the three fonts.
- **Rotation breaks the model.** Training only covered ±10°.
- **Scores are not reliable here.** Unlike the test-set errors, most of these mistakes are confident, so the low-score warning will miss them.
- **This check led to one fix.** A stray speck used to ruin the crop, leaving 3 of 30 correct. I added speck removal to the upload preprocessing before running the test evaluation. The model and its training did not change.

## Limitations

- **Few writers.** The images come from 13 people and the dataset does not say who wrote which. The same person's writing is probably in both training and test data, so accuracy for a new writer may be lower.
- **Real photos were not measured.** Shadows, lined paper or several digits in one picture will confuse the ink detection. Use one upright digit on plain paper.
- **It always answers with a digit,** even for a letter or an unrelated photo.
- **Teaching use only.** Do not use it to read cheques, forms, exam marks or anything else that matters.

## Compute and reproducibility

- **Hardware used:** a laptop with an Intel Core i7-8550U and no GPU. Training all four candidates took about 45 seconds.
- **Disk:** the Python packages need the most space, mainly PyTorch. The checkpoint is under 0.1 MB.
- **Tested with** Python 3.12.10 on Windows 11 and the exact versions in `requirements.txt`.
- **Repeatable:** training again from a clean copy on the same machine gave identical weights. Another machine or library version may differ slightly.

## Stretch work included

- A comparison of regularization and augmentation settings
- A FastAPI prediction endpoint
- Input validation, score display with a low-score warning, and a confusion-matrix view in the app
