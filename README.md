# FogLeaf

**Ahmed Saif Ul Islam and Hawa Sabir**

FogLeaf classifies tomato, bell pepper and potato leaves across 12 crop and disease labels. It tests when image restoration helps an EfficientNet-B0 classifier handle simulated fog.

[Research paper](paper/FogLeaf.pdf) · [Colab notebook](FogLeaf.ipynb) · [Results](results/summary.csv) · [Supported labels](results/details/labels.json)

## Try a leaf photo

[![Open prediction demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/itxsaify15-web/FogLeaf/blob/main/demo/Predict.ipynb)

1. Click **Open in Colab** and sign in to Google if Colab asks.
2. Choose **Runtime → Run all**. The demo downloads and verifies the 16.4 MB model from GitHub. It does not request Drive access.
3. Upload a JPG or PNG. Try the [clear](demo/clear.jpg) and [simulated fog](demo/foggy.png) examples. Rerun the last cell for another photo.

The demo runs on CPU. It compares the original and processed images, reports a fog score and ranks the top three matches. The model always picks from its 12 labels, even for unsupported photos. Potato labels cover only early and late blight.

## What the experiment found

Accuracy on the same 3,730 test photos at five synthetic densities, in percent. R denotes conditional dark-channel restoration and local contrast enhancement.

| Density | Baseline | Baseline + R | Fog-trained | Fog-trained + R |
|---:|---:|---:|---:|---:|
| 0 | 99.57 | 98.58 | **99.62** | 99.57 |
| 0.2 | 98.63 | 94.80 | **99.57** | 99.36 |
| 0.4 | 94.93 | 94.93 | **99.49** | 99.12 |
| 0.6 | 77.83 | 97.24 | **99.33** | 99.17 |
| 0.8 | 35.98 | 96.70 | 97.77 | **99.17** |

At density 0.8, restoration corrected 61 errors and introduced nine for the fog-trained model. At lower densities that model scored slightly higher without restoration. The experiment uses one training seed and a shared fog simulator. Natural fog performance is unknown. The restricted analysis covers 620 mapped leaf groups and 11 classes because some leaf IDs are unavailable.

![Training and evaluation curves from the completed Colab run](results/measured_results.png)

## Reproduce or audit

For training only, open the [full experiment in Colab](https://colab.research.google.com/github/itxsaify15-web/FogLeaf/blob/main/FogLeaf.ipynb), select a GPU in Colab and run through the evaluation charts. The notebook downloads PlantVillage and saves new checkpoints in your Google Drive. Both models start from ImageNet weights. The audited split contains 12,988 training, 2,269 validation and 3,730 test images. See [the configuration](results/details/config.json) for the exact training environment. The optional field section requires independent, documented field photos and a completed [field template](results/details/field_template.csv).

To audit the published files locally with Python 3.11 or newer, run from the repository root in a virtual environment.

~~~sh
python -m pip install -r results/details/requirements.txt
python results/details/verify.py
~~~

The verifier checks file hashes, split integrity, 74,600 prediction records, accuracy, macro-F1 and both best checkpoints. The repository omits optimizer snapshots, intermediate summaries and raw training images.

Use [the Overleaf ZIP](paper/FogLeaf_Review_Overleaf.zip) to edit the paper, or compile FogLeaf_Review.tex inside paper/source with IEEEtran. Run python paper/source/figures.py to regenerate the figures and paired counts. [Browse the 30 reviewed papers](paper/Literature.md).

## Sources and credits

- [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) and [Mohanty et al.](https://doi.org/10.3389/fpls.2016.01419) provided the source data and leaf-group metadata.
- [Faiza-338's project](https://github.com/Faiza-338/EfficientNetB0-Based-Crop-Disease-Detection-and-Severity-Estimation) inspired the original demo. The final experiment independently fine-tuned both models.
- The [clear sample](https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___Early_blight/0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B%208389.JPG) is a PlantVillage tomato early blight image. The foggy sample is an AI edit of the same leaf.
