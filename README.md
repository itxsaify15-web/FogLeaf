<h1 align="center">FogLeaf</h1>
<p align="center"><strong>Leaf disease classification under simulated fog</strong><br>
Ahmed Saif Ul Islam · Hawa Sabir</p>

<p align="center">
<a href="https://colab.research.google.com/github/itxsaify15-web/FogLeaf/blob/main/demo/Predict.ipynb"><img height="30" src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the prediction demo in Colab"></a>
</p>
<p align="center"><a href="paper/FogLeaf.pdf">Research paper</a> · <a href="results/summary.csv">Measured results</a> · <a href="FogLeaf.ipynb">Training notebook</a> · <a href="results/details/labels.json">12 supported labels</a></p>

FogLeaf uses EfficientNet-B0 to classify tomato, bell pepper and potato leaves. It estimates fog in each photo and decides whether to restore the image before classification.

**At the highest simulated fog density**, the fog-trained model classified **3,699 of 3,730** test images correctly with restoration enabled (99.17% accuracy, 0.9901 macro-F1). At lower densities, the same model performed slightly better with restoration disabled.

## Try the demo

1. Click **Open in Colab** above and sign in to Google if prompted.
2. Select **Runtime → Run all**. The notebook downloads and verifies the 16.4 MB model from GitHub. A CPU runtime is enough.
3. Click **Choose Files** and upload a JPG or PNG. You can select both [clear.jpg](demo/clear.jpg) and [foggy.png](demo/foggy.png) together. No Drive access or model upload is required.

### One leaf, two predictions

These screenshots show the live Colab output. Each pair shows the uploaded photo on the left and the classifier input on the right.

| Clear photo · Original retained | Simulated fog · Restoration applied |
|:---:|:---:|
| ![Clear tomato leaf and unchanged model input](results/clear-prediction.png) | ![Foggy tomato leaf and restored model input](results/fog-prediction.png) |
| **Tomato early blight · 99.98%** | **Tomato early blight · 98.92%** |
| Fog score 0.035 | Fog score 0.363 |

The foggy example is an AI edit of the clear photo. The percentages are model scores for these two inputs. The classifier always ranks its 12 labels, even for unrelated photos. For potato, it supports only early and late blight.

## Benchmark results

We evaluated both models on the same **3,730 PlantVillage images** at each density. Zero denotes the original photos. **+ R** enables conditional dark-channel restoration and local contrast enhancement. All table values are accuracy percentages. Bold marks the best result in each row.

![Accuracy across fog densities and error counts at density 0.8](results/robustness.png)

| Density | Baseline | Baseline + R | Fog-trained | Fog-trained + R |
|---:|---:|---:|---:|---:|
| 0 | 99.57 | 98.58 | **99.62** | 99.57 |
| 0.2 | 98.63 | 94.80 | **99.57** | 99.36 |
| 0.4 | 94.93 | 94.93 | **99.49** | 99.12 |
| 0.6 | 77.83 | 97.24 | **99.33** | 99.17 |
| 0.8 | 35.98 | 96.70 | 97.77 | **99.17** |

**What changed at density 0.8?** The fog-trained model made 83 errors before restoration and 31 afterward. Restoration [corrected 61 predictions and introduced nine errors](results/details/paired.csv). At density 0.4, it corrected six and introduced 20, which explains the drop in accuracy.

**Scope.** Training and evaluation used one seed and a shared fog simulator. Performance in natural fog remains unverified. A separate analysis using one image per mapped leaf group covers 620 groups and 11 classes because some leaf IDs are unavailable.

<details>
<summary><strong>Training curves and detailed evaluation plots</strong></summary>

![Training and evaluation curves from the completed Colab run](results/measured_results.png)

[Baseline history](results/details/baseline_history.csv) · [Fog training history](results/details/fog_history.csv) · [Per-image predictions](results/details/controlled)

</details>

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
