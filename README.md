# 🧠 Brain Tumour Segmentation & Classification

A **multi-task U-Net** that takes a single brain MRI slice and does two things at once:
1. **Segments** the tumour pixel by pixel (draws its outline)
2. **Classifies** it as **meningioma**, **glioma** or **pituitary** tumour

**🔗 Live demo:** https://huggingface.co/spaces/Sanjeevani009/brain-tumor-segmentation
(runs entirely in your browser, so no image is uploaded anywhere)

![Example predictions](results/examples.png)

---

## Results (held-out test set: 530 slices from 34 unseen patients)

| Task | Metric | Score |
|---|---|---|
| Segmentation | Dice | **0.765** |
| Segmentation | IoU | **0.665** |
| Classification | Accuracy | **91.9%** |

**Dice per tumour type**

| Meningioma | Glioma | Pituitary |
|---|---|---|
| 0.867 | 0.654 | 0.868 |

**Confusion matrix** (rows = true type, columns = predicted)

| | Meningioma | Glioma | Pituitary |
|---|---|---|---|
| **Meningioma** | 125 | 16 | 18 |
| **Glioma** | 5 | 246 | 2 |
| **Pituitary** | 1 | 1 | 116 |

**What the numbers show**
- Glioma (97%) and pituitary (98%) are almost always named correctly. Most mistakes are **meningiomas predicted as another type** (79% recall).
- Glioma outlines are the hardest (Dice 0.65): gliomas grow *into* the brain with irregular, diffuse edges, while meningiomas and pituitary tumours have clearer boundaries.

<p float="left">
  <img src="results/training_curves.png" width="62%">
  <img src="results/confusion_matrix.png" width="34%">
</p>

---

## Method

**Data:** the Figshare brain tumour dataset (Cheng et al.): 3,064 T1-weighted contrast-enhanced MRI slices from 233 patients, each with a tumour mask, a tumour type and a patient ID. Loaded via the Hugging Face copy [`chehablab/JCBTD`](https://huggingface.co/datasets/chehablab/JCBTD).

**Preprocessing:** greyscale → intensity clipped at the 1st/99.5th percentile and rescaled to [0, 1] → resized to 256×256.

**Patient-level split (70 / 15 / 15):** all slices from one patient stay in the same split (stratified group K-fold), so the test score isn't inflated by the model having seen the same patient during training.

**Augmentation:** random horizontal flips, ±15° rotation, 0.9–1.1× zoom and brightness/contrast jitter, applied identically to image and mask.

**Model:** a U-Net (4 down / 4 up levels, base width 32, 7.8M parameters) with two heads:
- **Segmentation head:** 1×1 conv on the final decoder features → per-pixel tumour logit
- **Classification head:** global average pooling on the bottleneck → MLP → 3 classes

**Loss:** `(BCE + Dice)` for segmentation `+ 0.5 × cross-entropy` for classification.

**Training:** AdamW (lr 3e-4, one-cycle schedule), batch 16, 40 epochs, mixed precision on a Kaggle T4 GPU. The best epoch was chosen on the validation set by (Dice + accuracy) / 2.

**Deployment:** the trained PyTorch model is exported to **ONNX** and runs in the browser with **ONNX Runtime Web**, hosted as a free static page on Hugging Face Spaces.

---

## Repository structure

```
brain_tumor_seg_cls.ipynb   # full pipeline: data → split → train → evaluate → figures
export_onnx.py              # model.pth → model.onnx (for the web demo)
web/                        # the live demo (static site)
  index.html                #   UI + preprocessing + inference in JavaScript
  metrics.json              #   test scores shown on the page
  demo_samples/             #   6 test-set images (file name = true type)
gradio_app/                 # alternative Python demo (Gradio)
  app.py, requirements.txt
results/                    # test metrics and figures from the training run
```
The trained weights (`model.pth`, `model.onnx`, ~31 MB each) are not stored in this repo. `model.onnx` is in the Hugging Face Space.

## Reproduce
1. Import `brain_tumor_seg_cls.ipynb` into Kaggle and set **Accelerator → GPU T4** and **Internet → on**.
2. **Save & Run All**. The dataset downloads automatically, and outputs (`model.pth`, `metrics.json`, figures) are saved to `/kaggle/working`.
3. `python export_onnx.py model.pth web/model.onnx`, then serve the `web/` folder (e.g. `python -m http.server`) or upload it to a Static Space.

## Limitations
- Trained only on slices that **contain** a tumour, so it can't say "no tumour". Adding healthy scans as a 4th class is a natural next step.
- Single 2D slices of one MRI type (T1 contrast-enhanced). Other sequences, CT scans or 3D volumes are out of scope.
- 34 test patients is a small test set. Patient-level cross-validation would give more reliable estimates.
- Educational project, **not a medical device**.

## Next steps
- Pretrained encoder (e.g. ResNet-34) and comparison against this from-scratch U-Net
- 5-fold patient-level cross-validation
- Grad-CAM on the classification head to show which regions drive the prediction
- "No tumour" class using healthy scans

---

**Dataset citation:** Cheng, J. *et al.* "Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition." PLoS ONE 10(10), 2015. Dataset: figshare, doi:10.6084/m9.figshare.1512427.

Built by **Sanjeevani Barua**, MSc Data Science, Trinity College Dublin.
