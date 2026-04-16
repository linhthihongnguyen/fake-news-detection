# Multimodal Fake News Detection
### ViT + BERT + Cross-Attention Fusion | PyTorch

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-80.3%25-green)

A multimodal deep learning system that detects fake news by jointly analyzing news images and headlines using a custom cross-attention fusion architecture built in PyTorch.

---

## Architecture

```
Image → ViT-B/16  → (768-dim) ─┐
                                 ├→ Cross-Attention → FC(512) → ReLU → Dropout → FC(2)
Text  → BERT-base → (768-dim) ─┘
```

- **Visual Encoder** — Pre-trained ViT-B/16, CLS token → 768-dim image embedding
- **Text Encoder** — Pre-trained BERT-base-uncased, CLS token → 768-dim text embedding
- **Cross-Attention Fusion** — Bidirectional, 8 heads, residual connections + LayerNorm → 1,536-dim → binary classifier

---

## Results

| Model | Test Accuracy | Test F1 |
|---|---|---|
| Image-only (ViT) | 71.3% | 0.711 |
| Text-only (BERT) | 79.0% | 0.790 |
| Concat fusion | 81.8% | 0.818 |
| **Cross-attention (ours)** | **80.3%** | **0.803** |

---

## Key Findings

- Multimodal fusion outperforms both unimodal baselines
- Text carries stronger predictive signal than image
- Gradual encoder unfreezing produced a significant boost at epoch 3 (Val F1: 0.766 → 0.834)
- The model is a **consistency checker, not a truth verifier** — it detects image-text mismatches but cannot identify coordinated misinformation where both modalities are fabricated yet consistent

---

## Dataset

[Fakeddit](https://github.com/entitize/Fakeddit) — Reddit-based multimodal fake news benchmark with 1M+ samples. We used a balanced subset of 9,760 samples (4,880 real, 4,880 fake) due to expired image URLs.

---

## Installation

```bash
git clone https://github.com/thihonglinhnguyen/fake-news-detection
cd fake-news-detection
pip install -r requirements.txt
```

---

## Usage

**Run the notebook:**
Open `notebook.ipynb` in Kaggle or Jupyter. Add the following datasets:
- `thihonglinhnguyen/fakeddit-tsv`
- `thihonglinhnguyen/fakeddit-images`
- `thihonglinhnguyen/fakeddit-results`

**Load the trained model:**
```python
import torch

model = FakeNewsDetector(freeze_encoders=False)
model.load_state_dict(torch.load("best_model.pt", map_location="cpu"))
model.eval()
```

**Live demo:** [huggingface.co/spaces/linhnguyen799/fake-news-detector](https://huggingface.co/spaces/linhnguyen799/fake-news-detector)

---

## Project Structure

```
fake-news-detection/
├── README.md
├── notebook.ipynb
├── report.pdf
├── app.py
└── requirements.txt
```

---

## Requirements

PyTorch 2.0+, HuggingFace Transformers, torchvision, scikit-learn, Gradio, pandas, matplotlib. See `requirements.txt` for full list.

---

## Citation

```bibtex
@inproceedings{nakamura2020fakeddit,
  title={r/Fakeddit: A New Multimodal Benchmark Dataset for Fine-grained Fake News Detection},
  author={Nakamura, Kai and Levy, Sharon and Wang, William Yang},
  booktitle={LREC},
  year={2020}
}
```

---

## References

1. Nakamura et al. (2020). *r/Fakeddit*. LREC. https://aclanthology.org/2020.lrec-1.755/
2. Dosovitskiy et al. (2021). *An Image is Worth 16x16 Words*. ICLR. https://arxiv.org/abs/2010.11929
3. Devlin et al. (2019). *BERT*. NAACL. https://aclanthology.org/N19-1423/
4. Luo et al. (2021). *NewsCLIPpings*. EMNLP. https://arxiv.org/abs/2104.05893
