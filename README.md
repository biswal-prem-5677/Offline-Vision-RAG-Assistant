<p align="center"><img src="https://raw.githubusercontent.com/biswal-prem-5677/Offline-Vision-RAG-Assistant/main/assets/banner.svg" alt="Offline Vision RAG" width="100%"/></p>

<div align="center">

# 🔎 Offline Vision RAG Assistant

**Search an image collection by picture or by text, entirely offline, with a local LLM re-ranking the results.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0467DF?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</div>

---

## Overview

Offline Vision RAG Assistant is a retrieval-augmented image search system that runs with **no external API calls**. It indexes a folder of images with a CNN encoder trained in this project, retrieves matches with FAISS from either an **image query** or a **text query**, and optionally lets a small local LLM judge and re-rank the candidates.

## Features

- **Image-to-image search:** embeddings come from a CNN trained on CIFAR-100, with no pretrained cloud model involved.
- **Text-to-image search:** text queries are matched against class names using `all-MiniLM-L6-v2` embeddings.
- **Hybrid scoring:** image and text scores are blended (`ALPHA = 0.7`).
- **Local LLM judge:** `TinyLlama-1.1B-Chat` re-scores the top candidates, and the final score combines retrieval (0.6) and judge (0.4).
- **Stale-index detection:** an MD5 comparison warns you when the images changed after the index was built.
- **Polished Streamlit UI:** dark theme, thresholds, pagination and "show all" results.
- **Fully offline:** Hugging Face hub and Transformers run in offline mode (`HF_HUB_OFFLINE=1`).

## Pipeline

```text
Query (image and/or text)
        │
        ├── CNN encoder ──────────► FAISS image index ─┐
        └── MiniLM text encoder ──► class-name matches ─┤
                                                         ▼
                                   Hybrid retrieval and thresholds
                                                         ▼
                              TinyLlama judge re-ranks the top-N candidates
                                                         ▼
                                       Paginated results in Streamlit
```

## Encoder comparison

Retrieval quality of the encoders compared during the project (CIFAR-100):

| Model | Recall@1 | Recall@5 | Recall@10 | Precision@10 | mAP@10 | Vector size |
| :-- | --: | --: | --: | --: | --: | --: |
| Original CNN (from scratch) | 59.9 | 78.8 | 84.9 | 52.9 | 45.7 | 256 |
| ResNet-18 (from scratch) | 72.9 | 81.4 | 84.5 | 71.7 | 68.4 | 256 |
| ResNet-50 (frozen, ImageNet) | 62.7 | 82.8 | 88.7 | 52.0 | 44.2 | 2048 |
| DINOv2 ViT-S/14 (frozen) | 76.4 | 90.7 | 94.2 | 69.0 | 63.1 | 384 |
| CLIP ViT-B/32 (frozen) | 65.2 | 84.4 | 90.2 | 56.2 | 48.6 | 512 |

See `comparison_table.csv`, `evaluation_report.json` and the project report for full details.

## Quick start

```bash
git clone https://github.com/biswal-prem-5677/Offline-Vision-RAG-Assistant.git
cd Offline-Vision-RAG-Assistant
pip install -r requirements.txt

# 1) Obtain the encoder weights: run train_embedding_model.ipynb (e.g. in Colab)
#    and place the downloaded embedding_model.pth in the project root.

# 2) Build the index from any folder of images
python build_index.py --images_dir ./your_images

# 3) Evaluate
python evaluate.py

# 4) Launch the app
streamlit run app.py
```

> The first run needs the `all-MiniLM-L6-v2` and `TinyLlama-1.1B-Chat` models available locally (downloaded once, then used offline).

## Project structure

| File | Purpose |
| :-- | :-- |
| `app.py` | Streamlit interface |
| `build_index.py` | Builds the FAISS index and metadata from an image folder |
| `retrieval.py` | `VisionRetriever`: image, text and hybrid retrieval, stale-index check |
| `llm.py` | Local LLM judge and answer generation |
| `embedding_model.py` | CNN encoder definition and loader |
| `config.py` | Thresholds, weights and model names |
| `evaluate.py` | Precision and self-match evaluation |
| `train_embedding_model.ipynb`, `Final_Image_Embedding_Training.ipynb` | Encoder training |
| `Vision_RAG_Project_Report.docx`, `Literature_Review_Table.docx` | Project report and literature review |

## Known limitations

- The judge is text-only and cannot see the images directly.
- Text search matches CIFAR-100 class names only.
- The CNN is trained on 64×64 CIFAR-100 images, so features are weaker on real-world photos.
- The judge may not improve precision on out-of-distribution images.

## Author

Built by **[Priyabrata Biswal](https://github.com/biswal-prem-5677)**.
