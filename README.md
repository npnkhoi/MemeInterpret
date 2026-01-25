# MemeInterpret: Towards an All-in-one Dataset for Meme Understanding

Data and code accompanying the paper **“MemeInterpret: Towards an All-in-One Dataset for Meme Understanding”** (*EMNLP Findings 2025*)

Paper: https://aclanthology.org/2025.findings-emnlp.871/

## Data

Download images from the [Facebook Hateful Memes Challenge](https://ai.meta.com/tools/hatefulmemes/) into `fhm_image/original/`. If you cannot obtain the official dataset, there is an _unofficial_ dataset hosted on [huggingface](https://huggingface.co/datasets/neuralcatcher/hateful_memes/tree/main/img). Use at your own risk.

<!-- Run this script to prepare data for HatReD:
```bash
mkdir -p data/hatred
wget https://github.com/Social-AI-Studio/HatReD/raw/refs/heads/main/datasets/hatred/annotations/fhm_test_reasonings.jsonl -P data/hatred
wget https://github.com/Social-AI-Studio/HatReD/raw/refs/heads/main/datasets/hatred/annotations/fhm_train_reasonings.jsonl -P data/hatred
``` -->

## Install

```bash
pip install poetry
poetry shell
poetry install
git clone https://github.com/chjwon/LLM_EVAL
```

## Experiments

To be updated

## Cite

```bibtex
@inproceedings{park-etal-2025-memeinterpret,
  title = "{M}eme{I}nterpret: Towards an All-in-One Dataset for Meme Understanding",
  author = "Park, Jeongsik and Nguyen, Khoi P. N. and Park, Jihyung and Kim, Minseok and Lee, Jaeheon and Choi, Jae Won and Ganta, Kalyani and Kasu, Phalgun Ashrit and Sarakinti, Rohan and Vipperla, Sanjana and Sathanapalli, Sai and Vaghani, Nishan and Ng, Vincent",
  booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2025",
  pages = "16073--16087",
  year = "2025",
  address = "Suzhou, China",
  publisher = "Association for Computational Linguistics",
  doi = "10.18653/v1/2025.findings-emnlp.871"
}
```
