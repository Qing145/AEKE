# Project structure

```text
AEKE/
├── data/
│   ├── download_datasets.py
│   ├── check_dataset.py                   
│   ├── FB15K-237/
│   ├── DB15K/
│   └── YAGO15K/
├── src/
│   ├── data.py                
│   ├── batching.py             
│   ├── model.py                
│   ├── params.py               
│   ├── trainer.py              
│   ├── evaluate.py              
│   ├── detect.py                
│   └── train.py                

```

## Installation

```bash
pip install -r requirements.txt
```

Python 3.6+ and PyTorch 2.0+ are required.


## Run

```bash
# Train
python -m src.train \
    --data data/FB15K-237 \
    --output runs/fb237 \
    --dim 128 \
    --batch-size 512

# Evaluate filtered link prediction
python -m src.evaluate --data data/FB15K-237 --checkpoint runs/fb237/best.pt --split test

# Rank candidate triples from least to most confident
python -m src.detect --data data/FB15K-237 --checkpoint runs/fb237/best.pt \
  --input data/FB15K-237/test.txt --output runs/fb237/ranked.tsv
```
