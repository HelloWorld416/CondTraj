# CondTraj

PyTorch implementation of **Fine-Grained Motion Pattern-Guided Conditional
Diffusion for Pedestrian Trajectory Prediction**. 

## Environment

- Python 3.10+
- PyTorch 1.12+
- CUDA 11.3+

```bash
pip install -r requirements.txt
```

## Data Preparation

We provide the preprocessed datasets used in our experiments.

| Dataset | Download |
|:--------|:--------:|
| Stanford Drone Dataset (SDD) | [Google Drive]([SDD_LINK](https://drive.google.com/drive/folders/1azuW_AKYqBjJCBM9UllvNmkNwJszny4B?usp=sharing)) |
| NBA SportVU (NBA) | [Google Drive]([NBA_LINK](https://drive.google.com/drive/folders/1-eu0y9caDBv_EdcepRL5tGEMNrfW77D9?usp=sharing)) |


Please download the corresponding dataset and place it under
`data/` with the following directory structure:

```text
data/
|-- sdd/
|   |-- sdd_train.npy
|   `-- sdd_test.npy
`-- nba/
    |-- nba_train.npy
    `-- nba_test.npy
```


## Configuration

| Dataset | Observation | Prediction | DCT coefficients | Reverse steps | Samples |
| --- | ---: | ---: | ---: | ---: | ---: |
| SDD | 8 | 12 | 10 | 5 | 20 |
| NBA | 10 | 20 | 20 | 5 | 20 |

Training parameters are defined in `configs/sdd.yml` and `configs/nba.yml`.

## Training and Evaluation

Train the motion-pattern classifier before training CondTraj.

SDD:

```bash
python main.py --cfg configs/sdd.yml --mode train_classifier
python main.py --cfg configs/sdd.yml --mode train
python main.py --cfg configs/sdd.yml --mode eval
```

NBA:

```bash
python main.py --cfg configs/nba.yml --mode train_classifier
python main.py --cfg configs/nba.yml --mode train
python main.py --cfg configs/nba.yml --mode eval
```

By default, checkpoints are stored as `checkpoint/<DATASET>/classifier.pt` and
`checkpoint/<DATASET>/condtraj.pt`. Use `--classifier-ckpt` and `--model-ckpt`
to provide custom paths. Evaluation reports APD, minADE, and minFDE.

## License

This project is released under the [Apache License 2.0](LICENSE).

## Acknowledgement

The code implementation borrows from
[HumanMAC](https://github.com/LinghaoChan/HumanMAC) and
[LED](https://github.com/MediaBrain-SJTU/LED). We thank
the authors for sharing their work and code.
