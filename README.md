# <p align=center> Global-to-Snippet Spatiotemporal Modeling with Dual-Spectral Complementary Learning for Skeleton-Based Action Segmentation</p>




<p align="center">
    <img src="image/gsds.jpg"  width="1000"/> <br />
    <em> 
    Figure 1: Overview of the GSDS framework..
    </em>
</p>



## Abstract
Skeleton-based Temporal Action Segmentation (STAS) aims to perform frame-wise action prediction on untrimmed skeleton sequences. Existing methods primarily rely on global spatiotemporal modeling, which struggles to sufficiently capture fine-grained local motion differences and tends to attenuate high-frequency discriminative information, leading to confusion among similar actions. To address these limitations, we propose GSDS, which employs Global-to-Snippet Spatiotemporal Modeling to capture both global spatiotemporal dependencies and locally discriminative motion patterns. We further design Dual-Spectral Complementary Frequency Modeling to jointly capture global spectral characteristics and local time-frequency variations, together with Spectral Prototype Contrastive Learning to enhance the separability of similar actions. Experiments on the PKU-MMD v2 and LARa datasets demonstrate that GSDS achieves superior segmentation performance.

### Enviroment Setup
Within the newly instantiated virtual environment, execute the following command to install all dependencies listed in the `requirements.txt` file.

``` python
pip install -r requirements.txt
```

## Datasets
All datasets can be downloaded from
[SpecScalpel](https://github.com/HaoyuJi/SpecScalpel).


## Get Started

### Training

To train our model on different datasets, use the following command:

```shell
python train.py --dataset PKU-subject --cuda 0
```


### Evaluation

To evaluate the performance of the results obtained after running the training:

```shell
python evaluate.py --dataset PKU-subject --cuda 0
```
