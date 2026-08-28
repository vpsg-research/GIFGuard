<div align="center">
<h1> [MM'26]GIFGuard: Proactive Forensics against Deepfakes in Facial GIFs via Spatiotemporal Watermarking </h1>

</div>
<div align="center">
<br>
<a href="https://arxiv.org/abs/2604.26519v2"><img src="https://img.shields.io/badge/arXiv-<Paper>-red.svg" alt="Paper"></a>

</div>

## 📰 News
* **[2026-07]** Our paper was accepted to ACM International Conference on Multimedia 2026 **(MM 2026)**!  🎉


## ✨ Highlights

* **🎞️ First Proactive Forensic Watermarking Framework for Facial GIFs:** We propose GIFGuard, the first watermarking framework tailored for proactive deepfake forensics in facial GIFs, extending face proactive forensics from static images to short-loop dynamic media.
* **🧩 Spatiotemporal Encoder-Decoder Design:** We design the Spatiotemporal Adaptive Residual Encoder (STARE) and Deep Integrity Restoration Decoder (DIRD), which jointly embed and recover watermarks in robust spatiotemporal representations to preserve temporal consistency, visual fidelity, and resistance to deepfake reconstruction.
* **📊 GIFfaces Dataset:** We construct GIFfaces, the first large-scale benchmark dataset for proactive face forensics in GIFs, containing 50,000 samples. This dataset bridges the data scarcity in GIF forensic research.

## 📖 Introduction
This is the official repository for the MM 2026 paper *"[GIFGuard: Proactive Forensics against Deepfakes in Facial GIFs via Spatiotemporal Watermarking](https://arxiv.org/abs/2604.26519v2)"*.


<div align="center"> 
  <img width="600" alt="Comparison of proactive forensic paradigms" src="images/fig1.png"> 
</div>

> **Fig. 1: Comparison of proactive forensic paradigms.** : Comparison of proactive forensics paradigms. (a)Existing methods rely solely on spatial features, neglecting
temporal correlations and failing against GIF-based distortions. (b) Our GIFGuard exploits spatiotemporal dependencies to ensure robustness against deepfakes and temporal
manipulations.


## 🧩 Overview
<div align="center"> 
  <img width="800" alt="Overall Architecture of GIFGuard" src="images/fig2.png"> 
</div>

> **Fig. 2: Overview of the GIFGuard framework.** The architecture consists of three key modules: (1) STARE, an encoder that embeds watermarks into the cover GIF; (2) RDS, a simulator that subjects the watermarked GIF to deepfake forgeries and various distortions; and (3) DIRD, an extractor that robustly recovers the watermark from the forged content. 

## 🗂️ Dataset Construction

Existing proactive forensics studies mostly rely on static face image datasets, which are insufficient to cover the dynamic variations and complex backgrounds in real-world forged GIF scenarios. To support model training and fair evaluation in the GIF domain, we construct GIFfaces, the first large-scale dataset for proactive face forensics in facial GIFs. GIFfaces contains 50,000 samples collected from diverse real-world sources, including celebrity interviews and speeches, movie and TV clips, and social media videos, covering typical facial GIF content that is vulnerable to forgery and tampering on social networks.

<div align="center"> 
  <img width="800" alt="Comparison between existing face image datasets and GIFfaces" src="images/fig3.png"> 
</div>

> **Fig. 3: Comparison between existing face image datasets and GIFfaces.** GIFfaces provides richer backgrounds and scene contexts for real-world facial GIF forensics.

<div align="center"> 
  <img width="800" alt="Continuous frames and optical flow visualization of GIFfaces samples" src="images/fig4.png"> 
</div>

> **Fig. 4: Continuous frames and optical flow visualization of GIFfaces samples.** The examples show the natural temporal variations captured by GIFfaces.

> **Note:** GIFfaces is publicly available. Due to the large dataset size (over 20 GB), please contact [cheshupeng@stu.xju.edu.cn](mailto:cheshupeng@stu.xju.edu.cn) to request access.


## 🧬 Training Preparation

* **Environment Setup:** Install the dependencies listed in `requirements.txt`.
```bash
    # 1. Create and activate a new environment with Python 3.8
    conda create -n GIFGuard python=3.8 -y
    conda activate GIFGuard

    # 2. Install PyTorch (Conda is recommended for CUDA compatibility)
    conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=12.1 -c pytorch -c nvidia

    # 3. Install the remaining dependencies
    pip install -r requirements.txt
```
* **Attack Model Preparation:** GIFGuard uses both external forgery models and built-in distortion modules during robustness training and evaluation.

  The following forgery models should be prepared according to their official instructions and placed at the repository root:

  * [SimSwap](https://github.com/neuralchen/SimSwap)
  * [MobileFaceSwap](https://github.com/Seanseattle/MobileFaceSwap)
  * [Ghost](https://github.com/ai-forever/ghost)

  Common non-forgery distortions, such as geometric perturbations and signal degradations, are already provided in the `noises/` folder.

> **Note:** Large third-party pretrained weights are not included in this repository. Please download the required checkpoints for each forgery model from its official project and place them according to that project's instructions.

### 📦 Project Structure

Ensure that your final project directory is organized as follows:

```
GIFGuard/
├── noises/
│   ├── random_crop.py
│   ├── gaussian.py
│   ├── jpeg_utils.py
│   └── ...
├── SimSwap/
├── MobileFaceSwap/
├── Ghost/
├── adv/
├── decoders/
├── encoders/
├── loader/
├── model/
└── new_train/
```

## 🚀 Training

```python
python new_train.py
```

> **Tip:** To retrain GIFGuard, modify the dataset paths, `batch_size`, `epochs`, watermark length, and other training parameters in `new_train.py` according to your needs. To add or remove noise types, edit the `apply_noise`-related code in `model.py`.

## 🧪 Test Command

```python
python test.py
```

> **Tip:** During testing, make sure to select the appropriate trained checkpoint and noise index according to your evaluation setting.

## 🎨 Visualization Results

<div align="center">
  <img width="1000" alt="Visualization results of GIFGuard" src="images/fig5.png">
</div>

> **Fig. 5: Visualization results of GIFGuard.** The examples demonstrate the high visual fidelity of the watermarked frames and the framework's robust defense against mixed attacks, ranging from signal-level distortions to semantic deepfakes.
>
> ## 📚 Citation

If you find our work useful in your research, please consider citing:

```bibtex
@inproceedings{che2026gifguard,
  author = {Che, Shupeng and Guo, Zhiqing and Miao, Changtao and Ma, Dan and Yang, Gaobo},
  title = {{GIFGuard}: Proactive Forensics against Deepfakes in Facial {GIFs} via Spatiotemporal Watermarking},
  year = {2026},
  isbn = {9798400722134},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3767308.3836167},
  doi = {10.1145/3767308.3836167},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  location = {Rio de Janeiro, Brazil},
  series = {MM '26}
}
```
