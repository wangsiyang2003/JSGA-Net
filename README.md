# JSGA-Net

[Trained checkpoints on Hugging Face](https://huggingface.co/wsywsywsy/JSGA-Net/tree/main)

## Pretrained backbone weights

For training, download the checkpoint for your backbone from [OpenGVLab/DCNv4 on Hugging Face](https://huggingface.co/OpenGVLab/DCNv4/tree/main). Keep the original filename and place it in `JSGA-Net-Main/pretrained/` for main experiments or `JSGA-Net-Ablation/pretrained/` for ablation experiments.

- FlashInternImage-B: [mask2former_flash_internimage_b_640_160k_ade20k_ss.pth](https://huggingface.co/OpenGVLab/DCNv4/blob/main/mask2former_flash_internimage_b_640_160k_ade20k_ss.pth)
- FlashInternImage-L: [mask2former_flash_internimage_l_640_160k_ade20k_ss.pth](https://huggingface.co/OpenGVLab/DCNv4/blob/main/mask2former_flash_internimage_l_640_160k_ade20k_ss.pth)

## Main experiments

### Training

```bash
(cd JSGA-Net-Main && python3 run.py train refsegrs-full-large-480-seed2401 --bert-path ../bert-base-uncased)
(cd JSGA-Net-Main && python3 run.py train rrsisd-full-large-800-seed2401 --bert-path ../bert-base-uncased)
(cd JSGA-Net-Main && python3 run.py train risbench-full-large-512-seed2401 --bert-path ../bert-base-uncased)
```

### Validation with published checkpoints

```bash
(cd JSGA-Net-Main && python3 run.py val refsegrs-full-large-480-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/refsegrs.pth)
(cd JSGA-Net-Main && python3 run.py val rrsisd-full-large-800-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/rrsisd.pth)
(cd JSGA-Net-Main && python3 run.py val risbench-full-large-512-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/risbench.pth)
(cd JSGA-Net-Main && python3 run.py val refsegrs-full-large-512-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/refsegrs512.pth)
```

### Testing with published checkpoints

```bash
(cd JSGA-Net-Main && python3 run.py test refsegrs-full-large-480-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/refsegrs.pth)
(cd JSGA-Net-Main && python3 run.py test rrsisd-full-large-800-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/rrsisd.pth)
(cd JSGA-Net-Main && python3 run.py test risbench-full-large-512-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/risbench.pth)
(cd JSGA-Net-Main && python3 run.py test refsegrs-full-large-512-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/refsegrs512.pth)
```

## Ablation experiments

### Training

```bash
(cd JSGA-Net-Ablation && python3 run.py train refsegrs-jsae_no_esw-large-480-seed2401 --bert-path ../bert-base-uncased)
(cd JSGA-Net-Ablation && python3 run.py train refsegrs-jsae_pwam-large-480-seed2401 --bert-path ../bert-base-uncased)
(cd JSGA-Net-Ablation && python3 run.py train rrsisd-jsae_no_esw-large-800-seed2401 --bert-path ../bert-base-uncased)
(cd JSGA-Net-Ablation && python3 run.py train rrsisd-jsae_pwam-large-800-seed2401 --bert-path ../bert-base-uncased)
```

### Validation with published checkpoints

```bash
(cd JSGA-Net-Ablation && python3 run.py val refsegrs-jsae_no_esw-large-480-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/refsegrs-ab-model/var7.pth)
(cd JSGA-Net-Ablation && python3 run.py val refsegrs-jsae_pwam-large-480-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/refsegrs-ab-model/var8.pth)
(cd JSGA-Net-Ablation && python3 run.py val rrsisd-jsae_no_esw-large-800-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/rrsisd-ab-model/var7.pth)
(cd JSGA-Net-Ablation && python3 run.py val rrsisd-jsae_pwam-large-800-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/rrsisd-ab-model/var8.pth)
```

### Testing with published checkpoints

```bash
(cd JSGA-Net-Ablation && python3 run.py test refsegrs-jsae_no_esw-large-480-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/refsegrs-ab-model/var7.pth)
(cd JSGA-Net-Ablation && python3 run.py test refsegrs-jsae_pwam-large-480-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/refsegrs-ab-model/var8.pth)
(cd JSGA-Net-Ablation && python3 run.py test rrsisd-jsae_no_esw-large-800-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/rrsisd-ab-model/var7.pth)
(cd JSGA-Net-Ablation && python3 run.py test rrsisd-jsae_pwam-large-800-seed2401 --bert-path ../bert-base-uncased --checkpoint ../weights/rrsisd-ab-model/var8.pth)
```
