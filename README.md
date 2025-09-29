# WasViT: Wavelet-Based Attention on Spatial-Frequency for Vision Transformers

![Acc](./fig1.png)
This paper introduces WasViT, a novel vision transformer that effectively captures both local and global contextual information within spatial-frequency domain. Recent studies on window-based vision transformers have struggled to capture global dependencies due to their reliance on fixed-size windows. To address this limitation, WasViT employs a wavelet-based stem that encodes spatial-frequency information and projects the feature map into 1-level spectral subbands, thereby enhancing intra- and inter-subband representational correlations. By exploiting frequency-localized features across multi-level spectral subbands, WasViT strengthens its understanding of global context beyond the spatial domain. Experimental results on the ImageNet-1K classification benchmark show that WasViT, with 100M parameters and 22.3G FLOPs, achieves an 85.7% top-1 accuracy when trained from scratch. This performance sets a new state of the art among vision transformers with comparable model complexity.

![Model](./fig3.png)

## Requirements

```
pip install -r requirements.txt
```

## Results

### ImageNet-1K Trained Models

|   Model   | Resolution | Params (M) | Flops (G) | Top-1 Acc | Download |
| :-------: | :--------: | :--------: | :-------: | :-------: | :------: |
| WasViT-P1 |   224x224  |     5.0    |    1.04   |   79.3%   | [here](https://drive.google.com/file/d/1uVRpwQrGuua4aqRbl98TJJM3FxzgLFR8/view?usp=sharing) |
| WasViT-P2 |   224x224  |     6.0    |    1.35   |   80.5%   | [here](https://drive.google.com/file/d/1549ck87uPED2o9lnxRZV9f-TDzScw2Ud/view?usp=sharing)    |
| WasViT-N  |   224x224  |    10.6    |    1.97   |   82.2%   | [here](https://drive.google.com/file/d/14hRG10d8tOF9D9G9ud5p51yyszajeBZa/view?usp=sharing)    |
| WasViT-T  |   224x224  |    23.3    |    4.6    |   84.1%   | [here](https://drive.google.com/file/d/1REKQXtoR0rq54mU_qyGNaLuQ9ifaUGvx/view?usp=sharing) |
| WasViT-S  |   224x224  |    41.7    |    7.5    |   84.7%   | [here](https://drive.google.com/file/d/1w4YkdQSzakzRmnWhVzt9sdpXsTVzl8Lo/view?usp=sharing) |
| WasViT-M  |   224x224  |    69.7    |   12.4    |   85.3%   | [here](https://drive.google.com/file/d/13j7trl_-1dQ6GA8ZVHv8_WtU9a0qpu-g/view?usp=sharing) |
| WasViT-B  |   224x224  |   100.0    |   17.0    |   85.5%   | [here](https://drive.google.com/file/d/1c88koh9amhwSXwwHVkbAi4Hpr8-WOwU-/view?usp=sharing)    |
| WasViT-B  |   256x256  |   100.0    |   22.2    |   85.7%   | [here](https://drive.google.com/file/d/1WRlJcsAgskN2w_S7lhH_5fsVXjUMl6Gy/view?usp=sharing)    |

### ImageNet-1k FineTuned
|   Model   | Resolution | Params (M) | Flops (G) | Top-1 Acc | Download |
| :-------: | :--------: | :--------: | :-------: | :-------: | :------: |
| WasViT-T  |   384x384  |    23.3    |   14.1    |   85.3%   | [here](https://drive.google.com/file/d/1f_k1UMx_mNMYA-oTOO8QFv3DgIqM6Otl/view?usp=sharing)    |
| WasViT-S  |   384x384  |    41.8    |   22.9    |   85.8%   | [here](https://drive.google.com/file/d/17vlNbO7Gx8MSzdsolY0iDyAZYqXWF8oj/view?usp=sharing) |
| WasViT-M  |   384x384  |    69.7    |   37.8    |   86.2%   | [here](https://drive.google.com/file/d/1_LxJhS--bqtXW5usRVEQyUKlqSeKMVHb/view?usp=sharing) |
| WasViT-B  |   384x384  |   100.0    |   51.7    |   86.3%   | [here](https://drive.google.com/file/d/1EsxD7Hwgtd0dwWF8s-spq8BLnOjLf4gq/view?usp=sharing) |

### Train
The code to train WasViT on ImageNet-1k.
```shell
bash ./scripts/wasvit_t_224_1k.sh /path/to/imagenet-1k num_gpus
```

### Anaylysis 
The code to validate accuracy of WasViT.
```shell
python validate.py /path/to/imagenet-1k --model wasvit_t_224 --checkpoint /path/to/checkpoint --img-size 224
```

The code to count params and flops of WasViT variants
```shell
python get_flops.py --model wasvit_t_224  --img-size 224
```

The code to visuallize Grad-CAM activation maps
```shell
python cam_image.py --data-dir ./images --checkpoint /path/to/checkpoint
```
![cam_image](./fig2.png)

### Object Detection
|   Method   | Backbone |   Pretrain  | Resolution | Params | FLOPS  | Lr schd | box mAP | AP50 | AP75 | mask mAP | AP50 | AP75 | Download |
| :--------: | :------: | :---------: | :--------: | :----: | :----: | :-----: | :-----: | :--: | :--: | :------: | :--: | :--: | :------: |
| Mask R-CNN | WasViT-T | ImageNet-1K | 1120 x 896 |  42.7M | 254.6G |  MS 3x  |   48.6  | 70.6 | 53.6 |   43.7   | 67.6 | 47.2 | [here](https://drive.google.com/file/d/1hU18OHPWalD48PM0dslPKsBkUdHZDS6v/view?usp=sharing) |

|       Method       | Backbone |   Pretrain  | Resolution | Params | FLOPS |  Lr schd   | box mAP | AP50 | AP75 | mask mAP | AP50 | AP75 | Download |
| :----------------: | :------: | :---------: | :--------: | :----: | :---: | :--------: | :-----: | :--: | :--: | :------: | :--: | :--: | :------: |
| Cascade Mask R-CNN | WasViT-T | ImageNet-1K | 1120 x 896 |  80.5M |  733G | GIOU+MS 3x |  52.3   | 71.1 | 56.6 |  45.2    | 68.4 | 49.0 | [here](https://drive.google.com/file/d/1mZ5UP8AWYX393yH_sGo9OU0xc14u_XSv/view?usp=sharing) |
| Cascade Mask R-CNN | WasViT-S | ImageNet-1K | 1120 x 896 |  98.9M |  788G | GIOU+MS 3x |  53.2   | 72.2 | 57.9 |  46.0    | 69.6 | 49.9 | [here](https://drive.google.com/file/d/1c7geqYmchrMUGZIa9KDI31Khdzu5tUxk/view?usp=sharing) |
| Cascade Mask R-CNN | WasViT-M | ImageNet-1K | 1120 x 896 | 126.7M |  885G | GIOU+MS 3x |  53.6   | 72.4 | 58.2 |  46.4    | 69.8 | 50.5 | [here](https://drive.google.com/file/d/1lehb6UxvK8c3C9v9uYMqVdiBb8JblAxO/view?usp=sharing) |


### Video Prediction on Moving MNIST
| Architecture |   Setting  | Params | FLOPs |  MSE  |  MAE  |  SSIM  |  PSNR | Download |
| :----------: | :--------: | :----: | :---: | :---: | :---: | :----: | :---: | :------: |
|   WasViT     |  200 epoch |  37.6M | 14.0G | 25.68 | 75.59 | 0.9317 | 38.38 | [here](https://drive.google.com/file/d/1I9gRwAwVD-_zufah7HYSVu4BhjBqKIk9/view?usp=sharing) |
|   WasViT     | 2000 epoch |  37.6M | 14.0G | 16.37 | 53.57 | 0.9579 | 39.26 | [here](https://drive.google.com/file/d/14YQfmXi_P6R8GTh1h0VSmND0Iea-UEgo/view?usp=sharing) |
