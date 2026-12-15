| Engine | SSIM ↑ | LPIPS ↓ | FID paired ↓ | KID×1000 paired ↓ | FID unpaired ↓ | KID×1000 unpaired ↓ | s / image | GPU memory |
|---|---|---|---|---|---|---|---|---|
| Real photos (best possible for 300 images) | 1 | 0 | 23.78 | -0.16 | 23.78 | -0.16 | – | – |
| Classical (perspective + TPS), CPU | 0.845 | 0.181 | 45.42 | 13.16 | 47.52 | 14.43 | 0.15 | CPU only |
| Ours: classical + our U-Net (stage 1: L1 + SSIM) | 0.901 | 0.134 | 37.60 | 7.37 | 40.23 | 8.74 | 0.22 | 0.8 GB |
| Ours: classical + our U-Net (stage 2: + discriminator) | 0.894 | 0.111 | 33.19 | 3.93 | 35.86 | 5.37 | 0.19 | 0.8 GB |
| CatVTON mix 384×512, 30 steps | 0.853 | 0.157 | 32.00 | 2.79 | 34.59 | 4.12 | 1.62 | 2.2 GB |
| CatVTON mix 768×1024, 30 steps | 0.858 | 0.130 | 30.41 | 2.44 | 34.69 | 4.47 | 8.61 | 3.6 GB |
| CatVTON vitonhd 384×512, 5 steps | 0.867 | 0.128 | 29.76 | 2.46 | 32.87 | 3.14 | 0.34 | 2.2 GB |
| CatVTON vitonhd 384×512, 10 steps | 0.874 | 0.118 | 28.74 | 1.75 | 31.18 | 2.28 | 0.60 | 2.2 GB |
| CatVTON vitonhd 384×512, 20 steps | 0.871 | 0.114 | 27.82 | 0.90 | 30.59 | 1.47 | 1.11 | 2.2 GB |
| CatVTON vitonhd 384×512, 30 steps | 0.871 | 0.114 | 27.42 | 0.72 | 30.31 | 1.28 | 1.62 | 2.2 GB |
| CatVTON vitonhd 384×512, 50 steps | 0.871 | 0.113 | 27.58 | 0.75 | 30.55 | 1.28 | 2.64 | 2.2 GB |
