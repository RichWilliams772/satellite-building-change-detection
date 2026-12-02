## Clean test set

| Method | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| Image differencing | 10.56 | 17.02 | 13.03 | 6.97 |
| U-Net | 89.83 | 87.10 | 88.44 | 79.28 |
| U-Net + quality aug. | 86.13 | 84.47 | 85.29 | 74.35 |

## Test F1 (%) under degradation of the after image

| Condition | Image differencing | U-Net | U-Net + quality aug. |
|---|---|---|---|
| clean | 13.03 | 88.44 | 85.29 |
| brightness=0.6 | 9.77 | 67.07 | 80.46 |
| brightness=0.8 | 10.73 | 85.65 | 84.36 |
| brightness=1.2 | 13.96 | 87.28 | 84.45 |
| brightness=1.4 | 14.51 | 82.27 | 81.28 |
| blur=1.0 | 12.85 | 80.28 | 84.82 |
| blur=2.0 | 12.72 | 33.84 | 83.72 |
| blur=3.0 | 12.63 | 8.98 | 81.53 |
| jpeg=50 | 12.89 | 84.01 | 84.15 |
| jpeg=30 | 13.00 | 84.76 | 83.31 |
| jpeg=10 | 12.89 | 49.54 | 75.08 |
