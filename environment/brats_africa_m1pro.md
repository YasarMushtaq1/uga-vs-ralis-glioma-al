# BraTS-Africa runs (R05-R07): Apple silicon environment

| Item | Value |
|---|---|
| Machine | Apple MacBook Pro, M1 Pro chip, 16 GB unified memory |
| OS | macOS 26.5.1 (arm64) |
| Backend | PyTorch MPS (Metal), one device |
| Python | 3.12.16 (conda environment) |
| PyTorch | 2.15.0 |
| NumPy | 2.5.5 |
| Upstream code | RALMIS commit a0b065989a57b6a973b4eaa37eb6c739e8eb3209 + `src/patches/ralmis_mac_mps.patch` + `src/patches/mps_shim.py` |
| Sleep prevention | `caffeinate -i -s` around each launcher |

`mps_shim.py` redirects the `.cuda()` calls and the `torch.cuda.*` helpers of the
upstream code to the MPS device and casts float64 tensors to float32 (MPS has no
float64). It does not change any acquisition rule, model, loss or metric.

Wall-clock times: R05 1.6 h, R06 3.1 h, R07 4.3 h (`experiments/timelines/brats_africa_seed1.log`).
