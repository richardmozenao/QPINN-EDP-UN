# Procedencia de los artefactos

Los archivos de `outputs/heat`, `outputs/barrido` y `outputs/sens` se
copiaron de las ejecuciones originales. Todo lo generado vive bajo `outputs/`,
con una subcarpeta por experimento. La columna `sha256` permite
comprobar que el contenido no cambió.

| Archivo | Origen | Bytes | sha256 |
|---|---|---:|---|
| `outputs/heat/classical_seed42_ckpt.pt` | `/tmp/opencode/stage_paper/classical_seed42_ckpt.pt` | 67269 | `5bd0b7686478a0c1` |
| `outputs/heat/classical_seed42_loss.csv` | `/tmp/opencode/stage_paper/classical_seed42_loss.csv` | 99700 | `d0197c02d78bcd5e` |
| `outputs/heat/classical_seed42_metrics.json` | `/tmp/opencode/stage_paper/classical_seed42_metrics.json` | 1019 | `7e8bfeb5185bef90` |
| `outputs/heat/fnn_te_seed42_ckpt.pt` | `/tmp/opencode/stage_paper/fnn_te_seed42_ckpt.pt` | 5536 | `b48e8b8ced9af148` |
| `outputs/heat/fnn_te_seed42_loss.csv` | `/tmp/opencode/stage_paper/fnn_te_seed42_loss.csv` | 93036 | `531a89e945e1c09d` |
| `outputs/heat/fnn_te_seed42_metrics.json` | `/tmp/opencode/stage_paper/fnn_te_seed42_metrics.json` | 1008 | `a00ddcb4dc7c243d` |
| `outputs/heat/qnn_te_seed42_ckpt.pt` | `/tmp/opencode/stage_paper/qnn_te_seed42_ckpt.pt` | 3029 | `03a4af8f48446e88` |
| `outputs/heat/qnn_te_seed42_loss.csv` | `/tmp/opencode/stage_paper/qnn_te_seed42_loss.csv` | 90796 | `0e55544d91ea8032` |
| `outputs/heat/qnn_te_seed42_metrics.json` | `/tmp/opencode/stage_paper/qnn_te_seed42_metrics.json` | 1005 | `2ca319f4849a74fc` |
| `outputs/heat/classical_lam100_seed42_ckpt.pt` | `outputs/previos/heat/classical_seed42_ckpt.pt` | 66981 | `8951e3f10b58ca2b` |
| `outputs/heat/classical_lam100_seed42_loss.csv` | `outputs/previos/heat/classical_seed42_loss.csv` | 100036 | `88f31930f560b47d` |
| `outputs/heat/classical_lam100_seed42_metrics.json` | `outputs/previos/heat/classical_seed42_metrics.json` | 798 | `e41e6426f1f926c4` |
| `outputs/heat/fnn_te_lam100_seed42_ckpt.pt` | `outputs/previos/heat/fnn_te_seed42_ckpt.pt` | 5216 | `44d4bb3f09df822b` |
| `outputs/heat/fnn_te_lam100_seed42_loss.csv` | `outputs/previos/heat/fnn_te_seed42_loss.csv` | 96368 | `442b59065d14f72f` |
| `outputs/heat/fnn_te_lam100_seed42_metrics.json` | `outputs/previos/heat/fnn_te_seed42_metrics.json` | 832 | `497012e61ca502c7` |
| `outputs/heat/qnn_te_lam100_seed42_ckpt.pt` | `outputs/previos/heat/qnn_te_seed42_ckpt.pt` | 2621 | `0c65419fb27cbc55` |
| `outputs/heat/qnn_te_lam100_seed42_loss.csv` | `outputs/previos/heat/qnn_te_seed42_loss.csv` | 57504 | `4a554437f8597cc4` |
| `outputs/heat/qnn_te_lam100_seed42_metrics.json` | `outputs/previos/heat/qnn_te_seed42_metrics.json` | 814 | `59f3f25474b51fa8` |
| `outputs/barrido/classical_nref_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/classical_nref_seed42_metrics.json` | 1018 | `3695171b0f9ddca7` |
| `outputs/barrido/fnn_te_n2_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/fnn_te_n2_seed42_metrics.json` | 1002 | `1796ebc42d52065c` |
| `outputs/barrido/fnn_te_n3_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/fnn_te_n3_seed42_metrics.json` | 1011 | `fc66fb61f99140d8` |
| `outputs/barrido/fnn_te_n4_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/fnn_te_n4_seed42_metrics.json` | 1006 | `b7c7c45938d777d6` |
| `outputs/barrido/fnn_te_n5_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/fnn_te_n5_seed42_metrics.json` | 1011 | `39f3232d74f81cf8` |
| `outputs/barrido/fnn_te_n6_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/fnn_te_n6_seed42_metrics.json` | 1009 | `59c62ef39c6aee6a` |
| `outputs/barrido/fnn_te_n7_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/fnn_te_n7_seed42_metrics.json` | 1007 | `a70130cd61480202` |
| `outputs/barrido/qnn_te_n2_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/qnn_te_n2_seed42_metrics.json` | 998 | `45553746dd7a581c` |
| `outputs/barrido/qnn_te_n3_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/qnn_te_n3_seed42_metrics.json` | 999 | `43da5d6515bf4519` |
| `outputs/barrido/qnn_te_n4_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/qnn_te_n4_seed42_metrics.json` | 998 | `bb1b28cb4023c444` |
| `outputs/barrido/qnn_te_n5_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/qnn_te_n5_seed42_metrics.json` | 1008 | `4fe4ce83b7d81fc1` |
| `outputs/barrido/qnn_te_n6_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/qnn_te_n6_seed42_metrics.json` | 1005 | `2ca319f4849a74fc` |
| `outputs/barrido/qnn_te_n7_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_barrido/qnn_te_n7_seed42_metrics.json` | 1004 | `6d920e5005f4b685` |
| `outputs/barrido/fnn_te_n5_seed42_ckpt.pt` | `/tmp/opencode/stage_best/fnn_te_n5_seed42_ckpt.pt` | 5511 | `3d188a82917853b0` |
| `outputs/barrido/fnn_te_n5_seed42_loss.csv` | `/tmp/opencode/stage_best/fnn_te_n5_seed42_loss.csv` | 94660 | `b1f76fbac41de0d6` |
| `outputs/barrido/qnn_te_n5_seed42_ckpt.pt` | `/tmp/opencode/stage_best/qnn_te_n5_seed42_ckpt.pt` | 2901 | `044bfe0e96d57a95` |
| `outputs/barrido/qnn_te_n5_seed42_loss.csv` | `/tmp/opencode/stage_best/qnn_te_n5_seed42_loss.csv` | 90348 | `f5c503ee0074ca3d` |
| `outputs/barrido/qnn_te_n6_seed42_ckpt.pt` | `/tmp/opencode/stage_paper/qnn_te_n6_seed42_ckpt.pt` | 3029 | `03a4af8f48446e88` |
| `outputs/barrido/qnn_te_n6_seed42_loss.csv` | `/tmp/opencode/stage_paper/qnn_te_n6_seed42_loss.csv` | 90796 | `0e55544d91ea8032` |
| `outputs/sens/classical_lam1000_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/classical_lam1000_seed42_metrics.json` | 1018 | `93be9668d4085f92` |
| `outputs/sens/classical_lam10_n10000_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/classical_lam10_n10000_seed42_metrics.json` | 1019 | `40fe8859bf96f615` |
| `outputs/sens/classical_lam10_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/classical_lam10_seed42_metrics.json` | 1019 | `7e8bfeb5185bef90` |
| `outputs/sens/classical_lam300_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/classical_lam300_seed42_metrics.json` | 1020 | `552e90080eca4d86` |
| `outputs/sens/classical_lam30_n10000_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/classical_lam30_n10000_seed42_metrics.json` | 1023 | `0c035a85d7060d20` |
| `outputs/sens/classical_lam30_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/classical_lam30_seed42_metrics.json` | 1013 | `9fde01a3383a90df` |
| `outputs/sens/classical_n10000_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/classical_n10000_seed42_metrics.json` | 1023 | `df73025c2d75f80f` |
| `outputs/sens/classical_n50000_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/classical_n50000_seed42_metrics.json` | 1025 | `89f986def932accc` |
| `outputs/sens/fnn_te_lam10_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/fnn_te_lam10_seed42_metrics.json` | 1007 | `2c217753b82048b0` |
| `outputs/sens/fnn_te_lam300_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/fnn_te_lam300_seed42_metrics.json` | 1005 | `b99f2b6ef0516135` |
| `outputs/sens/fnn_te_lam30_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/fnn_te_lam30_seed42_metrics.json` | 1009 | `ab576c84d97112e5` |
| `outputs/sens/qnn_te_lam10_seed42_metrics.json` | `/tmp/opencode/remote_metrics/omarchy/outputs_sens/qnn_te_lam10_seed42_metrics.json` | 983 | `2558a7979a8a30cd` |

## Ejecuciones del grid pareado

Los pares de `outputs/ruido_lab/lam30` (16 semillas) y `outputs/ruido_lab/lam10`
(8 semillas) se generaron en la máquina `lab` con `grid_ruido.py`, en CPU y con
4 hilos por ejecución. Los JSON de la FNN a lambda=10 se incorporaron al
repositorio el 13 de diciembre; las clásicas ya estaban.
