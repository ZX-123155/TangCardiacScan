# TangCardiacScan · 肾脏超声连续扫查

本项目把 [Tang 等（2024）](https://doi.org/10.3389/frobt.2024.1383732) 的曲面路径与灰度图像伺服迁移到移动肾脏仿体。主实验使用 [IRCAD TRUSTED](https://www.ircad.fr/research-and-development/dataset-trusted/) 原生三维超声、Renal3D89 的双曲率凸阵探头和三分量有限元模型。保留仓库原名。真机控制代码只接入内存设备，全部结果来自离线仿真。

## 接触后跟随

- 使用 `lmr_ur5` 中的真实接触控制器、标定运动学、运动生成、配准、调力和保护逻辑。[现场配置变更](https://github.com/ZX-123155/lmr_ur5/commit/90bc61e887cd9daf244714c2dc9b0d12ff94cdcb)去掉统一冻结。非定时连续双点扫查持续接收视觉参考，普通单点按压仍固定。移动档保留显式 `--scan-allow-motion` 约束。
- 在 755L 的同一 32 s 运动周期，关闭图像转角、仅改变接触后视觉更新设置。长轴切向偏差 RMS 从 4.623 降到 1.885 mm，横轴从 4.714 降到 1.857 mm。冻结组停在起点，在线组继续进给。误差对应各自当前应到达的体表点。
- 连续跟随中，目标力随控制器内部切向误差改变。短线对照中调力后的目标最低 9.644 和 9.665 N。相对固定 10 N，峰值降幅不足 0.04 N，平均跟踪误差没有降低。

## 本地查看与复算

先看 `results/trusted/media/TRUSTED_755L_long_follow_AB.mp4` 和 `TRUSTED_755L_transverse_follow_AB.mp4`。每段 32 s，两个视窗使用同一仿真时间。所有病例文件、图像、录像、传感器记录、场景资产和个人配置只保存在本机。

[TRUSTED 数据与复算步骤](docs/TRUSTED.md)介绍当前模型、输入、安装依赖、验证和局限。[需求及验收](docs/PRD.md)和[开发日志](CHANGELOG.md)记录版本演进。历史 USForce 重建体结果单列在[旧版实验报告](docs/实验报告.md)，旧版命令见[复算记录](docs/复现实验.md)，原有心超论文前端、控制类和坐标定义见[接口](docs/接口.md)。

## 离线快检

使用项目专属 conda 环境 `tang_cardiacscan` 与同级工程 `lmr_ur5`、`ForceU-VLA2/renal-isaac` 和 `ForceU-VLA2/results/Renal3D89`。在 WSL 项目根目录执行。

```bash
conda activate tang_cardiacscan
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m cardiacscan.check --mode control --out results/trusted/env_wsl.json
test -f results/trusted/plans/geometry.json || python -B -m cardiacscan.renal_plan --source trusted
python -B -m cardiacscan.loop --case 755L --kidney long --motion --isc --lanes 8 8 --force-trace --capture --out results/demo_755L
```

运行目录必须是新目录。每条记录都绑定路线和病例文件摘要。姿态、运动和传感器时钟未经过本机实测。这些试验不能用于判断临床标准切面或实机安全性。

数据归属 IRCAD France，[Ndzimbong, Fourniol, Themyr 等（2025）](https://doi.org/10.1038/s41597-025-04467-1)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本地处理含坐标配准、材料形变、超声重切片、网格提取和视频合成。
