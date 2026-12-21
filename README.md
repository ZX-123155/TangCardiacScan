# TangCardiacScan · 肾脏超声连续扫查

本项目把 [Tang 等（2024）](https://doi.org/10.3389/frobt.2024.1383732) 的曲面路径与灰度图像伺服迁移到移动肾脏仿体。主实验使用 [IRCAD TRUSTED](https://www.ircad.fr/research-and-development/dataset-trusted/) 原生三维超声、Renal3D89 的双曲率凸阵探头和三分量有限元模型。保留仓库原名。真机控制代码只接入内存设备，全部结果来自离线仿真。

## 接触后跟随

- 使用 `lmr_ur5` 中的真实接触控制器、标定运动学、运动生成、配准、调力和保护逻辑。[现场配置变更](https://github.com/ZX-123155/lmr_ur5/commit/90bc61e887cd9daf244714c2dc9b0d12ff94cdcb)去掉统一冻结。非定时连续双点扫查持续接收视觉参考，普通单点按压仍固定。移动档保留显式 `--scan-allow-motion` 约束。
- 在 755L 的同一 32 s 运动周期，关闭图像转角、仅改变接触后视觉更新设置。长轴切向偏差 RMS 从 4.623 降到 1.885 mm，横轴从 4.714 降到 1.857 mm。旧冻结组停止进给且维持固定 10 N 目标，在线组继续进给并自适应调整目标。误差对应各自当前应到达的体表点。
- 755L 移动体模长、横轴八线分别完成 343.53 和 346.98 mm 连续进给并卸载。两轴自适应目标最低分别为 9.683 和 9.529 N。相对固定 10 N，跟随时的反馈峰值下降 0.030 和 0.105 N，对各自目标的平均绝对误差均下降不到 0.001 N。
- 图像转角在横轴有 99.56% 的帧达到限幅。五例分别从末线起扫，开启转角后仅一例长轴连续 94 帧满足双人标注几何条件。当前采用已配准的肾脏位置，尚未验证未知位置的自主定位或标准切面成功率。

## 本地查看与复算

[实验结果](docs/TRUSTED实验结果.md)包含视觉触发、力控、图像伺服、病例对照和验证边界。原始数据、场景、录像、传感器记录和本机配置仅在本地。打开 `results/trusted/media/README.md` 可直接选择文件。建议按下列顺序查看。

1. `TRUSTED_755L_long_cycle_8x.mp4` 在约 92 秒内同步显示 UR5、声窗、B 模超声、目标与反馈力、路径及卸载。换用 `transverse` 看横轴，换用 `cycle_1x` 看原速。
2. `TRUSTED_755L_long_follow_AB.mp4` 和 `TRUSTED_755L_transverse_follow_AB.mp4` 用相同 32 s 运动输入，对比接触后冻结与持续刷新视觉参考。
3. `TRUSTED_755L_long_motion_1x.mp4` 的 7.00 s 和 `TRUSTED_755L_transverse_motion_1x.mp4` 的 6.24 s 能看到目标力短暂下降。仿真全景为 `TRUSTED_755L_scene.png`，长轴压入剖面为 `TRUSTED_755L_long_section.png`。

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
