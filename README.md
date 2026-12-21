# TangCardiacScan · 肾脏超声连续扫查

将 [Tang 等（2024）](https://doi.org/10.3389/frobt.2024.1383732) 的体位校正、曲面路径与图像伺服方法用于肾脏仿体。保留原仓库名。核心问题是探头接触后能否跟随移动仿体，超声反馈又改变了什么。

**本地先看 `results/media/UR5_contact_AB.mp4`。** 同一段横轴仿体运动下，左侧冻结视觉参考，右侧保持更新。再看 `UR5_transverse_cycle_8x.mp4` 和 `UR5_long_cycle_8x.mp4`，能看到接近、接触、八线往返与卸载。照片是 `UR5_kidney_scene.png`，带同一时刻超声的截图是 `UR5_kidney_sync.png`。本仓库不上传原图、逐帧文件、视频、权重和本机配置。

## 已验证的范围

- 运动仿体动态扫查开启图像伺服后，长轴 343.63 mm、横轴 347.15 mm 均完成并卸载。跟随期切向均方根误差分别为 0.85、0.91 mm，法向力相对自适应目标的平均绝对误差为 0.184、0.172 N。
- 运动开始后首个 32 s，在同一条短程任务中关闭图像转角修正，旧配置到新配置的横轴切向均方根误差从 4.71 降到 1.48 mm。旧配置在 A 点保持。两组均采集深度，区别在于控制器使用的参考。
- 运动、力控、配准与保护调用 `lmr_ur5` 现场工程。对应的[配置变更](https://github.com/ZX-123155/lmr_ur5/commit/90bc61e887cd9daf244714c2dc9b0d12ff94cdcb)去掉了统一冻结设置。普通单点仍固定，非定时连续双点接触后更新视觉。移动档仍需显式启用 `--scan-allow-motion`。本项目只允许内存执行器，没有启动真机。
- 自适应接触力已启用。完整移动扫查中长轴、横轴的目标力最低为 9.676、9.538 N。额外四次短程对照核验了 12,378 个调力拍。与固定 10 N 相比，峰值仅略降，平均力误差没有降低。详见[调力实验](docs/实验报告.md)。
- 超声由 [USForce](https://huggingface.co/datasets/usvla/USForce/tree/3c1fd775995ddfb62c279ca6ee2aca0e5e43fd65) 的二维示教帧重建后按当拍位姿和组织形变重切。没有独立解剖标注。可计算转角的比例、灰度与到达终点均不能证明取得标准切面。

## 入口

| 需要做的事 | 文档 |
|---|---|
| 查看整组指标、失败工况、局限和后续验证顺序 | [实验报告](docs/实验报告.md) |
| 复算、录像、回读并检查时间同步 | [复现实验](docs/复现实验.md) |
| 查看坐标系、真实控制类、数据结构与使用约束 | [数据与接口](docs/接口.md) |
| 核对设计与变更 | [需求与验收](docs/PRD.md) · [开发日志](CHANGELOG.md) |

## 快速验证

两侧均使用项目专属 conda 环境 `tang_cardiacscan`。默认目录为同级的 `lmr_ur5`、`ForceU-VLA2/renal-isaac` 和本仓库。依赖已有控制工程、数据、传感器参数和标定文件。首次运行请按[复现实验](docs/复现实验.md)准备。进入 WSL 项目根目录执行下列离线检查。

```bash
conda activate tang_cardiacscan
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m cardiacscan.check --mode control --out results/renal/env_wsl.json
# 仅在尚无路线时生成，保留已有记录所对应的路线与哈希
test -e results/renal/long.npz || python -B -m cardiacscan.renal_plan
TANG_INTEGRATION=1 TANG_LMR_TESTS=1 python -B -m unittest discover -s tests
python -B -m cardiacscan.suite movement --folder results/demo_movement --jobs 2
```

每次闭环执行使用新输出目录。复核已有实验用 `--check-only`，无需重复求解。
