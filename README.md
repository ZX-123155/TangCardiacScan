# TangCardiacScan · 肾脏超声连续扫查

基于 [Tang 等 2024](https://doi.org/10.3389/frobt.2024.1383732) 的离线器官迁移实验。主任务为肾脏长轴与横轴。保留仓库原名。目标、边界和验收条件见 [PRD](docs/PRD.md)。所有伺服实验只接受内存执行器，无机器人连接入口。

- 在已有数值肾脏体模上生成两组各 8 条扫查线，使用真实 USForce 灰度与 24 分区图像反馈。
- 体表和数据的空间关系来自仿体约定。图像不提供独立肾脏标准面标注。
- 原始资料、权重、现场配置和逐拍数据均留在本地。仓库只存代码、操作说明与汇总。

## 规划复算

项目专用 conda 环境名为 `tang_cardiacscan`。将 `lmr_ur5`、`ForceU-VLA2` 与本仓库放在同一上级目录。也可以复制 `config.yaml` 为 `config.local.yaml` 后配置这两个根目录。

在具备 Open3D 的 Ubuntu 环境中进入项目根目录运行下列命令。

```bash
conda activate tang_cardiacscan
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m cardiacscan.renal_plan
python -B -m unittest tests.test_math
```

[数据与接口说明](docs/接口.md) · [开发日志](CHANGELOG.md)
