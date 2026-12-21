# TRUSTED 肾脏超声实验

## 来源与分工

[IRCAD France TRUSTED](https://www.ircad.fr/research-and-development/dataset-trusted/) 提供原生三维超声体、融合分割、融合标志点和两名标注者各自的七点。出处为 [Ndzimbong W., Fourniol C., Themyr L. 等，Scientific Data 12, 615 (2025)](https://doi.org/10.1038/s41597-025-04467-1)，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本地处理包括坐标变换、重采样、三维形变、网格提取、切片和视频合成。使用五个已有左肾超声体 263L、418L、506L、755L 和 861L。未使用 CT。755L 沿用原展示病例，兼作显示和数据支持范围标定样本。

| 组件 | 实际调用和边界 |
|---|---|
| `lmr_ur5` | 原有 `ContactServoSession.step`、`ContactForceReader`、`PhantomTemplate.track`、Pinocchio、Ruckig、接触保护和卸载。`MemoryArm` 是唯一执行器，上一拍指令理想到位。没有连接机器人。 |
| `ForceU-VLA2/results/Renal3D89` | 从原路径只读加载 `calibrated.ValidContact`、`tissue3d.Phantom.response`、`warp.Warp`、`volume.Native` 和 `probe.build_parts`。只复用仿真环境与数据，未执行学习策略或更新权重。 |
| `ForceU-VLA2/renal-isaac` | 复用 URDF、传感器安装、相机、独立图像质量评分等。关节反馈由本工程内存时钟驱动，录像为离屏 OpenGL 回放。未运行 Isaac 关节动力学。 |
| Tang 方法 | 双视点模拟点云、粗细配准、八线蛇形曲面路径、三次样条和法向、24 分区的图像伺服。肾脏位置已在仿体中配准。肩髋校正单独复核，原文心前区比例不参与肾脏定位。 |

### 输入与坐标

- 默认路径在项目 `config.yaml`。Renal3D89 需要 `data/manifest.json` 及源文件、`prepared/<病例>/` 下的 `native.npy`、`mask.npy`、`geometry.json`、`visual_mesh.npz` 和 `surface_check.json`，以及 `full/` 全顶面响应基、`fem/calibration.json` 和原始脚本。原项目的 `prepare.py`、`surface.py` 说明准备方式。版本核对时先检查 `full/valid_fit.json`。不会自动回退到 USForce。
- `extension` 在单进程启动阶段暂时切换工作目录并隔离同名模块，构造完成即恢复路径、模块表和工作目录。批处理使用独立进程。运行时只读外部工程。
- 机械臂世界坐标下的 LMR 探头 +Y 沿声窗长边，+Z 入射。凸阵网格、接触解和图像坐标共用常量旋转 `A=[+Y,-X,+Z]`。对应的局部成像位姿为 `T_local = translate(-shift) @ inv(T_motion) @ T_probe @ A`。安装长度 285 mm 沿用现场轴向假设。图像和力学都用反馈位姿，不使用下一步的期望位置。
- 三套七点中，融合点用于将原生体一次配准到材料坐标。肾盂中心位于仿体中部表面下 64 mm，长轴由两极确定。切片先反解当前场，再经 RAS 和体素仿射采原始灰度。未把分割描边、解剖评分或标志点误差送给控制器。位置先验使本任务不能评价未知肾脏的自动定位。

### 接触与运动

- 65 × 34 mm 的椭圆声窗按 60 / 55 mm 双曲率半径建模。25 × 21 × 9 个网格节点构成 3,840 个八节点单元，顶面力学包含互补接触、垫层、摩擦和松弛。用原版本的 `full` 柔度、响应和 1～14 mm 有效拟合，超限抛错。接触点处的合力矩叠加到传感器力臂项，校验原始和去皮六轴量。
- 原流程从预压开始。此次加入空中接近和释放，未接触时反力、形变和超声为零。0～1 mm 浅压入沿用 1 mm 端点的材料系数，弹性互补解随压入趋零。卸载时若松弛项将给出拉力，单边接触传力和扭矩归零。上述区间独立计数，不算有效标定。仿体采用腹壁力学代理，未做患者个体材料辨识。
- 仿真伺服 125 Hz，力传感器 200 Hz，点云和图像转角更新分别 30 Hz，切片 50 Hz。按采样索引选择不晚于观测时刻的力包和位移场。50 Hz 离散曝光落实到 125 Hz 伺服反馈拍，实际时间看 `tick/125`。三路时戳是模拟时钟，不能代表实机同步已验收。
- 运动于仿真 48 s 开始。周期 32 s，平移峰值为 6.5、1.5、0.45 mm，第二轴频率加倍，偏航峰值 0.35°。ICP 输入来自同一有限元体表的三维位移、刚体运动与深度噪声。模拟全视野，未建完整遮挡、血流、声传播或呼吸引起的器官滑移。原控制器保持 5 mm 或 5° 死区和连续三帧确认逻辑。
- `F_target = 4 + 6 exp(-60 e_t)`，误差以米计，是控制器内部的切向偏差。日志另按真实仿体运动计算同一进给点的切向误差，两者有区别。刚切入跟随时保留稳力阶段交接拍。固定力对照只关闭进程内的自适应分支。

### 成像与评价

- 保留 60° 扇面，宽 156.8 mm，深 145 mm，虚拟原点在声窗后方 60 mm。灰度采样用三线性插值，标签用最近邻。超出原始体、超出有限元实体或无回波的位置保持黑色，不补造组织。
- 最初用完整扇角计算时，中心姿态最边缘分区仅约 14% 有数据。随后在第 1、4、8 条线的首、中、末各取 9 mm 名义压入点，按长横轴各 9 个位置检查原始支持。以每轴至少 80% 姿态满足覆盖为准，在 60、54、48、42、36、30° 中采用最宽可用值 48°。此为本次工程标定。两轴分别 8/9 和 9/9 有效。保持距声窗 22～95 mm 环带、24 分区、均值大于 0.16、整窗至少 70%、最差分区至少 60% 的门槛。无效则保持角度。限幅 ±2°、限速 0.65°/s，受原有力带约束。左右暗区差驱动的旋转围绕 LMR +X，即切面法向，主要改变面内入射方向和视野，不能直接纠正离面误差。
- 原生图像的独立技术检查采用 Renal3D89 的 15～78 mm 区域、覆盖至少 70%、质量指数至少 0.45、接触力至少 1 N。质量指数结合对比度、回声、边缘、饱和与相邻相关。技术检查、允许调角和肾脏几何检查是不同指标。
- 长轴按变形后的七点重拟合参考面，融合点及两套人工标志点分别检查。肾盂离面 ≤5 mm、横向偏心 ≤13 mm、深度为正、平面夹角 ≤0.15 rad、投影跨度比 ≥0.78，且通过技术检查。`joint` 对应融合点，`dual` 同时要求两名标注者的几何条件，`pole_check` 另要求融合双极离面均 ≤5 mm。三者共用融合分割。连续 12 个 50 Hz 采样点按本实验时基判断，原展示 30 Hz 的 12 帧与此时长不同。横轴只报告技术和肾盂离面距离。上述均为研究代理，缺少医师对虚拟切面的独立判读。

## 从已有环境复算

项目根目录下使用专属 conda 环境 `tang_cardiacscan`。两端已验证 Python 3.11.18、NumPy、SciPy、PyYAML、loguru、OpenCV。WSL 用 Open3D、Pinocchio、Ruckig。Windows 另用 nibabel、Pillow、ModernGL、glcontext 和可调用的 FFmpeg / ffprobe。数据读写用 Path。源工程各保留一份，WSL 从挂载目录读相同文件。

### Windows 数据检查

```powershell
conda activate tang_cardiacscan
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m cardiacscan.check --mode data --out results/trusted/env_win.json
python -B -m cardiacscan.trusted.integrity
python -B -m cardiacscan.trusted.accel
python -B -m cardiacscan.trusted.equivalence --out results/trusted/equivalence_win.json
```

`integrity` 按 8 层一批解压 NIfTI，逐体素核验准备的灰度和二值掩膜，同时检查三套标志点、坐标变换、原始清单和分割网格散列。加速选项需要 g++ 与 C++17。编译只生成本地库。`--fast` 仅替换六面体行列式和坐标反解两项数值运算，使用原网格、梯度和迭代门槛。没有编译器时可略过编译、快速内核等价检查、单元内部额外验证，并从闭环和高清重切命令移除 `--fast`，改用原数值方法。

### WSL 计划与运行

```bash
conda activate tang_cardiacscan
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m cardiacscan.check --mode control --out results/trusted/env_wsl.json
python -B -m cardiacscan.trusted.accel
python -B -m cardiacscan.trusted.equivalence --out results/trusted/equivalence_wsl.json
test -f results/trusted/plans/geometry.json || python -B -m cardiacscan.renal_plan --source trusted
python -B -m cardiacscan.trusted.aperture
TANG_INTEGRATION=1 TANG_LMR_TESTS=1 python -B -m unittest discover -s tests
python -B -m cardiacscan.trusted.suite short --fast --out results/repro_trusted
python -B -m cardiacscan.trusted.suite full --fast --out results/repro_trusted
python -B -m cardiacscan.trusted.suite cases --fast --out results/repro_trusted/cases
```

保留与录像绑定的原路径散列。复算用新输出目录，以下命令假定 `results/repro_trusted`，本次本地实测目录是 `results/trusted`。`short` 在末线按 24 mm 截取，含首次达到该距离的离散节点，实际稍长。每轴各有自适应、固定 10 N、冻结参考三组。冻结组在 98 s 请求退出。`full` 固定同一路径、种子、时钟和接触条件，每轴只切换图像伺服。`cases` 对全部五例逐一运行第八线全长，启用转角，重新开始控制回合。`--axes long` 或 `--axes transverse` 可分开执行。`cardiacscan.suite` 是保留的旧版 USForce 批次入口。

### 分项核验

```bash
R=results/repro_trusted
python -B -m cardiacscan.force_audit --folder "$R" --recordings "$R/full_long_isc" "$R/full_transverse_isc" --out "$R/force.json"
python -B -m cardiacscan.trusted.wrench "$R/adaptive_long" "$R/adaptive_transverse" "$R/full_long_isc" "$R/full_transverse_isc"
python -B -m cardiacscan.trusted.field_check "$R/full_long_isc" "$R/full_transverse_isc"
```

`summary.json` 包含执行选项、控制文件散列、数据摘要、力学与终止状态。`servo.csv` 保存逐拍控制和三路时间，`images.csv` 保存跟随期灰度与评分，`force_trace.csv` 保存自适应权重，`contact.f64` 按 `wrench_fields` 定义的小端双精度 200 Hz 记录原始与补偿六轴值、力矩、松弛和力采样时的局部声窗位姿。`wrench` 对全部力包复核姿态、重力、力臂和传感器输出，并按设定步长重算接触互补解。`--stride 1` 可重算每个带载时刻。`field_check` 在各个 50 Hz 保存场上检查每个单元内部的 Bernstein 行列式比值界。该项不覆盖两次成像之间未保存的中间位移场。
