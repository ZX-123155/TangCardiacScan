# TRUSTED 肾脏超声实验

[实验结果与局限](TRUSTED实验结果.md)给出接触后跟随、调力、灰度伺服及病例对照。本页记录实现边界和复算方法。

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

两端在项目专属 conda 环境 `tang_cardiacscan` 使用 Python 3.11.18 和 loguru 0.8.0。源工程各保留一份，WSL 从挂载目录读相同文件。

| 环境 | 已核对的依赖 | 用途 |
|---|---|---|
| WSL Ubuntu 22.04 | NumPy 2.4.6、SciPy 1.17.1、PyYAML 6.0.3、OpenCV 5.1.0、Open3D 0.20.0、Pinocchio 4.1.0、Ruckig 0.19.4 | 计划、接触控制和复演 |
| Windows | NumPy 1.26.4、SciPy 1.15.3、PyYAML 6.0.5、OpenCV 4.11.0、nibabel 5.4.2、Pillow、ModernGL、glcontext、FFmpeg / ffprobe | 数据校验、高清重切、离屏渲染与回读 |

启动前核对 `lmr_ur5` 的 `records/phantom_follow_profile_001.yaml`、`records/vision_tracking.local.yaml`、现场配置引用的标定 URDF 和网格。从原仿真工程只取设备、环境模型或坐标数据。接触、调力和运动确认的执行入口见 `cardiacscan/live.py`。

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

### 补充对照和汇总

以下命令同样在 WSL 工程根目录执行，保留前述单线程设置。`full_fixed` 保留图像伺服和在线视觉参考，只把目标力固定为 10 N。`motion` 使用末线短程，运行静止、纯平移和纯偏航三种工况。`cases_base` 使用相同病例的末线，关闭转角。

```bash
R=results/repro_trusted
python -B -m cardiacscan.trusted.suite full_fixed --fast --out "$R"
python -B -m cardiacscan.trusted.suite cases_base --fast --out "$R/cases_base"
python -B -m cardiacscan.trusted.suite motion --fast --out "$R"
python -B -m cardiacscan.onset "$R/adaptive_long" "$R/adaptive_transverse" "$R"/full_*_isc --plans results/trusted/plans --limits results/trusted/env_wsl.json --out "$R/onset.json"
python -B -m cardiacscan.onset "$R/yaw_long" "$R/yaw_transverse" "$R/small_long" "$R/small_transverse" --plans results/trusted/plans --limits results/trusted/env_wsl.json --out "$R/threshold_onset.json"
python -B -m cardiacscan.trusted.gate "$R"/full_*_isc "$R/adaptive_long" "$R/adaptive_transverse" "$R/yaw_long" "$R/yaw_transverse"
python -B -m cardiacscan.trusted.wrench "$R"/full_*_isc --stride 1
for pack in "$R"/*/contact.f64 "$R"/cases*/*/contact.f64
do
  run=$(dirname "$pack")
  if [[ "$run" != *_isc ]]; then
    python -B -m cardiacscan.trusted.wrench "$run"
  fi
done
python -B -m cardiacscan.force_audit --folder "$R" --full-pairs --recordings "$R"/full_*_isc --out "$R/force.json"
python -B -m cardiacscan.trusted.results --root "$R" --inputs results/trusted --groups short motion full full_fixed cases cases_base
```

- `--root` 指运行输出，`--inputs` 对应包含 `integrity.json` 和 `plans/` 的目录。两者在本次试验中都为 `results/trusted`。配对前检查源文件、配置、各选项、输入数据、轨迹散列和行程。重新生成轨迹可能产生微小数值差异，不能把新旧计划混作同一对照。
- `force_audit` 在 `paired` 中只比较同一时刻两条记录都在跟随的伺服拍。按 `tick × force_hz // 125` 复核源包号。统计阈值 `--drop-n` 默认 0.1 N，用于说明调力幅度，不改控制参数。
- `onset` 按 125 Hz 理想运动计算计划路径上的最大刚体位移，与现场代码实际置位的补偿标志比较。`trusted.gate` 逐拍复演运动开始后前 8 秒及之前全部过程，先检查各控制字段与旧记录一致，另行估计不含局部形变的点云。旁路保留同样的刚体运动、探头排除区、随机数种子、三帧中值滤波和确认逻辑。两路各自使用 `ScanMotionMonitor`。只有含局部形变的观测驱动闭环。此项仅用于分析识别时机。
- 关节反馈、视觉参考和超声的时刻按同一条模拟时轴对齐。`images.csv` 在本拍控制更新前记录当前可用的声束转角和进给，`servo.csv` 和视频台账记录该拍产生的指令与进给。转角指令不是附带标定误差和执行动态的实测角度。

### 重放和视频校验

在 Windows 端激活 `tang_cardiacscan`。OpenGL 3.3 及以上，字体使用微软雅黑、Consolas、Bahnschrift。确保可以从 PATH 调用 FFmpeg 和 ffprobe。本次使用 RTX 3060 Laptop 编码，无 NVENC 时去掉 `--codec h264_nvenc` 用 libx264。机械臂取自原 URDF 对应的七个可视网格。使用本机 ROS 2 Humble 时在 WSL 工程根目录把 `/opt/ros/humble/share/ur_description/meshes/ur5/visual/*.dae` 复制到 `local/ur5_visual/`。没有此目录时使用已有碰撞网格。视图中的半透明体表、肾脏着色和声束剖面仅为解释位置关系，不进入灰度控制或评分。

```powershell
conda activate tang_cardiacscan
$r = "results/repro_trusted"
$p = "results/trusted/plans"
$m = "$r/media"
New-Item -ItemType Directory -Force -Path $m | Out-Null
foreach ($axis in @("long","transverse")) {
    $path = "$r/full_${axis}_isc"
    $dest = "$m/TRUSTED_755L_$axis"
    $route = "$p/$axis.npz"
    python -B -m cardiacscan.trusted.hd $path --case 755L --stride 2 --detail 45 80 --fast
    $opts = @("--run",$path,"--route",$route,"--native-hd","--codec","h264_nvenc","--quality","16")
    python -B -m cardiacscan.render video @opts --speed 8 --all-phases --out "${dest}_cycle_8x.mp4"
    python -B -m cardiacscan.render video @opts --speed 1 --all-phases --out "${dest}_cycle_1x.mp4"
    python -B -m cardiacscan.render video @opts --speed 1 --start 45 --duration 35 --out "${dest}_motion_1x.mp4"
    $movies = @("${dest}_cycle_8x.mp4","${dest}_cycle_1x.mp4","${dest}_motion_1x.mp4")
    python -B -m cardiacscan.media_audit --run $path --route $route --recording --interval 1 --video @movies --out "$m/${axis}_check.json"
    python -B -m cardiacscan.comparison --route $route --frozen "$r/frozen_$axis" --live "$r/adaptive_$axis" --interval 1 --codec h264_nvenc --quality 16 --out "${dest}_follow_AB.mp4"
}
python -B -m cardiacscan.render photo --run "$r/full_long_isc" --route "$p/long.npz" --at 717.78 --out "$m/TRUSTED_755L_scene.png"
python -B -m cardiacscan.render frame --run "$r/full_long_isc" --route "$p/long.npz" --native-hd --at 717.78 --out "$m/TRUSTED_755L_sync.png"
python -B -m cardiacscan.render frame --run "$r/full_transverse_isc" --route "$p/transverse.npz" --native-hd --at 380.50 --out "$m/TRUSTED_755L_transverse_sync.png"
python -B -m cardiacscan.render frame --run "$r/full_long_isc" --route "$p/long.npz" --native-hd --at 52 --out "$m/TRUSTED_755L_long_force.png"
python -B -m cardiacscan.render frame --run "$r/full_transverse_isc" --route "$p/transverse.npz" --native-hd --at 51.24 --out "$m/TRUSTED_755L_transverse_force.png"
python -B -m cardiacscan.render section --run "$r/full_long_isc" --route "$p/long.npz" --at 717.78 --out "$m/TRUSTED_755L_long_section.png"
python -B -m cardiacscan.render section --run "$r/full_transverse_isc" --route "$p/transverse.npz" --at 380.50 --out "$m/TRUSTED_755L_transverse_section.png"
python -B -m cardiacscan.media_audit --run "$r/full_long_isc" --route "$p/long.npz" --photo "$m/TRUSTED_755L_scene.png" "$m/TRUSTED_755L_sync.png" "$m/TRUSTED_755L_long_section.png" "$m/TRUSTED_755L_long_force.png" --out "$m/long_photos.json"
python -B -m cardiacscan.media_audit --run "$r/full_transverse_isc" --route "$p/transverse.npz" --photo "$m/TRUSTED_755L_transverse_sync.png" "$m/TRUSTED_755L_transverse_section.png" "$m/TRUSTED_755L_transverse_force.png" --out "$m/transverse_photos.json"
```

高清重切先在相同病例、反馈位姿和三维材料位移下复算 112 × 112 控制图像，逐像素比对原灰度和支持掩膜。通过后再从体数据直接采样 448 × 448 图像。声束剖面使用控制图像。右侧高清窗口按 156.8∶145 的物理宽深比显示，采用固定窗 [45,175]，不改变控制器输入。无接触或原始无支持区保持黑色，底部黑边来自数据边界。冻结与在线对照视频的两个小窗使用各自的 112 像素控制图像。

- `--stride 16` 仅生成 8 倍速所需的规则帧。`--stride 2` 生成原速全程，已包含 8 倍速所需的帧，均另存末帧。`--detail 45 80` 补齐以 45 s 为起点的原速片段。`--prefill-from 88` 可由另一进程先计算后段，全片索引仍须从头校验。可用 `--hd-timeout 300` 在重切过程中等待同编号帧。超时即报错。
- 文件名相同会拒绝再次录制。`*.frames.csv` 给出播放帧号、采集索引、伺服拍、模拟时间、弧长、测量力和转角。`media_audit` 检查该曝光首次可用的伺服拍、跟随阶段、目标力、运动补偿状态、关节正解、声窗变换、位移场及力包索引，再逐帧解码 MP4 对照实际超声窗，阈值为每帧灰度平均绝对误差 ≤3。`comparison` 同时检查两路的仿体运动矩阵与时间。原速全程和加速版本分开验证时另存 `*_raw_check.json`。
- `--at` 按 50 Hz 采样编号寻址。截图与影片共用同一条记录。长轴第 35,889 帧对应模拟 717.784 s，横轴第 19,025 帧对应模拟 380.504 s。摄影机视角、透明材料和展示角度均为本项目选择。原三维超声来自公开数据，影片是闭环记录的离屏渲染。

### 识读照片

- `photo` 使用机械臂全景。`frame` 使用和视频相同的仪表与高清超声窗。核对编号、反馈时间、力和路线进度后，再把四张 `frame` 中不含深度刻度的灰度区域逐像素与重切片比对。
- `section` 沿当前声束中心面剖开体模。以三维形变后的单元棱与中心面求交，直线连接相邻交点。蓝色纹理来自 448 像素重切片，珊瑚色来自融合分割。特写为避免遮挡隐藏机械臂连杆。格线表示有限元结构，颜色未编码应力或声压。录像左下角小窗用 112 像素的控制帧，右侧 B 模窗使用同一曝光的 448 像素重切片。

### 全部含反馈帧的回合

如需复核固定力、关图像转角等未录成影片的回合，沿用上面的 Windows 项目环境和 `$r`、`$p`。以下命令只读取闭环记录，无需启动机械臂或重复生成影片。

```powershell
foreach ($axis in @("long","transverse")) {
    $runs = @("full_${axis}_isc","full_${axis}_base","full_${axis}_fixed",
              "adaptive_$axis","fixed_$axis","frozen_$axis")
    foreach ($name in $runs) {
        python -B -m cardiacscan.media_audit --run "$r/$name" --route "$p/$axis.npz" --recording --out "$r/$name/recording_check.json"
        if ($LASTEXITCODE -ne 0) { throw $name }
    }
}
```

本机另将这 12 条 `recording` 检查结果按目录名合并保存为 `results/trusted/recordings.json`。`results/trusted/verification.json` 汇总本轮的输入散列、回合、伺服与图像数量，`media/still_video_check.json` 记录同帧截图和压缩视频的抽查。复算时，病例文件、传感器参数、路径或控制源码版本有变化都要保留新的输出目录以便区分。
