# NovaLink 灵巧复合机器人工作台

NovaLink 集成 Nova 机械臂、夹爪、移动底盘、升降台、Quest 遥操与双相机，支持数据采集、LeRobot 数据转换、ACT 训练，以及 ACT / π0.5 推理。

桌面上位机代码集中在 `operator_ui/`，设备与算法代码按功能放在项目根目录。日常操作可以通过桌面图标或命令行完成。

## 1. 环境配置与启动

当前板端项目目录为 `/home/nvidia/dsw_ws/Novalink`，机器人功能使用 `nova` Conda 环境。

```bash
cd ~/dsw_ws/Novalink
conda activate nova
```

启动桌面上位机：

```bash
./operator_ui/start.sh
```
## 2. 上位机使用

左侧栏提供七个页面，底部 **CN / EN** 可即时切换界面语言。运行日志保留程序原始输出。

| 页面 | 功能 |
|---|---|
| 设备状态 | 整机图片、运行状态和日志；Clear 清空界面日志 |
| 遥操设置 | 模式、相机 SN、分辨率、帧率、录制频率、速度、任务提示词和保存路径 |
| 数据采集 | 遥操启停、双相机预览、开始录制、结束并保存、机械臂与夹爪回位、升降台回最高点 |
| 数据转换 | 选择原始轨迹与输出目录，转换为 LeRobot v3，显示已处理条数 / 总条数 |
| 模型训练 | 本机 ACT 训练，显示 Step、Loss 曲线和预计剩余时间 |
| 模型推理 | 默认 ACT，可选 π0.5；选择权重、启动、阶段确认和停止 |
| 手动控制 | 关节与末端点动、夹爪开合、底盘摇杆、升降台上下和回最高点 |

### 采集流程

1. 在遥操设置中确认相机、保存目录、任务提示词和模式。
2. 在数据采集页点击「启动遥操」。
3. 确认运动范围和急停条件后，单击 Quest 右手柄 A 键激活。
4. 等待双相机画面和「可以录制」状态。
5. 点击「开始录制」，或短按 B 开录。
6. 点击「结束并保存」，或再次短按 B 保存本条轨迹。
7. 等待保存完成后继续采集下一条，结束时点击「停止遥操」。

两路预览在按 A 激活、采集进程启动后出现。机械臂与夹爪回位、升降台回最高点为独立操作，需先停止遥操并退出手动控制。

### 训练与推理

ACT 训练页可调整数据集目录、输出目录、训练步数、Batch size 和数据加载进程数。当前动作块长度为 25，每 20 step 输出日志，每 5000 step 保存检查点，训练结束时也会保存。Loss 和预计剩余时间按真实日志更新；预计剩余时间需要积累多个训练记录后才能估算。

训练和转换均需指定新的输出目录。模型推理默认选 ACT，可切换 π0.5，所选类型必须与权重目录中的 `config.json` 一致。启动推理后先查看运行日志的阶段提示，再点击「确认当前阶段（Enter）」。

### 手动控制

先停止遥操、推理和其他设备任务，再点击「进入手动控制」。关节模式提供 J1–J6，末端模式提供 X / Y / Z 平移及 Rx / Ry / Rz 旋转。末端操作以机械臂基座为坐标系。

按住点动按钮或拖动底盘摇杆操作，松手、窗口失焦或输入超时后停止持续控制。切换页面会清除当前输入，手动控制仍保持接管；启动其他设备任务前需主动退出。

手动页可设置底盘线速度、角速度和机械臂执行倍率，进入手动控制时应用。关节和末端速度上限沿用设备配置。

## 3. Quest 遥操方法

上位机模式名称与命令行模式对应如下：

| 上位机选项 | 命令行模式 | 控制范围 |
|---|---|---|
| arm_only | arm_only | 机械臂、夹爪；读取底盘反馈 |
| arm_base | full | 机械臂、夹爪、底盘 |
| arm_lift | test | 机械臂、夹爪、底盘、升降台 |

当前默认训练配置下，`full` 固定升降台高度。三种模式都支持数据采集。

| 右手柄输入 | 功能 |
|---|---|
| 首次单击 A | 自检、使能并张开夹爪，以机械臂当前位置建立遥操相对零点 |
| 双击 A | 底盘停车，机械臂回标准位；正在进行的录制继续 |
| 短按 B | 开始录制 / 结束并保存 |
| 按住 Grip | 机械臂跟随右手柄 |
| 松开 Grip | 机械臂保持，重新握住时建立新的相对零点 |
| 按住 / 松开 Trigger | 夹爪逐步闭合 / 张开 |
| 右摇杆前后 / 左右 | 底盘前后移动 / 原地转向，仅 full、test 生效 |
| 长按 A / B | 升降台上升 / 下降，仅 test 生效 |

首次 A 激活使用当前位置，不自动回标准位。初始化、回位后先松开 Grip、A/B，并让摇杆回中，再继续控制。升降台按钮松开后保持位置。

实体灯状态为黄灯待录制、绿灯录制中、红灯异常。控制柜使能前可能无法显示灯光。

## 4. 命令行运行

以下命令均在项目根目录、`nova` 环境中执行。

### 遥操与数采

```bash
bash run_teleop.sh full
```

可选 `arm_only` 或 `test`。采集进程已经集成在遥操入口中，按 A 激活后等待 ready，再用 B 控制录制。

### 数据检查与转换

```bash
python -m scripts.validate_raw
python -m scripts.convert_to_lerobot_v3
```

指定转换目录：

```bash
python -m scripts.convert_to_lerobot_v3 \
  --raw-root /path/to/raw \
  --output-root /path/to/new_lerobot_dataset
```

提示词、保存频率和数据格式要求来自 `config/dataset.py` 及已保存的本机采集设置。

### ACT 推理

在上位机选择 ACT 和权重目录，或使用命令行：

```bash
NOVA_CHECKPOINT=/path/to/act/pretrained_model bash run_act_inference.sh
```

### π0.5 推理

```bash
NOVA_CHECKPOINT=/path/to/pi05/pretrained_model bash run_inference.sh
```

当前两个 shell 入口默认开启真机执行，仍需按各自终端提示确认。首次使用权重时应核对模型类型、输入输出和设备状态。上位机提供 ACT 训练以及 ACT / π0.5 推理。

## 5. 常用工具

### 升降台回最高点

```bash
python -m scripts.lift_home --execute
```

现场确认后输入 `HOME`。脚本持续上升至控制柜 DI2 最高限位，并建立零位。

整机断电后升降台坐标可能丢失。如提示零位未确认，先退出手动控制并执行回最高点，再继续操作。

### 机械臂与夹爪回初始位

```bash
python -m scripts.arm_gripper_home --execute
```

现场确认后输入 `HOME`，机械臂回配置的标准位，随后夹爪张开。

### 夹爪检查与标定

```bash
python -m scripts.gripper_calibrate --status
python -m scripts.gripper_calibrate --execute
```

`--status` 读取反馈，`--execute` 进入实机标定。

### 相机查看

```bash
python -m scripts.view_cameras
```

独立查看器会占用相机，使用前先结束正在使用相机的遥操或推理程序。

### 数据回放

先检查最新一条完整、成功的轨迹：

```bash
python -m scripts.replay_episode latest
```

真机回放需额外指定 `--execute`，并输入 `REPLAY`：

```bash
python -m scripts.replay_episode latest --execute
```

也可以用完整 episode 路径替换 `latest`。回放包含机械臂、夹爪和底盘，按原始记录频率执行；升降台高度需提前恢复。场景与底盘起始位置、朝向应与原示教一致。

## 6. 目录与配置

```text
Novalink/
├── operator_ui/        # 桌面界面、手动控制、训练监控、翻译与图片
│   ├── start.sh        # 上位机启动入口
│   └── assets/         # 整机图片、应用图标
├── config/             # 设备、路径、采集、推理和本机设置
├── Dobot_Init/         # 机械臂、夹爪、底盘、升降台与相机接口
├── Dobot_Collection/   # Quest 遥操与原始数据采集
├── Dobot_Inference/    # ACT / π0.5 推理
├── Dobot_Train/        # LeRobot 源码与加载助手
├── quest_vr/           # Quest 通信、映射与运动学
├── scripts/            # 转换、回放、回位、标定与诊断工具
├── system/             # 系统服务模板
├── datasets/           # 原始及转换后数据
├── outputs/            # 模型和训练结果
├── logs/               # 运行日志
├── run_teleop.sh
├── run_act_inference.sh
└── run_inference.sh
```

运行产物目录按需创建。

| 配置文件 | 用途 |
|---|---|
| config/devices.py | 设备连接、Quest 网络、相机、控制速度及限位 |
| config/teleop.py | 默认模式、坐标映射、手柄跳变阈值 |
| config/paths.py | 项目与数据目录 |
| config/dataset.py | 采集和转换参数 |
| config/inference_act.py | ACT 推理参数 |
| config/inference.py | π0.5 推理参数 |
| config/runtime.env | 启动脚本的 Python 环境 |
| config/collection.local.json | 上位机保存的采集设置，优先覆盖对应默认值 |
| config/pipeline.local.json | 转换、训练和推理表单记忆 |
| config/ui.local.json | 界面语言选择 |

`config/training.py` 保留 π0.5 命令行训练参考参数；桌面 ACT 训练使用 `operator_ui/act_pipeline.py` 构造命令。

## 7. 使用说明

- 采集数据包含 9 维状态和 9 维动作，夹爪统一为 `1=张开，0=闭合`。升降台不进入模型状态和动作。
- 默认采集频率为 25 Hz，相机采流为 30 FPS，机械臂遥操控制为 50 Hz。上位机可修改采集相关参数。
- 正常结束并保存的 episode 会标记为成功，仍需人工筛选任务是否完成。异常退出留下的 `.partial` 不进入正常转换。
- 遥操、手动控制、回放和推理应依次运行，避免设备与相机资源冲突。
- 双击 A、回位、手动控制和真机推理都会产生设备运动。操作前确认现场和急停条件。
- 底盘注册与心跳服务模板位于 `system/chassis-platform-monitor.service`，安装时需核对部署路径。
- 图标在 `operator_ui/assets/novalink-icon.png`。替换同名 PNG 后，桌面菜单可能需要刷新缓存。
