# Unitree Fleet · 宇树多机器人控制台

**[中文](README.md)** · [English](README.en.md)

一个用于**同时控制多台宇树机器人**（Go2 四足、G1 人形）的 PyQt6 桌面应用，通过 WebRTC datachannel 直连，支持 LAN 群控、动作编排和实时录制。

[视频演示](https://www.bilibili.com/video/BV1H33b6mE7S/?vd_source=ea8c547d8c9602db9ea992116d51bc55)

> 🐕🤖 一台电脑、一个界面、N 台机器人。

![PyQt6](https://img.shields.io/badge/PyQt6-6.4+-blue) ![Python](https://img.shields.io/badge/Python-3.10+-green) ![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS-lightgrey) ![License](https://img.shields.io/badge/License-MIT-blue)

---

## ✨ 主要特性

- **多机器人并发**：任意数量 Go2 / G1 混编群控，命令通过 `asyncio.gather` 并发下发
- **新固件支持**：兼容 Go2 ≥ 1.1.15 / G1 ≥ 1.5.1 的 `data2=3` 加密握手；内置宇树账号云端登录一键拉取 AES-128 密钥
- **三种添加方式**：
  - `+ IP 添加`：手动填 IP / SN / AES 密钥，Go2 和 G1 都支持
  - `📡 扫描添加`：UDP 多播自动发现局域网内机器人（**仅支持 Go2**；G1 请用 IP 添加）
  - `📂 配置连接`：从已保存的配置一键加载多台机器人
- **配置保存**：当前机器人列表可命名保存，方便不同演出场景一键还原
- **动作编排**：
  - 多轨道时间线编辑器，按位置映射到机器人
  - Go2 sport 动作（含舞蹈、特技）与 G1 手臂/运动模式固定时长，自动避免漂移
  - 支持并行追加多个编排文件
- **实时录制**：抓取用户实时操作（动作、移动、模式切换），自动转成可重放的 `ChoreoScript`
- **键盘 + 触屏**：`WASD` 前后转向、`Z/X` 侧移、`Space` 紧急停止；按钮全部触摸友好
- **中英双语**：左侧顶部 `🌐 EN` 按钮一键切换，语言偏好持久化到配置

---

## 📦 安装

### 1. 安装 Python 依赖

```bash
git clone https://github.com/Owen1257173018/unitree-fleet.git
cd unitree-fleet

# 安装本地 WebRTC 库（已包含本地修改：EC 公钥兼容 + 中文 Windows headers 修复）
pip install -e unitree_webrtc_connect-master/

# 安装应用依赖
pip install -r requirements.txt
```

### 2. 启动应用

```bash
python MultiRobotApp.py
```

### 3. (可选) 打包独立运行的应用

`MultiRobotApp.spec` 同时支持 Windows 和 macOS，**在哪个系统跑就出哪个产物**：

```bash
pip install pyinstaller
pyinstaller MultiRobotApp.spec
```

- Windows → `dist/MultiRobotApp.exe`（onefile，双击即用）
- macOS → `dist/MultiRobotApp.app`（.app bundle，可直接拖进 Applications）

> 注意：跨平台不能交叉打包，要在目标系统上自己执行一次 pyinstaller。

---

## 🚀 快速上手

### 第一次连机器人（老固件 Go2 < 1.1.15 / G1 < 1.5.1）

1. 让电脑和机器人在同一个 Wi-Fi 网段（或直连机器人热点）
2. **Go2**：点 `📡 扫描添加` → 「开始扫描」（SN 框留空可扫到所有在线 Go2）→ 勾选目标 → `✅ 添加选中设备`
3. **G1**：点 `+ IP 添加` → 填 IP / SN / 类型选 G1 → 连接

### 第一次连新固件机器人（data2=3）

新固件需要一把 **per-device AES-128 密钥**，存在宇树云端。两种获取方式：

- **方式 A（推荐）应用内拉取**：扫描结果或 IP 添加对话框里点 `☁` → 输入宇树官方账号 → 自动写入密钥
- **方式 B 命令行**：`python -m unitree_webrtc_connect._cli --email <你的邮箱> --sn <机器人SN>`

拉到密钥后，机器人连上之后**这把密钥已经存在本地配置里了**，后续不需要再次登录。

### 保存 / 还原配置

把添加好的机器人组合命名保存：`💾 保存配置` → 输入名称（例：「演出A组」）。
下次直接 `📂 配置连接` → 选择配置 → 一键连接所有机器人。

---

## 🏗 架构

```
MultiRobotApp.py  →  main_window.py  →  backend.py  →  unitree_webrtc_connect-master/
   (入口)             (PyQt6 UI)        (异步管理)         (WebRTC 库)
```

- **`backend.py`** 跑独立的 asyncio 事件循环线程，所有机器人连接和命令在那执行；通过 `pyqtSignal` 把结果送回 UI 线程
- **`main_window.py`** 左侧机器人列表 + 右侧控制面板，根据选中机器人类型切换 Go2 / G1 / 混合 UI
- **`choreography.py`** 编排编辑器 + 播放器 + 录制 (`RecordingSession`)
- **`unitree_webrtc_connect-master/`** 是宇树官方库的本地分叉，加了几处本地补丁（EC 公钥兼容、中文 Windows headers 修复等，详见下方致谢）

---

## 三维建图

右侧控制面板顶部的「三维建图」打开非模态采集窗口。选择已连接的 Go2 后点击「开始采集」，在主窗口用原有移动控制手动绕场一圈，再点击「停止采集」。后台使用现有 WebRTC native LiDAR 解码器，只累计持续一致且已注册的 `odom`、`map` 或 `world` 坐标帧；未标注或局部雷达坐标帧会提示并跳过，避免在没有可靠外参和时间同步时生成错误地图。

没有实机时可以点击「加载离线示例」检查三维视图、旋转缩放和 PCD 导出流程。视图使用随程序分发的 Three.js，不访问 CDN。当前 PCD 导入和导出为 ASCII 格式，真实设备的雷达型号、固件点云坐标和闭环误差仍需实机确认。

双机自动匹配先用地面估计粗略高度差。若仍有多个候选且已知两台机器的中心，算法会分别拟合地面，排除机身周围可能的回波，再比较两台机器近处、超过机身高度的物体。这一步只调整已有候选的顺序，不预设机器并排或前后摆放。只有平地、长墙或单侧可见物体时，不要把首选当成已标定的位置；可换一个能让两台机器同时看到墙角或家具的位置重新采集。

粗配准还会检查低、高两层离地回波能否由同一个平移和转角解释。它在两层中位位置附近的有限网格内搜索（平移步长 12 cm、航向步长 5°），将正反方向分别找到且相互吻合的解交给三维精配准。只有得到这种双向证据时，才用较弱一层的匹配分调整候选排序。缺少一层、搜索超出计算预算或有过多竞争峰时，沿用原有搜索。网格步长不是最终精度；唯一候选也不等于实测真值。

当两侧看到的房间范围不同，匹配器还会在**双方都扫到的区域**比较局部高度变化和高度离散程度，不把未扫到的空白当作墙或障碍物。新的位姿必须在两个方向、两种网格尺度上有足够的结构支持，且评分明显优于原有候选，才会排到前面；不同位置的原首选仍保留作备选。对已知机身中心但只有一个弱匹配的情况，最多额外做一次小幅裁剪复算：只有它也得到单解、且机身位置和朝向都明显冲突时，才撤回这个唯一结果。界面显示没有可靠匹配时，可换视角复采或手工标记，并非两台机器人一定不在同一场地。

对准备提升的新候选，算法还会暂时遮掉最显眼的一块，检查剩余区域能否支持同一个位姿。这能避免单个突出物盖过其他结构，但不证明两幅图来自同一场地。两个场地若都有同款货架，仍可能得到单个高分位姿；要区分“同一件物体”和“外形一样的两件物体”，需要两侧能共同辨认的第二处固定结构，不能只看候选数或闭环误差。

估算未通过时，窗口会区分“无共视证据”和“有叠图初值，但位置未确定”。后者只显示已有拟合：例如离地物有部分重叠但某个方向约束不足，或完整点云和裁剪复核给出相互冲突的位置。可切换初值核对；它们不能确认、应用或用于移动定位。请在两云标记至少两对分开的共同特征后精配准，或重新采集。无机身中心时，展示的是两个点云坐标系之间的变换，不是两只机器狗之间的距离。严格匹配 API 的拒绝行为不变。

---


## 离线点图预演（不会驱动机器人）

在 **三维建图 → 离线点图预演** 中预览单台或编队路径。也可独立启动，不用配置或连接机器人：

```bash
python -m offline_nav_dialog
# 打开一份已保存的地图包
python -m offline_nav_dialog examples/offline_navigation_demo.json
```

示例含两台虚拟 Go2。保持默认领航机 Go2-A，点击地图约 **(8.25, 0.25) m**，可看到两条绕过墙的路径；选择「添加禁行格」后点击 Go2-B 的目标 **(8.25, 1.75) m**，整队路径将清空并提示 B 受阻。取消勾选「保持队形（离线）」，可验证 A 单独仍能到达。编辑后可保存地图包，或恢复示例重试。

这里的定位来自**各台虚拟机在自己的里程计坐标系中观测到的已知地标**，不是在旧 PCD 上自动找到了现场机器人。二维规划保持地图坐标系中的队形偏移不变，并检查整段路径的机身占用；不模拟编队随航向转弯、实时障碍物、落足或制动，点选本身不启动任何执行。

需要验证转向和停止逻辑时，点选目标后单独打开「转向与执行仿真」，再明确点击「确认开始本次模拟」。它显示虚拟轨迹、航向和停稳状态，可以注入某台虚拟机的障碍、落差、地面缺测、失联或定位丢失，并验证整队暂停后不会自动恢复。此窗口无 WebRTC/SDK 运动出口。

已有 ASCII XYZ 点云可转成水平单层的**地图草图**。必须提供输入坐标系下的地面高度，不默认 Z=0。例如对仓库这份采集使用近似 -0.25 m，仅供离线检查：

```bash
python -m offline_nav_import tests/testdata/pointcloud/live-20261129-181108-side-by-side/01-cloud.pcd draft.json --floor-z=-0.25 --map-id=181108-review --resolution=0.30
python -m offline_nav_dialog draft.json
```

转换不会覆盖已有文件；草图保存原始文件名、SHA-256 和地面假设，**不创建机器人位置**。原始 PCD 请单独保留。未充分观测的格为未知，不按可行走处理。规划器和真机安全控制之间没有命令通道。详见[分阶段验收清单](docs/Go2控制与导航重构验收清单.md)。

便携 `.go2map` 包可保留原始扫描字节及导航层。下面的例子从归档 PCD 生成带模拟真值的两机观测，在不同本机 odom 下重定位，并把 B 的位姿表达在 A 的机身坐标中：

```bash
python -m examples.make_localization_replay ./go2-replay-demo
python -m go2_map_localization pack ./go2-replay-demo/map.json ./go2-replay-demo/map.pcd ./replay.go2map
python -m go2_map_localization localize ./replay.go2map ./go2-replay-demo/observations.json --reference A
```

也可从离线窗口打开 `.go2map`，再用「载入定位观测」打开对应的 `observations.json`。**定位成功不等于允许通行，更不等于实机已校准。**

主界面会逐台区分控制来源、停止原因、避障请求和最近一次设备回读。有效 Go2 连接默认请求开启并读取状态；「刷新设备回读」只查询，不重设。读回开启不证明当前运动通道物理避障有效，也不证明停稳。

---

## ⚠️ 已知限制

- 新固件需要先用宇树官方 App 完成首次激活/绑定，账号 → 设备列表里能看到才能从云端拉密钥
- 多播扫描仅识别 Go2（依赖宇树多播协议），G1 必须走 `+ IP 添加` 手动加
- 多播扫描依赖路由器允许 UDP 多播 + 同子网；部分企业/酒店网络会被拦


---

## 🤝 致谢

- 上游 WebRTC 库：**[unitree_webrtc_connect](https://github.com/legion1581/unitree_webrtc_connect)** by Konstantin Severov（MIT License）

---

## 📄 License

本仓库以 **MIT License** 发布。`unitree_webrtc_connect-master/` 子目录保留其原始 MIT License，归 Konstantin Severov 所有。
