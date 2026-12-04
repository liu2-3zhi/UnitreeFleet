"""
i18n.py — 极简双语翻译

设计思路：
  * 中文作为 key（源语言 = zh），en 字典按需翻译
  * 未命中的字符串直接原样返回，永不 crash
  * 支持 str.format() 占位：`tr("已连接 {n} 台", n=3)`
  * 切换语言 = 修改 _current_lang；建议在 UI 完全构建前设定，
    切换后需重启窗口/进程才能全部生效（因为大部分静态 QLabel/QPushButton
    的 text 是在构造时一次性写入的）

使用：
    from i18n import tr
    btn = QPushButton(tr("＋ IP 添加"))
    label.setText(tr("已连接 {n} 台", n=connected_count))
"""

from __future__ import annotations
from typing import Callable

_current_lang = "zh"

def set_language(lang: str) -> None:
    global _current_lang
    if lang not in ("zh", "en"):
        lang = "zh"
    _current_lang = lang

def get_language() -> str:
    return _current_lang


def tr(text: str, **fmt) -> str:
    """翻译 text。若当前语言是 en 且字典命中则返回英文，否则原样。
    可选 kwargs 参与 str.format 展开。"""
    if _current_lang == "en":
        out = _EN.get(text, text)
    else:
        out = text
    if fmt:
        try:
            out = out.format(**fmt)
        except (KeyError, IndexError, ValueError):
            pass
    return out


# 便捷别名（模仿 gettext 风格）
_: Callable[..., str] = tr


# ─────────────────────────────────────────────────────────────
# 英文翻译字典
# 添加/修改翻译只需要往这里加/改条目；缺失条目会自动 fallback 到中文。
# ─────────────────────────────────────────────────────────────
_EN: dict[str, str] = {
    "成员刹停范围可能重叠": "Members' stopping envelopes may intersect",
    "设备连接或里程计会话已变化": "Device connection or odometry session changed",
    "避障回读过期或不属于当前连接": "Avoidance read-back is stale or unrelated to the current connection",
    "刹停范围可能进入不可通行区域：{area}": "Stopping envelope may enter blocked area: {area}",
    "转向编队虚拟执行": "Virtual formation run with turns",
    "仅驱动虚拟机，不连接真实机器人。地图点击不会启动任务。": "Virtual robots only. No physical connection. Clicking the map does not start a run.",
    "虚拟编队执行地图": "Virtual formation execution map",
    "□ 起点   × 目标   ▲ 当前位置与朝向   虚线：计划   实线：实际模拟轨迹": "□ Start   × Target   ▲ Current position and heading   Dashed: plan   Solid: simulated trace",
    "任务状态": "Run status",
    "虚拟机位姿": "Virtual robot poses",
    "虚拟机": "Virtual robot",
    "起点 (m)": "Start (m)",
    "当前位置 (m)": "Position (m)",
    "目标 (m)": "Target (m)",
    "当前航向": "Heading",
    "{name}（领航）": "{name} (leader)",
    "确认开始本次模拟": "Confirm and start simulation",
    "停止模拟": "Stop simulation",
    "模拟手动接管": "Simulate manual takeover",
    "虚拟故障": "Virtual fault",
    "故障成员": "Affected member",
    "故障类型": "Fault type",
    "注入故障": "Inject fault",
    "清除此成员故障": "Clear this member's fault",
    "已注入：{faults}。清除后不会自动恢复任务。": "Injected: {faults}. Clearing faults will not resume the run.",
    "当前无注入故障；停止的任务不会自动恢复。": "No active injected faults. A stopped run will not resume automatically.",
    "等待明确开始": "Waiting for explicit start",
    "虚拟运行中": "Simulation running",
    "已请求停止，等待停稳反馈": "Stop requested; waiting for stationary feedback",
    "已到达并停稳": "Arrived and stationary",
    "已确认停稳": "Stationary state confirmed",
    "停稳未确认": "Stop not confirmed",
    "地面缺测": "Missing ground returns",
    "地面落差": "Drop-off",
    "前方障碍": "Obstacle ahead",
    "模拟失联": "Disconnect",
    "模拟定位丢失": "Lose localization",
    "准备就绪，尚未开始": "Ready; not started",
    "正在跟踪同步路径": "Tracking synchronized paths",
    "领航等待队员跟上": "Leader waiting for formation",
    "已接近目标，需持续停稳反馈": "Near target; sustained stationary feedback required",
    "位置、航向和停稳反馈已满足条件": "Pose, heading and stationary feedback verified",
    "操作员停止模拟任务": "Operator stopped the simulation",
    "操作员模拟接管": "Operator requested virtual takeover",
    "成员失联": "Member disconnected",
    "成员定位未确认": "Member localization unconfirmed",
    "障碍或障碍状态未知": "Obstacle or unknown clearance",
    "检测到虚拟地面落差": "Virtual drop-off detected",
    "检测到虚拟凸起": "Virtual raised obstacle detected",
    "缺少扫掠范围内的地面回波": "Ground returns missing in swept area",
    "到达未获反馈确认": "Arrival not verified by feedback",
    "达到虚拟运行上限": "Simulation budget reached",
    "未生成转向编队路径": "No turning formation plan",
    "当前有限搜索未找到安全队形路径": "This bounded search found no safe formation route",
    "格 ({x}, {y})": "Cell ({x}, {y})",
    "{phase} · {detail} · 路点 {index}/{total} · 模拟 {time:.1f} s": "{phase} · {detail} · Waypoint {index}/{total} · Virtual time {time:.1f} s",
    "画面位置是仿真真值，不是失联设备的反馈。": "Displayed positions are simulation truth, not feedback from a disconnected device.",
    "刷新设备回读": "Read device status",
    "显示当前连接的最近一次设备回读，不代表已停稳或可以自主出发。": "Last read-back on the current connection; it does not prove standstill or readiness for autonomous movement.",
    "控制来源": "Control owner",
    "停止原因": "Stop reason",
    "避障请求": "Avoidance request",
    "设备回读": "Device read-back",
    "回读时间": "Read-back time",
    "{age:.1f} 秒前": "{age:.1f} s ago",
    "本机单调时钟 {at:.3f} s（非设备时刻）": "Host monotonic clock {at:.3f} s (not device time)",
    "设备控制与避障状态": "Device control and avoidance",
    "开启所选 Go2 避障": "Enable avoidance for selected Go2",
    "关闭所选 Go2 避障…": "Disable avoidance for selected Go2…",
    "关闭避障": "Disable avoidance",
    "关闭 {names} 的设备避障？这不会关闭急停或地面保护。": "Disable on-device avoidance for {names}? This does not disable emergency stop or ground protection.",
    "空闲": "Idle",
    "手动": "Manual",
    "编队": "Formation",
    "移动校准": "Motion calibration",
    "导航": "Navigation",
    "已请求停止": "Stop requested",
    "等待读回": "Waiting for read-back",
    "{actual}（请求未生效）": "{actual} (request not applied)",
    "转向与执行仿真…": "Simulate turns and execution…",
    "编队档案回放…": "Fleet archive replay…",
    "待确认": "Awaiting confirmation",
    "影子运行中": "Shadow run active",
    "已请求停止": "Stop requested",
    "模拟已停止": "Simulation stopped",
    "模拟已到达": "Simulation arrived",
    "停稳未确认": "Stop unconfirmed",
    "跟踪中": "Tracking",
    "反馈时钟启动代次不符": "Feedback clock boot mismatch",
    "跨机观测不同步": "Fleet observations are out of sync",
    "等待队形": "Waiting for formation",
    "已到达目标，等待停稳证据": "At target; waiting for stable-stop evidence",
    "本机证据有效；整队暂停": "This device has valid evidence; fleet paused",
    "本帧证据已恢复；旧任务保持停止": "Evidence recovered this frame; previous task remains stopped",
    "影子回放地图（只读）": "Shadow replay map (read-only)",
    "编队影子证据回放": "Fleet shadow evidence replay",
    "只读模拟回放：不连接设备、不发送运动指令；实机停稳未确认。": "Read-only simulation: no device connections or motion commands. Physical stop unconfirmed.",
    "打开编队回放档案…": "Open fleet replay archive…",
    "尚未载入回放档案": "No replay archive loaded",
    "线为规划路径，叉为目标，圆点仅代表本帧有证据的地图位置。": "Lines are planned paths, crosses are targets, and dots show only positions supported by evidence in this frame.",
    "上一帧": "Previous frame",
    "下一帧": "Next frame",
    "回放帧": "Replay frame",
    "逐机回放证据": "Evidence by device",
    "地图位姿（m, m, rad）": "Map pose (m, m, rad)",
    "影子意图（m/s, m/s, rad/s）": "Shadow intent (m/s, m/s, rad/s)",
    "证据记录": "Evidence records",
    "正在验证回放档案：{name}": "Verifying replay archive: {name}",
    "已载入：{name} · 地图 {map_id} · 领航 {leader}": "Loaded {name} · Map {map_id} · Leader {leader}",
    "回放载入失败：{error}": "Could not load replay: {error}",
    "帧 {frame}/{total} · 时间 {time} ns · 阶段 {phase} · 原因 {reason} · 关联设备 {robot}": "Frame {frame}/{total} · Time {time} ns · Phase {phase} · Reason {reason} · Device {robot}",
    "地面采时：[{lo}, {hi}] ns": "Ground capture: [{lo}, {hi}] ns",
    "模拟记录内已稳定": "Stable within the simulated record",
    "定位未确认": "Localization unconfirmed",
    "重置视图": "Reset view",
    "设备": "Device",
    "原因": "Reason",
    "复核已保存的模拟轨迹和逐机证据；不启动仿真或实机。": "Review saved simulated paths and each robot’s evidence without starting simulation or hardware.",
    "独立计算转向路径，确认后仅驱动虚拟机器人。": "Compute a turning route; confirmation only drives virtual robots.",
    "载入定位观测…": "Load localization observations…",
    "选择离线定位观测": "Select offline localization observations",
    "正在用各台扫描对已保存地图独立定位；不发送运动命令。": "Relocalizing each scan independently against the saved map; no motion command is sent.",
    "定位回放失败，不能规划：{detail}": "Localization replay failed; no plan can be made: {detail}",
    "离线观测已重定位：{good}/{total} 台。仅供虚拟预演。": "Offline observations localized: {good}/{total}. Virtual preview only.",
    "便携地图包需要原始 PCD，不会从文件名自动查找。": "A portable map requires the original PCD. No file will be looked up by name.",
    "请选择 .json 或 .go2map 文件。": "Choose a .json or .go2map file.",
    "选择与地图摘要匹配的原始 PCD": "Select the original PCD matching the map checksum",
    " · 所点地图坐标 ({x:.2f}, {y:.2f}) m": " · clicked map coordinates ({x:.2f}, {y:.2f}) m",
    "地图轴：+X {x}　+Y {y}": "Map axes: +X {x}   +Y {y}",
    "移入地图以查看米制坐标和格状态。": "Hover over the map for coordinates and cell state.",
    "格 ({col}, {row}) · {kind}": "cell ({col}, {row}) · {kind}",
    "指针 ({x:.2f}, {y:.2f}) m · {state}": "Pointer ({x:.2f}, {y:.2f}) m · {state}",
    "PCD 草图：{file} · 假定水平地面 Z={z:g} m；不是实测通行许可。": "PCD draft: {file} · assumed horizontal floor Z={z:g} m; not verified clearance.",
    "禁行编辑失败，地图未修改：{detail}": "No-go edit failed; map unchanged: {detail}",
    "虚拟设备数超过单次规划上限": "Too many virtual robots for one plan",
    "离线导航地图": "Offline navigation map",
    "离线点图预演": "Offline route preview",
    "打开地图包": "Open map package",
    "保存地图包": "Save map package",
    "重置为示例地图": "Reset to demo map",
    "领航机": "Leader",
    "保持队形（离线）": "Keep formation (offline)",
    "浅绿：可通行　灰蓝：墙　紫灰：未知　橙：禁行　红：落差　● 起点　× 目标": "Pale green: walkable  ·  Blue-grey: wall  ·  Lilac: unknown  ·  Orange: no-go  ·  Red: drop  ·  ● Start  × Goal",
    "添加禁行格": "Add no-go cell",
    "旋转 90°": "Rotate 90°",
    "缩小": "Zoom out",
    "放大": "Zoom in",
    "复位视图": "Reset view",
    "禁行编辑：点击可通行格添加禁行区；已有目标将重新检查。": "Edit no-go cells: click a walkable cell to block it. Any current route is checked again.",
    "目标点选：点击地图以预演路径。此窗口仅处理虚拟设备，不发送运动指令。": "Click the map to preview routes. Virtual devices only; no movement commands are sent.",
    "离线地图：{id} · 版本 {revision} · 分辨率 {metres:g} 米/格": "Offline map: {id} · version {revision} · {metres:g} m/cell",
    "未修改地图：只能把地图内的可通行格标为禁行。": "Map unchanged: only a walkable map cell can be marked no-go.",
    "地图可查看，但没有虚拟设备定位，不能预演路径。": "Map view only: no virtual device localization is available.",
    "不能预演：缺少可靠地图定位：{robots}": "Preview unavailable: no reliable map localization for {robots}",
    "已定位：{robots}。请选择目标。": "Localized: {robots}. Select a goal.",
    "预演可达 · 地图目标（米）：{coords}": "Reachable in preview · map goals (m): {coords}",
    "不能预演": "Preview unavailable",
    " · 格 ({x}, {y})": " · cell ({x}, {y})",
    "未生成路径：{robot} · {cause}": "No route: {robot} · {cause}",
    "打开失败，保留原地图：{detail}": "Open failed, original map retained: {detail}",
    "保存失败：{detail}": "Save failed: {detail}",
    "地图包已保存：{path}": "Map package saved: {path}",
    "可通行": "Walkable",
    "墙体": "Wall",
    "禁行": "No-go",
    "落差": "Drop-off",
    "地图外": "Outside map",
    "无效目标": "Invalid goal",
    "无有效定位": "Invalid localization",
    "地图无效": "Invalid map",
    "领航机未定位": "Leader not localized",
    "机器人间距不足": "Insufficient robot clearance",
    "起点在地图外": "Start outside map",
    "目标在地图外": "Goal outside map",
    "起点或机身占用范围不可通行": "Start or its footprint is blocked",
    "目标或机身占用范围不可通行": "Goal or its footprint is blocked",
    "没有可通行路径": "No traversable path",
    "无法让全队按当前队形通过": "Cannot pass with this formation",
    "超过离线规划搜索上限": "Offline search limit exceeded",
    "打开独立的虚拟导航地图，不读取或控制已连接设备": "Open a separate virtual navigation map; connected devices are not read or controlled.",
    "离线地图加载失败：{error}": "Could not load offline map: {error}",
    "标点精配准未通过。": "Landmark refinement failed. ",
    "仅供核查：不能确认、应用或用于移动定位。请在两云上标记至少两对共同特征后精配准，或重新采集。": "Review only: cannot confirm, apply or use for motion localization. Mark at least two corresponding pairs of features in both clouds and refine, or capture again.",
    "仅供核查 · {source} 相对 {target} 的机身中心 ΔX {x:.2f} m、ΔY {y:.2f} m、ΔZ {z:.2f} m；点云偏航 {yaw:.1f}°": "Review only · {source} body center relative to {target}: ΔX {x:.2f} m, ΔY {y:.2f} m, ΔZ {z:.2f} m; cloud yaw {yaw:.1f}°",
    "局部坐标系": "local frame",
    "仅供核查 · 点云坐标变换 {source} ({src}) → {target} ({dst})：X {x:.2f} m、Y {y:.2f} m、Z {z:.2f} m、偏航 {yaw:.1f}°；无机身中心，不是两机相对位置": "Review only · cloud transform {source} ({src}) → {target} ({dst}): X {x:.2f} m, Y {y:.2f} m, Z {z:.2f} m, yaw {yaw:.1f}°. Body centers unavailable; not relative robot position.",
    "核查初值 {n}": "Review hypothesis {n}",
    "无法可靠估算位置，无可核查初值。请在两云上按相同编号标记至少两对共同特征后精配准，或扩大共视区域重新采集。": "No reviewable position. Mark at least two corresponding feature pairs in matching order and refine, or recapture with greater overlap.",
    "{name}（仅供核查）": "{name} (review only)",
    "精细移动参数超出范围": "Precision movement parameters are out of range",
    "精细移动仅支持 Go2": "Precision movement is available on Go2",
    "该机器人已有精细移动在执行": "This robot is already performing a precision movement",
    "无法订阅运动状态": "Could not subscribe to motion state",
    "精细移动缺少有效的机器人位姿反馈": "Precision movement did not receive valid pose feedback",
    "精细移动未检测到进展": "Precision movement detected no progress",
    "精细移动超时": "Precision movement timed out",
    # ── 主窗口 / 面板通用 ──
    "机器人列表": "Robots",
    "＋ IP 添加": "+ Add by IP",
    "💾 保存配置": "💾 Save Preset",
    "📂 配置连接": "📂 Load Preset",
    "📡 扫描添加": "📡 Scan LAN",
    "☑ 全选": "☑ Select All",
    "☐ 全不选": "☐ Deselect All",
    "🗑 删除": "🗑 Remove",
    "🎬 编排": "🎬 Choreo",
    "📂 编排库": "📂 Library",
    "📋 编排库": "📋 Library",
    "🔴 录制": "🔴 Record",
    "🎬 打开编排编辑器": "🎬 Open Choreography",
    "请在左侧选择机器人": "Select a robot on the left",
    "语言": "Language",
    "🌐 中文": "🌐 中文",
    "🌐 English": "🌐 English",
    "切换语言": "Switch Language",
    "语言已切换。": "Language changed.",
    "重启后完全生效。": "Restart the app to fully apply.",
    "现在退出？": "Quit now?",
    "对讲播放音量": "Talk playback volume",
    "麦克风：静音（点击开启说话）": "Mic: muted (click to talk)",
    "麦克风：开启（点击静音）": "Mic: on (click to mute)",

    # ── 移动控制 ──
    "移动控制 (W/S/A/D + Q/E 旋转 | Z/X 侧走 | Space 停止)":
        "Move (W/S/A/D + Q/E rotate | Z/X strafe | Space stop)",
    "移动控制（全部选中的机器人）": "Move (all selected robots)",
    "精细移动": "Precision Move",
    "前后距离": "Forward/back distance",
    "前后方向": "Forward/back direction",
    "横向距离": "Lateral distance",
    "横向方向": "Lateral direction",
    "平移速度": "Translation speed",
    "平移速度上限": "Translation speed limit",
    "平移上限 {speed} m/s": "Translation cap {speed} m/s",
    "默认速度": "Default speed",
    "自定义": "Custom",
    "前进": "Forward",
    "后退": "Backward",
    "旋转": "Rotate",
    "转向": "Turn direction",
    "向左": "Left",
    "向右": "Right",
    "圈": "turns",
    "旋转单位": "Rotation unit",
    "先旋转，再按转向后的朝向移动。": "Turn first, then move relative to the new heading.",
    "请选择一台已连接的 Go2": "Select one connected Go2",
    "执行精细移动": "Start Precision Move",
    "正在精细移动…": "Moving to target…",
    "正在停止移动…": "Stopping movement…",
    "已停止移动": "Movement stopped",
    "精细移动完成": "Precision move complete",
    "精细移动失败：{msg}": "Precision move failed: {msg}",
    "三维建图": "3D Mapping",
    "摄像头": "Camera",
    "实时点云（俯视）": "Live Point Cloud (Top View)",
    "等待设备连接…": "Waiting for the robot to connect…",
    "等待摄像头画面…": "Waiting for video…",
    "等待点云…": "Waiting for point cloud…",
    "该设备暂不支持点云预览": "Point cloud preview is unavailable on this device",
    "暂未收到数据": "No data received",
    "暂未收到雷达点云": "No LiDAR point cloud received",
    "雷达点云已中断，等待恢复…": "LiDAR stream interrupted. Waiting for new frames…",
    "预览连接失败": "Could not start the preview",
    "手动采集 LiDAR 点云并打开离线三维视图": "Capture LiDAR points manually and open the offline 3D view",
    "采集设备": "Capture device",
    "开始采集": "Start capture",
    "停止采集": "Stop capture",
    "加载离线示例": "Load offline demo",
    "导入 PCD": "Import PCD",
    "打开三维视图": "Open 3D view",
    "导出 PCD": "Export PCD",
    "尚未加载点云": "No point cloud loaded",
    "已开始采集，请手动绕场移动机器人": "Capture started. Manually drive the robot around the scene.",
    "已停止采集，可以打开三维视图或导出 PCD": "Capture stopped. Open the 3D view or export a PCD.",
    "正在启动雷达采集…": "Starting LiDAR capture…",
    "正在停止雷达采集…": "Stopping LiDAR capture…",
    "启动采集失败：{msg}": "Could not start capture: {msg}",
    "停止采集失败：{msg}": "Could not stop capture: {msg}",
    "已加载离线示例，共 {n} 点": "Loaded offline demo with {n} points",
    "离线示例用于没有实机时检查三维视图和导出流程": "Use the offline demo to check the 3D view and export flow without a robot",
    "已导入 {name}，共 {n} 点": "Imported {name} with {n} points",
    "PCD 已加载": "PCD loaded",
    "三维视图已打开，可拖拽旋转、滚轮缩放": "3D view opened. Drag to orbit and use the wheel to zoom.",
    "三维建图仅支持 Go2": "3D mapping is available for Go2",
    "该机器人已有三维采集在执行": "This robot already has an active 3D capture",
    "雷达数据已被其它采集会话占用": "LiDAR data is already used by another capture session",
    "三维采集已停止，共 {frames} 帧，{points} 个原始点": "3D capture stopped: {frames} frames, {points} raw points",
    "三维点云": "Unitree 3D point cloud",
    "实时三维点云": "Live 3D point cloud",
    "高度 (m)": "Height (m)",
    "筛选高度 (m)": "Filter height (m)",
    "最低": "Min",
    "最高": "Max",
    "显示全部高度": "Show all heights",
    "最低高度必须小于或等于最高高度": "Minimum height must be at or below maximum height",
    "请输入有效的高度": "Enter valid heights",
    "当前设备": "Current robot",
    "显示实时点云": "Show live point clouds",
    "定格点云": "Freeze point clouds",
    "正在等待实时点云…": "Waiting for live point clouds…",
    "保持相对位置": "Hold formation",
    "点云校准": "Calibrate point clouds",
    "已校准": "Calibrated",
    "请先校准当前选中的所有 Go2": "Calibrate all selected Go2 robots first.",
    "已确认点云校准，可用于主界面多机控制和编排。":
        "Point-cloud calibration confirmed for group control and choreography.",
    "正在等待所有 Go2 的有效位姿反馈…": "Waiting for pose feedback from all Go2 robots…",
    "相对位置保持需要所有设备已连接": "Formation control requires all robots to be connected.",
    "相对位置保持设备连接已变化": "A robot connection changed during formation control.",
    "相对位置保持缺少位姿反馈": "Formation control lost pose feedback.",
    "相对位置保持已停止": "Formation control stopped",
    "保持相对位置已停止：{error}": "Formation control stopped: {error}",
    "已收到位姿，正在使用 {lidar} 台设备的雷达定位数据保持相对位置。":
        "Holding formation using pose feedback from {lidar} robots.",
    "已定格 {count} 台设备的点云": "Point clouds frozen for {count} robots",
    "已收到 {count}/{total} 台设备的实时点云": "Live point clouds received from {count}/{total} robots",
    "{name} 暂无可用点云": "No point cloud available from {name}",
    "标记编号": "Marker number",
    "查看参考设备点云": "View reference cloud",
    "配准候选": "Registration candidates",
    "候选 {n} · X {x:.2f} m · Y {y:.2f} m · {yaw:.0f}°":
        "Candidate {n} · X {x:.2f} m · Y {y:.2f} m · {yaw:.0f}°",
    "发现 {n} 个相近的配准候选，请对比点云后确认":
        "{n} similar registration candidates. Inspect the overlay before confirming.",
    "发现 {n} 个相近的配准候选，请选择后精配准":
        "{n} similar registration candidates. Select one and refine it.",
    "精配准未通过，请检查候选或标记相同墙角、障碍物":
        "Refinement did not pass. Check the candidate or mark matching corners and obstacles.",
    "对应特征点过近，请选择相距更远的特征":
        "Matching features are too close. Choose features farther apart.",
    "对应特征点无法确定航向，请检查标记编号":
        "The features do not determine a heading. Check the marker numbers.",
    "点击替换当前编号，调高编号添加对应点": "Click to replace this marker. Increase the number to add a correspondence.",
    "{name} 点云已更新标记 {number}（对应 {peer}）":
        "Updated marker {number} for {peer} in the {name} cloud",
    "估算设备位置": "Estimate robot position",
    "比较参考设备和当前设备的点云，估算相对位置":
        "Compare the reference and current point clouds to estimate their relative position.",
    "确认本组配准": "Confirm this pair",
    "放弃本组估算": "Discard estimate",
    "已放弃本组估算": "Estimate discarded",
    "三维配准对比": "3D registration comparison",
    "设备原点：蓝色 {reference}，红色 {current}":
        "Robot origins: blue {reference}, red {current}",
    "{name}（估算）": "{name} (estimated)",
    "正在对比 {reference} 与 {current} 的点云…":
        "Comparing point clouds for {reference} and {current}…",
    "无法可靠估算位置，请增加重叠区域或标记共同特征后精配准":
        "No reliable estimate. Capture more overlap or mark matching features and refine.",
    "{name} 相对 {reference} 的机身中心 ΔX {x:.2f} m，ΔY {y:.2f} m，ΔZ {z:.2f} m":
        "{name} body center relative to {reference}: ΔX {x:.2f} m, ΔY {y:.2f} m, ΔZ {z:.2f} m",
    "已估算点云配准，未获取两台设备的机身中心":
        "Point cloud alignment estimated. The two body centers are unavailable.",
    "请在要配准的两台设备点云上按相同顺序标记至少两处特征":
        "Mark at least two corresponding features in the same order on both point clouds.",
    "两台设备已经通过其他配准组关联": "These robots are already linked by other pairs.",
    "正在合并已确认的点云…": "Merging confirmed point clouds…",
    "已确认 {pairs} 组配准，当前参考坐标系已关联 {count}/{total} 台设备":
        "{pairs} pairs confirmed. {count}/{total} robots are linked to the reference frame.",
    "联合点云已生成，共 {n} 点": "Merged cloud generated with {n} points.",
    "配准完成，请检查叠加点云后确认应用":
        "Registration complete. Inspect the overlay and confirm to apply.",
    "使用估算候选或共同特征标记作为精配准初值":
        "Refine the selected estimate or matching feature markers.",
    "请先估算设备位置，或为两台设备标记至少两对共同特征":
        "Estimate the robot position or mark at least two matching features on both robots.",
    "精配准已完成，等待确认本组配准": "Refinement complete. Confirm this pair.",
    "已精配准匹配稳定的方向，弱约束方向保留估算值。请对比点云后确认本组配准。":
        "Well-constrained directions were refined. The weak direction retains its estimate."
        " Compare the clouds before confirming this pair.",
    "部分设备缺少已注册坐标系，请重新预览并配准":
        "Some devices have no registered coordinate frame. Preview and align them again.",
    "所有设备已配准，等待确认配准": "All devices are aligned. Confirm registration.",
    "确认配准": "Confirm registration",
    "允许移动定位": "Allow movement for localization",
    "设为默认距离": "Save default distance",
    "移动定位": "Localize by moving",
    "移动当前设备，参考设备保持原位": "Move the current robot with the reference robot stationary.",
    "取消定位": "Cancel localization",
    "请在当前连接中重新定格两台设备的点云并估算位置":
        "Freeze point clouds for both robots on the current connections and estimate their positions again.",
    "正在获取移动前点云…": "Reading point clouds before movement…",
    "正在获取移动后点云…": "Reading point clouds after movement…",
    "移动定位需要两台设备都有足够的点云":
        "Motion localization needs enough points from both robots.",
    "移动定位中断：设备坐标系已变化": "Motion localization stopped because a coordinate frame changed.",
    "移动定位中断：设备采集时间基准已变化": "Motion localization stopped because a device changed its capture clock.",
    "设备连接已变化，请重新预览并配准": "A device connection changed. Refresh the previews and run registration again.",
    "闭环校验通过，偏差 {distance:.2f} m、{angle:.1f}°":
        "Loop check passed with a difference of {distance:.2f} m and {angle:.1f}°.",
    "闭环偏差过大（{distance:.2f} m、{angle:.1f}°），请检查本组和已有配准":
        "Loop difference is too large ({distance:.2f} m, {angle:.1f}°). Check this pair and the existing registrations.",
    "移动定位超时：未收到两台设备的点云": "Motion localization timed out waiting for both point clouds.",
    "移动停止确认失败": "Could not confirm the movement stopped.",
    "移动定位已取消": "Motion localization canceled.",
    "移动定位失败：{msg}": "Motion localization failed: {msg}",
    "{name} 正在移动…": "{name} is moving…",
    "正在比较移动前后的点云…": "Comparing point clouds before and after movement…",
    "正在停止定位移动…": "Stopping localization movement…",
    "移动后仍无法区分候选，可手动选择或补充标记":
        "Candidates remain ambiguous after movement. Select one or add feature markers.",
    "已自动选定移动定位结果，请进行精配准":
        "Motion localization selected one result. Refine the alignment to continue.",
    "已确认配准，可以开始采集": "Registration confirmed. Capture can start.",
    "请先完成并确认联合配准": "Complete and confirm registration before joint capture.",
    "合成联合三维图": "Build combined 3D map",
    "正在合成联合三维图…": "Building the combined 3D map…",
    "采集已结束，可以合成联合三维图": "Capture ended. The combined 3D map can now be built.",
    "联合三维图已生成，可查看或导出": "The combined 3D map is ready to view or export.",
    "以下设备缺少有效采集点云或坐标系已变化：{names}":
        "Missing valid captured points or a coordinate frame changed for: {names}",
    "请先确认配准、完成采集并合成联合三维图":
        "Confirm registration, finish capture, and build the combined 3D map first.",
    "请先完成采集、加载离线示例或导入 PCD。":
        "Finish capture, load the offline demo, or import a PCD first.",
    "左键拖拽旋转视角，右键拖拽平移，滚轮缩放":
        "Left-drag to orbit, right-drag to pan, and use the wheel to zoom.",
    "左键单击标记对应点": "Left-click to mark a matching point.",
    "设备：{name}": "Robot: {name}",
    "设备 {name} 的三维点云": "3D cloud for {name}",
    "点云 {name} · 对应 {peer}": "{name} cloud · matching {peer}",
    "对应 {peer} · {number}": "Match {peer} · {number}",
    "三维配准对比：蓝色 {reference}，红色 {current}":
        "3D registration: blue {reference}, red {current}",
    "参考 {reference} / 当前 {current}":
        "Reference {reference} / current {current}",
    "三维配准对比，蓝色为参考，红色为当前设备":
        "3D registration. Blue is reference and red is current.",
    "没有点云": "No point cloud",
    "请先开始采集、加载离线示例或导入 PCD。": "Start a capture, load the offline demo, or import a PCD first.",
    "导入失败": "Import failed",
    "导出失败": "Export failed",
    "打开三维视图失败": "Could not open 3D view",
    "PCD 已导出：{name}": "PCD exported: {name}",
    "已接收当前帧 {frame} 点，累计地图 {total} 点": "Received {frame} points in the current frame, {total} accumulated",
    "已跳过不支持的雷达坐标帧：{frame}": "Skipped unsupported LiDAR coordinate frame: {frame}",
    "坐标帧发生变化，已跳过：{frame}": "Coordinate frame changed; skipped: {frame}",
    "已收到注册坐标帧，正在累计": "Registered LiDAR frame received; accumulating points",
    "达到点数上限，已按空间采样：{names}": "Point limit reached. Spatial sampling active: {names}",
    "速度：": "Speed:",
    "  W/S = 前后  |  A/D/Q/E = 左右转  |  Z/X = 左右走  |  Space = 停止":
        "  W/S = forward/back  |  A/D/Q/E = turn  |  Z/X = strafe  |  Space = stop",
    "ℹ️  同时选中了 Go2 和 G1 机器人 — 混合模式下仅显示移动控制":
        "ℹ️  Mixed Go2 & G1 selection — only movement is shown in mixed mode",

    # ── 状态 ──
    "已连接": "Connected",
    "连接中…": "Connecting…",
    "已断开": "Disconnected",
    "错误": "Error",
    "重连中": "Reconnecting",
    "错误：{msg}": "Error: {msg}",

    # ── 按钮通用 ──
    "取消": "Cancel",
    "确定": "OK",
    "保存": "Save",
    "关闭": "Close",
    "连接": "Connect",
    "删除": "Delete",
    "提示": "Info",
    "警告": "Warning",
    "确认": "Confirm",
    "全选": "Select All",
    "全不选": "Deselect All",
    "已保存": "Saved",

    # ── AddByIPDialog ──
    "手动添加机器人": "Add Robot by IP",
    "设备信息": "Device Info",
    "名称：": "Name:",
    "IP 地址：": "IP address:",
    "SN：": "SN:",
    "Token：": "Token:",
    "AES 密钥：": "AES key:",
    "机器人类型": "Robot type",
    "🐕  Go2 机器狗": "🐕  Go2 Quadruped",
    "🤖  G1 人形机器人": "🤖  G1 Humanoid",
    "例：机器狗A  /  G1铁柱": "e.g. DogA / G1-01",
    "例：192.168.88.10": "e.g. 192.168.88.10",
    "选填，新固件拉取 AES 密钥时必需": "Optional; required to fetch AES key for new firmware",
    "选填（LocalSTA 通常不需要）": "Optional (LocalSTA usually not needed)",
    "32 位 16 进制（仅新固件需要，留空=老固件）":
        "32-hex chars (new firmware only; leave blank for old firmware)",
    "☁ 从云端获取": "☁ Fetch from cloud",
    "缺少名称": "Missing name",
    "请输入机器人名称。": "Please enter a robot name.",
    "缺少 IP": "Missing IP",
    "请填写机器人的 IP 地址。": "Please enter the robot's IP address.",
    "需要 SN": "SN required",
    "云端拉取需要 SN 序列号，请先填写。SN 可在机器人电池仓或机身贴纸找到。":
        "Fetching from cloud requires the SN. It's on the battery bay or a sticker on the robot.",

    # ── UnitreeCloudLoginDialog ──
    "从宇树云端获取 AES 密钥": "Fetch AES Key from Unitree Cloud",
    "目标机器人 SN：<b>{sn}</b><br>需要用您的 <b>宇树官方账号</b> 登录，仅用于一次性拉取该设备的<br>AES-128 密钥（持久化在本地配置，密码不会保存）。":
        "Target robot SN: <b>{sn}</b><br>Log in with your <b>Unitree account</b> to fetch this device's<br>AES-128 key once (cached locally; password is never stored).",
    "邮箱：": "Email:",
    "密码：": "Password:",
    "区域：": "Region:",
    "设备类型：": "Device type:",
    "global（国际）": "global (International)",
    "cn（中国）": "cn (China)",
    "获取密钥": "Fetch key",
    "获取中…": "Fetching…",
    "⚠ 请填写邮箱": "⚠ Please enter email",
    "⚠ 请填写密码": "⚠ Please enter password",
    "⏳ 正在连接宇树云端，请稍候…": "⏳ Connecting to Unitree cloud, please wait…",
    "云端未返回密钥（SN 可能未绑定到此账号）":
        "Cloud returned no key (SN may not be bound to this account)",
    "库不支持此功能（请确认已升级到新版）：{err}":
        "Library does not support this (please upgrade): {err}",
    "✅ 获取成功：{key}": "✅ Success: {key}",
    "❌ {msg}": "❌ {msg}",

    # ── AutoAddDialog ──
    "自动扫描添加": "Auto-Scan & Add",
    "目标 SN 列表（每行一个）": "Target SN list (one per line)",
    "保存此 SN 列表，下次自动填入": "Remember these SNs for next time",
    "超时：": "Timeout:",
    " 秒": " s",
    "📡  开始扫描": "📡  Start Scan",
    "扫描中…": "Scanning…",
    "扫描结果（勾选要添加的设备）": "Scan results (check items to add)",
    "✅  添加选中设备": "✅  Add Selected",
    "❌  未发现任何设备，请检查网络连接": "❌  No devices found — check network",
    "✅  发现 {n} 台设备，目标命中 {hit} 台": "✅  Found {n} devices; {hit} matched",
    "，{n} 台未在线": ", {n} offline",
    "离线": "offline",
    "设备名称": "Device name",
    "🐕 Go2 机器狗": "🐕 Go2",
    "🤖 G1 人形机器人": "🤖 G1",
    "✓ 已有密钥": "✓ Has key",
    "⚠ 需获取": "⚠ Need key",
    "从宇树云端拉取此设备的 AES-128 密钥": "Fetch AES-128 key for this device from cloud",
    "没有选中任何在线设备。": "No online device is selected.",
    "请在上方输入至少一个序列号。\n如果想扫描网络中所有设备，可不填 SN 直接扫描。":
        "Please enter at least one SN above.\nOr leave blank to scan all devices on the network.",

    # ── ConfirmDeleteDialog ──
    "确认删除": "Confirm Delete",
    "确定要断开并删除以下 {n} 台设备吗？": "Disconnect and remove these {n} devices?",

    # ── SaveConfigDialog / ConfigPickerDialog ──
    "保存当前配置": "Save Current Preset",
    "当前机器人列表为空，请先添加再保存。": "The robot list is empty — add robots first.",
    "将保存当前 {n} 台机器人的 IP / AES 密钥：":
        "Will save IP / AES key of the current {n} robot(s):",
    "配置名称：": "Preset name:",
    "例：客厅3只 / 演出A组": "e.g. LivingRoom3 / ShowGroupA",
    "✓ 含密钥": "✓ has key",
    "无密钥": "no key",
    "⚠ 请填写配置名称": "⚠ Please enter a preset name",
    "覆盖已有配置？": "Overwrite existing preset?",
    "配置「{name}」已存在，确定覆盖吗？": "Preset '{name}' already exists. Overwrite?",
    "当前机器人列表为空，请先添加机器人再保存配置。":
        "The robot list is empty. Add robots before saving a preset.",
    "配置「{name}」已保存（{n} 台机器人）。": "Preset '{name}' saved ({n} robots).",

    "配置连接": "Load Preset",
    "还没有保存任何配置。\n\n先用 IP 添加 / 扫描添加把机器人加到列表，\n再点「💾 保存配置」给当前列表取名保存。":
        "No presets yet.\n\nAdd robots via '+ Add by IP' or '📡 Scan LAN',\nthen click '💾 Save Preset' to name and save the current list.",
    "共 {n} 个配置，选择一个连接：": "{n} preset(s). Pick one to connect:",
    "连接此配置": "Connect this preset",
    "{n} 台 · {k} 台含密钥": "{n} robots · {k} with key",
    "删除配置": "Delete preset",
    "确定要删除配置「{name}」吗？此操作不可撤销。": "Delete preset '{name}'? This cannot be undone.",
    "请选择一个配置。": "Please select a preset.",

    # ── 主窗口右键菜单 / AES ──
    "🔑 编辑 AES 密钥（新固件）…": "🔑 Edit AES Key (new firmware)…",
    "需要 SN": "SN required",
    "此机器人没有 SN，无法从云端拉取 AES 密钥。请先删除后用「IP 添加」重新创建并填写 SN。":
        "This robot has no SN, cannot fetch key from cloud. Remove it and re-add via 'IP Add' with an SN.",
    "已更新": "Updated",
    "AES 密钥已更新，请尝试重新连接此机器人。": "AES key updated. Please reconnect this robot.",

    # ── 通话 / 对讲 ──
    "开启对讲": "Start talk",
    "结束对讲": "End talk",
    "🎙 [{name}] 开启对讲": "🎙 [{name}] talk started",
    "🎙 [{name}] 结束对讲": "🎙 [{name}] talk ended",
    "对讲当前仅支持 Go2": "Talk is currently Go2-only",
    "机器人未连接，无法开启对讲": "Robot not connected; cannot start talk",
    "对讲功能不可用：{err}": "Talk unavailable: {err}",
    "开启对讲失败：{err}": "Failed to start talk: {err}",
    "重新连接此机器人": "Reconnect this robot",

    # ── 连接错误 / 提示 ──
    "连接超时（15 秒），请检查 {addr} 是否在线":
        "Connection timeout (15s). Check whether {addr} is online.",
    "此机器人为新固件 (data2=3)，需要 AES-128 密钥。请右键机器人 → 编辑 AES 密钥，从云端拉取。":
        "New firmware (data2=3) requires an AES-128 key. Right-click the robot → Edit AES Key.",
    "AES 密钥不匹配（机器人重置/重置 SN 后会重新分配）。请重新从云端拉取。详情：{err}":
        "AES key mismatch (reassigned after robot reset). Please re-fetch from cloud. Details: {err}",
    "无法连接机器人 9991/8081 端口，请检查电源 / 网络（{err}）":
        "Cannot reach robot ports 9991/8081. Check power/network ({err})",
    "机器人已被其它客户端占用（手机 APP 等），请断开后重试":
        "Robot is already used by another client (mobile app). Disconnect it and retry.",
    "握手超时，机器人可能掉线：{err}": "Handshake timeout — robot may be offline: {err}",
    "连接失败：{err}": "Connection failed: {err}",
    "没有提供 IP 或 SN，无法连接": "No IP or SN provided; cannot connect",

    # ── 编排编辑器 ──
    "编排": "Choreography",
    "轨道": "Track",
    "步骤": "Step",
    "当前角色步骤列表": "Steps of current role",
    "↑ 上移": "↑ Up",
    "↓ 下移": "↓ Down",
    "✕ 删除": "✕ Delete",
    "应用": "Apply",
    "修改时长：": "Duration:",
    "移动": "Move",
    "移动适用于 Go2 和 G1，播放时持续发送摇杆指令直到步骤结束。":
        "Move works for both Go2 and G1; joystick signals are sent continuously until step ends.",
    "方向控制": "Direction",
    "↺\n左转": "↺\nTurn L",
    "▲\n前进": "▲\nForward",
    "↻\n右转": "↻\nTurn R",
    "◀\n左移": "◀\nStrafe L",
    "▶\n右移": "▶\nStrafe R",
    "▼\n后退": "▼\nBack",
    "▲ 前进": "▲ Forward",
    "▼ 后退": "▼ Back",
    "↺ 左转": "↺ Turn L",
    "↻ 右转": "↻ Turn R",
    "◀ 左移": "◀ Strafe L",
    "▶ 右移": "▶ Strafe R",
    "手臂动作（固定 {n} 秒）": "Arm Actions (fixed {n}s)",
    "运动模式（固定 {n} 秒）": "Move Modes (fixed {n}s)",
    "手臂动作": "Arm Actions",
    "运动模式": "Move Modes",
    "该动作时长：{s} s（已固定）": "Duration: {s}s (fixed)",
    "该模式时长：{s} s（已固定）": "Duration: {s}s (fixed)",
    "时长过短": "Duration too short",
    "该 {type} 动作的标准时长为 {std}s。\n缩短到 {new}s 会导致动作还没跑完就开始下一步，造成时间线与实际不同步。\n\n确定要缩短吗？":
        "The standard duration of this {type} action is {std}s.\nShortening to {new}s can cause the next step to fire before this one finishes, breaking timeline sync.\n\nProceed?",
    "sport": "sport",
    "G1 手臂": "G1 arm",
    "G1 运动模式": "G1 move mode",
    "新编排": "New Choreography",

    # ── 保存 / 导入 / 导出 ──
    "打开编排": "Open Choreography",
    "保存编排": "Save Choreography",
    "另存为": "Save As",
    "导入": "Import",
    "导出": "Export",
    "未命名": "Untitled",

    # ── 录制 ──
    "🔴 开始录制": "🔴 Start Recording",
    "⏹ 停止录制": "⏹ Stop Recording",
    "录制": "Recording",

    # ── 电量 ──
    "{pct}%": "{pct}%",

    # ── 主窗口 / 选择状态 / 日志面板 ──
    "已选 {n} / {t}": "{n} / {t} selected",
    "无法录制": "Cannot record",
    "列表中没有机器人，请先添加并连接机器人。":
        "The robot list is empty. Add and connect a robot first.",
    "注意": "Notice",
    "当前没有已连接的机器人。录制会记录设备列表的布局，但至少需要连接一台机器人才能实际捕获动作。\n\n录制已开始，连接机器人后的操作将被记录。":
        "No robots are connected. Recording will keep the layout, but at least one connected robot is needed to capture actions.\n\nRecording started; actions on any newly-connected robot will be captured.",
    "⏹ 停止录制": "⏹ Stop Recording",
    "⏺ 录制": "⏺ Record",
    "录制为空": "Recording empty",
    "录制期间没有捕获到任何操作，未保存文件。\n请确认在录制期间有对机器人执行动作（移动、sport 指令等）。":
        "No actions captured; nothing was saved.\nMake sure the robot received some action during the recording (movement, sport commands, etc.).",
    "保存失败": "Save failed",
    "录制完成": "Recording done",
    "录制已保存：\n{path}": "Recording saved to:\n{path}",
    "是否立即在编排编辑器中打开以查看或继续编辑？":
        "Open it in the Choreography Editor now to review or edit?",
    "打开编排编辑器：为多个机器人设计动作时间线，保存到 choreo_auto/":
        "Open the Choreography Editor: design action timelines for multiple robots, saved to choreo_auto/",
    "扫描 choreo_auto/ 目录，选择兼容的编排直接播放":
        "Scan choreo_auto/ and pick a compatible choreography to play directly",
    "开始录制：记录对所有机器人的操作，停止后保存为可回放的 JSON 文件":
        "Start recording: capture all robot actions and save as a replayable JSON",
    "已选中": "Selected",
    "日志": "Log",
    "清空": "Clear",
    "↺ 重连": "↺ Reconnect",
    "← 在左侧选择机器人\n单选：显示该机器人全部控制\n多选（Ctrl/Shift）：显示通用移动控制":
        "← Select a robot on the left\nSingle-select: show that robot's full controls\nMulti-select (Ctrl/Shift): show shared movement controls",

    # ── Go2 / G1 Tab labels ──
    "高级设置": "Advanced",
    "LED 颜色：": "LED color:",
    "LED 亮度：": "LED brightness:",
    "设置": "Apply",
    "运动模式：": "Motion mode:",
    "普通": "Normal",
    "AI": "AI",
    "音乐播放": "Music",

    # ── Choreography 编辑器 ──
    "机器人编排编辑器": "Choreography Editor",
    "编排名称：": "Choreography name:",
    "📂 加载": "📂 Load",
    "➕ 追加编排": "➕ Append",
    "💾 保存": "💾 Save",
    "▶  播放": "▶  Play",
    "🗑 清空步骤": "🗑 Clear steps",
    "选择另一份编排 JSON，把它的步骤按位置并联地接在当前编排末尾。\n两份编排将同时运行。轨道布局（数量 + 每个位置的类型）必须完全一致。":
        "Pick another choreography JSON and append its steps in parallel by track position.\nBoth choreographies run at the same time. Track layout (count + type per slot) must match exactly.",
    "清空所有轨道的步骤，但保留轨道布局":
        "Clear all steps but keep the track layout",
    "时间线预览（点击步骤可快速定位）":
        "Timeline preview (click a step to jump)",
    "轨道（对应设备列表位置）": "Tracks (mapped to device list positions)",
    "轨道 #N 对应左侧设备列表第 N 个机器人。\n可手动添加 Go2 / G1 轨道，也可按设备列表自动生成。":
        "Track #N maps to the Nth robot in the device list on the left.\nAdd Go2/G1 tracks manually, or auto-generate from the device list.",
    "添加一条 Go2（机器狗）空轨道": "Add an empty Go2 track",
    "添加一条 G1（人形）空轨道": "Add an empty G1 track",
    "删除选中轨道": "Delete selected track",
    "从本编排移除选中的轨道并重新编号。通常用于裁掉未使用的空轨道，\n让编排文件可在更少机器人的设备列表上播放。":
        "Remove the selected track from this choreography and renumber. Typically used to trim unused empty tracks\nso the file plays on device lists with fewer robots.",
    "按当前设备列表重置": "Reseed from device list",
    "清空当前所有步骤，按当前设备列表（从上到下）重新 seed 轨道。":
        "Clear all steps and reseed tracks from the current device list (top to bottom).",
    "动作选择": "Actions",
    "步骤时长：": "Step duration:",
    "⏸  添加等待": "⏸  Add wait",
    "不发命令，仅等待指定时长": "Send no command; just wait the given duration",
    "等待 {s}s": "wait {s}s",
    "Go2 动作": "Go2 Actions",
    "G1 动作": "G1 Actions",
    "当前角色步骤列表": "Steps of Current Track",
    "修改时长：": "Change duration:",
    "请先在左侧选择一个角色": "Please select a track on the left",
    "编排为空，请先添加角色和步骤": "Choreography is empty; add tracks and steps first",
    "加载失败": "Load failed",
    "编排为空，请先在左侧添加机器人": "Choreography is empty; add robots on the left first",
    "所有轨道都没有步骤，无法播放": "No steps in any track; nothing to play",
    "无法播放": "Cannot play",
    "编排播放器": "Choreography Player",
    "播放进度": "Progress",
    "▶  开始播放": "▶  Play",
    "⏹  停止": "⏹  Stop",
    "停止编排": "Stop Choreography",
    "🚨  全体紧急停止": "🚨  Emergency Stop All",
    "编排布局与当前设备列表不一致，无法开始播放。\n请在「编排库」打开本编排，在编辑器中删除多余的空轨道后保存再试。":
        "Track layout does not match the current device list; cannot play.\nOpen it in the Library and remove unused tracks from the editor, then save and retry.",
    "执行日志": "Execution log",
    "编排中所有轨道都没有步骤。": "No steps in any track.",
    "编排库  —  choreo_auto/": "Choreography Library — choreo_auto/",
    "↺ 刷新": "↺ Refresh",
    "▶  播放选中编排": "▶  Play Selected",
    "✏ 在编辑器中打开": "✏ Open in Editor",
    "📂 打开目录": "📂 Open Directory",
    "当前设备列表为空": "Device list is empty",

    # ── Go2 action categories (from backend.GO2_ACTIONS) ──
    "基础姿态": "Basic Postures",
    "情感互动": "Emotion & Interaction",
    "舞蹈": "Dance",
    "杂技": "Stunts",
    "步态": "Gaits",

    # ── Joystick / button labels ──
    "⬛\n停止\nSpace": "⬛\nStop\nSpace",
    "重连中…": "Reconnecting…",
    "连接中…": "Connecting…",
    "已断开": "Disconnected",
    "A / ← 左转": "A / ← Turn L",
    "D / → 右转": "D / → Turn R",
    "Z 左移": "Z Strafe L",
    "X 右移": "X Strafe R",

    # ── Main window title + status bar ──
    "Unitree 多机器人控制台": "Unitree Fleet",
    "机器人：{n}": "Robots: {n}",
    "已连接：{n}": "Connected: {n}",
    "✓ {name} 指令成功": "✓ {name} command OK",
    "✓ {name} 已连接": "✓ {name} connected",
    " 等 {n} 台": " and {n} more",
    "⚠️ 确认对 G1 急停？": "⚠️ Emergency-stop G1?",
    "G1 急停会立即切阻尼、腿部瞬间卸力——如果这时候正在走跑，会直接摔倒。\n这个场景没有实测验证过安全性，确定要继续吗？\n\n目标：{names}":
        "G1 emergency-stop switches to damping mode immediately and legs go limp — if it's walking/running it will fall over.\nThis scenario is untested; are you sure?\n\nTarget: {names}",

    # ── Music panel ──
    "机器人内置音频：": "On-robot audio:",
    "刷新列表": "Refresh",
    "▶ 播放": "▶ Play",
    "⏸ 暂停": "⏸ Pause",
    "⏵ 继续": "⏵ Resume",
    "上传": "Upload",
    "取消上传": "Cancel Upload",
    "正在取消…": "Cancelling…",
    "已取消向 {robot} 上传音频「{name}」": "Cancelled upload of ‘{name}’ to {robot}",
    "删除音频": "Delete Audio",
    "确定从 {robot} 删除音频「{name}」吗？": "Delete audio ‘{name}’ from {robot}?",
    "音频删除失败": "Audio deletion failed",
    "正在加载…": "Loading…",
    "（无音频文件）": "(no audio files)",
    "获取音频列表失败：{err}": "Could not fetch audio files: {err}",
    "未知": "Unknown",
    "音频上传失败": "Audio upload failed",
    "等待机器人回复超时": "Timed out waiting for the robot",
    "机器人返回错误码 {code}": "The robot returned error code {code}",
    "机器人返回了无效的音频响应": "The robot returned an invalid audio response",
    "机器人返回了无效的音频列表": "The robot returned an invalid audio list",
    "机器人中已存在同名音频「{name}」，请先删除或更改文件名":
        "The robot already has an audio file named ‘{name}’. Delete it or choose another name.",
    "非 Go2 机器人": "The robot is not a Go2",
    "无法解码音频文件，请检查文件格式": "Could not decode the audio file. Check its format.",
    "音频文件为空": "The audio file is empty",
    "选择音频文件": "Choose audio file",
    "音频文件 (*.mp3 *.wav);;MP3 (*.mp3);;WAV (*.wav)":
        "Audio files (*.mp3 *.wav);;MP3 (*.mp3);;WAV (*.wav)",
    "音频": "Audio",
    "选择音频": "Select audio",
    "添加音频播放": "Add Audio",
    "异步播放": "Async",
    "同步播放": "Sync",
    "播放延迟": "Delay",
    "延迟 {s} 秒": "{s}s delay",
    "播放时长": "Length",
    "不限": "Full",
    "最多 {s} 秒": "Up to {s}s",
    "不限时完整播放。设定时长后，播放到时暂停。":
        "Unlimited plays the whole file. A time limit pauses playback when it expires.",
    "紧接旋转步骤时，从发出旋转指令开始计时。否则从本步开始计时。":
        "After a turn step, the delay starts when the turn command is sent. Otherwise it starts at this step.",
    "同步播放会等当前音频结束，再执行本轨道的下一步。":
        "Sync playback waits for this audio to finish before advancing this track.",
    "电脑同步播放": "Computer playback",
    "电脑同步": "Computer sync",
    "启用电脑本地播放": "Play a local file on the computer",
    "编排触发机器人音频时，同时播放电脑上的本地文件。":
        "Play a local file on the computer when the choreography triggers robot audio.",
    "选择电脑本地音频文件": "Choose a local audio file",
    "浏览": "Browse",
    "本地音频 (*.mp3 *.wav *.m4a *.flac *.ogg *.aac);;所有文件 (*)":
        "Local audio (*.mp3 *.wav *.m4a *.flac *.ogg *.aac);;All files (*)",
    "音频文件无效": "Invalid audio file",
    "请先选择存在的电脑本地音频文件。":
        "Choose an existing local audio file first.",
    "电脑本地音频不存在：{path}": "Local audio file does not exist: {path}",
    "电脑本地音频播放失败：{err}": "Local audio playback failed: {err}",
    "未知错误": "Unknown error",
    "更新所选音频步骤": "Update Step",
    "等待音频播放结束 · {s}": "Waiting for audio · {s}",
    "等待精细移动到位 · {s}": "Waiting for precision movement · {s}",
    "添加精细移动": "Add Precision Move",
    "更新所选移动步骤": "Update Move Step",
    "左转 {angle}°": "Turn left {angle}°",
    "右转 {angle}°": "Turn right {angle}°",
    "前进 {distance} m": "Move forward {distance} m",
    "后退 {distance} m": "Move backward {distance} m",
    "左移 {distance} m": "Move left {distance} m",
    "右移 {distance} m": "Move right {distance} m",
    "未分配设备": "Unassigned",
    "{name}（类型不匹配）": "{name} (type mismatch)",
    "{role} 的精细移动「{name}」失败，已停止该轨道：{error}":
        "Precision move ‘{name}’ failed on {role}. Track stopped: {error}",
    "等待机器人报告音频播放状态超时": "Timed out waiting for the robot's audio status",
    "目标音频被另一首音频打断": "Another track interrupted the selected audio",
    "{role} 的音频「{name}」播放失败：{err}": "Audio ‘{name}’ failed on {role}: {err}",
    "该轨道对应的 Go2 未连接": "The Go2 assigned to this track is disconnected",
    "正在读取编排所需的音频列表…": "Loading audio lists for this choreography…",
    "{robot} 的音频列表读取失败：{err}": "Could not load audio from {robot}: {err}",
    "{robot} 不支持 Go2 音频播放": "{robot} does not support Go2 audio playback",
    "{robot} 上找不到音频「{name}」": "Audio ‘{name}’ was not found on {robot}",
    "{robot} 上有多个同名音频「{name}」": "More than one file is named ‘{name}’ on {robot}",
    "编排播放完成": "Choreography complete",

    # ── Choreography extras ──
    "确认删除": "Confirm delete",
    "{role} 有 {n} 个步骤，删除后这些步骤会一并丢失，确定吗？":
        "{role} has {n} steps. Delete anyway (steps will be lost)?",
    "确认重置": "Confirm reset",
    "将清空当前所有轨道和步骤，按设备列表重新生成空轨道，确定吗？":
        "Clear all tracks and steps and reseed from the device list. Proceed?",
    "编排为空": "Empty choreography",
    "当前编排的所有轨道都没有任何步骤，保存后也无法播放。\n确定要保存这个空编排吗？":
        "None of the tracks have any steps. This choreography cannot be played after saving.\nSave anyway?",
    "新编排": "New Choreography",
    "保存编排": "Save Choreography",
    "保存成功": "Saved",
    "已保存：\n{path}\n\n（choreo_auto/ 目录中的文件可从主界面直接加载播放）":
        "Saved to:\n{path}\n\n(Files in choreo_auto/ can be loaded directly from the Library.)",
    "加载编排": "Load Choreography",
    "选择要并行追加的编排 JSON": "Choose choreography JSON to append in parallel",
    "无可追加内容": "Nothing to append",
    "待追加的编排里没有任何轨道。": "The chosen file has no tracks.",
    "追加成功": "Appended",
    "已把《{name}》以并行方式追加为新轨道。\n轨道数：{a} → {b}\n总时长：{ta}s  →  {tb}s\n\n⚠ 播放时设备列表必须有至少 {b} 个机器人，且每个位置的类型要匹配，否则请先在设备列表中补齐/换位。":
        "Appended '{name}' as parallel tracks.\nTracks: {a} → {b}\nTotal duration: {ta}s → {tb}s\n\n⚠ Playback requires at least {b} robots in the device list with matching types at each position.",
    "确认清空": "Confirm clear",
    "清空将删除所有步骤（保留轨道布局），确定吗？":
        "This clears all steps (tracks are kept). Proceed?",
    "未保存的更改": "Unsaved changes",
    "当前编排有未保存的修改，直接关闭会丢失这些内容。\n\n确定要放弃修改并关闭吗？":
        "This choreography has unsaved changes.\n\nDiscard changes and close?",
    "暂无内容 — 请先添加角色和步骤":
        "Empty — please add a track and some steps first",
    "移动": "Move",
    "等待": "wait",
    "等待 {s}s": "wait {s}s",
    "{label} (速度{speed})": "{label} (speed {speed})",
    "{dir}(速度{speed})": "{dir} (speed {speed})",

    # ── Timeline player (dynamic labels) ──
    "剧本：{name}  |  位置数：{n}  |  总时长：{s} 秒":
        "Script: {name}  |  Tracks: {n}  |  Duration: {s}s",
    "位置映射  —  编排轨道 #N  →  设备列表第 N 个机器人":
        "Track mapping — Choreo track #N → Nth robot in device list",
    "{n} 步  →": "{n} steps  →",
    "（编排无第 {i} 条轨道）  →": "(no track #{i} in choreography)  →",
    "已连接": "Connected",
    "未连接": "Not connected",
    "第 {i} 个：": "#{i}: ",
    "（编排无此轨道）": "(no matching track)",
    "（设备列表无第 {i} 个机器人）": "(no robot #{i} in device list)",
    "⚠ 布局不匹配：{msg}": "⚠ Layout mismatch: {msg}",
    "▶ 开始播放": "▶ Playback started",
    "⏹ 播放停止": "⏹ Playback stopped",
    "🚨 全体紧急停止！": "🚨 Emergency stop all!",
    "⚠ {role}：机器人未连接，跳过 [{label}]":
        "⚠ {role}: robot not connected, skipping [{label}]",
    "✅ 编排播放完成，已发送收尾停止+恢复站立":
        "✅ Playback complete; sent StopMove + RecoveryStand",

    # ── Choreography library ──
    "📂  扫描目录：{path}": "📂  Scanning: {path}",
    "当前设备列表（按顺序）：{n} 个 — ": "Device list (in order): {n} — ",
    "  （choreo_auto/ 目录为空，请先在编排编辑器中保存剧本）":
        "  (choreo_auto/ is empty — save a choreography from the editor first)",
    "  ⚠ {name}  （解析失败：{err}）": "  ⚠ {name}  (parse failed: {err})",
    "✅ 可播放": "✅ Playable",
    "⚠ 布局不匹配": "⚠ Layout mismatch",
    "要求：": "requires: ",
    "（共 {n} 个位置）": "（{n} slots total）",
    "本编排要求设备列表有 {ns} 个机器人（按顺序），但当前设备列表有 {nd} 个。请在编排库中打开编辑器删除多余的空白轨道后再试。":
        "This choreography needs {ns} robots (in order), but the current device list has {nd}. Open it in the Library and remove unused empty tracks in the editor first.",
    "第 {i} 个位置类型不匹配：编排需要 {want}，当前设备列表该位置是 {have}（{name}）。":
        "Position #{i} type mismatch: choreography wants {want}, device list has {have} ({name}).",

    # ── G1 action labels + move modes (from backend constants) ──
    "握手": "Handshake",
    "击掌": "High Five",
    "拥抱": "Hug",
    "高挥手": "Wave High",
    "鼓掌": "Clap",
    "脸旁挥手": "Face Wave",
    "左飞吻": "Kiss (L)",
    "手心爱心": "Palm Heart",
    "右爱心": "Heart (R)",
    "双手举起": "Hands Up",
    "X光造型": "X-Ray Pose",
    "右手举起": "Right Hand Up",
    "拒绝": "Refuse",
    "收手/取消": "Retract / Cancel",
    "阻尼": "Damping",
    "锁定站立": "Stand Lock",
    "蹲起/蹲下": "Squat / Rise",
    "跑步": "Run",

    # ── Go2 sport action categories + labels (backend.GO2_ACTIONS) ──
    "基本姿态": "Basic Postures",
    "舞蹈动作": "Dances",
    "高难特技": "Stunts",
    "互动动作": "Interactions",
    "归正": "Recovery",
    "正常站立": "Stand Up",
    "趴下": "Lie Down",
    "坐下": "Sit",
    "平衡站": "Balance Stand",
    "停止移动": "Stop Move",
    "停止动作": "Stop Action",
    "阻尼模式": "Damping Mode",
    "舞蹈1": "Dance 1",
    "舞蹈2": "Dance 2",
    "扭臀": "Wiggle Hips",
    "太空步": "Moon Walk",
    "交叉步": "Cross Step",
    "单侧步": "One-sided Step",
    "跳跃奔跑": "Bound",
    "前空翻": "Front Flip",
    "后空翻": "Back Flip",
    "左空翻": "Left Flip",
    "右空翻": "Right Flip",
    "向前跳": "Front Jump",
    "前扑": "Front Pounce",
    "倒立": "Handstand",
    "打招呼": "Hello",
    "伸展": "Stretch",
    "比心": "Finger Heart",
    "打滚": "Wallow",
    "挠头": "Scrape",
    "满足": "Content",
    "造型": "Pose",
    "坐立": "Rise Sit",

    # ── VUI colors ──
    # ── 最后一批补漏 ──
    "⚠ 请填写 SN 序列号": "⚠ Please enter the SN",
    "✓ 密钥": "✓ key",
    "不会保存到本地": "Not stored locally",
    "在这里直接填 <b>SN</b> 和选 <b>设备类型</b>，再用您的 <b>宇树官方账号</b> 登录，<br>一次性拉取该设备的 AES-128 密钥（持久化在本地配置，密码不会保存）。":
        "Enter the <b>SN</b> and pick the <b>device type</b> here, then log in with your <b>Unitree account</b><br>to fetch this robot's AES-128 key (cached locally; password is never stored).",
    "机器人电池仓/机身贴纸上的序列号":
        "Serial number from the robot's battery bay or body sticker",

    "白": "White",
    "红": "Red",
    "黄": "Yellow",
    "蓝": "Blue",
    "绿": "Green",
    "青": "Cyan",
    "紫": "Purple",
}
