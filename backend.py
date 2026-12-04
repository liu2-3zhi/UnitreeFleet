"""
backend.py — RobotManager + ConfigManager
所有的 asyncio 连接/指令逻辑都在这里，完全在后台线程运行，
通过 Qt 信号把结果安全地推回 UI 线程。
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import logging.handlers
import math
import os
import socket
import sys
import threading
import time
import uuid
import wave
from concurrent.futures import Future
from dataclasses import replace
from io import BytesIO
from functools import partial
from types import coroutine
from itertools import count
from typing import Dict, Iterable, List, Optional

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QImage

# ──────────────────────────────────────────────────────────
# 路径：让 PyInstaller 打包后也能找到库
# ──────────────────────────────────────────────────────────
_LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "unitree_webrtc_connect-master")
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

from unitree_webrtc_connect import UnitreeWebRTCConnection, WebRTCConnectionMethod
from unitree_webrtc_connect import constants as sdk_constants
from unitree_webrtc_connect.constants import RTC_TOPIC, SPORT_CMD, VUI_COLOR, AUDIO_API, DATA_CHANNEL_TYPE
from unitree_webrtc_connect.util import get_nested_field

from i18n import tr as _t
from go2_avoidance import AvoidanceSession, AvoidanceState
from lidar_frames import LidarSourceClock
from log_archive import LOG_DIR
from motion_authority import MotionAuthority, MotionStatus
from precision_motion import (
    PRECISION_MAX_ANGLE_DEG, PRECISION_MAX_DISTANCE_M, PRECISION_MAX_SPEED_MPS,
    PRECISION_MIN_SPEED_MPS, PrecisionMotion, read_pose,
    precision_progress_threshold as _precision_progress_threshold,
)

_PRECISION_TELEMETRY_TIMEOUT = 0.75
_LIVE_CLOUD_TIMEOUT = 3.0
_LIDAR_POSE_MAX_AGE_S = 0.5
_GO2_LIDAR_FORWARD_OFFSET_M = 0.28945
_FORMATION_SLOWDOWN_ERROR_M = 0.10
_FORMATION_PAUSE_ERROR_M = 0.30
_FORMATION_CRUISE_SPEED_MPS = 0.60
_FORMATION_MAX_SPEED_MPS = 0.75
_precision_request_ids = count(1)

_SPORT_SUPERSEDED = object()


@coroutine
def _guarded_sport_request(make_request, dispatch):
    """Drive the SDK coroutine only while authorized; never lock across an await.

    publish_request_new sends to its channel in its initial synchronous step
    and then awaits its reply. Guarding just coroutine *creation* races with
    stop/takeover. Forward each coroutine step, including any later send, via
    the authority's synchronous dispatch. Compatible with Python 3.10+.
    """
    iterator = None

    def start():
        nonlocal iterator
        iterator = make_request().__await__()
        return next(iterator)

    resume = start
    try:
        while True:
            suspended = []
            try:
                if not dispatch(lambda: suspended.append(resume())):
                    return _SPORT_SUPERSEDED
            except StopIteration as finished:
                return finished.value
            try:
                value = yield suspended[0]
            except (GeneratorExit, asyncio.CancelledError):
                raise
            except Exception as exc:
                resume = partial(iterator.throw, exc)
            else:
                resume = partial(iterator.send, value)
    finally:
        if iterator is not None:
            iterator.close()


def _sport_ack_code(reply):
    # The response is an SDK service envelope, not proof of physical posture.
    if not isinstance(reply, dict):
        return None
    envelope = reply.get("data", reply)
    if not isinstance(envelope, dict):
        return None
    header = envelope.get("header")
    status = header.get("status") if isinstance(header, dict) else None
    code = status.get("code") if isinstance(status, dict) else None
    return code if type(code) is int else None


# 新版库的结构化异常（旧版没有，导入失败说明库还是旧的）
try:
    from unitree_webrtc_connect import (
        AesKeyRequiredError, AesKeyRejectedError,
        LocalSignalingPortError, RobotBusyError,
        NoSdpAnswerError, DataChannelTimeoutError,
    )
    _NEW_LIB_ERRORS = True
except ImportError:
    # 旧库降级：用占位类避免 isinstance 报错；除 Exception 之外永远不会被命中
    class _Placeholder(Exception):
        pass
    AesKeyRequiredError = AesKeyRejectedError = _Placeholder
    LocalSignalingPortError = RobotBusyError = _Placeholder
    NoSdpAnswerError = DataChannelTimeoutError = _Placeholder
    _NEW_LIB_ERRORS = False

# ──────────────────────────────────────────────────────────
# 日志系统：同时输出到控制台 + 滚动日志文件
# ──────────────────────────────────────────────────────────
LOG_DIR.mkdir(parents=True, exist_ok=True)
_LOG_FILE = str(LOG_DIR / "app.log")

# 根 logger
_root_logger = logging.getLogger()
_root_logger.setLevel(logging.DEBUG)

# ---- 屏蔽第三方库的高频噪音 ----
for _noisy in ("aiortc", "aioice", "asyncio", "urllib3",
               "urllib3.connectionpool", "websockets"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# ---- 过滤器：屏蔽高频重复消息（心跳/摇杆/lowstate）----
class _NoiseFilter(logging.Filter):
    _SKIP = (
        "> message sent:",           # 摇杆/心跳每100ms发一次
        "Received message on data channel:",  # lowstate 完整 JSON
        "电量=",                      # 每次 lowstate 都打
        "Receiving audio frame",     # 通话时每 20ms 一条，上游库固定 INFO
        "Heartbeat response received",  # 每 2s 一条
        "Network status message received",
    )
    # 编排播放期间临时开启 verbose，把摇杆/数据通道收发都打出来用于排查
    _VERBOSE = False

    @classmethod
    def set_verbose(cls, on: bool):
        cls._VERBOSE = bool(on)

    def filter(self, record: logging.LogRecord) -> bool:
        if _NoiseFilter._VERBOSE:
            return True
        msg = record.getMessage()
        return not any(s in msg for s in self._SKIP)


def set_playback_verbose_logging(on: bool):
    """编排播放时临时把摇杆/数据通道收发等高频日志放出来，便于诊断。"""
    _NoiseFilter.set_verbose(on)
    logger.info("[playback verbose] %s", "ON" if on else "OFF")

# ---- 文件 handler（带滚动：单个文件最大 5MB，最多保留 5 个）----
_fh = logging.handlers.RotatingFileHandler(
    _LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=5,
    encoding="utf-8")
_fh.setLevel(logging.DEBUG)
_fh.setFormatter(logging.Formatter(
    "%(asctime)s  %(levelname)-8s  [%(name)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"))
_fh.addFilter(_NoiseFilter())
_root_logger.addHandler(_fh)

# ---- 控制台 handler（WARNING 及以上）----
_ch = logging.StreamHandler(sys.stdout)
_ch.setLevel(logging.WARNING)
_ch.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"))
_root_logger.addHandler(_ch)

logger = logging.getLogger("unitree.backend")
logger.info("=" * 60)
logger.info("Unitree 多机器人控制台 启动  log→%s", _LOG_FILE)
logger.info("=" * 60)


# ──────────────────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────────────────
ROBOT_TYPE_GO2 = "go2"
ROBOT_TYPE_G1  = "g1"

STATUS_CONNECTING    = "connecting"
STATUS_CONNECTED     = "connected"
STATUS_DISCONNECTED  = "disconnected"
STATUS_RECONNECTING  = "reconnecting"
STATUS_ERROR         = "error"

_AUDIO_REQUEST_TIMEOUT = 10.0
_AUDIO_STATE_TIMEOUT = 10.0
_audio_list_request_ids = count(1)

GO2_SN_PREFIXES = ("B42D",)
G1_SN_PREFIXES  = ("B42F", "G100", "G1")

# G1 手臂动作
G1_ARM_ACTIONS = [
    (27, "握手"),
    (18, "击掌"),
    (19, "拥抱"),
    (26, "高挥手"),
    (17, "鼓掌"),
    (25, "脸旁挥手"),
    (12, "左飞吻"),
    (20, "手心爱心"),
    (21, "右爱心"),
    (15, "双手举起"),
    (24, "X光造型"),
    (23, "右手举起"),
    (22, "拒绝"),
    (99, "收手/取消"),
]

# G1 运动模式
# 2026-07-27 拿真机抓包实测确认（同一个 api_id=7101, parameter={"data": code}）：
# 阻尼(1) 是蹲起(706) 的前置条件——必须先进阻尼才能蹲起；蹲起/蹲下是同一个按钮、
# 同一个 code(706)，机器人自己的状态机根据当前是阻尼还是走跑决定蹲起还是蹲下，
# 蹲起后会自动（不用再发指令）转成走跑(801)。fsm_id 状态含义对照见下面
# G1_FSM_LABELS。
# 锁定站立(4)=Unitree G1 loco 的 StandUp，抓包实测发 {"data":4}：让人形以锁定姿态
# 站直、待命，是阻尼/趴地后重新站起来的必经状态。走路(500)/走路腰控(501) 实测没什么
# 用，已从按钮里去掉；移动直接用点击/摇杆。
G1_MOVE_MODES = [
    (1, "阻尼"),
    (4, "锁定站立"),
    (706, "蹲起/蹲下"),
    (801, "跑步"),
]

# rt/lf/sportmodestate 的 fsm_id 字段翻译成人话，抓包实测对照表见上面注释。
G1_FSM_LABELS = {
    0: "零力矩",
    1: "阻尼",
    4: "锁定站立",
    500: "走路",
    501: "走路(腰控)",
    706: "起蹲切换中…",
    801: "跑步",
}

def g1_fsm_label(fsm_id) -> str:
    if fsm_id is None:
        return "未知"
    return G1_FSM_LABELS.get(fsm_id, f"未知({fsm_id})")

# Go2 动作分组
GO2_ACTIONS: Dict[str, List[tuple]] = {
    "基本姿态": [
        (SPORT_CMD["RecoveryStand"], "归正"),
        (SPORT_CMD["StandUp"],       "正常站立"),
        (SPORT_CMD["StandDown"],     "趴下"),
        (SPORT_CMD["Sit"],           "坐下"),
        (SPORT_CMD["BalanceStand"],  "平衡站"),
        (SPORT_CMD["StopMove"],      "停止移动"),
        (SPORT_CMD["Damp"],          "阻尼模式"),
    ],
    "舞蹈动作": [
        (SPORT_CMD["Dance1"],        "舞蹈1"),
        (SPORT_CMD["Dance2"],        "舞蹈2"),
        (SPORT_CMD["WiggleHips"],    "扭臀"),
        (SPORT_CMD["MoonWalk"],      "太空步"),
        (SPORT_CMD["CrossStep"],     "交叉步"),
        (SPORT_CMD["OnesidedStep"],  "单侧步"),
        (SPORT_CMD["Bound"],         "跳跃奔跑"),
    ],
    "高难特技": [
        (SPORT_CMD["FrontFlip"],    "前空翻"),
        (SPORT_CMD["BackFlip"],     "后空翻"),
        (SPORT_CMD["LeftFlip"],     "左空翻"),
        (SPORT_CMD["RightFlip"],    "右空翻"),
        (SPORT_CMD["FrontJump"],    "向前跳"),
        (SPORT_CMD["FrontPounce"],  "前扑"),
        (SPORT_CMD["Handstand"],    "倒立"),
    ],
    "互动动作": [
        (SPORT_CMD["Hello"],        "打招呼"),
        (SPORT_CMD["Stretch"],      "伸展"),
        (SPORT_CMD["FingerHeart"],  "比心"),
        (SPORT_CMD["Wallow"],       "打滚"),
        (SPORT_CMD["Scrape"],       "挠头"),
        (SPORT_CMD["Content"],      "满足"),
        (SPORT_CMD["Pose"],         "造型"),
        (SPORT_CMD["RiseSit"],      "坐立"),
    ],
}

VUI_COLORS = [
    (VUI_COLOR.WHITE,  "白"),
    (VUI_COLOR.RED,    "红"),
    (VUI_COLOR.YELLOW, "黄"),
    (VUI_COLOR.BLUE,   "蓝"),
    (VUI_COLOR.GREEN,  "绿"),
    (VUI_COLOR.CYAN,   "青"),
    (VUI_COLOR.PURPLE, "紫"),
]


# ──────────────────────────────────────────────────────────
# ConfigManager — 保存 / 读取用户配置
# ──────────────────────────────────────────────────────────
class ConfigManager:
    """
    持久化配置到 ~/.unitree_multicontrol/config.json。
    包含两类数据：
      saved_entries  — 自动扫描用的 SN 列表（原有）
      saved_robots   — 用户手动/扫描添加的完整机器人配置，供快速重连
    """

    DEFAULT_PATH = os.path.join(os.path.expanduser("~"),
                                ".unitree_multicontrol", "config.json")

    def __init__(self, path: Optional[str] = None):
        self._path = path or self.DEFAULT_PATH
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        self._data: dict = self._load()
        logger.info("ConfigManager 初始化，配置文件：%s", self._path)

    def _load(self) -> dict:
        if os.path.exists(self._path):
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    logger.info("加载配置成功，saved_robots=%d",
                                len(data.get("saved_robots", [])))
                    return data
            except Exception as e:
                logger.warning("配置文件损坏，重置：%s", e)
        return {"saved_entries": [], "saved_robots": []}

    def _save(self):
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
            logger.debug("配置已写入 %s", self._path)
        except Exception as e:
            logger.error("保存配置失败: %s", e)

    # ---- SN 扫描列表（供 AutoAddDialog）----
    def get_saved_entries(self) -> List[dict]:
        return list(self._data.get("saved_entries", []))

    def save_entry(self, sn: str, name: str = "", token: str = "",
                   robot_type: str = ROBOT_TYPE_GO2):
        entries = self._data.setdefault("saved_entries", [])
        for e in entries:
            if e.get("sn") == sn:
                e.update(name=name, token=token, robot_type=robot_type)
                self._save()
                return
        entries.append(dict(sn=sn, name=name, token=token, robot_type=robot_type))
        self._save()

    def replace_saved_entries(self, sns: List[str]):
        """用文本框当前内容完整替换 saved_entries，多余的会被删除。"""
        def _detect(sn: str) -> str:
            if any(sn.upper().startswith(p) for p in G1_SN_PREFIXES):
                return ROBOT_TYPE_G1
            return ROBOT_TYPE_GO2

        new_entries = []
        for sn in sns:
            # 保留旧条目中已有的额外字段（name/token），仅补全缺失
            old = next((e for e in self._data.get("saved_entries", [])
                        if e.get("sn") == sn), {})
            new_entries.append(dict(
                sn=sn,
                robot_type=old.get("robot_type", _detect(sn)),
                name=old.get("name", ""),
                token=old.get("token", ""),
            ))
        self._data["saved_entries"] = new_entries
        logger.info("覆盖保存 SN 列表：%s", sns)
        self._save()

    def remove_saved_entry_by_sn(self, sn: str):
        entries = self._data.get("saved_entries", [])
        before = len(entries)
        self._data["saved_entries"] = [e for e in entries if e.get("sn") != sn]
        if len(self._data["saved_entries"]) < before:
            logger.info("删除已保存 SN 条目：%s", sn)
            self._save()

    # ---- 完整机器人配置（供快速重连）----
    def get_saved_robots(self) -> List[dict]:
        """
        返回已保存的完整机器人配置列表。
        每项格式：{cfg_id, name, robot_type, ip, sn, token, aes_128_key}
        老配置缺 aes_128_key 字段默认空串（即按老固件处理）。
        """
        return list(self._data.get("saved_robots", []))

    def save_robot(self, name: str, robot_type: str,
                   ip: Optional[str], sn: Optional[str], token: str = "",
                   aes_128_key: str = "") -> str:
        """
        保存一条机器人配置，若 ip+name 或 sn 已存在则更新。
        返回 cfg_id（内部唯一 ID，与 RobotManager 的 robot_id 无关）。

        注意：aes_128_key 传空串时**不会覆盖**已保存的旧值，避免扫描添加等
        路径误删用户之前手动获取的密钥。要清空请用 update_saved_robot_aes_key。
        """
        robots = self._data.setdefault("saved_robots", [])
        # 同 SN 视为同一台
        for r in robots:
            if sn and r.get("sn") == sn:
                update = dict(name=name, robot_type=robot_type,
                              ip=ip, token=token)
                if aes_128_key:
                    update["aes_128_key"] = aes_128_key
                r.update(update)
                self._save()
                logger.info("更新已保存机器人：%s (SN=%s)", name, sn)
                return r["cfg_id"]
            if not sn and ip and r.get("ip") == ip and r.get("name") == name:
                update = dict(robot_type=robot_type, token=token)
                if aes_128_key:
                    update["aes_128_key"] = aes_128_key
                r.update(update)
                self._save()
                logger.info("更新已保存机器人：%s (IP=%s)", name, ip)
                return r["cfg_id"]

        cfg_id = uuid.uuid4().hex[:8]
        robots.append(dict(cfg_id=cfg_id, name=name, robot_type=robot_type,
                           ip=ip, sn=sn, token=token,
                           aes_128_key=aes_128_key))
        self._save()
        logger.info("新保存机器人：%s (cfg_id=%s, IP=%s, SN=%s)",
                    name, cfg_id, ip, sn)
        return cfg_id

    def update_saved_robot_aes_key(self, cfg_id: str, aes_128_key: str):
        """单独更新某台机器人的 AES-128 密钥（用于「编辑 AES 密钥」入口）。"""
        robots = self._data.get("saved_robots", [])
        for r in robots:
            if r.get("cfg_id") == cfg_id:
                r["aes_128_key"] = aes_128_key
                self._save()
                logger.info("更新机器人 AES 密钥 cfg_id=%s", cfg_id)
                return True
        return False

    # ── 宇树云端登录记忆（只存邮箱，密码绝不持久化）──
    def get_unitree_email(self) -> str:
        return self._data.get("unitree_email", "")

    def set_unitree_email(self, email: str):
        self._data["unitree_email"] = email
        self._save()

    # ── UI 语言（zh / en）──
    def get_language(self) -> str:
        return self._data.get("language", "zh")

    def set_language(self, lang: str):
        if lang not in ("zh", "en"):
            lang = "zh"
        self._data["language"] = lang
        self._save()

    # ── 命名配置：一次性保存当前列表的所有机器人（含 IP / AES 密钥），
    # 之后用「配置连接」一键把整个配置加回来。结构：
    #     saved_configs: [
    #         {"name": "客厅3只", "created_at": 1716...,
    #          "robots": [{name, robot_type, ip, sn, token, aes_128_key}, ...]},
    #         ...
    #     ]
    def get_saved_configs(self) -> List[dict]:
        return list(self._data.get("saved_configs", []))

    def save_config(self, name: str, robots: List[dict]) -> bool:
        """保存或覆盖一个命名配置。robots 里每项至少包含 ip + robot_type，
        建议同时附带 name / sn / aes_128_key / token。"""
        if not name:
            return False
        configs = self._data.setdefault("saved_configs", [])
        entry = dict(name=name, created_at=int(time.time()),
                     robots=list(robots))
        for i, c in enumerate(configs):
            if c.get("name") == name:
                configs[i] = entry
                self._save()
                logger.info("覆盖配置：%s（%d 台机器人）", name, len(robots))
                return True
        configs.append(entry)
        self._save()
        logger.info("新增配置：%s（%d 台机器人）", name, len(robots))
        return True

    def delete_saved_config(self, name: str) -> bool:
        configs = self._data.get("saved_configs", [])
        before = len(configs)
        self._data["saved_configs"] = [c for c in configs if c.get("name") != name]
        if len(self._data["saved_configs"]) < before:
            self._save()
            logger.info("删除配置：%s", name)
            return True
        return False

    def remove_saved_robot(self, cfg_id: str):
        robots = self._data.get("saved_robots", [])
        before = len(robots)
        self._data["saved_robots"] = [r for r in robots if r.get("cfg_id") != cfg_id]
        if len(self._data["saved_robots"]) < before:
            logger.info("删除已保存机器人 cfg_id=%s", cfg_id)
        self._save()

    def remove_robot_by_sn(self, sn: str):
        """删除 saved_robots 中对应 SN 的记录（保留 saved_entries）"""
        robots = self._data.get("saved_robots", [])
        before = len(robots)
        self._data["saved_robots"] = [r for r in robots if r.get("sn") != sn]
        if len(self._data["saved_robots"]) < before:
            logger.info("删除已保存机器人 SN=%s", sn)
        self._save()

    def clear_saved_robots(self):
        self._data["saved_robots"] = []
        self._save()
        logger.info("已清空所有保存的机器人配置")

    @property
    def config_path(self) -> str:
        return self._path


# ──────────────────────────────────────────────────────────
# RobotInfo — 单台机器人的数据模型
# ──────────────────────────────────────────────────────────
class RobotInfo:
    def __init__(self, robot_id: str, name: str, robot_type: str,
                 ip: Optional[str] = None, sn: Optional[str] = None,
                 token: str = "", aes_128_key: str = ""):
        self.id         = robot_id
        self.name       = name
        self.robot_type = robot_type
        self.ip         = ip
        self.sn         = sn
        self.token      = token
        # 新固件 (data2=3) 的 per-device AES-128 key（32 位十六进制字符串）
        self.aes_128_key = aes_128_key
        self.status     = STATUS_DISCONNECTED
        self.battery: Optional[int] = None
        self.error_msg  = ""
        self.conn: Optional[UnitreeWebRTCConnection] = None
        self._avoidance_session: AvoidanceSession | None = None
        self._avoidance_conn = None
        self._avoidance_epoch = 0
        # 对应的 ConfigManager cfg_id（可选，已保存的机器人才有）
        self.cfg_id: Optional[str] = None
        # Go2 姿态标记：趴下/坐下/站立等姿态指令后置 True，
        # 下次摇杆移动前自动发 RecoveryStand 恢复行走模式
        self.needs_recovery: bool = False

    @property
    def is_go2(self) -> bool:
        return self.robot_type == ROBOT_TYPE_GO2

    @property
    def is_g1(self) -> bool:
        return self.robot_type == ROBOT_TYPE_G1

    @property
    def display_name(self) -> str:
        prefix = "🐕" if self.is_go2 else "🤖"
        return f"{prefix} {self.name}"


# ──────────────────────────────────────────────────────────
# RobotManager — 核心后台管理器
# ──────────────────────────────────────────────────────────
class RobotManager(QObject):
    """
    在后台 asyncio 线程中管理所有机器人的 WebRTC 连接。
    通过 Qt 信号向 UI 报告状态变化，完全线程安全。
    """

    # ── Qt 信号 ──
    robot_added           = pyqtSignal(str)           # robot_id
    robot_removed         = pyqtSignal(str)           # robot_id
    robot_updated         = pyqtSignal(str)           # robot_id
    robot_status_changed  = pyqtSignal(str, str, str) # id, status, error_msg
    robot_battery_updated = pyqtSignal(str, int)      # id, battery_%
    scan_progress         = pyqtSignal(str)           # 进度文字
    scan_finished         = pyqtSignal(dict)          # sn -> ip
    command_result        = pyqtSignal(str, bool, str) # id, ok, msg
    log_message           = pyqtSignal(str)           # UI 日志（带时间戳）
    audio_list_result     = pyqtSignal(str, list, str, int)  # robot_id, items, error, request_id
    audio_upload_progress = pyqtSignal(str, int, int)  # robot_id, current, total
    audio_upload_cancelled = pyqtSignal(str)          # robot_id
    audio_upload_done     = pyqtSignal(str, bool, str) # robot_id, ok, msg
    audio_delete_done     = pyqtSignal(str, str, bool, str)  # robot_id, audio_uuid, ok, error
    lidar_capture_status  = pyqtSignal(str, object, bool, str)  # robot_id, map, running, message
    lidar_capture_frame   = pyqtSignal(str, object, int, int)  # robot_id, map, frame points, accumulated points
    live_preview_frame    = pyqtSignal(str, object)  # robot_id, QImage
    live_preview_cloud    = pyqtSignal(str, object)  # robot_id, Nx3 ndarray
    live_preview_status   = pyqtSignal(str, str, str)  # robot_id, channel, status
    mapping_preview_cloud = pyqtSignal(str, object, object)  # robot_id, Nx3 ndarray, LidarFrameMetadata
    mapping_preview_status = pyqtSignal(str, str)  # robot_id, status
    choreography_interrupted = pyqtSignal(object, str)  # exact playback lease, local reason
    relative_position_status = pyqtSignal(str, str)  # hold_id, message
    relative_position_failed = pyqtSignal(str, str)  # hold_id, error
    ground_alignment_changed = pyqtSignal()
    avoidance_changed = pyqtSignal(str)  # re-read this device's connection-bound state

    # 执行后会脱离行走模式的 sport 指令 api_id 集合。
    # 发送这些指令后，需要在下次摇杆移动前先发 RecoveryStand 恢复行走。
    _POSTURE_BREAK_CMDS = {
        SPORT_CMD["StandDown"],      # 趴下
        SPORT_CMD["StandUp"],        # 站立（非行走姿态）
        SPORT_CMD["Sit"],            # 坐下
        SPORT_CMD["BalanceStand"],   # 平衡站
        SPORT_CMD["Damp"],           # 阻尼模式
        SPORT_CMD["RiseSit"],        # 坐立
        # 动作与舞蹈类（执行后会导致无法行走，需要自动恢复）
        SPORT_CMD["Dance1"],
        SPORT_CMD["Dance2"],
        SPORT_CMD["Hello"],
        SPORT_CMD["Stretch"],
        SPORT_CMD["Wallow"],
        SPORT_CMD["Pose"],
        SPORT_CMD["Scrape"],
        SPORT_CMD["FrontFlip"],
        SPORT_CMD["LeftFlip"],
        SPORT_CMD["RightFlip"],
        SPORT_CMD["BackFlip"],
        SPORT_CMD["FrontJump"],
        SPORT_CMD["FrontPounce"],
        SPORT_CMD["WiggleHips"],
        SPORT_CMD["FingerHeart"],
        SPORT_CMD["Bound"],
        SPORT_CMD["MoonWalk"],
        SPORT_CMD["OnesidedStep"],
        SPORT_CMD["CrossStep"],
        SPORT_CMD["Handstand"],
        SPORT_CMD["StandOut"],
    }
    # Coalesce competing *posture* selections. Keep explicit performance
    # actions and brakes (Damp/StopMove) deliverable under their motion lease.
    _ORDERED_MANUAL_POSTURES = frozenset(SPORT_CMD[name] for name in (
        "StandUp", "StandDown", "BalanceStand", "RecoveryStand", "Sit", "RiseSit"))

    def __init__(self, parent: Optional[QObject] = None,
                 config: Optional["ConfigManager"] = None):
        super().__init__(parent)
        self._robots: Dict[str, RobotInfo] = {}
        self._config = config
        self._lock   = threading.Lock()
        # 按 IP/SN 键追踪正在清理中的旧连接，避免删除后立即重新连接时端口冲突
        self._pending_cleanup: Dict[str, object] = {}
        # 看门狗代际编号：每次新建看门狗时递增，旧看门狗检测到不匹配后自动退出
        self._watchdog_gen: Dict[str, int] = {}
        self._connection_gen: Dict[str, int] = {}
        self._avoidance_tasks: set[asyncio.Task] = set()
        self._audio_playback_tasks: Dict[str, asyncio.Task] = {}
        self._motion = MotionAuthority()
        self._playback_lock = threading.RLock()
        self._playback_lease = None
        self._precision_connections = {}
        self._precision_intents = {}
        self._hold_intents = {}
        # Event-loop only: later joystick ticks must observe the same standing dwell.
        self._joystick_ready_at = {}
        self._hold_connections = {}
        self._precision_move_tasks: Dict[str, asyncio.Task] = {}
        # A hold occupies its robots while the initial telemetry handshake is pending.
        # Keeping the preparation task separate lets stop/disconnect cancel that wait.
        self._relative_position_hold_start_tasks: Dict[str, asyncio.Task] = {}
        self._relative_position_hold_tasks: Dict[str, asyncio.Task] = {}
        self._relative_position_hold_robots: Dict[str, tuple[str, ...]] = {}
        self._relative_position_hold_paused: Dict[str, set[str]] = {}
        self._manual_hold_state = None
        self._managed_topic_subscriptions: Dict[tuple[int, str], dict] = {}
        # 仅在后台事件循环访问；None 表示取消中，仍占用该机器人的上传位置。
        self._audio_uploads: Dict[str, Optional[asyncio.Task]] = {}
        # 每台机器人的独立 LiDAR 采集会话。会话只在后台 asyncio 线程读写。
        self._lidar_sessions: Dict[str, dict] = {}
        self._lidar_starting: Dict[str, asyncio.Task] = {}
        self._lidar_stopping: Dict[str, asyncio.Task] = {}
        self._lidar_capture_requests: Dict[str, asyncio.Task] = {}
        self._lidar_clocks: Dict[str, tuple[object, LidarSourceClock]] = {}
        self._live_preview: Dict[str, dict] = {}
        self._mapping_preview: Dict[str, dict] = {}
        self._live_preview_lock = asyncio.Lock()
        # Latest accepted multi-device ground alignment from the mapping dialog.
        # Kept as a snapshot so choreography can use it without sharing mutable
        # point-cloud objects across the Qt and asyncio threads.
        self._ground_alignment = None
        self._ground_alignment_connections = {}
        # 录制钩子：(event, robot_ids, **kw) 可选回调
        self._rec_hook = None

        self._loop   = asyncio.new_event_loop()
        self._submission_lock = threading.Lock()
        self._accept_submissions = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True,
                                        name="UnitreeAsyncLoop")
        self._thread.start()

    # ── 事件循环线程 ──
    def _run_loop(self):
        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_forever()
        finally:
            # 优雅地清理所有的异步生成器和悬空任务，确保底层连接完全释放
            tasks = asyncio.all_tasks(self._loop)
            for t in tasks:
                t.cancel()
            if tasks:
                self._loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            if hasattr(self._loop, "shutdown_default_executor"):
                self._loop.run_until_complete(self._loop.shutdown_default_executor())
            self._loop.close()

    def _submit(self, coro):
        # A Qt timer/signal can still fire during destruction. Close an
        # unsubmitted coroutine; do not let RuntimeError escape the event handler.
        with self._submission_lock:
            if self._accept_submissions and not self._loop.is_closed():
                try:
                    return asyncio.run_coroutine_threadsafe(coro, self._loop)
                except RuntimeError:
                    if not self._loop.is_closed():
                        coro.close()
                        raise
            coro.close()
            cancelled = Future()
            cancelled.cancel()
            return cancelled

    def shutdown(self):
        with self._submission_lock:
            if not self._accept_submissions:
                return
            self._accept_submissions = False
            for rid in tuple(self._robots):
                self._motion.transition(rid, self._motion_conn(rid), "stopping", _t("控制器正在关闭"))
            if self._loop.is_closed():
                return
            logger.info("RobotManager 关闭，断开所有连接…")
            coro = self._disconnect_all()
            try:
                future = asyncio.run_coroutine_threadsafe(coro, self._loop)
            except RuntimeError:
                coro.close()
                if self._loop.is_closed():
                    return
                raise
        if threading.current_thread() is self._thread:
            future.add_done_callback(lambda _f: self._loop.stop())
            return
        try:
            future.result(timeout=3.0)   # 最多等 3 秒让断开完成
        except Exception:
            pass
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._loop.stop)

    async def _disconnect_all(self):
        for robot in tuple(self._robots.values()):
            self._drop_avoidance_session(robot)
        for task in tuple(self._avoidance_tasks):
            task.cancel()
        await asyncio.gather(*(self._cancel_lidar_capture_request(rid)
                               for rid in tuple(self._lidar_capture_requests)))
        await self._set_mapping_preview_async(())
        await asyncio.gather(*(self._stop_live_preview_async(rid)
                               for rid in tuple(self._live_preview)),
                             return_exceptions=True)
        await asyncio.gather(*(
            self._stop_relative_position_hold_async(hold_id)
            for hold_id in set(self._relative_position_hold_tasks)
            | set(self._relative_position_hold_start_tasks)
        ), return_exceptions=True)
        await asyncio.gather(*(self._stop_lidar_capture_async(rid)
                               for rid in (set(self._lidar_sessions)
                                           | set(self._lidar_starting)
                                           | set(self._lidar_stopping))),
                             return_exceptions=True)
        await asyncio.gather(*(self._cancel_precision_move_async(rid)
                               for rid in tuple(self._precision_move_tasks)))
        tasks = [r.conn.disconnect()
                 for r in self._robots.values() if r.conn]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # ── 日志辅助 ──
    def _log(self, msg: str, level: str = "info"):
        ts = time.strftime("%H:%M:%S")
        ui_msg = f"[{ts}] {msg}"
        getattr(logger, level)(msg)
        self.log_message.emit(ui_msg)

    def log_user_action(self, action: str, detail: str = ""):
        """从 UI 线程记录用户操作（点击按钮等）。"""
        full = f"[用户操作] {action}" + (f" | {detail}" if detail else "")
        logger.info(full)
        ts = time.strftime("%H:%M:%S")
        self.log_message.emit(f"[{ts}] {full}")

    # ── 公开 API（Qt 线程调用）──

    @property
    def robots(self) -> Dict[str, RobotInfo]:
        return self._robots

    def get_robot(self, robot_id: str) -> Optional[RobotInfo]:
        return self._robots.get(robot_id)

    def avoidance_state(self, robot_id: str) -> AvoidanceState:
        """Last SDK read-back for this connection only; never infer it from intent."""
        robot = self._robots.get(robot_id)
        if robot is None:
            return AvoidanceState()
        if not robot.is_go2:
            return AvoidanceState(status="unsupported", detail="Go2 only")
        if robot.status != STATUS_CONNECTED or robot.conn is None:
            return AvoidanceState()
        session = robot._avoidance_session
        if session is None or robot._avoidance_conn is not robot.conn:
            return AvoidanceState(status="error", detail="No read-back for this connection")
        return session.state

    def set_avoidance(self, robot_id: str, enabled: bool) -> Future:
        """Set and verify one Go2's switch; queued work cannot follow a reconnect."""
        if type(enabled) is not bool:
            raise TypeError("avoidance enable must be a boolean")
        return self._avoidance_request(robot_id, enabled)

    def refresh_avoidance(self, robot_id: str) -> Future:
        """Read the current switch without issuing a physical write."""
        return self._avoidance_request(robot_id, None)

    def _avoidance_request(self, robot_id, enabled):
        robot = self._robots.get(robot_id)
        session = robot._avoidance_session if robot else None
        if (robot is None or not robot.is_go2 or robot.status != STATUS_CONNECTED
                or robot.conn is None or robot._avoidance_conn is not robot.conn
                or session is None):
            future = Future()
            future.set_result(self.avoidance_state(robot_id))
            return future
        return self._submit(session.refresh() if enabled is None else session.configure(enabled))

    def _drop_avoidance_session(self, robot: RobotInfo):
        session = robot._avoidance_session
        if session is not None:
            robot._avoidance_session = None
            robot._avoidance_conn = None
            session.close()
            self.avoidance_changed.emit(robot.id)

    def _start_avoidance_session(self, robot: RobotInfo):
        """Run only after connecting/reconnecting; do not delay monitoring or watchdog."""
        self._drop_avoidance_session(robot)
        if (self._robots.get(robot.id) is not robot or not robot.is_go2
                or robot.conn is None or robot.status != STATUS_CONNECTED):
            return
        conn = robot.conn
        robot._avoidance_epoch += 1
        pub = getattr(getattr(conn, "datachannel", None), "pub_sub", None)
        api = getattr(sdk_constants, "OBSTACLES_AVOID_API", {})

        def changed(state):
            if (self._robots.get(robot.id) is robot and robot.conn is conn
                    and robot._avoidance_session is session and robot.status == STATUS_CONNECTED):
                self.avoidance_changed.emit(robot.id)
                logger.info("Go2 avoidance [%s]: requested=%s actual=%s status=%s %s",
                            robot.id, state.requested, state.actual, state.status, state.detail)

        session = AvoidanceSession(getattr(pub, "publish_request_new", None),
                                   topic=RTC_TOPIC.get("OBSTACLES_AVOID"),
                                   set_id=api.get("SWITCH_SET"), get_id=api.get("SWITCH_GET"),
                                   changed=changed, connection_epoch=robot._avoidance_epoch)
        robot._avoidance_session, robot._avoidance_conn = session, conn
        task = asyncio.create_task(session.configure(True))
        self._avoidance_tasks.add(task)
        task.add_done_callback(self._avoidance_tasks.discard)

    @property
    def ground_alignment(self):
        """Return the latest accepted point-cloud alignment snapshot."""
        with self._lock:
            alignment = self._ground_alignment
            if alignment is None:
                return None
            reference_id, transforms, frames = alignment
            return (reference_id, dict(transforms), dict(frames))

    def set_ground_alignment(self, reference_id: str, transforms: dict,
                             frames: Optional[dict] = None, *, connections=None):
        """Store the accepted transforms and the connections that produced them."""
        with self._lock:
            current = {
                rid: robot.conn for rid in transforms
                if (robot := self._robots.get(rid)) is not None
            }
            if connections is not None and any(
                    current.get(rid) is not conn for rid, conn in connections.items()):
                return False
            self._ground_alignment = (
                str(reference_id), dict(transforms), dict(frames or {}))
            self._ground_alignment_connections = current
        self.ground_alignment_changed.emit()
        return True

    def clear_ground_alignment(self):
        with self._lock:
            self._ground_alignment = None
            self._ground_alignment_connections = {}
        self.ground_alignment_changed.emit()

    def _manual_hold_calibration(self, robot_ids):
        with self._lock:
            alignment = self._ground_alignment
            if (alignment is None or len(robot_ids) < 2 or
                    any(rid not in alignment[1] or alignment[2].get(rid) not in {"odom", "map", "world"}
                        or (robot := self._robots.get(rid)) is None
                        or not robot.is_go2 or robot.status != STATUS_CONNECTED or not robot.conn
                        or self._ground_alignment_connections.get(rid) is not robot.conn
                        for rid in robot_ids)):
                return None
            return alignment

    def can_hold_manual_relative_position(self, robot_ids):
        return self._manual_hold_calibration(tuple(dict.fromkeys(robot_ids))) is not None

    def add_robot(self, name: str, robot_type: str,
                  ip: Optional[str] = None,
                  sn: Optional[str] = None,
                  token: str = "",
                  cfg_id: Optional[str] = None,
                  aes_128_key: str = "") -> str:
        """添加机器人并开始连接，返回 robot_id。"""
        robot_id = uuid.uuid4().hex[:8]
        robot = RobotInfo(robot_id, name, robot_type, ip=ip, sn=sn,
                          token=token, aes_128_key=aes_128_key)
        robot.status = STATUS_CONNECTING
        robot.cfg_id = cfg_id
        with self._lock:
            self._robots[robot_id] = robot
            self._connection_gen[robot_id] = 1
        logger.info("添加机器人：name=%s type=%s ip=%s sn=%s robot_id=%s",
                    name, robot_type, ip, sn, robot_id)
        self.robot_added.emit(robot_id)
        self._submit(self._connect_robot(robot_id))
        return robot_id

    def update_robot(self, robot_id: str, *, name: str, ip: Optional[str],
                     sn: Optional[str] = None, token: Optional[str] = None,
                     aes_128_key: Optional[str] = None) -> Future:
        """Update editable robot fields and reconnect when its address changes."""
        return self._submit(self._update_robot_async(
            robot_id, name.strip(), ip.strip() if ip else None,
            sn.strip() if sn else None, token, aes_128_key))

    async def _update_robot_async(self, robot_id: str, name: str,
                                  ip: Optional[str], sn: Optional[str],
                                  token: Optional[str], aes_128_key: Optional[str]):
        robot = self._robots.get(robot_id)
        if not robot:
            raise RuntimeError("机器人不存在")
        if not name:
            raise ValueError("机器人名称不能为空")
        if not ip and not sn:
            raise ValueError("没有提供 IP 或 SN")
        old_ip = robot.ip
        old_sn = robot.sn
        old_conn = robot.conn
        robot.name = name
        address_changed = ip != old_ip or sn != old_sn
        robot.sn = sn
        if token is not None:
            robot.token = token
        if aes_128_key is not None:
            robot.aes_128_key = aes_128_key
        if address_changed:
            self._drop_avoidance_session(robot)
            robot.ip = ip
            self._connection_gen[robot_id] = self._connection_gen.get(robot_id, 0) + 1
            self._watchdog_gen[robot_id] = self._watchdog_gen.get(robot_id, 0) + 1
            robot.status = STATUS_CONNECTING
            robot.error_msg = ""
        self.robot_updated.emit(robot_id)
        if not address_changed:
            self.robot_status_changed.emit(robot_id, robot.status, robot.error_msg)
            return

        if old_conn is not None:
            cleanup_key = old_ip or old_sn or robot_id
            self._pending_cleanup[cleanup_key] = old_conn
            await self._cleanup_conn_async(robot_id, cleanup_key, old_conn)
        robot = self._robots.get(robot_id)
        if not robot:
            return
        robot.conn = None
        self.robot_status_changed.emit(robot_id, STATUS_CONNECTING, "")
        await self._connect_robot(robot_id)

    def remove_robot(self, robot_id: str):
        with self._lock:
            robot = self._robots.pop(robot_id, None)
        if robot:
            logger.info("删除机器人：%s (robot_id=%s)", robot.name, robot_id)
            self._drop_avoidance_session(robot)
            # 使旧看门狗失效
            self._watchdog_gen.pop(robot_id, None)
            self._connection_gen.pop(robot_id, None)
            if robot.conn:
                # 按 IP/SN 登记"清理中"，让后续同 IP 连接等待清理完成
                cleanup_key = robot.ip or robot.sn or robot_id
                self._pending_cleanup[cleanup_key] = robot.conn
                self._submit(self._cleanup_conn_async(robot_id, cleanup_key, robot.conn))
            elif (robot_id in self._lidar_sessions or robot_id in self._lidar_starting
                  or robot_id in self._lidar_stopping or robot_id in self._live_preview):
                self._submit(self._stop_robot_sensor_sessions_async(robot_id))
        self.robot_removed.emit(robot_id)

    async def _cleanup_conn_async(self, robot_id: str, cleanup_key: str, conn):
        """等待旧连接完全断开后，从 pending_cleanup 中移除。"""
        try:
            await self._stop_robot_sensor_sessions_async(robot_id)
            await self._stop_relative_position_holds_for_robot(robot_id, connection=conn)
            await self._cancel_precision_move_async(robot_id, connection=conn)
            await conn.disconnect()
            logger.info("旧连接已释放 [key=%s]", cleanup_key)
        except Exception as e:
            logger.debug("旧连接清理异常 [%s]: %s", cleanup_key, e)
        finally:
            self._pending_cleanup.pop(cleanup_key, None)
            if self._lidar_clocks.get(robot_id, (None,))[0] is conn:
                self._lidar_clocks.pop(robot_id, None)
            dwell = self._joystick_ready_at.get(robot_id)
            if dwell and dwell[1] is conn:
                self._joystick_ready_at.pop(robot_id, None)

    async def _stop_robot_sensor_sessions_async(self, robot_id: str):
        async with self._live_preview_lock:
            await self._cancel_lidar_capture_request(robot_id)
            await self._stop_mapping_preview_locked_async(robot_id)
            await self._stop_live_preview_locked_async(robot_id)
            await self._stop_lidar_capture_async(robot_id)

    def reconnect_robot(self, robot_id: str):
        robot = self._robots.get(robot_id)
        if robot:
            logger.info("手动重连：%s", robot.name)
            connection_gen = self._connection_gen.get(robot_id, 0) + 1
            self._connection_gen[robot_id] = connection_gen
            robot.status = STATUS_RECONNECTING
            self._drop_avoidance_session(robot)
            self.robot_status_changed.emit(robot_id, STATUS_RECONNECTING, "")
            self._submit(self._attempt_reconnect(robot_id, max_attempts=5, connection_gen=connection_gen))

    def set_recording_hook(self, hook):
        """注册录制钩子。hook(event, robot_ids, **kw) 将在每次发送指令时被调用。"""
        self._rec_hook = hook

    def clear_recording_hook(self):
        self._rec_hook = None

    def motion_status(self, robot_id: str) -> MotionStatus:
        """Local controller state only; never proof that the physical robot has stopped."""
        return self._motion.status_for(robot_id, self._motion_conn(robot_id))

    def _motion_conn(self, rid):
        robot = self._robots.get(rid)
        return robot.conn if robot is not None and robot.status == STATUS_CONNECTED else None

    def capture_motion_context(self, robot_ids):
        """Capture at scheduling time; delayed work must NEVER mint a fresh context on delivery."""
        return {rid: self._motion.capture(rid, self._motion_conn(rid)) for rid in robot_ids}

    def begin_choreography_control(self, robot_ids):
        """Claim the player's complete motion group before preflight/timers are scheduled."""
        ids = tuple(dict.fromkeys(robot_ids))
        with self._playback_lock:
            if (self._playback_lease is not None or not self._accept_submissions or
                    any(self.motion_status(rid).owner != "idle" for rid in ids)):
                raise RuntimeError(_t("其他控制任务正在执行，请先停止"))
            tickets = self.capture_motion_context(ids)
            lease = self._motion.claim(tickets, self._motion_conn, "choreography", allowed_owners={"idle"})
            if not lease:
                raise RuntimeError(_t("控制任务已取消或连接已变化"))
            self._playback_lease = lease
            return lease

    def _command_context(self, ids, context=None):
        # An ordinary tick cannot mint a new ticket for a robot reserved by a
        # player; a player must keep passing the SAME start-time lease.
        with self._playback_lock:
            group = self._playback_lease
            if context is not None:
                if group and set(ids).intersection(group) and group is not context:
                    return {}
                return {rid: context[rid] for rid in ids if rid in context}
            return self.capture_motion_context(rid for rid in ids if not group or rid not in group)

    def _dispatch_set(self, ticket):
        # A previously queued command for B must not slip out while A in the
        # same playback has been revoked but the player's Qt timer hasn't run.
        group = self._playback_lease
        owner = group.get(ticket.robot_id) if group else None
        if owner and owner.generation == ticket.generation and owner.connection is ticket.connection:
            return (*group.values(), ticket)
        return (ticket,)

    def _group_dispatch_set(self, tickets):
        first = next(iter(tickets.values()))
        guard = self._dispatch_set(first)
        return guard if len(guard) > 1 else tickets.values()

    def _ticket_current(self, ticket, *, stopping=False):
        return all(self._motion.matches(t, self._motion_conn(t.robot_id), allow_stopping=stopping)
                   for t in self._dispatch_set(ticket))

    def _inside_playback(self, tickets):
        with self._playback_lock:
            group = self._playback_lease
            return bool(tickets and group) and all(group.get(rid) is t for rid, t in tickets.items())

    def end_choreography_control(self, lease):
        """Release only this session (even when a late Qt completion arrives)."""
        with self._playback_lock:
            if lease is None or self._playback_lease is not lease:
                return
            # The player's final queued G1 joystick sample becomes obsolete
            # when we release this lease. Guarantee a terminal neutral sample on
            # the same connection; this is NOT the confirmed G1 damping action.
            g1 = [rid for rid in self._motion_targets(lease) if self._robots[rid].is_g1]
            if g1:
                self._submit_motion_stop(g1, self._neutral_g1_async, _t("编排控制已结束"), go2=False)
            for ticket in lease.values():
                self._finish_motion_ticket(ticket, _t("编排控制已结束"))
            self._playback_lease = None

    async def _neutral_g1_async(self, ids, *, stop_context):
        # Normal takeover releases the G1 joystick; it must never engage Damp.
        await self._send_joystick_async(ids, 0., 0., 0., 0., tickets=stop_context, stopping=True)

    def revoke_choreography_control(self, lease, reason):
        with self._playback_lock:
            if lease is None or self._playback_lease is not lease:
                return
            # Stop each still-owned member, even if another member's transport has gone.
            valid = [rid for rid, t in lease.items() if self._motion.matches(t, self._motion_conn(rid))]
            if any(self._robots[rid].is_go2 for rid in valid):
                self._submit_motion_stop(valid, self._stop_choreography_async, reason)
            if any(self._robots[rid].is_g1 for rid in valid):
                self._submit_motion_stop(valid, self._neutral_g1_async, reason, go2=False)
            # Keep the group fence visible until old tokens can no longer
            # dispatch (including a disconnected/skipped role).
            for ticket in lease.values():
                self._finish_motion_ticket(ticket, reason)
            self._playback_lease = None
        self.choreography_interrupted.emit(lease, reason)

    def begin_manual_gesture(self, robot_ids):
        ids = tuple(dict.fromkeys(robot_ids))
        with self._playback_lock:
            lease = self._playback_lease
            if lease and set(lease).intersection(ids):
                self.revoke_choreography_control(lease, _t("手动接管，已请求停止编排"))
                return {}   # This press only stops. A later press must obtain permission again.
            if any(self.motion_status(rid).owner == "stopping" for rid in ids):
                return {}
            return self.capture_motion_context(ids)

    def motion_context_current(self, tickets):
        return bool(tickets) and all(self._ticket_current(t) for t in tickets.values())

    def _motion_targets(self, tickets, *, stopping=False):
        return [rid for rid, t in tickets.items() if self._ticket_current(t, stopping=stopping)]

    def _finish_motion_ticket(self, ticket, reason):
        # Reset local state when the captured transport disappeared; identity by
        # generation still prevents an old task from releasing a newer owner.
        self._motion.finish(ticket, ticket.connection, reason)

    def _may_cleanup_motion(self, ticket):
        conn = self._motion_conn(ticket.robot_id)
        return ticket.connection is conn and (
            self._motion.matches(ticket, conn) or self.motion_status(ticket.robot_id).owner == "stopping")

    def _start_in_context(self, key, ids, operation, *, context=None):
        tickets = self._command_context(ids, context)
        version = self._motion.intent(key)

        async def enter():
            if (set(tickets) != set(ids) or self._motion.intent(key) != version
                    or not self.motion_context_current(tickets)):
                raise RuntimeError(_t("控制任务已取消或连接已变化"))
            return await operation(tickets, version)
        return self._submit(enter())

    def _submit_motion_stop(self, ids, operation, reason, *, go2=True):
        # Invalidate queued drives on the GUI thread, not when the backend eventually
        # gets CPU. No other drive can enter during the asynchronous stop sequence.
        tickets = {}
        for rid in dict.fromkeys(ids):
            robot = self._robots.get(rid)
            if robot and robot.status == STATUS_CONNECTED and robot.conn and (
                    robot.is_go2 if go2 else robot.is_g1):
                tickets[rid] = self._motion.transition(rid, robot.conn, "stopping", reason)

        async def stop():
            try:
                valid = self._motion_targets(tickets, stopping=True)
                if valid:
                    await operation(valid, stop_context=tickets)
            finally:
                for rid, ticket in tickets.items():
                    self._finish_motion_ticket(ticket, reason + " · " + _t("停止流程已结束，未验证物理停稳"))
        return self._submit(stop())

    def send_sport_cmd(self, robot_ids: List[str], api_id: int,
                       parameter: Optional[dict] = None):
        """向指定 Go2 机器人发送运动指令（每个 robot 独立 options 对象）。"""
        if self._rec_hook:
            self._rec_hook("sport", list(robot_ids), api_id=api_id)
        ids = list(dict.fromkeys(robot_ids))
        tickets = self._command_context(ids)
        # Capture order at the operator event, never at arrival on the async loop.
        # An explicit dance/action also supersedes an earlier automatic recovery.
        orders = {rid: self._motion.intent(("manual_sport", rid), revoke=True) for rid in tickets}
        self._submit(self._send_sport_cmd_async(
            ids, api_id, dict(parameter) if parameter else None, tickets=tickets, orders=orders))

    def send_sport_cmd_fire_and_forget(self, robot_ids: List[str], api_id: int,
                                       parameter: Optional[dict] = None, *, context=None):
        """
        发射后不管版 sport 指令，不等待机器人回复。
        专为编排播放设计：避免 publish_request_new 阻塞 18 秒等待舞蹈响应。
        """
        ids = list(robot_ids)
        self._submit(self._send_sport_cmd_ff_async(
            ids, api_id, dict(parameter) if parameter else None, tickets=self._command_context(ids, context)))

    def send_joystick(self, robot_ids: List[str],
                      lx: float, ly: float, rx: float, ry: float = 0.0, *, context=None):
        if self._rec_hook:
            self._rec_hook("joystick", list(robot_ids), lx=lx, ly=ly, rx=rx, ry=ry)
        ids = list(dict.fromkeys(robot_ids))
        origin = self._command_context(ids, context)
        tickets = {rid: t for rid in ids
                   if (t := self._motion.sample(rid, self._motion_conn(rid), origin)) is not None}
        self._submit(self._send_joystick_async(ids, lx, ly, rx, ry, tickets=tickets))

    def start_precision_move(self, robot_id: str, distance_m: float, angle_deg: float,
                             lateral_m: float = 0, speed_mps: Optional[float] = None, *, context=None) -> Future:
        """Rotate relative to the starting heading, then move the requested distance."""
        return self._start_in_context(("precision", robot_id), [robot_id],
            lambda tickets, version: self._run_precision_move(robot_id, distance_m, angle_deg, lateral_m,
                                                              speed_mps, expected=tickets, intent=version), context=context)

    def cancel_precision_move(self, robot_id: str) -> Future:
        cutoff = self._motion.intent(("precision", robot_id), revoke=True) - 1
        return self._submit(self._cancel_precision_move_async(robot_id, through=cutoff))

    def start_relative_position_hold(self, robot_ids: List[str], ground_markers: dict,
                                     reference_id: str, hold_id: str = "choreography", *, context=None) -> Future:
        """Hold Go2 robots at coarse ground-marked offsets while the reference moves."""
        ids, markers = tuple(robot_ids), dict(ground_markers)
        return self._start_in_context(("hold", hold_id), ids,
            lambda tickets, version: self._prepare_relative_position_hold(ids, markers, reference_id, hold_id,
                                                                          expected=tickets, intent=version), context=context)

    def cancel_relative_position_hold(self, hold_id: str = "choreography") -> Future:
        cutoff = self._motion.intent(("hold", hold_id), revoke=True) - 1
        return self._submit(self._stop_relative_position_hold_async(hold_id, through=cutoff))

    def start_manual_relative_position_hold(self, robot_ids, reference_id=None):
        ids = tuple(dict.fromkeys(robot_ids))
        return self._start_in_context(("hold", "manual"), ids,
            lambda tickets, version: self._start_manual_relative_position_hold_async(
                list(ids), reference_id, expected=tickets, intent=version))

    async def _start_manual_relative_position_hold_async(self, robot_ids, reference_id, *, expected=None, intent=None):
        calibration = self._manual_hold_calibration(robot_ids)
        if calibration is None:
            raise RuntimeError(_t("请先校准当前选中的所有 Go2"))
        calibrated_reference, transforms, _frames = calibration
        if reference_id is None:
            reference_id = calibrated_reference if calibrated_reference in robot_ids else robot_ids[0]
        return await self._prepare_relative_position_hold(
            robot_ids, transforms, reference_id, "manual", calibration=calibration, expected=expected, intent=intent)

    def update_manual_relative_position_input(self, robot_ids, lx, ly, rx, *, context=None):
        if self._rec_hook:
            self._rec_hook("joystick", list(robot_ids), lx=lx, ly=ly, rx=rx, ry=0.0)
        return self._submit(self._update_manual_hold_input(
            tuple(robot_ids), (lx, ly, rx), time.monotonic(), self._manual_hold_state, context))

    async def _update_manual_hold_input(self, robot_ids, axes, received, expected, context):
        if context is not None and (set(context) != set(robot_ids) or not self.motion_context_current(context)):
            return
        state = self._manual_hold_state
        if (state is None or state is not expected or tuple(state["robot_ids"]) != robot_ids
                or (state.get("last_input_at") is not None and received <= state["last_input_at"])):
            return
        state["last_input_at"] = received
        if "motion_tickets" in state and not self.motion_context_current(state["motion_tickets"]):
            return
        if any(axes) and all(math.isfinite(value) and abs(value) <= 1.0 for value in axes):
            state["input"] = (received, *axes)
        else:
            state["input"] = None
            self._stop_manual_hold_group(state)

    def set_relative_position_hold_paused(self, hold_id: str, robot_id: str,
                                          paused: bool):
        session = self._hold_connections.get(hold_id)
        return self._submit(self._set_relative_position_hold_paused_async(
            hold_id, robot_id, paused, session))

    async def _set_relative_position_hold_paused_async(self, hold_id: str,
                                                       robot_id: str, paused: bool, session):
        if session is None or self._hold_connections.get(hold_id) is not session:
            return
        if (hold_id not in self._relative_position_hold_start_tasks
                and hold_id not in self._relative_position_hold_tasks):
            return
        paused_ids = self._relative_position_hold_paused.setdefault(hold_id, set())
        if paused:
            paused_ids.add(robot_id)
        else:
            paused_ids.discard(robot_id)

    def _add_shared_topic_callback(self, pub, topic: str, callback):
        key = (id(pub), topic)
        record = self._managed_topic_subscriptions.get(key)
        if record is not None:
            record["callbacks"].append(callback)
            return

        was_subscribed = topic in pub.subscriptions
        previous_callback = pub.subscriptions.get(topic)
        record = {
            "pub": pub,
            "callbacks": [callback],
            "previous_callback": previous_callback,
            "was_subscribed": was_subscribed,
            "dispatch": None,
        }

        def dispatch(message):
            if previous_callback is not None:
                try:
                    previous_callback(message)
                except Exception:
                    logger.exception("位姿订阅回调失败 [%s]", topic)
            for subscriber in tuple(record["callbacks"]):
                try:
                    subscriber(message)
                except Exception:
                    logger.exception("位姿订阅回调失败 [%s]", topic)

        record["dispatch"] = dispatch
        self._managed_topic_subscriptions[key] = record
        if was_subscribed:
            pub.subscriptions[topic] = dispatch
        else:
            pub.subscribe(topic, dispatch)

    def _remove_shared_topic_callback(self, pub, topic: str, callback):
        key = (id(pub), topic)
        record = self._managed_topic_subscriptions.get(key)
        if record is None:
            return
        try:
            record["callbacks"].remove(callback)
        except ValueError:
            return
        if record["callbacks"]:
            return

        if pub.subscriptions.get(topic) is record["dispatch"]:
            if record["was_subscribed"]:
                pub.subscriptions[topic] = record["previous_callback"]
            else:
                pub.subscriptions.pop(topic, None)
                if pub.channel.readyState == "open":
                    try:
                        pub.unsubscribe(topic)
                    except Exception:
                        logger.debug("取消位姿订阅失败 [%s]", topic, exc_info=True)
        self._managed_topic_subscriptions.pop(key, None)

    async def _stop_relative_position_holds_for_robot(self, robot_id: str, *, connection=None):
        stops = []
        for hold_id, group in self._relative_position_hold_robots.items():
            if robot_id in group and (connection is None or
                    self._hold_connections.get(hold_id, {}).get(robot_id) is connection):
                expected = (self._relative_position_hold_start_tasks.get(hold_id),
                            self._relative_position_hold_tasks.get(hold_id))
                stops.append(self._stop_relative_position_hold_async(hold_id, expected=expected))
        await asyncio.gather(*stops, return_exceptions=True)

    async def _stop_relative_position_hold_async(self, hold_id: str, *, expected=None, through=None):
        if through is not None and self._hold_intents.get(hold_id, math.inf) > through:
            return
        current_task = asyncio.current_task()
        if expected is None:
            expected = (self._relative_position_hold_start_tasks.get(hold_id),
                        self._relative_position_hold_tasks.get(hold_id))
        tasks = [
            task for task in expected
            if task and task is not current_task and not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _prepare_relative_position_hold(self, robot_ids: List[str], ground_markers: dict,
                                              reference_id: str, hold_id: str, *, calibration=None, expected=None, intent=None):
        if (hold_id in self._relative_position_hold_start_tasks
                or hold_id in self._relative_position_hold_tasks):
            raise RuntimeError(_t("相对位置保持已在执行"))
        unique_ids = list(dict.fromkeys(robot_ids))
        if len(unique_ids) < 2 or reference_id not in unique_ids:
            raise ValueError(_t("相对位置保持至少需要两台设备和一个参考设备"))
        robots = []
        for robot_id in unique_ids:
            robot = self._robots.get(robot_id)
            if not robot or not robot.is_go2:
                raise RuntimeError(_t("相对位置保持仅支持 Go2"))
            if robot.status != STATUS_CONNECTED or not robot.conn:
                raise RuntimeError(_t("相对位置保持需要所有设备已连接"))
            if robot_id not in ground_markers:
                raise ValueError(_t("缺少设备的地面标记"))
            robots.append(robot)

        from relative_position import ground_marker_values
        from lidar_mapping import parse_pose_message
        markers = {robot_id: ground_marker_values(ground_markers[robot_id])
                   for robot_id in unique_ids}
        # Prefer the robot's U-SLAM odometry because it is derived from the
        # LiDAR map.  The sport-mode state remains a compatible fallback for
        # firmware that does not publish either U-SLAM topic.
        pose_topics = (
            RTC_TOPIC["LIDAR_LOCALIZATION_ODOM"],
            RTC_TOPIC["LIDAR_MAPPING_ODOM"],
            RTC_TOPIC["ROBOTODOM"],
            RTC_TOPIC["LF_SPORT_MOD_STATE"],
        )
        if calibration is not None:
            pose_topics = (RTC_TOPIC["ROBOTODOM"], *pose_topics[:2])
        queues = {robot_id: asyncio.Queue(maxsize=1) for robot_id in unique_ids}
        callbacks = {robot_id: {} for robot_id in unique_ids}
        initial_poses = {}
        latest_poses = {robot_id: None for robot_id in unique_ids}
        pose_times = {robot_id: 0.0 for robot_id in unique_ids}
        latest_by_topic = {robot_id: {} for robot_id in unique_ids}
        selected_topics = {}
        pubs = {}
        loop = asyncio.get_running_loop()
        current_task = asyncio.current_task()

        # Reserve the hold before the first await.  This closes the race where a
        # second start or a disconnect arrives while waiting for telemetry.
        if intent is None:
            intent = self._motion.intent(("hold", hold_id))
        self._hold_intents[hold_id] = intent
        motion_tickets = {}
        inherited = calibration is None and self._inside_playback(expected)
        self._hold_connections[hold_id] = {r.id: r.conn for r in robots}
        self._relative_position_hold_start_tasks[hold_id] = current_task
        self._relative_position_hold_robots[hold_id] = tuple(unique_ids)
        self._relative_position_hold_paused[hold_id] = set()

        def make_callback(robot_id, topic):
            def update_pose(pose):
                now = loop.time()
                latest_by_topic[robot_id][topic] = (now, pose)
                # Before selecting a source, retain the newest sample from
                # every topic.  Afterward, lock each robot to one coordinate
                # source so a fallback cannot jump between odometry frames.
                if (robot_id in selected_topics
                        and selected_topics[robot_id] != topic):
                    return
                latest_poses[robot_id] = pose
                pose_times[robot_id] = now
                queue = queues[robot_id]
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait(pose)

            def on_pose(message):
                try:
                    if topic == RTC_TOPIC["LF_SPORT_MOD_STATE"]:
                        pose = read_pose(message)
                    else:
                        parsed = parse_pose_message(message)
                        if parsed is None:
                            return
                        if calibration is not None:
                            payload = message.get("data", message)
                            header = payload.get("header", {})
                            frame = payload.get("frame_id") or (header or {}).get("frame_id")
                            # The native LiDAR pose and cloud streams share odom.
                            if not frame and topic == RTC_TOPIC["ROBOTODOM"]:
                                frame = "odom"
                            if str(frame or "").strip().lower() != calibration[2][robot_id]:
                                return
                        pose = (parsed[0], parsed[1], parsed[3])
                        if calibration is not None and topic == RTC_TOPIC["ROBOTODOM"]:
                            x, y, yaw = pose
                            # Convert the tracked LiDAR origin to the body origin.
                            pose = (x - _GO2_LIDAR_FORWARD_OFFSET_M * math.cos(yaw),
                                    y - _GO2_LIDAR_FORWARD_OFFSET_M * math.sin(yaw), yaw)
                except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError):
                    return
                loop.call_soon_threadsafe(update_pose, pose)
            return on_pose

        try:
            for hold_id_existing, robot_ids_existing in self._relative_position_hold_robots.items():
                if hold_id_existing == hold_id:
                    continue
                if set(unique_ids) & set(robot_ids_existing):
                    raise RuntimeError(_t("设备已参与其他相对位置保持"))
            for robot in robots:
                if robot.id in self._precision_move_tasks:
                    raise RuntimeError(_t("设备正在执行精细移动"))
            claimed = expected if inherited else self._motion.claim(
                expected if expected is not None else self.capture_motion_context(unique_ids),
                self._motion_conn, "formation" if calibration is not None else "choreography",
                _t("正在等候位姿"))
            if not claimed or not self.motion_context_current(claimed):
                raise RuntimeError(_t("控制任务已取消或连接已变化"))
            motion_tickets = claimed
            for robot in robots:
                pub = robot.conn.datachannel.pub_sub
                pubs[robot.id] = pub
                if pub.channel.readyState != "open":
                    raise RuntimeError(_t("无法订阅相对位置位姿"))
                for topic in pose_topics:
                    callback = make_callback(robot.id, topic)
                    callbacks[robot.id][topic] = callback
                    self._add_shared_topic_callback(pub, topic, callback)

            pose_tasks = {
                robot_id: asyncio.create_task(queues[robot_id].get())
                for robot_id in unique_ids
            }
            try:
                _done, pending = await asyncio.wait(
                    pose_tasks.values(), timeout=2.5,
                    return_when=asyncio.ALL_COMPLETED,
                )
                if pending:
                    raise RuntimeError(_t("相对位置保持缺少位姿反馈"))
                first_poses = [pose_tasks[robot_id].result() for robot_id in unique_ids]
            except BaseException:
                for task in pose_tasks.values():
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*pose_tasks.values(), return_exceptions=True)
                raise
            # Allow each robot's preferred pose stream to arrive before
            # fixing the odometry source for this session.
            await asyncio.sleep(0.15)
            now = loop.time()
            if (self._motion.intent(("hold", hold_id)) != intent or
                    not self.motion_context_current(motion_tickets)):
                raise RuntimeError(_t("控制任务已取消或连接已变化"))
            if calibration is not None and self._manual_hold_calibration(unique_ids) is not calibration:
                raise RuntimeError(_t("请先校准当前选中的所有 Go2"))
            for robot_id, fallback_pose in zip(unique_ids, first_poses):
                candidates = {
                    topic: sample
                    for topic, sample in latest_by_topic[robot_id].items()
                    if now - sample[0] <= _PRECISION_TELEMETRY_TIMEOUT
                }
                if calibration is not None and not candidates:
                    raise RuntimeError(_t("相对位置保持缺少位姿反馈"))
                selected = min(
                    candidates,
                    key=pose_topics.index,
                    default=RTC_TOPIC["LF_SPORT_MOD_STATE"],
                )
                selected_topics[robot_id] = selected
                if selected in candidates:
                    stamp, selected_pose = candidates[selected]
                    latest_poses[robot_id] = selected_pose
                    pose_times[robot_id] = stamp
                else:
                    latest_poses[robot_id] = fallback_pose
                initial_poses[robot_id] = latest_poses[robot_id]
            state = {
                "robot_ids": unique_ids,
                "robots": robots,
                "markers": markers,
                "reference_id": reference_id,
                "initial_poses": initial_poses,
                "latest_poses": latest_poses,
                "pose_times": pose_times,
                "callbacks": callbacks,
                "topics": pose_topics,
                "selected_topics": selected_topics,
                "pubs": pubs,
                "paused": self._relative_position_hold_paused[hold_id],
                "calibration": calibration,
                "motion_tickets": motion_tickets,
                "inherited_playback": inherited,
                "intent": intent,
                "hold_id": hold_id,
            }
            if calibration is not None:
                state.update(input=None, moving=False)
                self._manual_hold_state = state
            task = asyncio.create_task(self._run_relative_position_hold(hold_id, state))
            self._relative_position_hold_tasks[hold_id] = task
            for rid, ticket in motion_tickets.items():
                self._motion.note(ticket, self._motion_conn(rid),
                                  "formation" if calibration is not None else "choreography", "")
            self._relative_position_hold_start_tasks.pop(hold_id, None)
            localized_ids = [
                robot_id for robot_id, topic in selected_topics.items()
                if topic != RTC_TOPIC["LF_SPORT_MOD_STATE"]
            ]
            if localized_ids:
                source_message = _t(
                    "已收到位姿，正在使用 {lidar} 台设备的雷达定位数据保持相对位置。",
                    lidar=len(localized_ids),
                )
            else:
                source_message = _t(
                    "未收到可用雷达定位数据，正在使用运动状态里程计保持相对位置。")
            self.relative_position_status.emit(hold_id, source_message)
            return hold_id
        except BaseException:
            for robot in robots:
                pub = pubs.get(robot.id)
                if pub is None:
                    continue
                for topic, callback in callbacks.get(robot.id, {}).items():
                    self._remove_shared_topic_callback(pub, topic, callback)
            if not inherited:
                for ticket in motion_tickets.values():
                    self._finish_motion_ticket(ticket, _t("启动未完成"))
            if self._relative_position_hold_start_tasks.get(hold_id) is current_task:
                self._relative_position_hold_start_tasks.pop(hold_id, None)
                self._relative_position_hold_robots.pop(hold_id, None)
                self._relative_position_hold_paused.pop(hold_id, None)
                self._hold_connections.pop(hold_id, None)
                self._hold_intents.pop(hold_id, None)
            raise

    async def _run_relative_position_hold(self, hold_id: str, state: dict):
        from relative_position import estimate_ground_pose, formation_target_pose, formation_velocity

        correcting = set()
        end_reason = _t("保持任务已结束")
        try:
            if state["calibration"] is not None:
                await self._run_manual_relative_position_hold(state)
                return
            while True:
                await asyncio.sleep(0.08)
                now = asyncio.get_running_loop().time()
                if (self._motion.intent(("hold", hold_id)) != state["intent"] or
                        not self.motion_context_current(state["motion_tickets"])):
                    raise RuntimeError(_t("控制任务已取消或连接已变化"))
                if any(now - state["pose_times"][robot_id] > _PRECISION_TELEMETRY_TIMEOUT
                       for robot_id in state["robot_ids"]):
                    raise RuntimeError(_t("相对位置保持缺少位姿反馈"))
                reference_id = state["reference_id"]
                reference_pose = estimate_ground_pose(
                    state["markers"][reference_id],
                    state["initial_poses"][reference_id],
                    state["latest_poses"][reference_id],
                )
                for robot in state["robots"]:
                    if robot.id == reference_id:
                        continue
                    if (self._robots.get(robot.id) is not robot
                            or robot.status != STATUS_CONNECTED
                            or not robot.conn
                            or robot.conn.datachannel.pub_sub.channel.readyState != "open"):
                        raise RuntimeError(_t("相对位置保持设备连接已变化"))
                    current_pose = estimate_ground_pose(
                        state["markers"][robot.id], state["initial_poses"][robot.id],
                        state["latest_poses"][robot.id],
                    )
                    target_pose = formation_target_pose(
                        reference_pose, state["markers"][reference_id],
                        state["markers"][robot.id],
                    )
                    command = formation_velocity(current_pose, target_pose)
                    pub = robot.conn.datachannel.pub_sub
                    if robot.id in state.get("paused", set()):
                        if robot.id in correcting:
                            self._send_precision_command(pub, SPORT_CMD["StopMove"], {})
                            correcting.discard(robot.id)
                        continue
                    if command == (0.0, 0.0, 0.0):
                        if robot.id in correcting:
                            self._send_precision_command(pub, SPORT_CMD["StopMove"], {})
                            correcting.discard(robot.id)
                    else:
                        if not self._motion.dispatch(self._group_dispatch_set(state["motion_tickets"]), self._motion_conn, lambda:
                                self._send_precision_command(pub, SPORT_CMD["Move"],
                                                             dict(zip(("x", "y", "z"), command))),
                                intent=(("hold", hold_id), state["intent"])):
                            raise RuntimeError(_t("控制任务已取消或连接已变化"))
                        correcting.add(robot.id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            end_reason = str(exc)
            logger.warning("相对位置保持停止 [%s]: %s", hold_id, exc)
            self.relative_position_failed.emit(hold_id, str(exc))
            self.relative_position_status.emit(
                hold_id, _t("相对位置保持已停止：{error}", error=str(exc)))
        finally:
            owned = self._relative_position_hold_tasks.get(hold_id) is asyncio.current_task()
            if self._manual_hold_state is state:
                self._stop_manual_hold_group(state)
                self._manual_hold_state = None
            if owned:
                self._relative_position_hold_tasks.pop(hold_id, None)
                self._relative_position_hold_robots.pop(hold_id, None)
                self._relative_position_hold_paused.pop(hold_id, None)
                self._hold_connections.pop(hold_id, None)
                self._hold_intents.pop(hold_id, None)
            for robot in state["robots"]:
                pub = state["pubs"].get(robot.id)
                if pub is None:
                    continue
                for topic, callback in state["callbacks"].get(robot.id, {}).items():
                    self._remove_shared_topic_callback(pub, topic, callback)
                if (owned and robot.id in correcting and pub.channel.readyState == "open"
                        and self._may_cleanup_motion(state["motion_tickets"][robot.id])):
                    try:
                        self._send_precision_command(pub, SPORT_CMD["StopMove"], {})
                    except Exception:
                        pass
            if owned:
                if not state["inherited_playback"]:
                    for ticket in state["motion_tickets"].values():
                        self._finish_motion_ticket(ticket, end_reason)
                self.relative_position_status.emit(hold_id, _t("相对位置保持已停止"))

    def _stop_manual_hold_group(self, state):
        if not state["moving"]:
            return
        state["moving"] = False
        for rid, pub in state["pubs"].items():
            if pub.channel.readyState == "open" and self._may_cleanup_motion(state["motion_tickets"][rid]):
                try:
                    self._send_precision_command(pub, SPORT_CMD["StopMove"], {})
                except Exception:
                    logger.debug("多机停止指令发送失败", exc_info=True)

    async def _run_manual_relative_position_hold(self, state):
        from relative_position import estimate_ground_pose, formation_drive_velocity, formation_target_pose

        ids = state["robot_ids"]
        leader = state["reference_id"]
        pubs = state["pubs"]
        calibration = state["calibration"]

        def map_poses(odometry):
            return {
                rid: estimate_ground_pose(calibration[1][rid], (0, 0, 0), odometry[rid])
                for rid in ids
            }

        offsets = {rid: (*pose[:2], 0.0, pose[2])
                   for rid, pose in map_poses(state["initial_poses"]).items()}
        radius = max(math.hypot(offsets[rid][0] - offsets[leader][0],
                                offsets[rid][1] - offsets[leader][1]) for rid in ids)
        logger.info("主界面保持相对位置已启动 reference=%s pose_topics=%s initial_poses=%s",
                    leader, state["selected_topics"], offsets)
        recover_until = 0.0
        slowing = False
        loop = asyncio.get_running_loop()

        while True:
            await asyncio.sleep(0.08)
            now = loop.time()
            if (not self.motion_context_current(state["motion_tickets"])
                    or self._motion.intent(("hold", state["hold_id"])) != state["intent"]
                    or self._manual_hold_calibration(ids) is not calibration
                    or any(pub.channel.readyState != "open" for pub in pubs.values())):
                raise RuntimeError(_t("相对位置保持设备连接已变化"))
            if any(now - state["pose_times"][rid] > _PRECISION_TELEMETRY_TIMEOUT for rid in ids):
                raise RuntimeError(_t("相对位置保持缺少位姿反馈"))
            control = state["input"]
            if control is None or time.monotonic() - control[0] > 0.35:
                self._stop_manual_hold_group(state)
                continue

            recovery = [robot for robot in state["robots"] if robot.needs_recovery]
            if recovery:
                self._stop_manual_hold_group(state)
                for robot in recovery:
                    self._send_precision_command(pubs[robot.id], SPORT_CMD["RecoveryStand"], {})
                    robot.needs_recovery = False
                recover_until = now + 0.6
            if now < recover_until:
                continue

            poses = map_poses(state["latest_poses"])
            _, lx, ly, rx = control
            linear_scale = _FORMATION_CRUISE_SPEED_MPS / max(1.0, math.hypot(lx, ly))
            drive = (ly * linear_scale, -lx * linear_scale, -rx * 0.45)
            # Leave room for feedback and limit the feedforward speed of the
            # outermost robot while turning.
            speed_bound = math.hypot(*drive[:2]) + abs(drive[2]) * radius
            scale = max(1.0, speed_bound / _FORMATION_CRUISE_SPEED_MPS)
            targets = {rid: formation_target_pose(poses[leader], offsets[leader], offsets[rid])
                       for rid in ids if rid != leader}
            position_error = max(math.dist(poses[rid][:2], target[:2])
                                 for rid, target in targets.items())
            pace = min(1.0, max(0.0, (_FORMATION_PAUSE_ERROR_M - position_error)
                               / (_FORMATION_PAUSE_ERROR_M - _FORMATION_SLOWDOWN_ERROR_M)))
            if (pace < 1.0) != slowing:
                slowing = pace < 1.0
                logger.info("主界面保持相对位置调整速度 reference=%s position_error_m=%.3f pace=%.2f",
                            leader, position_error, pace)
            drive = tuple(component * pace / scale for component in drive)
            state["moving"] = True
            for rid in ids:
                command = drive
                if rid != leader:
                    command = formation_drive_velocity(
                        poses[rid], targets[rid], poses[leader], drive, _FORMATION_MAX_SPEED_MPS)
                if not self._motion.dispatch(self._group_dispatch_set(state["motion_tickets"]), self._motion_conn, lambda:
                        self._send_precision_command(pubs[rid], SPORT_CMD["Move"],
                                                     dict(zip(("x", "y", "z"), command))),
                        intent=(("hold", state["hold_id"]), state["intent"])):
                    raise RuntimeError(_t("控制任务已取消或连接已变化"))

    def start_lidar_capture(self, robot_id: str, map_obj=None,
                            map_pose=None) -> Future:
        """Start a manual LiDAR capture session for one connected Go2.

        The caller remains responsible for driving the robot around the scene.  Frames are
        decoded and accumulated on the asyncio thread so the Qt thread is never blocked.
        """
        return self._submit(self._start_manual_lidar_capture_async(robot_id, map_obj, map_pose))

    def set_live_preview(self, robot_id: Optional[str]) -> Future:
        """Select one robot for a passive camera and LiDAR preview.

        The preview owns no robot motion and shares the LiDAR subscription with an
        active capture session. Passing ``None`` releases the current preview.
        """
        return self._submit(self._set_live_preview_async(robot_id))

    def set_mapping_preview(self, robot_ids: Iterable[str]) -> Future:
        """Stream individual LiDAR frames for the selected mapping devices."""
        return self._submit(self._set_mapping_preview_async(tuple(dict.fromkeys(robot_ids))))

    def stop_lidar_capture(self, robot_id: str) -> Future:
        return self._submit(self._stop_manual_lidar_capture_async(robot_id))

    async def _start_manual_lidar_capture_async(self, robot_id: str, map_obj, map_pose):
        if robot_id in self._lidar_capture_requests:
            raise RuntimeError(_t("该机器人已有三维采集在执行"))
        self._lidar_capture_requests[robot_id] = asyncio.current_task()
        try:
            await self._start_lidar_capture_async(robot_id, map_obj, map_pose)
        finally:
            self._lidar_capture_requests.pop(robot_id, None)

    async def _cancel_lidar_capture_request(self, robot_id: str):
        task = self._lidar_capture_requests.get(robot_id)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _stop_manual_lidar_capture_async(self, robot_id: str):
        await self._cancel_lidar_capture_request(robot_id)
        session = self._lidar_sessions.get(robot_id)
        if robot_id in self._lidar_stopping or (session is not None and session["capture"]):
            await self._stop_lidar_capture_async(robot_id)

    async def _set_mapping_preview_async(self, robot_ids: tuple[str, ...]):
        async with self._live_preview_lock:
            await asyncio.gather(*(self._stop_mapping_preview_locked_async(robot_id)
                                   for robot_id in self._mapping_preview.keys() - set(robot_ids)))
            await asyncio.gather(*(self._start_mapping_preview_locked_async(robot_id)
                                   for robot_id in robot_ids if robot_id not in self._mapping_preview))

    async def _start_mapping_preview_locked_async(self, robot_id: str):
        robot = self._robots.get(robot_id)
        if not robot or robot.status != STATUS_CONNECTED or not robot.conn:
            self.mapping_preview_status.emit(robot_id, "waiting")
            return
        if not robot.is_go2:
            self.mapping_preview_status.emit(robot_id, "error")
            return
        self.mapping_preview_status.emit(robot_id, "waiting")
        state = {"timeout": None, "received": False}
        self._mapping_preview[robot_id] = state

        def report_no_data():
            if self._mapping_preview.get(robot_id) is state and not state["received"]:
                self.mapping_preview_status.emit(robot_id, "no_data")

        def on_cloud(points, metadata):
            if self._mapping_preview.get(robot_id) is not state:
                return
            if not state["received"]:
                state["received"] = True
                if state["timeout"] is not None:
                    state["timeout"].cancel()
                self.mapping_preview_status.emit(robot_id, "ready")
            self.mapping_preview_cloud.emit(robot_id, points, metadata)

        state["callback"] = on_cloud
        try:
            await self._attach_lidar_preview(robot_id, on_cloud)
            if not state["received"]:
                state["timeout"] = asyncio.get_running_loop().call_later(3.0, report_no_data)
        except asyncio.CancelledError:
            await self._stop_mapping_preview_locked_async(robot_id)
            raise
        except Exception:
            await self._stop_mapping_preview_locked_async(robot_id)
            self.mapping_preview_status.emit(robot_id, "error")
            logger.exception("[%s] 启动建图点云预览失败", robot.name)

    async def _stop_mapping_preview_locked_async(self, robot_id: str):
        state = self._mapping_preview.pop(robot_id, None)
        if state is not None:
            if state["timeout"] is not None:
                state["timeout"].cancel()
            await self._detach_lidar_preview(robot_id, state["callback"])

    async def _attach_lidar_preview(self, robot_id: str, callback):
        stopping = self._lidar_stopping.get(robot_id)
        if stopping is not None:
            await asyncio.shield(stopping)
        if robot_id not in self._lidar_sessions:
            await self._start_lidar_capture_async(robot_id, _preview_only=True)
        session = self._lidar_sessions.get(robot_id)
        if session is None:
            raise RuntimeError(_t("未连接"))
        session["preview_callbacks"].add(callback)

    async def _detach_lidar_preview(self, robot_id: str, callback):
        session = self._lidar_sessions.get(robot_id)
        if session is not None:
            session["preview_callbacks"].discard(callback)
            if session["preview_only"] and not session["preview_callbacks"]:
                await self._stop_lidar_capture_async(robot_id)

    async def _set_live_preview_async(self, robot_id: Optional[str]):
        async with self._live_preview_lock:
            await self._set_live_preview_locked_async(robot_id)

    async def _set_live_preview_locked_async(self, robot_id: Optional[str]):
        current = next(iter(self._live_preview), None)
        if current and current != robot_id:
            await self._stop_live_preview_locked_async(current)
        if not robot_id:
            return
        if robot_id in self._live_preview:
            return
        robot = self._robots.get(robot_id)
        if not robot or robot.status != STATUS_CONNECTED or not robot.conn:
            self.live_preview_status.emit(robot_id, "camera", "waiting")
            self.live_preview_status.emit(robot_id, "cloud", "waiting")
            return
        conn = robot.conn
        state = {"robot": robot, "conn": conn, "video_task": None,
                 "video_callback": None, "cloud_callback": None, "cloud_timeout": None}
        state["video_size"] = None
        self._live_preview[robot_id] = state
        try:
            video = getattr(conn, "video", None)
            switch = getattr(video, "switchVideoChannel", None)
            if switch is None:
                switch = getattr(conn.datachannel, "switchVideoChannel", None)
            if callable(switch):
                switch(True)

            async def read_track(track):
                try:
                    while self._live_preview.get(robot_id) is state:
                        frame = await track.recv()
                        array = frame.to_ndarray(format="rgb24")
                        height, width = array.shape[:2]
                        if state["video_size"] != (width, height):
                            state["video_size"] = (width, height)
                            logger.info("[%s] 摄像头源分辨率=%dx%d", robot.name, width, height)
                        image = QImage(array.data, width, height,
                                        int(array.strides[0]),
                                        QImage.Format.Format_RGB888).copy()
                        self.live_preview_frame.emit(robot_id, image)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("[%s] 摄像头预览结束：%s", robot.name, exc)
                    if self._live_preview.get(robot_id) is state:
                        self.live_preview_status.emit(robot_id, "camera", "error")

            callback = read_track
            state["video_callback"] = callback
            if video is not None and callable(getattr(video, "add_track_callback", None)):
                state["video_task"] = video.add_track_callback(callback)
            else:
                receivers = getattr(getattr(conn, "pc", None), "getReceivers", lambda: [])()
                track = next((item.track for item in receivers
                              if getattr(getattr(item, "track", None), "kind", None) == "video"), None)
                if track is not None:
                    state["video_task"] = asyncio.create_task(read_track(track))
                else:
                    self.live_preview_status.emit(robot_id, "camera", "no_data")

            if robot.is_go2:
                loop = asyncio.get_running_loop()
                last_frame_packets = None
                interrupted = False

                def report_cloud_timeout():
                    nonlocal interrupted
                    state["cloud_timeout"] = None
                    if self._live_preview.get(robot_id) is not state:
                        return
                    interrupted = True
                    session = self._lidar_sessions.get(robot_id)
                    status = "stalled" if last_frame_packets is not None else "no_data"
                    logger.warning(
                        "[%s] 主界面点云超时 status=%s lidar_callbacks=%s empty_frames=%s "
                        "replayed_frames=%s invalid_frames=%s callbacks_since_last_frame=%s",
                        robot.name, status,
                        session["lidar_callbacks"] if session else None,
                        session["empty_frames"] if session else None,
                        session["replayed_frames"] if session else None,
                        session["invalid_frames"] if session else None,
                        (session["lidar_callbacks"] - last_frame_packets
                         if session and last_frame_packets is not None else None),
                    )
                    self.live_preview_status.emit(robot_id, "cloud", status)

                def cloud_callback(points, metadata):
                    nonlocal last_frame_packets, interrupted
                    if self._live_preview.get(robot_id) is not state:
                        return
                    if last_frame_packets is None or interrupted:
                        logger.info("[%s] 主界面收到点云 status=%s frame=%s points=%d",
                                    robot.name, "resumed" if interrupted else "first_frame",
                                    metadata.frame_id, len(points))
                    interrupted = False
                    last_frame_packets = self._lidar_sessions[robot_id]["lidar_callbacks"]
                    if state["cloud_timeout"] is not None:
                        state["cloud_timeout"].cancel()
                    state["cloud_timeout"] = loop.call_later(_LIVE_CLOUD_TIMEOUT, report_cloud_timeout)
                    self.live_preview_cloud.emit(robot_id, points)

                state["cloud_callback"] = cloud_callback
                await self._attach_lidar_preview(robot_id, cloud_callback)
                if state["cloud_timeout"] is None:
                    state["cloud_timeout"] = loop.call_later(_LIVE_CLOUD_TIMEOUT, report_cloud_timeout)
            else:
                self.live_preview_status.emit(robot_id, "cloud", "no_data")
        except asyncio.CancelledError:
            await self._stop_live_preview_locked_async(robot_id)
            raise
        except Exception:
            await self._stop_live_preview_locked_async(robot_id)
            self.live_preview_status.emit(robot_id, "camera", "error")
            self.live_preview_status.emit(robot_id, "cloud", "error")
            logger.exception("[%s] 启动传感器预览失败", robot.name)

    async def _stop_live_preview_async(self, robot_id: str):
        async with self._live_preview_lock:
            await self._stop_live_preview_locked_async(robot_id)

    async def _stop_live_preview_locked_async(self, robot_id: str):
        state = self._live_preview.pop(robot_id, None)
        if not state:
            return
        if state["cloud_timeout"] is not None:
            state["cloud_timeout"].cancel()
        video_tasks = set()
        task = state.get("video_task")
        if task:
            task.cancel()
            video_tasks.add(task)
        callback = state.get("cloud_callback")
        if callback is not None:
            await self._detach_lidar_preview(robot_id, callback)
        video = getattr(state["conn"], "video", None)
        remove_track_callback = getattr(video, "remove_track_callback", None)
        if callable(remove_track_callback) and state.get("video_callback"):
            tasks = remove_track_callback(state["video_callback"])
            if tasks:
                video_tasks.update(tasks)
        if video_tasks:
            await asyncio.gather(*video_tasks, return_exceptions=True)
        switch = getattr(video, "switchVideoChannel", None)
        if switch is None:
            switch = getattr(state["conn"].datachannel, "switchVideoChannel", None)
        if callable(switch):
            try:
                switch(False)
            except Exception:
                pass

    async def _start_lidar_capture_async(self, robot_id: str, map_obj=None,
                                         map_pose=None, _preview_only: bool = False):
        from lidar_mapping import PointCloudMap, parse_native_lidar_message, parse_pose_message

        while (transition := self._lidar_starting.get(robot_id)
               or self._lidar_stopping.get(robot_id)) is not None:
            await asyncio.shield(transition)
        robot = self._robots.get(robot_id)
        if not robot or not robot.is_go2:
            raise RuntimeError(_t("三维建图仅支持 Go2"))
        if robot.status != STATUS_CONNECTED or not robot.conn:
            raise RuntimeError(_t("未连接"))
        existing = self._lidar_sessions.get(robot_id)
        if existing is not None:
            if not _preview_only and existing.get("preview_only"):
                existing["preview_only"] = False
                existing["capture"] = True
                existing["map"] = map_obj if map_obj is not None else PointCloudMap.full_resolution()
                existing["map_pose"] = tuple(map_pose) if map_pose is not None else None
                existing["frame_id"] = None
                existing["frames"] = existing["points"] = existing["discarded_frames"] = 0
                existing["frame_change_reported"] = False
                existing["capture_started"] = time.monotonic()
                self.lidar_capture_status.emit(robot_id, existing["map"], True,
                                               _t("已开始采集，请手动绕场移动机器人"))
                return
            if _preview_only:
                return
            raise RuntimeError(_t("该机器人已有三维采集在执行"))
        if (robot_id in self._lidar_starting or robot_id in self._lidar_stopping):
            raise RuntimeError(_t("该机器人已有三维采集在执行"))

        conn = robot.conn
        pub = conn.datachannel.pub_sub
        datachannel = conn.datachannel
        lidar_topic = RTC_TOPIC["ULIDAR_ARRAY"]
        clock_connection, clock = self._lidar_clocks.get(robot_id, (None, None))
        if clock_connection is not conn:
            clock = LidarSourceClock()
            self._lidar_clocks[robot_id] = conn, clock
        session = {
            "conn": conn,
            "datachannel": datachannel,
            "pub": pub,
            "map": map_obj if map_obj is not None else PointCloudMap.full_resolution(),
            "map_pose": tuple(map_pose) if map_pose is not None else None,
            "frames": 0,
            "points": 0,
            "last_emit": 0.0,
            "previous_decoder": getattr(datachannel, "decoder", None),
            "on_lidar": None,
            "on_robot_pose": None,
            "robot_pose_samples": {},
            "frame_id": None,
            "discarded_frames": 0,
            "frame_change_reported": False,
            "traffic_saving_disabled": False,
            "preview_only": bool(_preview_only),
            "capture": not _preview_only,
            "preview_callbacks": set(),
            "last_preview_emit": 0.0,
            "last_resolution_m": None,
            "capture_started": time.monotonic(),
            "lidar_callbacks": 0,
            "empty_frames": 0,
            "replayed_frames": 0,
            "invalid_frames": 0,
        }

        def on_lidar(message):
            if (self._lidar_sessions.get(robot_id) is not session
                    or self._robots.get(robot_id) is not robot or robot.conn is not conn):
                return
            now = time.monotonic()
            session["lidar_callbacks"] += 1
            try:
                points, parsed = parse_native_lidar_message(message)
                if points is None or len(points) == 0:
                    session["empty_frames"] += 1
                    return
                source_frame_id = parsed.get("frame_id")
                frame_id = str(source_frame_id or "").strip().lower()
                metadata = clock.observe(
                    frame_id=frame_id, source_frame_id=source_frame_id,
                    stamp=parsed.get("stamp"), pose=parsed.get("pose"),
                    received=now, connection=conn, resolution_m=parsed.get("resolution"))
                if metadata is None:
                    session["replayed_frames"] += 1
                    logger.debug("[%s] Dropped replayed LiDAR stamp %r", robot.name, parsed.get("stamp"))
                    return
                world_frame = frame_id in {"odom", "map", "world"}
                if world_frame:
                    pose = metadata.pose
                    sample = session["robot_pose_samples"].get(frame_id)
                    if pose is None and sample is not None:
                        pose_received, recent_pose = sample
                        captured = metadata.captured_monotonic
                        if captured is None:
                            captured = now
                        if (now - pose_received <= _LIDAR_POSE_MAX_AGE_S
                                and abs(captured - pose_received) <= _LIDAR_POSE_MAX_AGE_S):
                            pose = recent_pose
                    if pose is not None:
                        x, y, z, yaw = pose
                        center = (
                            x - _GO2_LIDAR_FORWARD_OFFSET_M * math.cos(yaw),
                            y - _GO2_LIDAR_FORWARD_OFFSET_M * math.sin(yaw),
                            z,
                        )
                        metadata = replace(metadata, robot_center=center)
                if metadata.resolution_m != session["last_resolution_m"]:
                    session["last_resolution_m"] = metadata.resolution_m
                    logger.info("[%s] LiDAR source resolution_m=%r frame=%s",
                                robot.name, metadata.resolution_m, frame_id)
                if session["preview_callbacks"] and now - session["last_preview_emit"] >= 0.25:
                    session["last_preview_emit"] = now
                    points.setflags(write=False)
                    for preview_callback in tuple(session["preview_callbacks"]):
                        try:
                            preview_callback(points, metadata)
                        except Exception:
                            logger.debug("[%s] 点云预览回调失败", robot.name, exc_info=True)
                if session["preview_only"]:
                    session["frames"] += 1
                    session["points"] += len(points)
                    return
                if (metadata.captured_monotonic is not None
                        and metadata.captured_monotonic < session["capture_started"]):
                    return
                if not world_frame:
                    session["discarded_frames"] += 1
                    if session["discarded_frames"] == 1:
                        self.lidar_capture_status.emit(
                            robot_id, session["map"], True,
                            _t("已跳过不支持的雷达坐标帧：{frame}", frame=frame_id or "未标注"))
                    return
                if session["frame_id"] is None:
                    session["frame_id"] = frame_id
                elif session["frame_id"] != frame_id:
                    session["discarded_frames"] += 1
                    if not session["frame_change_reported"]:
                        session["frame_change_reported"] = True
                        self.lidar_capture_status.emit(
                            robot_id, session["map"], True,
                            _t("坐标帧发生变化，已跳过：{frame}", frame=frame_id))
                    return
                if getattr(session["map"], "coordinate_frame", None) is None:
                    session["map"].coordinate_frame = frame_id
                session["map"].add_frame(points, pose=session["map_pose"])
                diagnostics = metadata.diagnostics()
                previous_capture = getattr(session["map"], "capture_metadata", {})
                resolutions = previous_capture.get("source_resolutions_m", ())
                if metadata.resolution_m is not None and metadata.resolution_m not in resolutions:
                    resolutions = tuple(sorted((*resolutions, metadata.resolution_m)))
                session["map"].capture_metadata = {
                    "first": previous_capture.get("first", diagnostics),
                    "last": diagnostics,
                    "source_frames": session["frames"] + 1,
                    "source_resolutions_m": resolutions,
                }
                session["frames"] += 1
                session["points"] += len(points)
                if session["frames"] == 1 and session["discarded_frames"]:
                    self.lidar_capture_status.emit(
                        robot_id, session["map"], True, _t("已收到注册坐标帧，正在累计"))
                if session["capture"] and now - session["last_emit"] >= 0.25:
                    session["last_emit"] = now
                    self.lidar_capture_frame.emit(
                        robot_id, session["map"], len(points), session["map"].point_count)
            except Exception as exc:
                session["invalid_frames"] += 1
                logger.debug("[%s] LiDAR 帧解析失败：%s", robot.name, exc)

        def on_robot_pose(message):
            if (self._lidar_sessions.get(robot_id) is not session
                    or self._robots.get(robot_id) is not robot or robot.conn is not conn):
                return
            try:
                pose = parse_pose_message(message)
                if pose is None:
                    return
                payload = message.get("data", message)
                header = payload.get("header", {}) if isinstance(payload, dict) else {}
                frame = payload.get("frame_id") if isinstance(payload, dict) else None
                frame = frame or (header or {}).get("frame_id") or "odom"
                frame = str(frame).strip().lower()
                if frame in {"odom", "map", "world"}:
                    session["robot_pose_samples"][frame] = (time.monotonic(), pose)
            except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError):
                return

        session["on_lidar"] = on_lidar
        session["on_robot_pose"] = on_robot_pose
        stream_started = False
        self._lidar_starting[robot_id] = asyncio.current_task()
        try:
            # The default decoder produces a triangle mesh.  Native decoding gives us
            # Nx3 points suitable for PCD export and offline registration.
            datachannel.set_decoder(decoder_type="native")
            try:
                session["traffic_saving_disabled"] = True
                applied = await asyncio.wait_for(
                    datachannel.disableTrafficSaving(True), timeout=3.0)
                if applied is False:
                    logger.info("[%s] 设备拒绝关闭雷达流量节省模式，使用当前点云流", robot.name)
            except Exception as exc:
                logger.info("[%s] 关闭雷达流量节省模式失败，继续采集：%s", robot.name, exc)
            if (self._robots.get(robot_id) is not robot or robot.conn is not conn
                    or robot.status != STATUS_CONNECTED
                    or datachannel.pub_sub.channel.readyState != "open"):
                raise RuntimeError(_t("未连接"))
            if lidar_topic in pub.subscriptions:
                raise RuntimeError(_t("雷达数据已被其它采集会话占用"))

            self._lidar_sessions[robot_id] = session
            self._add_shared_topic_callback(pub, RTC_TOPIC["ROBOTODOM"], on_robot_pose)
            pub.publish_without_callback(RTC_TOPIC["ULIDAR_SWITCH"], "on")
            stream_started = True
            pub.subscribe(lidar_topic, on_lidar)
            if not _preview_only:
                self.lidar_capture_status.emit(robot_id, session["map"], True,
                                               _t("已开始采集，请手动绕场移动机器人"))
            logger.info("[%s] %s", robot.name, "点云预览已开始" if _preview_only else "三维采集已开始")
        except BaseException:
            self._lidar_sessions.pop(robot_id, None)
            for topic, callback in ((lidar_topic, session["on_lidar"]),):
                if pub.subscriptions.get(topic) is callback:
                    pub.subscriptions.pop(topic, None)
                    if pub.channel.readyState == "open":
                        try:
                            pub.unsubscribe(topic)
                        except Exception as exc:
                            logger.debug("取消雷达订阅失败：%s", exc)
            if stream_started and pub.channel.readyState == "open":
                try:
                    pub.publish_without_callback(RTC_TOPIC["ULIDAR_SWITCH"], "off")
                except Exception as exc:
                    logger.debug("关闭雷达数据流失败：%s", exc)
            if conn.datachannel is datachannel:
                datachannel.decoder = session["previous_decoder"]
            self._remove_shared_topic_callback(pub, RTC_TOPIC["ROBOTODOM"], on_robot_pose)
            if session["traffic_saving_disabled"]:
                try:
                    await asyncio.wait_for(datachannel.disableTrafficSaving(False), timeout=1.0)
                except Exception as exc:
                    logger.debug("[%s] 恢复雷达流量节省模式失败：%s", robot.name, exc)
            raise
        finally:
            self._lidar_starting.pop(robot_id, None)

    async def _stop_lidar_capture_async(self, robot_id: str):
        current_task = asyncio.current_task()
        stopping = self._lidar_stopping.get(robot_id)
        if stopping and stopping is not current_task:
            await asyncio.gather(stopping, return_exceptions=True)
            return
        starting = self._lidar_starting.get(robot_id)
        if starting and starting is not current_task:
            starting.cancel()
            await asyncio.gather(starting, return_exceptions=True)
        session = self._lidar_sessions.pop(robot_id, None)
        if not session:
            return
        if session["preview_callbacks"]:
            self._lidar_sessions[robot_id] = session
            if session["capture"]:
                session["capture"] = False
                session["preview_only"] = True
                self.lidar_capture_status.emit(
                    robot_id, session["map"], False, _t("三维采集已停止"))
            return
        self._lidar_stopping[robot_id] = current_task
        pub = session["pub"]
        conn = session["conn"]
        lidar_topic = RTC_TOPIC["ULIDAR_ARRAY"]
        try:
            if pub.subscriptions.get(lidar_topic) is session["on_lidar"]:
                pub.subscriptions.pop(lidar_topic, None)
                if pub.channel.readyState == "open":
                    try:
                        pub.unsubscribe(lidar_topic)
                    except Exception as exc:
                        logger.debug("取消雷达订阅失败：%s", exc)
        finally:
            try:
                previous_decoder = session.get("previous_decoder")
                if getattr(conn, "datachannel", None) is session["datachannel"]:
                    session["datachannel"].decoder = previous_decoder
                if pub.channel.readyState == "open":
                    try:
                        pub.publish_without_callback(RTC_TOPIC["ULIDAR_SWITCH"], "off")
                    except Exception as exc:
                        logger.debug("关闭雷达数据流失败：%s", exc)
                try:
                    await asyncio.wait_for(
                        session["datachannel"].disableTrafficSaving(False), timeout=1.0)
                except Exception as exc:
                    logger.debug("恢复雷达流量节省模式失败：%s", exc)
                if session["capture"]:
                    self.lidar_capture_status.emit(
                        robot_id, session["map"], False,
                        _t("三维采集已停止，共 {frames} 帧，{points} 个原始点",
                           frames=session["frames"], points=session["points"]))
                logger.info("[%s] %s，frames=%d points=%d",
                            robot.name if (robot := self._robots.get(robot_id)) else robot_id,
                            "点云预览已停止" if session["preview_only"] else "三维采集已停止",
                            session["frames"], session["points"])
            finally:
                self._remove_shared_topic_callback(
                    pub, RTC_TOPIC["ROBOTODOM"], session.get("on_robot_pose"))
                self._lidar_stopping.pop(robot_id, None)

    def g1_ids_among(self, robot_ids: List[str]) -> List[str]:
        """筛出 robot_ids 里的 G1，UI 用来判断要不要在急停前弹二次确认。"""
        return [rid for rid in robot_ids
                if (r := self._robots.get(rid)) and r.is_g1]

    def emergency_stop_go2(self, robot_ids: List[str]):
        """Go2 急停（发零值摇杆 + StopMove+Damp），安全，无需二次确认，优先级最高。"""
        logger.info("🚨 Go2 紧急停止 → %s", robot_ids)
        self._submit_motion_stop(robot_ids, self._emergency_stop_go2_async, _t("已请求急停"))

    def emergency_stop_g1(self, robot_ids: List[str]):
        """G1 急停（切阻尼）——**调用前必须已经过用户二次确认**，见 _emergency_stop_g1_async
        的风险说明（走跑中被切阻尼会直接摔倒，和 Go2 不是一个风险量级）。"""
        logger.info("🚨 G1 紧急停止（切阻尼，未验证安全性）→ %s", robot_ids)
        self._submit_motion_stop(robot_ids, self._emergency_stop_g1_async, _t("已确认 G1 急停请求"), go2=False)

    def emergency_stop_robots(self, robot_ids: List[str]):
        """兼容旧调用方保留的名字，现在只做 Go2 部分（安全）。G1 请显式调用
        emergency_stop_g1（走"先弹二次确认再执行"的流程，不能在这里顺手一起发）。"""
        self.emergency_stop_go2(robot_ids)

    def emergency_stop_all_go2(self):
        """紧急停止所有已连接 Go2（编排播放器急停用，安全部分）。"""
        all_ids = [
            rid for rid, r in self._robots.items()
            if r.status == STATUS_CONNECTED and r.is_go2
        ]
        if all_ids:
            logger.info("🚨 全体 Go2 紧急停止 → %d 台", len(all_ids))
            self._submit_motion_stop(all_ids, self._emergency_stop_go2_async, _t("已请求急停"))
        else:
            logger.info("🚨 全体 Go2 紧急停止：当前无已连接 Go2")

    def emergency_stop_all_g1(self):
        """紧急停止所有已连接 G1（编排播放器急停用，风险部分）——调用前 UI 必须已经过
        用户二次确认，别直接绑到按钮上。"""
        all_ids = [
            rid for rid, r in self._robots.items()
            if r.status == STATUS_CONNECTED and r.is_g1
        ]
        if all_ids:
            logger.info("🚨 全体 G1 紧急停止（切阻尼，未验证安全性）→ %d 台", len(all_ids))
            self._submit_motion_stop(all_ids, self._emergency_stop_g1_async, _t("已确认 G1 急停请求"), go2=False)
        else:
            logger.info("🚨 全体 G1 紧急停止：当前无已连接 G1")

    def stop_choreography(self, robot_ids: List[str]):
        self._submit_motion_stop(robot_ids, self._stop_choreography_async, _t("已请求停止"))

    async def _stop_choreography_async(self, robot_ids: List[str], *, stop_context=None):
        # Cancel the formation loop before the normal StopMove/mode reset so
        # its periodic Move command cannot race with choreography cleanup.
        await asyncio.gather(*(self._stop_relative_position_holds_for_robot(rid) for rid in robot_ids))
        await self._stop_go2_actions_async(robot_ids, stop_context=stop_context)

    def stop_go2_actions(self, robot_ids: List[str]):
        """停止 Go2 当前动作并恢复可控站立。"""
        self._submit_motion_stop(robot_ids, self._stop_go2_actions_async, _t("已请求停止"))

    def send_g1_arm_action(self, robot_ids: List[str], action_data: int, *, context=None):
        if self._rec_hook:
            self._rec_hook("arm", list(robot_ids), action_data=action_data)
        ids = list(robot_ids)
        self._submit(self._send_g1_arm_action_async(ids, action_data, tickets=self._command_context(ids, context)))

    def send_g1_switch_mode(self, robot_ids: List[str], mode_data: int, *, context=None):
        if self._rec_hook:
            self._rec_hook("g1_mode", list(robot_ids), mode_data=mode_data)
        ids = list(robot_ids)
        self._submit(self._send_g1_switch_mode_async(ids, mode_data, tickets=self._command_context(ids, context)))

    def send_vui_color(self, robot_ids: List[str], color: str, duration: int = 5):
        self._submit(self._send_go2_vui_async(
            list(robot_ids), 1007, {"color": color, "time": duration}))

    def send_vui_brightness(self, robot_ids: List[str], level: int):
        self._submit(self._send_go2_vui_async(
            list(robot_ids), 1005, {"brightness": level}))

    def send_motion_mode(self, robot_ids: List[str], mode: str):
        ids = list(robot_ids)
        self._submit(self._send_go2_motion_mode_async(ids, mode, tickets=self._command_context(ids)))

    # ── 音频控制（AudioHub）──

    @staticmethod
    def next_audio_list_request_id() -> int:
        return next(_audio_list_request_ids)

    def fetch_audio_list(self, robot_id: str, request_id: int = 0):
        """获取指定机器人上的音频列表（结果通过 audio_list_result 信号返回）。"""
        self._submit(self._fetch_audio_list_async(robot_id, request_id))

    def play_audio(self, robot_ids: List[str], audio_uuid: str, audio_name: str):
        """在指定机器人上播放音频。"""
        self._submit(self._play_audio_async(list(robot_ids), audio_uuid, audio_name))

    def play_audio_until_finished(self, robot_id: str, audio_uuid: str,
                                  limit_ms: int = 0) -> Future:
        return self._submit(self._play_audio_until_finished_async(robot_id, audio_uuid, limit_ms))

    def pause_audio(self, robot_ids: List[str]):
        """暂停音频播放。"""
        self._submit(self._pause_audio_async(list(robot_ids)))

    def resume_audio(self, robot_ids: List[str]):
        """恢复音频播放。"""
        self._submit(self._resume_audio_async(list(robot_ids)))

    def upload_audio(self, robot_id: str, file_path: str):
        """上传音频文件到机器人（MP3 自动转 WAV）。"""
        self._submit(self._upload_audio_async(robot_id, file_path))

    def cancel_audio_upload(self, robot_id: str):
        self._submit(self._cancel_audio_upload_async(robot_id))

    def delete_audio(self, robot_id: str, audio_uuid: str, audio_name: str):
        self._submit(self._delete_audio_async(robot_id, audio_uuid, audio_name))

    def scan_network(self, timeout: float = 3.0):
        self._submit(self._scan_network_async(timeout))

    @staticmethod
    def detect_type_from_sn(sn: str) -> Optional[str]:
        upper = sn.upper()
        for p in GO2_SN_PREFIXES:
            if upper.startswith(p):
                return ROBOT_TYPE_GO2
        for p in G1_SN_PREFIXES:
            if upper.startswith(p):
                return ROBOT_TYPE_G1
        return None

    # ── 内部异步实现 ──

    async def _connect_robot(self, robot_id: str):
        robot = self._robots.get(robot_id)
        if not robot:
            return
        connection_gen = self._connection_gen.get(robot_id, 0)
        addr = robot.ip or robot.sn or "?"

        # 等待同 IP/SN 的旧连接清理完成，避免端口冲突（最多等 5 秒）
        cleanup_key = robot.ip or robot.sn or robot_id
        if cleanup_key in self._pending_cleanup:
            self._log(f"⏳ 等待旧连接释放 [{robot.name}]…")
            for _ in range(50):
                if cleanup_key not in self._pending_cleanup:
                    break
                await asyncio.sleep(0.1)
            # 如果超时仍未清理，强制移除并短暂等待
            if cleanup_key in self._pending_cleanup:
                logger.warning("旧连接清理超时，强制继续 [key=%s]", cleanup_key)
                self._pending_cleanup.pop(cleanup_key, None)
                await asyncio.sleep(0.5)

        try:
            self._log(f"⏳ 正在连接 [{robot.name}] ({robot.robot_type}) @ {addr}…")

            aes_key = robot.aes_128_key or None
            if robot.ip:
                conn = UnitreeWebRTCConnection(
                    WebRTCConnectionMethod.LocalSTA, ip=robot.ip,
                    aes_128_key=aes_key)
            elif robot.sn:
                conn = UnitreeWebRTCConnection(
                    WebRTCConnectionMethod.LocalSTA, serialNumber=robot.sn,
                    aes_128_key=aes_key)
            else:
                raise ValueError("没有提供 IP 或 SN，无法连接")

            if robot.token:
                conn.token = robot.token

            await asyncio.wait_for(conn.connect(), timeout=15.0)
            if (self._robots.get(robot_id) is not robot
                    or self._connection_gen.get(robot_id, 0) != connection_gen):
                try:
                    await conn.disconnect()
                except Exception:
                    pass
                return
            robot.conn = conn

            # 等待数据通道就绪
            await asyncio.sleep(1.2)

            if (self._robots.get(robot_id) is not robot
                    or self._connection_gen.get(robot_id, 0) != connection_gen):
                try:
                    await conn.disconnect()
                except Exception:
                    pass
                if robot.conn is conn:
                    robot.conn = None
                return
            robot.status    = STATUS_CONNECTED
            robot.error_msg = ""
            self._start_avoidance_session(robot)
            self._log(f"✅ [{robot.name}] 连接成功！"
                      f"  IP={addr}  type={robot.robot_type}")
            self.robot_status_changed.emit(robot_id, STATUS_CONNECTED, "")

            if robot.is_go2:
                await self._setup_go2_monitoring(robot_id)
            elif robot.is_g1:
                await self._setup_g1_monitoring(robot_id)

            gen = self._watchdog_gen.get(robot_id, 0) + 1
            self._watchdog_gen[robot_id] = gen
            asyncio.ensure_future(self._connection_watchdog(robot_id, gen))

        except asyncio.TimeoutError:
            msg = _t("连接超时（15 秒），请检查 {addr} 是否在线", addr=addr)
            self._log(f"❌ [{robot.name}] {msg}", "error")
            self._set_error(robot_id, msg, connection_gen)
        except AesKeyRequiredError:
            msg = _t("此机器人为新固件 (data2=3)，需要 AES-128 密钥。"
                     "请打开机器人编辑，从云端拉取 AES 密钥。")
            self._log(f"❌ [{robot.name}] {msg}", "error")
            self._set_error(robot_id, msg, connection_gen)
        except AesKeyRejectedError as e:
            msg = _t("AES 密钥不匹配（机器人重置/重置 SN 后会重新分配）。"
                     "请重新从云端拉取。详情：{err}", err=e)
            self._log(f"❌ [{robot.name}] {msg}", "error")
            self._set_error(robot_id, msg, connection_gen)
        except LocalSignalingPortError as e:
            msg = _t("无法连接机器人 9991/8081 端口，请检查电源 / 网络（{err}）", err=e)
            self._log(f"❌ [{robot.name}] {msg}", "error")
            self._set_error(robot_id, msg, connection_gen)
        except RobotBusyError:
            msg = _t("机器人已被其它客户端占用（手机 APP 等），请断开后重试")
            self._log(f"❌ [{robot.name}] {msg}", "error")
            self._set_error(robot_id, msg, connection_gen)
        except (NoSdpAnswerError, DataChannelTimeoutError) as e:
            msg = _t("握手超时，机器人可能掉线：{err}", err=e)
            self._log(f"❌ [{robot.name}] {msg}", "error")
            self._set_error(robot_id, msg, connection_gen)
        except ConnectionError as e:
            # 库返回的明确连接错误（旧 API / 兜底）
            self._log(f"❌ [{robot.name}] {e}", "error")
            self._set_error(robot_id, str(e), connection_gen)
        except ValueError as e:
            self._log(f"❌ [{robot.name}] 配置错误：{e}", "error")
            self._set_error(robot_id, str(e), connection_gen)
        except Exception as e:
            logger.exception("[%s] 连接异常详情", robot.name)
            self._log(f"❌ [{robot.name}] 连接异常：{type(e).__name__}: {e}", "error")
            self._set_error(robot_id, _t("连接失败：{err}", err=e), connection_gen)

    def _set_error(self, robot_id: str, msg: str, connection_gen: Optional[int] = None):
        robot = self._robots.get(robot_id)
        if connection_gen is not None and self._connection_gen.get(robot_id, 0) != connection_gen:
            return
        if robot:
            robot.status    = STATUS_ERROR
            robot.error_msg = msg
            self._drop_avoidance_session(robot)
        self.robot_status_changed.emit(robot_id, STATUS_ERROR, msg)
        if (robot_id in self._lidar_sessions or robot_id in self._lidar_starting
                or robot_id in self._lidar_stopping):
            asyncio.ensure_future(self._stop_robot_sensor_sessions_async(robot_id))

    async def _setup_go2_monitoring(self, robot_id: str):
        robot = self._robots.get(robot_id)
        if not robot or not robot.conn:
            return

        def _on_low_state(message):
            try:
                data = message.get("data", {})
                bms  = data.get("bms_state", {})
                soc  = bms.get("soc")
                if soc is not None:
                    # 修复P2：处理不同格式的电池值（int/float/str）
                    if isinstance(soc, (int, float)):
                        robot.battery = int(soc)
                    elif isinstance(soc, str) and soc.isdigit():
                        robot.battery = int(soc)
                    else:
                        logger.warning("[%s] 未知电池格式: %s (type=%s)",
                                      robot.name, soc, type(soc))
                        return
                    self.robot_battery_updated.emit(robot_id, robot.battery)
                    logger.debug("[%s] 电量=%d%%", robot.name, robot.battery)
            except Exception as e:
                logger.debug("LOW_STATE 解析错误：%s", e)

        try:
            robot.conn.datachannel.pub_sub.subscribe(
                RTC_TOPIC["LOW_STATE"], _on_low_state)
            logger.info("[%s] 已订阅 LOW_STATE", robot.name)
        except Exception as e:
            logger.warning("[%s] 订阅 LOW_STATE 失败: %s", robot.name, e)

    async def _setup_g1_monitoring(self, robot_id: str):
        """G1 电量监控：订阅 rt/lf/bmsstate，data.soc 直接就是百分比（不像 Go2 还要再
        解一层 bms_state）。抓包实测 soc=60 对应 60%。"""
        robot = self._robots.get(robot_id)
        if not robot or not robot.conn:
            return

        def _on_bms_state(message):
            try:
                data = message.get("data", {})
                soc  = data.get("soc")
                if soc is not None:
                    if isinstance(soc, (int, float)):
                        robot.battery = int(soc)
                    elif isinstance(soc, str) and soc.isdigit():
                        robot.battery = int(soc)
                    else:
                        logger.warning("[%s] 未知电池格式: %s (type=%s)",
                                      robot.name, soc, type(soc))
                        return
                    self.robot_battery_updated.emit(robot_id, robot.battery)
                    logger.debug("[%s] 电量=%d%%", robot.name, robot.battery)
            except Exception as e:
                logger.debug("BMS_STATE 解析错误：%s", e)

        topic = RTC_TOPIC.get("LF_BMS_STATE", "rt/lf/bmsstate")
        try:
            robot.conn.datachannel.pub_sub.subscribe(topic, _on_bms_state)
            logger.info("[%s] 已订阅 G1 bmsstate", robot.name)
        except Exception as e:
            logger.warning("[%s] 订阅 bmsstate 失败: %s", robot.name, e)

    async def _connection_watchdog(self, robot_id: str, gen: int):
        await asyncio.sleep(5)
        while robot_id in self._robots:
            # 代际检查：如果有新的看门狗产生，旧的自动退出
            if self._watchdog_gen.get(robot_id) != gen:
                logger.debug("[watchdog] robot_id=%s gen=%d 已过期，退出",
                             robot_id, gen)
                return

            robot = self._robots.get(robot_id)
            if not robot:
                break

            if robot.status == STATUS_CONNECTED and robot.conn:
                try:
                    pc = robot.conn.pc
                    if pc and pc.connectionState in ("disconnected", "failed", "closed"):
                        msg = f"WebRTC 连接中断（{pc.connectionState}）"
                        self._log(f"⚠️ [{robot.name}] {msg}，启动自动重连…", "warning")
                        robot.status    = STATUS_RECONNECTING
                        robot.error_msg = msg
                        self._drop_avoidance_session(robot)
                        self.robot_status_changed.emit(
                            robot_id, STATUS_RECONNECTING, msg)
                        await self._attempt_reconnect(robot_id)
                        return
                except Exception as e:
                    logger.debug("[%s] watchdog 检查异常: %s", robot.name, e)

            await asyncio.sleep(5)

    async def _attempt_reconnect(self, robot_id: str, max_attempts: int = 3, connection_gen=None):
        robot = self._robots.get(robot_id)
        if not robot:
            return
        if connection_gen is None:
            connection_gen = self._connection_gen.get(robot_id, 0)

        def current():
            return (self._robots.get(robot_id) is robot
                    and self._connection_gen.get(robot_id, 0) == connection_gen)

        if not current():
            return
        self._drop_avoidance_session(robot)
        await self._stop_robot_sensor_sessions_async(robot_id)
        await self._cancel_precision_move_async(robot_id)

        for attempt in range(1, max_attempts + 1):
            if not current():
                return

            msg = f"重连中 ({attempt}/{max_attempts})…"
            self._log(f"🔄 [{robot.name}] {msg}", "info")
            robot.status    = STATUS_RECONNECTING
            robot.error_msg = msg
            self.robot_status_changed.emit(robot_id, STATUS_RECONNECTING, msg)

            try:
                if not robot.ip and robot.sn:
                    scanned = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: _do_multicast_scan(2.0))
                    if not current():
                        return
                    if robot.sn in scanned:
                        new_ip = scanned[robot.sn]
                        logger.info("[%s] 重扫到新 IP=%s", robot.name, new_ip)
                        robot.ip   = new_ip
                        robot.conn = None
                        # 持久化新 IP（ConfigManager 由外部持有，这里仅更新内存）
                        if hasattr(self, '_config') and self._config:
                            self._config.save_robot(
                                name=robot.name,
                                robot_type=robot.robot_type,
                                ip=new_ip,
                                sn=robot.sn
                            )

                if robot.conn:
                    # 如果底层 PC 已彻底关闭，直接创建新连接（不能 reconnect 死连接）
                    pc_state = None
                    try:
                        pc = robot.conn.pc
                        pc_state = pc.connectionState if pc else None
                    except Exception:
                        pass
                    if pc_state in ("failed", "closed"):
                        logger.info("[%s] 旧连接已死（%s），创建新连接", robot.name, pc_state)
                        try:
                            await robot.conn.disconnect()
                        except Exception:
                            pass
                        if not current():
                            return
                        robot.conn = None
                        await self._connect_robot(robot_id)
                        # _connect_robot 内部处理了异常，检查结果决定是否重试
                        if robot.status == STATUS_CONNECTED:
                            return
                        raise ConnectionError("新建连接失败")
                    # Bug4 修复：不用 wait_for，直接 await 避免 Future cancelled 问题
                    conn = robot.conn
                    await conn.reconnect()
                    if not current() or robot.conn is not conn:
                        return
                    # The SDK has a new session behind the very same Python
                    # object. Revoke old inputs BEFORE advertising it online.
                    self._motion.transition(robot_id, conn, "idle", _t("连接已变化"))
                else:
                    await self._connect_robot(robot_id)
                    if robot.status == STATUS_CONNECTED:
                        return
                    raise ConnectionError("新建连接失败")

                robot.status    = STATUS_CONNECTED
                robot.error_msg = ""
                self._start_avoidance_session(robot)
                self._log(f"✅ [{robot.name}] 重连成功")
                self.robot_status_changed.emit(robot_id, STATUS_CONNECTED, "")

                if robot.is_go2:
                    await self._setup_go2_monitoring(robot_id)
                elif robot.is_g1:
                    await self._setup_g1_monitoring(robot_id)
                gen = self._watchdog_gen.get(robot_id, 0) + 1
                self._watchdog_gen[robot_id] = gen
                asyncio.ensure_future(self._connection_watchdog(robot_id, gen))
                return

            except Exception as e:
                logger.warning("[%s] 重连第 %d 次失败: %s", robot.name, attempt, e)
                await asyncio.sleep(3)

        msg = f"重连 {max_attempts} 次均失败，请检查设备是否在线"
        self._log(f"❌ [{robot.name}] {msg}", "error")
        self._set_error(robot_id, msg, connection_gen)

    # ─────────────── 指令实现 ───────────────
    # ⚠️ 核心规则：
    #   - 每个机器人独立构建 options dict（不共享对象）。
    #   - 使用 asyncio.gather(return_exceptions=True) 并发发送。

    async def _send_sport_cmd_async(self, robot_ids, api_id, parameter, *, tickets, orders):
        """Ordinary manual sport requests, with per-device submit/ack/follow-up ordering."""
        cmd_name = next((k for k, v in SPORT_CMD.items() if v == api_id), str(api_id))

        async def send(rid):
            ticket = tickets.get(rid)
            robot = self._robots.get(rid)
            if (ticket is None or not self._ticket_current(ticket) or robot is None or not robot.is_go2
                    or robot.status != STATUS_CONNECTED or robot.conn is not ticket.connection):
                return
            intent = (("manual_sport", rid), orders[rid])
            def guarded(emit, *, ordered=True):
                return self._motion.dispatch(self._dispatch_set(ticket), self._motion_conn, emit,
                                             intent=intent if ordered else None)

            if rid in self._relative_position_hold_robots.get("manual", ()) or rid in self._precision_move_tasks:
                guarded(lambda: self.command_result.emit(rid, False, _t("其他控制任务正在执行，请先停止")))
                return

            pub = ticket.connection.datachannel.pub_sub
            options = {"api_id": api_id}
            if parameter:
                options["parameter"] = dict(parameter)
            try:
                # Preserve *explicit* dance/event requests. Only competing
                # manual postures coalesce before send; old replies never arm recovery.
                response = await _guarded_sport_request(
                    lambda: pub.publish_request_new(topic=RTC_TOPIC["SPORT_MOD"], options=options),
                    lambda emit: guarded(emit, ordered=api_id in self._ORDERED_MANUAL_POSTURES))
                if response is _SPORT_SUPERSEDED:
                    return
                code = _sport_ack_code(response)
                if code is None:
                    raise ValueError(_t("无有效 SDK 状态码"))
                if code != 0:
                    raise RuntimeError(_t("机器人返回错误码 {code}", code=code))
            except Exception as exc:
                if guarded(lambda: self.command_result.emit(rid, False, str(exc))):
                    self._log(f"❌ [{robot.name}] 指令 [{cmd_name}] 失败：{exc}", "error")
                return

            def accepted():
                if api_id in self._POSTURE_BREAK_CMDS:
                    robot.needs_recovery = True
                elif api_id == SPORT_CMD["RecoveryStand"]:
                    robot.needs_recovery = False
                self.command_result.emit(rid, True, "")

            if not guarded(accepted):
                return
            if api_id in (SPORT_CMD["StandUp"], SPORT_CMD["BalanceStand"]):
                async def recover():
                    await asyncio.sleep(1.5)
                    await self._send_sport_cmd_async([rid], SPORT_CMD["RecoveryStand"], None,
                                                     tickets={rid:ticket}, orders={rid:orders[rid]})
                self._submit(recover())  # this robot need not wait for a peer's acknowledgement

        await asyncio.gather(*(send(rid) for rid in robot_ids))

    async def _send_sport_cmd_ff_async(self, robot_ids: List[str], api_id: int,
                                       parameter: Optional[dict], *, tickets=None, stopping=False,
                                       require_open=False):
        """Return locally submitted IDs, not device ACKs. Recovery requires a known-open channel to enable drive."""
        if tickets is None:
            tickets = self.capture_motion_context(robot_ids)
        allowed = set(self._motion_targets(tickets, stopping=stopping))
        robot_ids = [rid for rid in robot_ids if rid in allowed]
        cmd_name = next((k for k, v in SPORT_CMD.items() if v == api_id),
                        str(api_id))
        submitted = set()
        sent_names = []
        for robot_id in robot_ids:
            robot = self._robots.get(robot_id)
            if not robot or not robot.is_go2:
                continue
            if robot.status != STATUS_CONNECTED or not robot.conn:
                continue
            if (robot_id in self._precision_move_tasks or
                    (not stopping and robot_id in self._relative_position_hold_robots.get("manual", ()))):
                continue
            # 构建与 publish_request_new 相同格式的 payload
            import random as _rnd
            generated_id = int(time.time() * 1000) % 2147483648 + _rnd.randint(0, 1000)
            request_payload = {
                "header": {"identity": {"id": generated_id, "api_id": api_id}},
                "parameter": ""
            }
            if parameter:
                request_payload["parameter"] = json.dumps(parameter) if not isinstance(parameter, str) else parameter
            ticket = tickets[robot_id]

            def publish():
                pub = ticket.connection.datachannel.pub_sub
                # The bundled SDK returns None even when a closed channel silently
                # drops the packet. Unknown/closed cannot satisfy a drive prerequisite.
                channel = getattr(pub, "channel", None)
                check_open = require_open or (api_id == SPORT_CMD["RecoveryStand"] and channel is not None)
                if check_open and getattr(channel, "readyState", None) != "open":
                    raise RuntimeError("recovery channel is not open")
                receipt = pub.publish_without_callback(
                    RTC_TOPIC["SPORT_MOD"], request_payload, DATA_CHANNEL_TYPE["REQUEST"])
                if receipt is False or (check_open and getattr(channel, "readyState", None) != "open"):
                    raise RuntimeError("local motion submission not accepted")
                if not self._ticket_current(ticket, stopping=stopping):
                    return
                submitted.add(robot_id)
                sent_names.append(robot.name)
                if api_id in self._POSTURE_BREAK_CMDS:
                    robot.needs_recovery = True
                elif api_id == SPORT_CMD["RecoveryStand"] and check_open:
                    robot.needs_recovery = False  # local request sent, NOT observed standing
            try:
                self._motion.dispatch(self._dispatch_set(ticket), self._motion_conn, publish, stopping=stopping)
            except Exception as e:
                logger.warning("[%s] fire-and-forget 发送失败: %s", robot.name, e)

        if api_id in (SPORT_CMD["StandUp"], SPORT_CMD["BalanceStand"]) and sent_names:
            async def _auto_recover_ff():
                await asyncio.sleep(1.5)
                logger.info("后台接力(ff): 准备为 StandUp 发送 RecoveryStand...")
                await self._send_sport_cmd_ff_async(submitted, SPORT_CMD["RecoveryStand"], None, tickets=tickets)
            self._submit(_auto_recover_ff())
        if sent_names:
            self._log(f"▶ 发送(ff) [{cmd_name}(api_id={api_id})] → "
                      f"{', '.join(sent_names)}")
        return frozenset(submitted)

    async def _emergency_stop_go2_async(self, robot_ids: List[str], *, stop_context=None):
    #Go2 急停：零摇杆 + StopMove + Damp（req，priority=1 插队）。安全，无需二次确认。
 
        payload = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "keys": 0}
        names = []
        tasks = []

        await asyncio.gather(
            *(self._stop_relative_position_holds_for_robot(rid)
              for rid in robot_ids),
            *(self._cancel_precision_move_async(rid) for rid in robot_ids),
        )
        if stop_context is not None:
            robot_ids = self._motion_targets(stop_context, stopping=True)
        for robot_id in robot_ids:
            robot = self._robots.get(robot_id)
            if not robot or not robot.is_go2 or robot.status != STATUS_CONNECTED or not robot.conn:
                continue
            try:
                robot.conn.datachannel.pub_sub.publish_without_callback(
                    RTC_TOPIC["WIRELESS_CONTROLLER"], payload)
            except Exception as e:
                logger.debug("[%s] 紧急停止摇杆失败: %s", robot.name, e)

            pub = robot.conn.datachannel.pub_sub
            # publish_request_new 会 await 机器人的响应，一旦机器人没回（离线、
            # 队列堵塞……）会一直挂着——急停这种最高优先级的操作绝不能被这个卡住，
            # 所以包一层超时，超时也当成"这条没发成功"处理，不影响其它机器人。
            tasks.append(asyncio.wait_for(
                pub.publish_request_new(
                    RTC_TOPIC["SPORT_MOD"],
                    {"api_id": SPORT_CMD["StopMove"], "priority": 1}),
                timeout=2.0))
            tasks.append(asyncio.wait_for(
                pub.publish_request_new(
                    RTC_TOPIC["SPORT_MOD"],
                    {"api_id": SPORT_CMD["Damp"], "priority": 1}),
                timeout=2.0))
            names.append(robot.name)

        if names:
            self._log(f"🚨 Go2 紧急停止 → {', '.join(names)}")

        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger.warning("Go2 紧急停止指令下发失败: %s", result)

    async def _emergency_stop_g1_async(self, robot_ids: List[str], *, stop_context=None):
        """G1 急停：切阻尼（api_id=7101, data=1）——目前唯一抓包验证过的"降低电机出力"手段。

        ⚠️ **高风险，调用前上层（UI）必须让用户二次确认**：G1 是双足人形，阻尼会让腿部
        立刻卸力，如果这时候正在走跑(fsm_id=801)，站不住直接摔倒——这和 Go2 完全不是
        一个风险量级（Go2 四足，阻尼后自然趴下更稳）。抓包时没能测出官方在"走跑过程中"
        点急停会发生什么（每次都是先手动切回阻尼再蹲下），这里是"唯一已知的降力手段"，
        不是"验证过安全"的手段。这个函数故意和 Go2 分开、不合并成一个统一急停入口，就是
        为了逼上层调用方必须显式决定"这次要不要对 G1 也执行"。
        """
        payload = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "keys": 0}
        names = []
        tasks = []

        if stop_context is not None:
            robot_ids = self._motion_targets(stop_context, stopping=True)
        for robot_id in robot_ids:
            robot = self._robots.get(robot_id)
            if not robot or not robot.is_g1 or robot.status != STATUS_CONNECTED or not robot.conn:
                continue
            try:
                robot.conn.datachannel.pub_sub.publish_without_callback(
                    RTC_TOPIC["WIRELESS_CONTROLLER"], payload)
            except Exception as e:
                logger.debug("[%s] 紧急停止摇杆失败: %s", robot.name, e)

            tasks.append(asyncio.wait_for(
                robot.conn.datachannel.pub_sub.publish_request_new(
                    "rt/api/sport/request", {"api_id": 7101, "parameter": {"data": 1}}),
                timeout=2.0))
            names.append(robot.name)

        if names:
            self._log(f"🚨 G1 紧急停止（切阻尼，未验证安全性）→ {', '.join(names)}")

        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger.warning("G1 紧急停止指令下发失败: %s", result)

    async def _stop_go2_actions_async(self, robot_ids: List[str], *, stop_context=None):
        """用正常模式切换打断舞蹈，再恢复站立。"""
        go2_robots = []
        for rid in robot_ids:
            r = self._robots.get(rid)
            if r and r.is_go2 and r.status == STATUS_CONNECTED and r.conn:
                go2_robots.append(r)
        if not go2_robots:
            return

        if set(robot_ids).intersection(self._relative_position_hold_robots.get("manual", ())):
            await self._stop_relative_position_hold_async("manual")
            self.relative_position_failed.emit("manual", _t("已停止移动"))

        if stop_context is not None:
            go2_robots = [r for r in go2_robots if r.id in self._motion_targets(stop_context, stopping=True)]
        names = [r.name for r in go2_robots]
        self._log(f"停止动作 → {', '.join(names)}")

        await asyncio.gather(*(self._cancel_precision_move_async(r.id) for r in go2_robots))
        go2_robots = [r for r in go2_robots
                      if self._robots.get(r.id) is r and r.conn and r.status == STATUS_CONNECTED
                      and (stop_context is None or r.id in self._motion_targets(stop_context, stopping=True))]

        zero = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "keys": 0}
        for r in go2_robots:
            try:
                r.conn.datachannel.pub_sub.publish_without_callback(
                    RTC_TOPIC["WIRELESS_CONTROLLER"], zero)
            except Exception as e:
                logger.debug("[%s] 停止动作时摇杆归零失败: %s", r.name, e)

        go2_ids = [r.id for r in go2_robots]
        await self._send_sport_cmd_ff_async(go2_ids, SPORT_CMD["StopMove"], None,
                                            tickets=stop_context, stopping=True)

        # The mode reset also has to respect a newer emergency-stop or reconnect.
        async def reset_mode(rid, pub):
            if stop_context is not None and not self._motion.matches(
                    stop_context[rid], self._motion_conn(rid), allow_stopping=True):
                return
            await self._await_robot(pub.publish_request_new(
                RTC_TOPIC["MOTION_SWITCHER"], {"api_id": 1002, "parameter": {"name": "normal"}}), 2.0)
        mode_tasks = [reset_mode(r.id, r.conn.datachannel.pub_sub) for r in go2_robots]
        results = await asyncio.gather(*mode_tasks, return_exceptions=True)
        for r, result in zip(go2_robots, results):
            if isinstance(result, Exception):
                logger.warning("[%s] 停止动作时切 normal 失败: %s", r.name, result)

        await asyncio.sleep(0.3)
        await self._send_sport_cmd_ff_async(go2_ids, SPORT_CMD["RecoveryStand"], None,
                                            tickets=stop_context, stopping=True)

    @staticmethod
    def _send_precision_command(pub, api_id: int, parameter=None):
        pub.publish_without_callback(
            RTC_TOPIC["SPORT_MOD"],
            {
                "header": {"identity": {
                    "id": next(_precision_request_ids), "api_id": api_id,
                }, "policy": {"priority": 0, "noreply": True}},
                "parameter": json.dumps(parameter) if parameter is not None else "",
                "binary": [],
            },
        )

    async def _run_precision_move(self, robot_id: str, distance_m: float, angle_deg: float,
                                  lateral_m: float = 0, speed_mps: Optional[float] = None, *, expected=None, intent=None):
        if (type(distance_m) not in (int, float) or not abs(distance_m) <= PRECISION_MAX_DISTANCE_M
                or type(lateral_m) not in (int, float) or not abs(lateral_m) <= PRECISION_MAX_DISTANCE_M
                or type(angle_deg) not in (int, float) or not -PRECISION_MAX_ANGLE_DEG <= angle_deg <= PRECISION_MAX_ANGLE_DEG
                or (distance_m == 0 and lateral_m == 0 and angle_deg == 0)
                or (speed_mps is not None and
                    (type(speed_mps) not in (int, float)
                     or not PRECISION_MIN_SPEED_MPS <= speed_mps <= PRECISION_MAX_SPEED_MPS))):
            raise ValueError(_t("精细移动参数超出范围"))
        if speed_mps is None:
            speed_mps = PRECISION_MAX_SPEED_MPS
        robot = self._robots.get(robot_id)
        if not robot or not robot.is_go2:
            raise RuntimeError(_t("精细移动仅支持 Go2"))
        if robot.status != STATUS_CONNECTED or not robot.conn:
            raise RuntimeError(_t("未连接"))
        if robot_id in self._precision_move_tasks:
            raise RuntimeError(_t("该机器人已有精细移动在执行"))
        if robot_id in self._relative_position_hold_robots.get("manual", ()):
            raise RuntimeError(_t("设备已参与其他相对位置保持"))

        conn = robot.conn
        pub = conn.datachannel.pub_sub
        if pub.channel.readyState != "open":
            raise RuntimeError(_t("未连接"))
        topic = RTC_TOPIC["LF_SPORT_MOD_STATE"]
        loop = asyncio.get_running_loop()
        telemetry = asyncio.Queue(maxsize=1)

        def on_pose(message):
            try:
                pose = read_pose(message)
            except (KeyError, TypeError, ValueError, IndexError, OverflowError):
                return
            if telemetry.full():
                telemetry.get_nowait()
            telemetry.put_nowait((loop.time(), pose))

        status = self.motion_status(robot_id)
        if status.owner == "stopping":
            raise RuntimeError(_t("控制任务正在停止"))
        # Choreography deliberately pauses follower correction during a scripted
        # precision step. Keep that parent's lease; do not evict the entire formation.
        nested = self._inside_playback(expected) or (
            status.owner == "choreography" and robot_id in self._relative_position_hold_robots.get("choreography", ()))
        expected = expected if expected is not None else self.capture_motion_context([robot_id])
        claimed = expected if nested else self._motion.claim(expected, self._motion_conn, "precision")
        if not claimed or not self.motion_context_current(claimed):
            raise RuntimeError(_t("控制任务已取消或连接已变化"))
        ticket = claimed[robot_id]
        if intent is None:
            intent = self._motion.intent(("precision", robot_id))
        self._precision_intents[robot_id] = intent
        self._precision_connections[robot_id] = conn
        self._precision_move_tasks[robot_id] = asyncio.current_task()
        logger.info("[%s] 精细移动目标 前后=%.2f m 横向=%.2f m 转角=%.1f° 平移限速=%.2f m/s",
                    robot.name, distance_m, lateral_m, angle_deg, speed_mps)
        motion_started = False
        end_reason = _t("精细移动已结束")
        try:
            self._add_shared_topic_callback(pub, topic, on_pose)
            controller = None
            previous_pose = None
            last_phase = None
            last_command = -math.inf
            duration_limit = 12 + math.hypot(distance_m, lateral_m) / 0.08 + abs(math.radians(angle_deg)) / 0.12
            deadline = loop.time() + duration_limit
            while loop.time() < deadline:
                try:
                    stamp, pose = await self._await_robot(
                        telemetry.get(), _PRECISION_TELEMETRY_TIMEOUT if motion_started else 2.5,
                    )
                except asyncio.TimeoutError as error:
                    raise RuntimeError(_t("精细移动缺少有效的机器人位姿反馈")) from error
                if (not self._motion.matches(ticket, self._motion_conn(robot_id))
                        or self._motion.intent(("precision", robot_id)) != intent
                        or robot.conn is not conn or self._robots.get(robot_id) is not robot
                        or robot.status != STATUS_CONNECTED or pub.channel.readyState != "open"):
                    raise RuntimeError(_t("未连接"))
                now = loop.time()
                if now - stamp > _PRECISION_TELEMETRY_TIMEOUT:
                    raise RuntimeError(_t("精细移动缺少有效的机器人位姿反馈"))
                if not motion_started:
                    motion_started = True
                    pub.publish_without_callback(RTC_TOPIC["WIRELESS_CONTROLLER"],
                                                 {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "keys": 0})
                    self._send_precision_command(pub, SPORT_CMD["StopMove"], {})
                    if robot.needs_recovery:
                        self._send_precision_command(pub, SPORT_CMD["RecoveryStand"], {})
                        await asyncio.sleep(0.6)
                        if not self._motion.matches(ticket, self._motion_conn(robot_id)):
                            raise RuntimeError(_t("控制任务已取消或连接已变化"))
                        robot.needs_recovery = False
                    previous_pose = pose
                    continue
                if controller is None:
                    dx, dy = pose[0] - previous_pose[0], pose[1] - previous_pose[1]
                    dyaw = math.remainder(pose[2] - previous_pose[2], math.tau)
                    previous_pose = pose
                    if math.hypot(dx, dy) > 0.02 or abs(dyaw) > math.radians(1):
                        continue
                    controller = PrecisionMotion(distance_m, angle_deg, pose, lateral_m, speed_mps)
                command = controller.update(pose)
                if command is None:
                    return
                (vx, vy, yaw_speed), phase, remaining = command
                if (phase != last_phase
                        or remaining < best_remaining - _precision_progress_threshold(best_remaining)):
                    last_phase, best_remaining, last_progress = phase, remaining, now
                elif now - last_progress > 4:
                    logger.warning("[%s] 精细移动停滞 phase=%s remaining=%.3f best=%.3f command=(%.3f, %.3f, %.3f)",
                                   robot.name, phase, remaining, best_remaining, vx, vy, yaw_speed)
                    raise RuntimeError(_t("精细移动未检测到进展"))
                if now - last_command >= 0.05:
                    if not self._motion.dispatch(self._dispatch_set(ticket), self._motion_conn, lambda:
                            self._send_precision_command(pub, SPORT_CMD["Move"], {"x": vx, "y": vy, "z": yaw_speed}),
                            intent=(("precision", robot_id), intent)):
                        raise RuntimeError(_t("控制任务已取消或连接已变化"))
                    last_command = now
            raise RuntimeError(_t("精细移动超时"))
        except asyncio.CancelledError:
            end_reason = _t("精细移动已取消")
            raise
        except Exception as exc:
            end_reason = str(exc)
            raise
        finally:
            owned = self._precision_move_tasks.get(robot_id) is asyncio.current_task()
            if owned:
                self._precision_move_tasks.pop(robot_id, None)
                self._precision_connections.pop(robot_id, None)
                self._precision_intents.pop(robot_id, None)
            try:
                if owned and motion_started and pub.channel.readyState == "open" and self._may_cleanup_motion(ticket):
                    self._send_precision_command(pub, SPORT_CMD["StopMove"], {})
            finally:
                self._remove_shared_topic_callback(pub, topic, on_pose)
                if owned and not nested:
                    self._finish_motion_ticket(ticket, end_reason)

    async def _cancel_precision_move_async(self, robot_id: str, *, connection=None, through=None):
        if through is not None and self._precision_intents.get(robot_id, math.inf) > through:
            return
        if connection is None or self._precision_connections.get(robot_id) is connection:
            await self._cancel_task(self._precision_move_tasks.get(robot_id))

    @staticmethod
    async def _cancel_task(task):
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _send_joystick_async(self, robot_ids: List[str],
                                   lx: float, ly: float, rx: float, ry: float, *, tickets=None, stopping=False):
        if tickets is None:
            tickets = self.capture_motion_context(robot_ids)
        robot_ids = self._motion_targets(tickets, stopping=stopping)
        reserved = self._relative_position_hold_robots.get("manual", ())
        robot_ids = [rid for rid in robot_ids if rid not in self._precision_move_tasks and rid not in reserved]
        is_moving = (abs(lx) > 0.01 or abs(ly) > 0.01 or abs(rx) > 0.01)
        # 如果有 Go2 需要恢复行走姿态，先批量发 RecoveryStand
        if is_moving:
            recovery_targets = []
            for robot_id in robot_ids:
                robot = self._robots.get(robot_id)
                if (robot and robot.is_go2 and robot.needs_recovery
                        and robot.status == STATUS_CONNECTED and robot.conn):
                    recovery_targets.append(robot)
            if recovery_targets:
                names_to_recover = [r.name for r in recovery_targets]
                ids_to_recover = [r.id for r in recovery_targets]
                logger.info("摇杆触发自动 RecoveryStand -> %s", ", ".join(names_to_recover))
                # 使用标准的 ff_async 通道，确保发包格式和底层调用与 UI 一致
                submitted = await self._send_sport_cmd_ff_async(
                    ids_to_recover, SPORT_CMD["RecoveryStand"], None, tickets=tickets, require_open=True)
                rejected = set(ids_to_recover) - submitted
                # A later change to posture/connection is not a receipt for this
                # sample. Keep peers independent, but never re-add a rejected ID.
                robot_ids = [rid for rid in robot_ids if rid not in rejected]
                for rid in rejected:
                    self._motion.dispatch(self._dispatch_set(tickets[rid]), self._motion_conn,
                        lambda rid=rid: self.command_result.emit(
                            rid, False, _t("恢复站立未提交，已忽略本次摇杆输入")))
                ready_at = time.monotonic() + 0.6
                for rid in submitted:
                    t = tickets[rid]
                    self._joystick_ready_at[rid] = (t.generation, t.connection, ready_at)

            # All newer non-zero samples in this episode share the same delay;
            # a zero or a stop is immediate and makes pending drives obsolete.
            deadline = time.monotonic()
            for rid in robot_ids:
                dwell = self._joystick_ready_at.get(rid)
                if dwell and dwell[0] == tickets[rid].generation and dwell[1] is tickets[rid].connection:
                    deadline = max(deadline, dwell[2])
            delay = deadline - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

        payload = {"lx": lx, "ly": ly, "rx": rx, "ry": ry, "keys": 0}
        for robot_id in robot_ids:
            if not self._ticket_current(tickets[robot_id], stopping=stopping):
                continue
            if (robot_id in self._precision_move_tasks or
                    robot_id in self._relative_position_hold_robots.get("manual", ())):
                continue
            robot = self._robots.get(robot_id)
            if not robot or robot.status != STATUS_CONNECTED or not robot.conn:
                continue
            # This includes a newly accepted posture during the dwell. A tiny
            # or fourth-axis input is not an all-zero release packet.
            if robot.is_go2 and robot.needs_recovery and any((lx, ly, rx, ry)):
                continue
            try:
                if not self._motion.dispatch(self._dispatch_set(tickets[robot_id]), self._motion_conn, lambda:
                        robot.conn.datachannel.pub_sub.publish_without_callback(RTC_TOPIC["WIRELESS_CONTROLLER"], payload),
                        stopping=stopping):
                    continue
                if self.motion_status(robot_id).owner in ("idle", "manual"):
                    self._motion.note(tickets[robot_id], robot.conn, "manual" if is_moving else "idle",
                                      "" if is_moving else _t("摇杆已归零"))
            except Exception as e:
                logger.debug("摇杆发送失败 [%s]: %s", robot.name, e)

    async def _send_g1_arm_action_async(self, robot_ids: List[str], action_data: int, *, tickets=None):
        tickets = tickets if tickets is not None else self.capture_motion_context(robot_ids)
        robot_ids = self._motion_targets(tickets)
        action_label = next((l for d, l in G1_ARM_ACTIONS if d == action_data),
                            str(action_data))
        valid_ids = []
        valid_names = []
        tasks = []

        for robot_id in robot_ids:
            robot = self._robots.get(robot_id)
            if not robot or not robot.is_g1:
                continue
            if robot.status != STATUS_CONNECTED or not robot.conn:
                self._log(f"⚠️ [{robot.name}] 未连接，跳过 G1 手臂动作", "warning")
                self.command_result.emit(robot_id, False, f"未连接（{robot.status}）")
                continue
            async def send(rid=robot_id, pub=robot.conn.datachannel.pub_sub):
                if not self._ticket_current(tickets[rid]):
                    raise RuntimeError(_t("控制任务已取消或连接已变化"))
                return await pub.publish_request_new(
                "rt/api/arm/request",
                {"api_id": 7106, "parameter": {"data": action_data}})
            tasks.append(send())
            valid_ids.append(robot_id)
            valid_names.append(robot.name)

        if not tasks:
            return

        self._log(f"▶ G1 手臂动作 [{action_label}({action_data})] → "
                  f"{', '.join(valid_names)}")
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for robot_id, name, result in zip(valid_ids, valid_names, results):
            if not self._ticket_current(tickets[robot_id]):
                continue
            if isinstance(result, Exception):
                self._log(f"❌ [{name}] G1 动作失败：{result}", "error")
                self.command_result.emit(robot_id, False, str(result))
            else:
                logger.info("[%s] G1 动作 [%s] 成功", name, action_label)
                self.command_result.emit(robot_id, True, "")

    async def _send_g1_switch_mode_async(self, robot_ids: List[str], mode_data: int, *, tickets=None):
        tickets = tickets if tickets is not None else self.capture_motion_context(robot_ids)
        robot_ids = self._motion_targets(tickets)
        mode_label = next((l for c, l in G1_MOVE_MODES if c == mode_data),
                          str(mode_data))
        valid_ids = []
        valid_names = []
        tasks = []

        for robot_id in robot_ids:
            robot = self._robots.get(robot_id)
            if not robot or not robot.is_g1:
                continue
            if robot.status != STATUS_CONNECTED or not robot.conn:
                continue
            async def send(rid=robot_id, pub=robot.conn.datachannel.pub_sub):
                if not self._ticket_current(tickets[rid]):
                    raise RuntimeError(_t("控制任务已取消或连接已变化"))
                return await pub.publish_request_new(
                "rt/api/sport/request",
                {"api_id": 7101, "parameter": {"data": mode_data}})
            tasks.append(send())
            valid_ids.append(robot_id)
            valid_names.append(robot.name)

        if not tasks:
            return

        self._log(f"▶ G1 切换模式 [{mode_label}({mode_data})] → "
                  f"{', '.join(valid_names)}")
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for robot_id, name, result in zip(valid_ids, valid_names, results):
            if not self._ticket_current(tickets[robot_id]):
                continue
            if isinstance(result, Exception):
                self._log(f"❌ [{name}] 模式切换失败：{result}", "error")
                self.command_result.emit(robot_id, False, str(result))
            else:
                logger.info("[%s] G1 模式切换 [%s] 成功", name, mode_label)
                self.command_result.emit(robot_id, True, "")

    async def _send_go2_vui_async(self, robot_ids: List[str],
                                  api_id: int, parameter: dict):
        valid_ids = []
        valid_names = []
        tasks = []

        for robot_id in robot_ids:
            robot = self._robots.get(robot_id)
            if not robot or not robot.is_go2:
                continue
            if robot.status != STATUS_CONNECTED or not robot.conn:
                continue
            tasks.append(robot.conn.datachannel.pub_sub.publish_request_new(
                RTC_TOPIC["VUI"],
                {"api_id": api_id, "parameter": dict(parameter)}))
            valid_ids.append(robot_id)
            valid_names.append(robot.name)

        if not tasks:
            return

        self._log(f"▶ VUI api_id={api_id} {parameter} → {', '.join(valid_names)}")
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for robot_id, name, result in zip(valid_ids, valid_names, results):
            if isinstance(result, Exception):
                self._log(f"❌ [{name}] VUI 失败：{result}", "error")
                self.command_result.emit(robot_id, False, str(result))
            else:
                logger.info("[%s] VUI 成功", name)
                self.command_result.emit(robot_id, True, "")

    async def _send_go2_motion_mode_async(self, robot_ids: List[str], mode: str, *, tickets=None):
        tickets = tickets if tickets is not None else self.capture_motion_context(robot_ids)
        valid_ids = []
        valid_names = []
        tasks = []

        for robot_id in self._motion_targets(tickets):
            robot = self._robots.get(robot_id)
            if not robot or not robot.is_go2:
                continue
            async def switch(rid=robot_id, pub=robot.conn.datachannel.pub_sub):
                if (not self._ticket_current(tickets[rid])
                        or rid in self._precision_move_tasks
                        or rid in self._relative_position_hold_robots.get("manual", ())):
                    raise RuntimeError(_t("控制任务已取消或连接已变化"))
                return await pub.publish_request_new(
                    RTC_TOPIC["MOTION_SWITCHER"], {"api_id": 1001, "parameter": {"name": mode}})
            tasks.append(switch())
            valid_ids.append(robot_id)
            valid_names.append(robot.name)

        if not tasks:
            return

        self._log(f"▶ 切换运动模式 [{mode}] → {', '.join(valid_names)}")
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for robot_id, name, result in zip(valid_ids, valid_names, results):
            if not self._ticket_current(tickets[robot_id]):
                continue
            if isinstance(result, Exception):
                self._log(f"❌ [{name}] 运动模式切换失败：{result}", "error")
                self.command_result.emit(robot_id, False, str(result))
            else:
                logger.info("[%s] 运动模式切换 [%s] 成功", name, mode)
                self.command_result.emit(robot_id, True, "")

    # ── 音频控制（AudioHub）内部异步实现 ──

    @staticmethod
    async def _await_robot(awaitable, timeout: float):
        # Python 3.10/3.11 的 wait_for 在回包与取消同时到达时可能吞掉取消。
        task = asyncio.create_task(awaitable)
        try:
            done, _ = await asyncio.wait((task,), timeout=timeout)
            if not done:
                raise asyncio.TimeoutError
            return task.result()
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

    @staticmethod
    async def _request_audio_hub(pub_sub, api_id: int, parameter: dict):
        try:
            response = await RobotManager._await_robot(
                pub_sub.publish_request_new(
                    RTC_TOPIC["AUDIO_HUB_REQ"],
                    {"api_id": api_id, "parameter": json.dumps(parameter)},
                ),
                timeout=_AUDIO_REQUEST_TIMEOUT,
            )
        except asyncio.TimeoutError as e:
            raise RuntimeError(_t("等待机器人回复超时")) from e

        if not isinstance(response, dict):
            raise ValueError(_t("机器人返回了无效的音频响应"))
        envelope = response.get("data", response)
        code = get_nested_field(envelope, "header", "status", "code")
        if code is None:
            code = get_nested_field(response, "header", "status", "code")
        if code not in (None, 0, "0"):
            raise RuntimeError(_t("机器人返回错误码 {code}", code=code))
        return envelope.get("data", envelope) if isinstance(envelope, dict) else envelope

    @staticmethod
    def _audio_pub_sub(robot: Optional[RobotInfo]):
        if not robot or not robot.is_go2:
            raise ValueError(_t("非 Go2 机器人"))
        if robot.status != STATUS_CONNECTED or not robot.conn:
            raise RuntimeError(_t("未连接"))
        return robot.conn.datachannel.pub_sub

    @staticmethod
    def _parse_audio_list(items) -> list:
        if isinstance(items, (str, bytes, bytearray)):
            items = json.loads(items)
        if isinstance(items, dict):
            for key in ("audio_list", "music_list", "list"):
                if key in items:
                    value = items[key]
                    items = [] if value is None else value
                    break
        if not isinstance(items, list):
            raise ValueError(_t("机器人返回了无效的音频列表"))

        audio_list = []
        for item in items:
            if not isinstance(item, dict):
                continue
            audio_uuid = item.get("UNIQUE_ID") or item.get("unique_id") or item.get("uuid")
            if not isinstance(audio_uuid, str) or not audio_uuid.strip():
                continue
            name = item.get("CUSTOM_NAME") or item.get("file_name") or item.get("name")
            if not isinstance(name, str) or not name.strip():
                name = _t("未知")
            audio_list.append({"name": name, "uuid": audio_uuid})
        return audio_list

    async def _request_audio_list_async(self, pub_sub) -> list:
        items = await self._request_audio_hub(
            pub_sub, AUDIO_API["GET_AUDIO_LIST"], {})
        return self._parse_audio_list(items)

    async def _fetch_audio_list_async(self, robot_id: str, request_id: int = 0):
        robot = self._robots.get(robot_id)
        try:
            audio_list = await self._request_audio_list_async(self._audio_pub_sub(robot))
        except Exception as e:
            name = robot.name if robot else robot_id
            self._log(f"❌ [{name}] 获取音频列表失败：{e}", "error")
            self.audio_list_result.emit(robot_id, [], str(e) or type(e).__name__, request_id)
        else:
            logger.info("[%s] 音频列表：%d 首", robot.name, len(audio_list))
            self.audio_list_result.emit(robot_id, audio_list, "", request_id)

    async def _audio_hub_cmd_async(self, robot_ids: List[str],
                                   api_id: int, parameter: dict,
                                   label: str):
        """通用 AudioHub 指令发送。"""
        tasks = []
        valid_ids = []
        valid_names = []
        for robot_id in robot_ids:
            robot = self._robots.get(robot_id)
            if not robot or not robot.is_go2:
                continue
            if robot.status != STATUS_CONNECTED or not robot.conn:
                continue
            tasks.append(self._request_audio_hub(
                robot.conn.datachannel.pub_sub, api_id, parameter))
            valid_ids.append(robot_id)
            valid_names.append(robot.name)

        if not tasks:
            return

        self._log(f"♪ {label} → {', '.join(valid_names)}")
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for robot_id, name, result in zip(valid_ids, valid_names, results):
            if isinstance(result, Exception):
                self._log(f"❌ [{name}] {label}失败：{result}", "error")
                self.command_result.emit(robot_id, False, str(result))
            else:
                logger.info("[%s] %s 成功", name, label)
                self.command_result.emit(robot_id, True, "")

    async def _play_audio_async(self, robot_ids: List[str],
                                audio_uuid: str, audio_name: str):
        for robot_id in robot_ids:
            self._cancel_audio_playback(robot_id)
        await self._audio_hub_cmd_async(
            robot_ids, AUDIO_API["SELECT_START_PLAY"],
            {"unique_id": audio_uuid}, f"播放音频 [{audio_name}]")

    def _cancel_audio_playback(self, robot_id: str):
        task = self._audio_playback_tasks.pop(robot_id, None)
        if task is not None:
            task.cancel()

    async def _play_audio_until_finished_async(self, robot_id: str, audio_uuid: str, limit_ms: int = 0):
        robot = self._robots.get(robot_id)
        pub_sub = self._audio_pub_sub(robot)
        topic = RTC_TOPIC["AUDIO_HUB_PLAY_STATE"]
        states = asyncio.Queue()

        def on_state(message):
            data = message.get("data")
            if isinstance(data, (str, bytes)):
                try:
                    data = json.loads(data)
                except ValueError:
                    return
            if isinstance(data, dict) and isinstance(data.get("is_playing"), bool):
                states.put_nowait((data.get("current_audio_unique_id"), data["is_playing"]))

        self._cancel_audio_playback(robot_id)
        task = asyncio.current_task()
        self._audio_playback_tasks[robot_id] = task
        try:
            pub_sub.subscribe(topic, on_state)
            await self._request_audio_hub(
                pub_sub, AUDIO_API["SELECT_START_PLAY"], {"unique_id": audio_uuid})
            loop = asyncio.get_running_loop()
            acknowledged_at = loop.time()
            stop_at = acknowledged_at + limit_ms / 1000 if limit_ms > 0 else None
            start_deadline = acknowledged_at + _AUDIO_STATE_TIMEOUT
            started = False
            playing_uuid = None
            while self._audio_playback_tasks.get(robot_id) is task:
                if stop_at is not None:
                    timeout = stop_at - loop.time()
                else:
                    timeout = _AUDIO_STATE_TIMEOUT if started else start_deadline - loop.time()
                try:
                    state_uuid, is_playing = await self._await_robot(states.get(), timeout)
                except asyncio.TimeoutError as e:
                    if self._audio_playback_tasks.get(robot_id) is not task:
                        raise asyncio.CancelledError from e
                    if stop_at is None:
                        raise RuntimeError(_t("等待机器人报告音频播放状态超时")) from e
                    if playing_uuid and playing_uuid != audio_uuid:
                        raise RuntimeError(_t("目标音频被另一首音频打断")) from e
                    await self._request_audio_hub(pub_sub, AUDIO_API["PAUSE"], {})
                    return
                playing_uuid = state_uuid if is_playing else None
                if started:
                    if not is_playing:
                        return
                    if state_uuid != audio_uuid:
                        raise RuntimeError(_t("目标音频被另一首音频打断"))
                elif is_playing and state_uuid == audio_uuid:
                    started = True
            raise asyncio.CancelledError
        except Exception as e:
            self._log(f"❌ [{robot.name}] 播放音频失败：{e}", "error")
            raise
        finally:
            if self._audio_playback_tasks.get(robot_id) is task:
                del self._audio_playback_tasks[robot_id]
            if pub_sub.subscriptions.get(topic) is on_state:
                del pub_sub.subscriptions[topic]
                if pub_sub.channel.readyState == "open":
                    pub_sub.unsubscribe(topic)

    async def _pause_audio_async(self, robot_ids: List[str]):
        for robot_id in robot_ids:
            self._cancel_audio_playback(robot_id)
        await self._audio_hub_cmd_async(
            robot_ids, AUDIO_API["PAUSE"], {}, "暂停音频")

    async def _resume_audio_async(self, robot_ids: List[str]):
        await self._audio_hub_cmd_async(
            robot_ids, AUDIO_API["UNSUSPEND"], {}, "恢复音频")

    async def _delete_audio_async(self, robot_id: str, audio_uuid: str, audio_name: str):
        robot = self._robots.get(robot_id)
        name = robot.name if robot else robot_id
        try:
            await self._request_audio_hub(
                self._audio_pub_sub(robot), AUDIO_API["SELECT_DELETE"], {"unique_id": audio_uuid})
        except Exception as e:
            error = str(e) or type(e).__name__
            self._log(f"❌ [{name}] 删除音频 [{audio_name}] 失败：{error}", "error")
            self.audio_delete_done.emit(robot_id, audio_uuid, False, error)
        else:
            self._log(f"✅ [{name}] 已删除音频 [{audio_name}]")
            self.audio_delete_done.emit(robot_id, audio_uuid, True, "")

    @staticmethod
    def _read_audio_for_upload(file_path: str) -> bytes:
        with open(file_path, "rb") as source:
            data = source.read()
        if not data:
            return b""

        try:
            with wave.open(BytesIO(data)) as wav:
                if not wav.getnframes():
                    return b""
                if wav.getsampwidth() == 2:
                    return data
        except (wave.Error, EOFError):
            pass

        import av

        wav_file = BytesIO()
        try:
            # Some players accept mislabeled files, but AudioHub expects PCM WAV.
            with av.open(BytesIO(data)) as source:
                if not source.streams.audio:
                    return b""
                audio = source.streams.audio[0]
                rate = 44100 if audio.codec_context.name.startswith("mp3") else audio.rate
                with av.open(wav_file, "w", format="wav") as output:
                    pcm = output.add_stream("pcm_s16le", rate=rate)
                    pcm.layout = audio.layout
                    for frame in source.decode(audio):
                        output.mux(pcm.encode(frame))
                    output.mux(pcm.encode(None))
        except av.FFmpegError as exc:
            raise ValueError(_t("无法解码音频文件，请检查文件格式")) from exc
        return wav_file.getvalue()

    async def _cancel_audio_upload_async(self, robot_id: str):
        task = self._audio_uploads.get(robot_id)
        if task is not None:
            self._audio_uploads[robot_id] = None
            task.cancel()

    async def _upload_audio_async(self, robot_id: str, file_path: str):
        if robot_id in self._audio_uploads:
            return
        robot = self._robots.get(robot_id)
        if not robot or not robot.is_go2:
            self.audio_upload_done.emit(robot_id, False, _t("非 Go2 机器人"))
            return
        if robot.status != STATUS_CONNECTED or not robot.conn:
            self.audio_upload_done.emit(robot_id, False, _t("未连接"))
            return

        file_name = os.path.splitext(os.path.basename(file_path))[0]
        self._log(f"♪ 上传音频 [{file_name}] → [{robot.name}]")

        self._audio_uploads[robot_id] = asyncio.current_task()
        try:
            pub = robot.conn.datachannel.pub_sub
            audio_list = await self._request_audio_list_async(pub)
            if any(item["name"] == file_name for item in audio_list):
                raise ValueError(_t(
                    "机器人中已存在同名音频「{name}」，请先删除或更改文件名",
                    name=file_name))
            audio_data = await asyncio.to_thread(self._read_audio_for_upload, file_path)
            if not audio_data:
                raise ValueError(_t("音频文件为空"))

            file_md5 = hashlib.md5(audio_data).hexdigest()
            b64_data = base64.b64encode(audio_data).decode("utf-8")

            chunk_size = 4096
            chunks = [b64_data[i:i + chunk_size]
                      for i in range(0, len(b64_data), chunk_size)]
            total = len(chunks)
            logger.info("[%s] 上传 %s: %d 块, %.1f KB",
                        robot.name, file_name, total,
                        len(audio_data) / 1024)

            for i, chunk in enumerate(chunks, 1):
                param = {
                    "file_name": file_name,
                    "file_type": "wav",
                    "file_size": len(audio_data),
                    "current_block_index": i,
                    "total_block_number": total,
                    "block_content": chunk,
                    "current_block_size": len(chunk),
                    "file_md5": file_md5,
                    "create_time": int(time.time() * 1000),
                }
                await self._request_audio_hub(pub, AUDIO_API["UPLOAD_AUDIO_FILE"], param)
                self.audio_upload_progress.emit(robot_id, i, total)
                if i < total:
                    await asyncio.sleep(0.05)

            self._log(f"✅ 音频 [{file_name}] 上传完成")
            self.audio_upload_done.emit(robot_id, True, "")
        except asyncio.CancelledError:
            self._log(_t("已取消向 {robot} 上传音频「{name}」", robot=robot.name, name=file_name))
            self.audio_upload_cancelled.emit(robot_id)
            raise
        except Exception as e:
            self._log(f"❌ [{robot.name}] 上传音频失败：{e}", "error")
            self.audio_upload_done.emit(robot_id, False, str(e) or type(e).__name__)
        finally:
            del self._audio_uploads[robot_id]

    # ── 网络扫描 ──

    async def _scan_network_async(self, timeout: float):
        self.scan_progress.emit("正在扫描局域网设备，请稍候…")
        logger.info("开始网络扫描，timeout=%.1fs", timeout)
        try:
            result: dict = await asyncio.get_event_loop().run_in_executor(
                None, lambda: _do_multicast_scan(timeout))
            logger.info("扫描完成，发现 %d 台设备：%s", len(result), result)
            self.scan_finished.emit(result)
        except Exception as e:
            logger.error("扫描异常：%s", e)
            self.scan_progress.emit(f"扫描出错：{e}")
            self.scan_finished.emit({})


# ──────────────────────────────────────────────────────────
# 多播扫描（纯同步，在 executor 里运行）
# ──────────────────────────────────────────────────────────
def _do_multicast_scan(timeout: float) -> Dict[str, str]:
    """返回 {sn: ip}。兼容 Windows 多网卡。"""
    RECV_PORT       = 10134
    MULTICAST_GROUP = "231.1.1.1"
    MULTICAST_PORT  = 10131
    found: Dict[str, str] = {}

    host_name = socket.gethostname()
    try:
        _, _, ips = socket.gethostbyname_ex(host_name)
    except Exception:
        ips = []
    ips.append("0.0.0.0")

    listen_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listen_sock.bind(("", RECV_PORT))
    except OSError as e:
        logger.error("绑定扫描端口 %d 失败: %s", RECV_PORT, e)
        listen_sock.close()  # 修复P3：socket謂江需要关閭
        return found

    for ip in ips:
        try:
            mreq = socket.inet_aton(MULTICAST_GROUP) + socket.inet_aton(ip)
            listen_sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        except Exception:
            pass

    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send_sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 4)
    query = b'{"name": "unitree_dapengche"}'

    for ip in ips:
        if ip == "0.0.0.0":
            continue
        try:
            send_sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF,
                                 socket.inet_aton(ip))
            send_sock.sendto(query, (MULTICAST_GROUP, MULTICAST_PORT))
        except Exception:
            pass

    listen_sock.setblocking(False)
    deadline = time.time() + timeout

    while time.time() < deadline:
        try:
            data, addr = listen_sock.recvfrom(1024)
            msg = json.loads(data.decode("utf-8"))
            if "sn" in msg:
                sn     = msg["sn"]
                ip_str = msg.get("ip", addr[0])
                if sn not in found:
                    found[sn] = ip_str
                    logger.info("扫描发现设备: SN=%s IP=%s", sn, ip_str)
        except (BlockingIOError, json.JSONDecodeError):
            time.sleep(0.05)
        except Exception:
            break

    listen_sock.close()
    send_sock.close()
    return found
