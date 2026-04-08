#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════╗
║  AIRBEAT Spike v2.0  —  打击乐触发延迟验证原型                  ║
║                                                                  ║
║  v2.0 改进:                                                      ║
║   · 姿态门控：基于大臂/小臂角度约束区域敲击                      ║
║   · 前臂主导检测：小臂速度/大臂速度比值过滤                      ║
║   · 界面优化：PIL中文渲染、姿态可视化、参数说明                  ║
║                                                                  ║
║  安装依赖:                                                        ║
║    pip install mediapipe opencv-python sounddevice numpy         ║
║                                                                  ║
║  运行:                                                            ║
║    python spike.py                                               ║
║    python spike.py --camera 1 --width 640 --height 480          ║
║                                                                  ║
║  按键:                                                            ║
║    Q      退出                                                    ║
║    R      重置延迟统计                                            ║
║    C      重新校准躯干长度                                        ║
║    P      切换预判模式 / 阈值模式                                 ║
║    1~6    手动测试鼓声                                            ║
║    Space  暂停/继续                                               ║
╚══════════════════════════════════════════════════════════════════╝
"""

import sys
import os
import argparse
import time
import queue
import collections
import threading
import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, List, Dict, Tuple, Deque

import cv2
import mediapipe as mp
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import functools

@functools.lru_cache(maxsize=16)
def _cn_font(size: int) -> ImageFont.FreeTypeFont:
    """加载支持中文的字体，按平台依次尝试常见路径"""
    candidates = [
        # Windows
        r'C:/Windows/Fonts/msyh.ttc',       # 微软雅黑
        r'C:/Windows/Fonts/msyhbd.ttc',
        r'C:/Windows/Fonts/simhei.ttf',      # 黑体
        r'C:/Windows/Fonts/simsun.ttc',      # 宋体
        # Linux
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        # macOS
        '/System/Library/Fonts/PingFang.ttc',
        '/Library/Fonts/Arial Unicode MS.ttf',
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()

# ── 音频后端 ────────────────────────────────────────────────────────
try:
    import sounddevice as sd
    AUDIO_OK = True
except ImportError:
    AUDIO_OK = False
    print("⚠  sounddevice 未安装，将无音频输出。\n   pip install sounddevice\n")

# ════════════════════════════════════════════════════════════════════
# §1  常量 & 配置
# ════════════════════════════════════════════════════════════════════

SR          = 44100
AUDIO_BUF   = 128          # samples — 128/44100 ≈ 2.9ms
MAX_VOICES  = 24
PANEL_W     = 380          # 右侧信息面板宽度（像素）
HISTORY_N   = 90           # 速度历史帧数（~1.5s@60fps）
HIT_LOG_N   = 10           # 显示最近 N 次击打

# MediaPipe 关键点索引
LM_LS, LM_RS = 11, 12     # 左/右 肩
LM_LE, LM_RE = 13, 14     # 左/右 肘
LM_LW, LM_RW = 15, 16     # 左/右 腕
LM_LH, LM_RH = 23, 24     # 左/右 髋
LM_LK, LM_RK = 25, 26     # 左/右 膝
LM_LA, LM_RA = 27, 28     # 左/右 踝

SKELETON_SEGS = [
    (LM_LS, LM_RS), (LM_LS, LM_LE), (LM_LE, LM_LW),
    (LM_RS, LM_RE), (LM_RE, LM_RW),
    (LM_LS, LM_LH), (LM_RS, LM_RH), (LM_LH, LM_RH),
    (LM_LH, LM_LK), (LM_LK, LM_LA),
    (LM_RH, LM_RK), (LM_RK, LM_RA),
]

# 绘图颜色 (BGR)
C = dict(
    bg      = ( 10,  15,  22),
    panel   = ( 14,  20,  30),
    border  = ( 35,  55,  80),
    cyan    = (220, 200,  55),
    green   = ( 80, 210,  80),
    amber   = ( 55, 190, 230),
    red     = ( 80,  80, 230),
    purple  = (200, 110, 170),
    blue    = (230, 140,  65),
    dim     = ( 80, 100, 120),
    text    = (200, 215, 232),
    white   = (255, 255, 255),
)

# ── 区域定义（归一化坐标，以髋为原点，向上为正，单位=躯干长度）──
# 边界重新分配（原版中间区域偏窄、上区偏高）：
#   上区 (crash/hihat) : y > 0.65  ← 原 0.80，降低使高位更易触达
#   中区 (snare)       : -0.20 ~ 0.65  ← 原 0.10~0.80，向下扩展覆盖自然持臂高度
#   下区 (floor/tom)   : y < -0.20  ← 原 0.10，需要明确低臂才进入
# trigger_dir: 'down' = 腕部快速向下 | 'up' = 踝部快速向上
ZONE_DEFS = {
    'crash':      dict(limb='left_wrist',  sample='crash',     y_min=0.65, y_max=9.9,   color=(  50,200,255), label='CRASH',     trigger_dir='down'),
    'snare_l':    dict(limb='left_wrist',  sample='snare',     y_min=-0.20, y_max=0.65, color=( 100,100,240), label='SNARE L',   trigger_dir='down'),
    'floor_tom':  dict(limb='left_wrist',  sample='floor_tom', y_min=-9.9, y_max=-0.20, color=( 210,100,255), label='FLOOR TOM', trigger_dir='down'),
    'hihat':      dict(limb='right_wrist', sample='hihat',     y_min=0.65, y_max=9.9,   color=( 255,215, 50), label='HI-HAT',    trigger_dir='down'),
    'snare_r':    dict(limb='right_wrist', sample='snare',     y_min=-0.20, y_max=0.65, color=( 100,100,240), label='SNARE R',   trigger_dir='down'),
    'tom':        dict(limb='right_wrist', sample='tom',       y_min=-9.9, y_max=-0.20, color=(  80,230,130), label='TOM',       trigger_dir='down'),
    'kick':       dict(limb='left_ankle',  sample='kick',      y_min=-9.9, y_max=9.9,   color=(  50,140,255), label='KICK',      trigger_dir='up'),
}

LIMB_IDS = ['left_wrist', 'right_wrist', 'left_ankle', 'right_ankle']

LIMB_LM = {
    'left_wrist':  LM_LW, 'right_wrist': LM_RW,
    'left_ankle':  LM_LA, 'right_ankle': LM_RA,
}

# 可靠性过滤阈值
EDGE_MARGIN     = 0.10   # 原始坐标距帧边缘 10% 以内视为"近边界"
VIS_TRIGGER     = 0.65   # 触发判定所需最低 visibility（比绘制阈值高）
JITTER_RESET_N  = 3      # 连续 N 帧反向则认定为噪声跳动

# 手动测试按键 → 鼓声
KEY_TO_SAMPLE = {
    ord('1'): 'kick',
    ord('2'): 'floor_tom',
    ord('3'): 'snare',
    ord('4'): 'tom',
    ord('5'): 'hihat',
    ord('6'): 'crash',
}

# ── 新版 mediapipe Tasks API 适配层 ────────────────────────────────

def _ensure_pose_model(filename: str = 'pose_landmarker_full.task') -> str:
    """若模型文件不存在则自动下载（仅首次运行需要约 30MB 网络下载）"""
    if not os.path.exists(filename):
        url = ('https://storage.googleapis.com/mediapipe-models/'
               'pose_landmarker/pose_landmarker_full/float16/latest/'
               'pose_landmarker_full.task')
        print('▶  首次运行：下载姿态模型 (~30MB)...', end='', flush=True)
        import urllib.request
        urllib.request.urlretrieve(url, filename)
        print(' 完成')
    return filename

class _LMListAdapter:
    """将新版 Tasks API 的 landmark list 包装成旧版 .landmark 属性访问形式"""
    __slots__ = ('landmark',)
    def __init__(self, lms):
        self.landmark = lms   # list[NormalizedLandmark]，支持整数下标访问

# ════════════════════════════════════════════════════════════════════
# §2  鼓声合成（纯数值，无需外部音频文件）
# ════════════════════════════════════════════════════════════════════

def _synth_kick(sr: int = SR, dur: float = 0.75) -> np.ndarray:
    """底鼓：超深低频扫频 + 强冲击瞬态 + 低沉隆声
    特征：最低沉、最长、sub-bass 感强，有明显 "咚" 的撞击感"""
    n = int(sr * dur)
    t = np.linspace(0, dur, n, False)
    # 主体：深沉扫频 185Hz → 38Hz，衰减慢
    pitch = 38 + 147 * np.exp(-t * 42)
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    body  = np.sin(phase) * np.exp(-t * 5.0) * 0.90
    # 二次谐波让声音更饱满
    body += np.sin(2 * phase) * np.exp(-t * 11) * 0.18
    # 超短冲击噪音（5ms 内消失）
    click = np.random.default_rng(0).standard_normal(n) * np.exp(-t * 220) * 0.40
    # 低频隆声（sub rumble）
    rumble = np.sin(2 * np.pi * 52 * t) * np.exp(-t * 2.8) * 0.14
    return np.clip(body + click + rumble, -1, 1).astype(np.float32)

def _synth_snare(sr: int = SR, dur: float = 0.35) -> np.ndarray:
    """军鼓：爆裂瞬态冲击 + 多层白噪音 + 弦振长尾
    特征：有明显 "啪" 的裂声，中高频，衰减中等"""
    n = int(sr * dur)
    t = np.linspace(0, dur, n, False)
    rng = np.random.default_rng(1)
    # 鼓皮共振（两个频率叠加更真实）
    body  = np.sin(2 * np.pi * 180 * t) * np.exp(-t * 30) * 0.28
    body += np.sin(2 * np.pi * 330 * t) * np.exp(-t * 38) * 0.14
    # 快速爆裂冲击（弦的撞击声）
    crack = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 65) * 0.55
    # 弦振长拖尾（snare wire buzz）
    wire  = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 9) * 0.38
    # 高通差分让噪音更尖脆
    wire_hp = np.concatenate([[0.0], np.diff(wire)]) * 0.55
    return np.clip(body + crack + wire + wire_hp, -1, 1).astype(np.float32)

def _synth_hihat(sr: int = SR, dur: float = 0.13) -> np.ndarray:
    """踩镲：密集非谐波金属泛音 + 极快衰减
    特征：最短、最亮、尖锐金属感，无低频成分"""
    n = int(sr * dur)
    t = np.linspace(0, dur, n, False)
    rng = np.random.default_rng(2)
    # 非谐波金属音（铜锣/镲片的 inharmonic 特征）
    # 使用类似真实镲片的非整数频率比
    partials = [
        (3150, 95), (4450, 105), (5600, 115),
        (6300, 120), (7920, 128), (9980, 135),
        (12600, 142), (15900, 150),
    ]
    sig = np.zeros(n, np.float32)
    for f, d in partials:
        if f < sr / 2:
            sig += np.sin(2 * np.pi * f * t).astype(np.float32) * np.exp(-t * d) * 0.13
    # 高频白噪打底
    noise = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 70) * 0.35
    return np.clip(sig + noise, -1, 1).astype(np.float32)

def _synth_crash(sr: int = SR, dur: float = 2.5) -> np.ndarray:
    """叮叮镲：爆炸性起奏 + 超长混沌衰减 + 噪音大尾巴
    特征：最长（2.5s）、最"炸"，起奏有强烈冲击感，长尾淡出"""
    n = int(sr * dur)
    t = np.linspace(0, dur, n, False)
    rng = np.random.default_rng(3)
    # 低频非谐波成分（crash 的 "翻滚" 感）
    parts = [
        (148, 1.2), (235, 1.8), (373, 2.5), (592, 3.5),
        (940, 5.0), (1492, 8.0), (2369, 13), (3760, 22),
        (5970, 36), (9477, 58),
    ]
    sig = np.zeros(n, np.float32)
    for f, d in parts:
        sig += np.sin(2 * np.pi * f * t).astype(np.float32) * np.exp(-t * d) / len(parts)
    # 爆炸性起奏噪音（前 80ms 很响）
    attack = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 40) * 0.60
    # 长尾噪音（1.5s 后仍有余韵）
    tail   = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 3.5) * 0.16
    return np.clip(sig * 0.55 + attack + tail, -1, 1).astype(np.float32)

def _synth_tom(sr: int = SR, dur: float = 0.52) -> np.ndarray:
    """中鼓（high tom）：中高频明亮扫频 + 短促干脆
    特征：比落地鼓高 1.5 倍音高，衰减更快，有明显 "咚" 但比 kick 亮"""
    n = int(sr * dur)
    t = np.linspace(0, dur, n, False)
    # 高起点扫频 290Hz → 100Hz，速度快
    pitch = 100 + 190 * np.exp(-t * 32)
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    body  = np.sin(phase) * np.exp(-t * 10) * 0.80
    # 二次谐波增加亮度和层次感
    body += np.sin(2 * phase) * np.exp(-t * 18) * 0.22
    body += np.sin(3 * phase) * np.exp(-t * 30) * 0.08
    # 冲击噪音
    noise = np.random.default_rng(4).standard_normal(n).astype(np.float32) * np.exp(-t * 90) * 0.20
    return np.clip(body + noise, -1, 1).astype(np.float32)

def _synth_floor_tom(sr: int = SR, dur: float = 0.80) -> np.ndarray:
    """落地鼓：深沉低频 + 长延音 + 厚实共振
    特征：比中鼓低约 1 个八度，延音长，有明显低沉的 "嗡" 共鸣感"""
    n = int(sr * dur)
    t = np.linspace(0, dur, n, False)
    # 低沉扫频 90Hz → 52Hz，衰减很慢
    pitch = 52 + 38 * np.exp(-t * 16)
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    body  = np.sin(phase) * np.exp(-t * 4.8) * 0.88
    # 厚重二次谐波（增加低沉共鸣感）
    body += np.sin(2 * phase) * np.exp(-t * 8.0) * 0.28
    # 超低共鸣 sub（加强落地鼓的 "重量感"）
    body += np.sin(2 * np.pi * 58 * t) * np.exp(-t * 3.5) * 0.15
    # 轻微瞬态噪音
    noise = np.random.default_rng(5).standard_normal(n).astype(np.float32) * np.exp(-t * 50) * 0.12
    return np.clip(body + noise, -1, 1).astype(np.float32)

def precompute_samples() -> dict:
    print("▶  合成鼓声样本...", end='', flush=True)
    s = {
        'kick':      _synth_kick(),
        'snare':     _synth_snare(),
        'hihat':     _synth_hihat(),
        'crash':     _synth_crash(),
        'tom':       _synth_tom(),
        'floor_tom': _synth_floor_tom(),
    }
    print(f" 完成 ({sum(len(v) for v in s.values())/SR*1000:.0f}ms 总时长)")
    return s

# ════════════════════════════════════════════════════════════════════
# §3  音频引擎（sounddevice 回调 + 预分配声部池）
# ════════════════════════════════════════════════════════════════════

class _Voice:
    __slots__ = ('sample', 'pos', 'gain', 'active')
    def __init__(self):
        self.sample: Optional[np.ndarray] = None
        self.pos:    int   = 0
        self.gain:   float = 1.0
        self.active: bool  = False

class AudioEngine:
    """
    实时音频引擎。
    hit_queue 供外部推送 (sample_id, velocity) 元组。
    音频回调从 queue 消费，混合所有活跃声部输出。
    """
    def __init__(self, samples: dict):
        self.samples   = samples
        self.hit_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._voices   = [_Voice() for _ in range(MAX_VOICES)]
        self._lock     = threading.Lock()   # 声部池保护（非实时保护，仅初始化）
        self._stream   = None
        self._enabled  = AUDIO_OK
        self._mix_buf  = np.zeros(AUDIO_BUF, dtype=np.float32)   # 预分配，避免回调分配

        # 延迟统计
        self.audio_latency_ms = AUDIO_BUF / SR * 1000

    def start(self):
        if not self._enabled:
            return
        try:
            self._stream = sd.OutputStream(
                samplerate   = SR,
                blocksize    = AUDIO_BUF,
                dtype        = 'float32',
                channels     = 2,
                callback     = self._callback,
                latency      = 'low',
            )
            self._stream.start()
            self.audio_latency_ms = self._stream.latency * 1000
            print(f"▶  音频引擎启动 | buffer={AUDIO_BUF} samples | "
                  f"估算延迟={self.audio_latency_ms:.1f}ms")
        except Exception as e:
            print(f"⚠  音频启动失败: {e}")
            self._enabled = False

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def play(self, sample_id: str, velocity: float = 0.8):
        """外部调用：推送一次击打事件"""
        self.hit_queue.put_nowait((sample_id, max(0.0, min(1.0, velocity))))

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status):
        """
        实时线程！禁止：Python对象分配 / 阻塞 / GC压力
        """
        buf = self._mix_buf
        buf[:] = 0.0

        # 激活新的击打事件（不阻塞）
        while True:
            try:
                sid, vel = self.hit_queue.get_nowait()
                sample = self.samples.get(sid)
                if sample is not None:
                    for v in self._voices:
                        if not v.active:
                            v.sample = sample
                            v.pos    = 0
                            v.gain   = 0.2 + vel * 0.8   # velocity [0,1] → gain [0.2,1.0]
                            v.active = True
                            break
            except queue.Empty:
                break

        # 混合所有活跃声部
        for v in self._voices:
            if not v.active:
                continue
            remaining = len(v.sample) - v.pos
            n = min(frames, remaining)
            buf[:n] += v.sample[v.pos:v.pos + n] * v.gain
            v.pos += n
            if v.pos >= len(v.sample):
                v.active = False

        np.clip(buf, -1.0, 1.0, out=buf)
        outdata[:, 0] = buf
        if outdata.shape[1] > 1:
            outdata[:, 1] = buf

# ════════════════════════════════════════════════════════════════════
# §4  姿态归一化
# ════════════════════════════════════════════════════════════════════

@dataclass
class NormLandmark:
    x: float = 0.0    # 归一化 X（右为正，已镜像）
    y: float = 0.0    # 归一化 Y（上为正，髋部=0，单位=躯干长度）
    z: float = 0.0    # 深度（辅助参考，不用于主判定）
    vis: float = 0.0  # 置信度
    x_raw: float = 0.5  # MediaPipe 原始 x（0-1，用于边界检测）
    y_raw: float = 0.5  # MediaPipe 原始 y（0-1，用于边界检测）

@dataclass
class ArmPosture:
    """单侧手臂姿态分析结果"""
    upper_arm_angle: float = 0.0   # 大臂-躯干夹角 (度, 0=贴身, 180=完全上举)
    elbow_angle:     float = 180.0 # 肘关节角 (度, 180=伸直, 0=完全弯曲)
    forearm_dir:     str   = 'unknown'  # 小臂方向: 'up'/'horizontal'/'down'/'unknown'
    hand_below_elbow: bool = False # 手是否低于肘
    posture_zone:    str   = 'none'  # 姿态适合的区域: 'high'/'mid'/'low'/'none'
    forearm_speed:   float = 0.0   # 小臂(腕)速度
    upper_arm_speed: float = 0.0   # 大臂(肘)速度
    forearm_dominance: float = 0.0 # 小臂/大臂 速度比值 (>1=前臂主导)
    posture_valid:   bool  = False # 姿态是否满足当前区域的敲击条件

@dataclass
class FrameData:
    ts_s:       float
    landmarks:  Dict[int, NormLandmark] = field(default_factory=dict)
    velocities: Dict[int, Tuple[float,float]] = field(default_factory=dict)  # (vx, vy)
    trunk_len:  float = 1.0
    # 以下三个字段用于骨骼正确还原到画面坐标
    mid_hip_x:  float = 0.5    # 髋中点原始 x（相对帧宽，0-1）
    mid_hip_y:  float = 0.58   # 髋中点原始 y（相对帧高，0-1）
    trunk_ref:  float = 0.15   # 校准帧的躯干长度（相对帧高，0-1）
    # v2.0: 姿态分析结果
    arm_postures: Dict[str, ArmPosture] = field(default_factory=dict)  # 'left'/'right'

class CoordNormalizer:
    """
    将 MediaPipe 原始归一化坐标转换为：
    - 原点：双髋中点 (mid_hip)
    - Y 轴向上（与 MediaPipe 相反）
    - 单位：躯干长度（肩中点到髋中点距离）
    - X 轴：已镜像（用户视角右为正）
    """
    def __init__(self):
        self.trunk_len_cache: Optional[float] = None
        self.calibrating = False

    def recalibrate(self):
        self.trunk_len_cache = None

    def normalize(self, lm_list) -> Optional[FrameData]:
        if not lm_list:
            return None
        lm = lm_list.landmark

        # 双髋中点（原始坐标系）
        mid_hip_x = (lm[LM_LH].x + lm[LM_RH].x) / 2
        mid_hip_y = (lm[LM_LH].y + lm[LM_RH].y) / 2

        # 双肩中点
        mid_sh_y  = (lm[LM_LS].y + lm[LM_RS].y) / 2

        # 躯干长度（屏幕归一化单位）
        trunk = abs(mid_sh_y - mid_hip_y)
        if trunk < 1e-4:
            return None  # 身体太近/不可见

        if self.trunk_len_cache is None:
            self.trunk_len_cache = trunk
        trunk_ref = self.trunk_len_cache   # 用首次校准值，防止靠近/远离漂移

        frame = FrameData(ts_s=time.perf_counter(), trunk_len=trunk,
                          mid_hip_x=mid_hip_x, mid_hip_y=mid_hip_y,
                          trunk_ref=trunk_ref)

        for idx in (LM_LS, LM_RS, LM_LE, LM_RE, LM_LW, LM_RW,
                    LM_LH, LM_RH, LM_LK, LM_RK, LM_LA, LM_RA):
            raw = lm[idx]
            # 镜像 X（用户视角）
            nx = (mid_hip_x - raw.x) / trunk_ref   # 右为正（镜像后）
            ny = (mid_hip_y - raw.y) / trunk_ref   # 上为正
            nz = raw.z / trunk_ref
            frame.landmarks[idx] = NormLandmark(nx, ny, nz, raw.visibility,
                                                x_raw=raw.x, y_raw=raw.y)

        return frame

    def compute_velocities(self, curr: FrameData, prev: FrameData) -> FrameData:
        dt = curr.ts_s - prev.ts_s
        if dt < 1e-6:
            return curr
        for idx, lm in curr.landmarks.items():
            if idx in prev.landmarks:
                plm = prev.landmarks[idx]
                curr.velocities[idx] = (
                    (lm.x - plm.x) / dt,
                    (lm.y - plm.y) / dt,
                )
        return curr

# ════════════════════════════════════════════════════════════════════
# §4b  姿态分析器（v2.0 新增）
# ════════════════════════════════════════════════════════════════════

def _vec2d(a: NormLandmark, b: NormLandmark) -> Tuple[float, float]:
    """从 a 到 b 的 2D 向量 (x, y)"""
    return (b.x - a.x, b.y - a.y)

def _vec_len(v: Tuple[float, float]) -> float:
    return math.sqrt(v[0]**2 + v[1]**2)

def _angle_between(v1: Tuple[float,float], v2: Tuple[float,float]) -> float:
    """两个2D向量的夹角（度）"""
    l1, l2 = _vec_len(v1), _vec_len(v2)
    if l1 < 1e-6 or l2 < 1e-6:
        return 0.0
    dot = v1[0]*v2[0] + v1[1]*v2[1]
    cos_a = max(-1.0, min(1.0, dot / (l1 * l2)))
    return math.degrees(math.acos(cos_a))

class PostureAnalyzer:
    """
    v2.0 姿态分析器。
    基于手臂关节角度判断当前是否处于合理的敲击准备姿势，
    并计算前臂/大臂速度比值来区分有意敲击与无意晃动。

    姿态规则：
      高区: 大臂-躯干角>=70°, 小臂方向偏上(接近垂直), 做前后/侧向敲
      中区: 大臂-躯干角30~90°, 小臂横向, 横向敲击
      低区: 大臂-躯干角<=45°, 小臂向下(手低于肘)

    敲击特征：
      · 小臂运动最明显（forearm_dominance > 阈值）
      · 大臂相对稳定
    """
    # 姿态角度阈值
    HIGH_UPPER_ARM_MIN  = 65.0   # 高区大臂-躯干最小角度(度)
    MID_UPPER_ARM_MIN   = 25.0   # 中区大臂-躯干最小角度
    MID_UPPER_ARM_MAX   = 100.0  # 中区大臂-躯干最大角度
    LOW_UPPER_ARM_MAX   = 50.0   # 低区大臂-躯干最大角度
    FOREARM_UP_ANGLE    = 50.0   # 小臂与垂直方向夹角 < 此值 → "向上"
    FOREARM_DOWN_ANGLE  = 50.0   # 小臂与向下方向夹角 < 此值 → "向下"
    # 前臂主导阈值
    FOREARM_DOMINANCE_MIN = 1.2  # 小臂速度/大臂速度 > 此值才认为是前臂主导

    def analyze(self, fd: FrameData) -> FrameData:
        """分析左右臂的姿态，结果写入 fd.arm_postures"""
        lm = fd.landmarks
        for side, (sh_idx, el_idx, wr_idx, hp_idx) in [
            ('left',  (LM_LS, LM_LE, LM_LW, LM_LH)),
            ('right', (LM_RS, LM_RE, LM_RW, LM_RH)),
        ]:
            ap = ArmPosture()
            if not all(idx in lm for idx in (sh_idx, el_idx, wr_idx, hp_idx)):
                fd.arm_postures[side] = ap
                continue
            sh, el, wr, hp = lm[sh_idx], lm[el_idx], lm[wr_idx], lm[hp_idx]
            if min(sh.vis, el.vis, wr.vis) < 0.4:
                fd.arm_postures[side] = ap
                continue

            # --- 大臂-躯干角 ---
            # 躯干向量: 肩→髋 (向下)
            trunk_vec = _vec2d(sh, hp)
            # 大臂向量: 肩→肘
            upper_arm_vec = _vec2d(sh, el)
            ap.upper_arm_angle = _angle_between(trunk_vec, upper_arm_vec)

            # --- 肘关节角 ---
            # 上臂向量 (肘→肩) 与 前臂向量 (肘→腕)
            elbow_to_sh = _vec2d(el, sh)
            elbow_to_wr = _vec2d(el, wr)
            ap.elbow_angle = _angle_between(elbow_to_sh, elbow_to_wr)

            # --- 小臂方向 ---
            forearm_vec = _vec2d(el, wr)  # 肘→腕
            up_ref = (0.0, 1.0)    # 归一化坐标中 y正=上
            down_ref = (0.0, -1.0)
            angle_to_up = _angle_between(forearm_vec, up_ref)
            angle_to_down = _angle_between(forearm_vec, down_ref)
            if angle_to_up < self.FOREARM_UP_ANGLE:
                ap.forearm_dir = 'up'
            elif angle_to_down < self.FOREARM_DOWN_ANGLE:
                ap.forearm_dir = 'down'
            else:
                ap.forearm_dir = 'horizontal'

            ap.hand_below_elbow = (wr.y < el.y)  # y正=上, 手在肘下方

            # --- 前臂/大臂速度比 ---
            wr_vel = fd.velocities.get(wr_idx, (0.0, 0.0))
            el_vel = fd.velocities.get(el_idx, (0.0, 0.0))
            ap.forearm_speed = math.sqrt(wr_vel[0]**2 + wr_vel[1]**2)
            ap.upper_arm_speed = math.sqrt(el_vel[0]**2 + el_vel[1]**2)
            if ap.upper_arm_speed > 0.005:
                ap.forearm_dominance = ap.forearm_speed / ap.upper_arm_speed
            else:
                ap.forearm_dominance = ap.forearm_speed / 0.005  # 大臂几乎静止

            # --- 姿态适合的区域判定 ---
            if (ap.upper_arm_angle >= self.HIGH_UPPER_ARM_MIN
                    and ap.forearm_dir in ('up', 'horizontal')):
                ap.posture_zone = 'high'
            elif (self.MID_UPPER_ARM_MIN <= ap.upper_arm_angle <= self.MID_UPPER_ARM_MAX
                    and ap.forearm_dir in ('horizontal', 'down')):
                ap.posture_zone = 'mid'
            elif (ap.upper_arm_angle <= self.LOW_UPPER_ARM_MAX
                    and (ap.forearm_dir == 'down' or ap.hand_below_elbow)):
                ap.posture_zone = 'low'
            else:
                ap.posture_zone = 'none'

            fd.arm_postures[side] = ap
        return fd

    def check_posture_for_zone(self, zone_id: str, side: str,
                                fd: FrameData) -> bool:
        """检查当前姿态是否满足指定区域的敲击条件"""
        ap = fd.arm_postures.get(side)
        if ap is None:
            return False
        # 区域→姿态映射
        zone_to_posture = {
            'crash': 'high', 'hihat': 'high',
            'snare_l': 'mid', 'snare_r': 'mid',
            'floor_tom': 'low', 'tom': 'low',
            'kick': None,  # 踢鼓不需姿态门控
        }
        required = zone_to_posture.get(zone_id)
        if required is None:
            return True  # kick 等不需要姿态约束
        return ap.posture_zone == required

# ════════════════════════════════════════════════════════════════════
# §5  区域解析（当前肢体归一化 Y → 哪个鼓区）
# ════════════════════════════════════════════════════════════════════

class ZoneResolver:
    """查找某个肢体当前所在的鼓区（含滞回防抖）"""
    HYSTERESIS = 0.08   # 躯干长度单位

    def __init__(self):
        # 每个 (limb_id, zone_id) 对的当前状态
        self._active: Dict[Tuple[str,str], bool] = {
            (z['limb'], zid): False for zid, z in ZONE_DEFS.items()
        }

    def resolve(self, limb_id: str, norm_y: float) -> Optional[str]:
        """返回当前激活的 zone_id（最近一个）；None = 无激活区域"""
        best_zone = None
        for zid, zdef in ZONE_DEFS.items():
            if zdef['limb'] != limb_id:
                continue
            key = (limb_id, zid)
            currently_active = self._active[key]
            h = self.HYSTERESIS

            if currently_active:
                # 已在区域内：扩展边界（滞回，防止在边界反复跳）
                if zdef['y_min'] - h <= norm_y <= zdef['y_max'] + h:
                    best_zone = zid
                else:
                    self._active[key] = False
            else:
                # 未在区域内：严格边界进入
                if zdef['y_min'] <= norm_y <= zdef['y_max']:
                    self._active[key] = True
                    best_zone = zid

        return best_zone

# ════════════════════════════════════════════════════════════════════
# §6  触发引擎 —— 每个肢体的独立 FSM
# ════════════════════════════════════════════════════════════════════

class FSMState(Enum):
    IDLE      = auto()
    ARMED     = auto()    # 速度超过 onset_lo，进入待命
    PREDICT   = auto()    # 速度超过 onset_hi，开始预测撞击时刻
    TRIGGERED = auto()    # 已触发
    COOLDOWN  = auto()    # 冷却中
    RETRACT   = auto()    # 等待肢体收回（才允许下次触发）

FSM_COLORS = {
    FSMState.IDLE:      C['dim'],
    FSMState.ARMED:     C['amber'],
    FSMState.PREDICT:   C['blue'],
    FSMState.TRIGGERED: C['green'],
    FSMState.COOLDOWN:  C['purple'],
    FSMState.RETRACT:   C['red'],
}

FSM_LABELS = {
    FSMState.IDLE:      'IDLE',
    FSMState.ARMED:     'ARMED',
    FSMState.PREDICT:   'PREDICT',
    FSMState.TRIGGERED: 'HIT!',
    FSMState.COOLDOWN:  'COOL',
    FSMState.RETRACT:   'RETR',
}

@dataclass
class TriggerEvent:
    limb_id:   str
    zone_id:   str
    sample_id: str
    ts_s:      float
    velocity:  float       # [0,1]
    det_lag_ms: float      # frame → trigger 延迟 (ms)
    predict_mode: bool

@dataclass
class TriggerParams:
    onset_lo:       float = 0.055    # 进入 ARMED 的速度下限（原 0.018，调高防止静止误触）
    onset_hi:       float = 0.120    # 进入 PREDICT/直接触发 的速度阈值（原 0.038）
    cooldown_ms:    float = 250.0    # 触发后冷却 (ms)（原 160ms，加长防连击）
    surface_y:      float = -0.15   # 虚拟鼓面 Y（预判模式用，髋部偏下）
    system_lat_s:   float = 0.028   # 系统总延迟估算（校准后写入）
    jerk_thresh:    float = 1.5     # 进入 PREDICT 所需 Jerk 阈值（归一化速度变化量/s）
                                    # 区分"爆发性击打"（高 Jerk）和"缓慢随意晃动"（低 Jerk）

# 全局可调参数（由滑块修改）
g_params = TriggerParams()
g_predict_mode = False  # P 键切换

MIN_COOLDOWN_MS   = 80.0    # 任意两次触发之间的绝对最短间隔（ms）
RETRACT_TIMEOUT_S = 0.55   # RETRACT 状态超时：若超时仍未收回则强制回 IDLE

class LimbTrigger:
    """
    单肢体触发 FSM。
    状态流：IDLE → ARMED → PREDICT → [fire] → COOLDOWN → RETRACT → IDLE

    新增行为：
    · 向身体方向运动（收回方向）不触发：FSM 只在击打方向速度大时升级
    · COOLDOWN 期间检测到快速收回 + 紧接快速击打 → 跳过剩余冷却立即响应
    · COOLDOWN 到期后强制进入 RETRACT，确认收回动作后才允许下次 ARMED
    """
    HISTORY_LEN    = 8
    SMOOTH_ALPHA   = 0.35
    DIR_CONFIRM_N  = 3      # ARMED → PREDICT 需连续同向帧数

    def __init__(self, limb_id: str, trigger_dir: str = 'down'):
        self.limb_id     = limb_id
        self.trigger_dir = trigger_dir
        self.state       = FSMState.IDLE
        self.history: Deque[Tuple[float, float, float]] = collections.deque(maxlen=self.HISTORY_LEN)
        self.cooldown_end       = 0.0
        self.triggered          = False
        self.peak_vel           = 0.0
        self.frame_ts           = 0.0
        self._smooth_vel        = 0.0
        self._smooth_retract    = 0.0   # 收回方向速度的 EMA
        self._dir_streak        = 0
        self._unreliable_streak = 0
        self.last_fire_ts       = 0.0   # 上次触发时间戳
        self._retract_ready     = False  # 收回动作已确认（可提前解锁）
        self._retract_enter_ts  = 0.0   # 进入 RETRACT 状态的时间戳

    def force_reset(self):
        """外部：信号不可靠时清零，防止噪声积累触发"""
        self._unreliable_streak += 1
        if self.state in (FSMState.ARMED, FSMState.PREDICT):
            if self._unreliable_streak >= 2:
                self._hard_reset()
        elif self.state == FSMState.IDLE:
            self._hard_reset()

    def _hard_reset(self):
        self.state              = FSMState.IDLE
        self.triggered          = False
        self.peak_vel           = 0.0
        self._smooth_vel        = 0.0
        self._smooth_retract    = 0.0
        self._dir_streak        = 0
        self._unreliable_streak = 0
        self._retract_ready     = False
        # last_fire_ts 不重置，用于 MIN_COOLDOWN_MS 保护

    def update(self, ts_s: float, frame_ts: float, norm_y: float,
               vel_y: float) -> Optional[float]:
        """
        返回触发速度 [0,1] 或 None。
        vel_y：上为正，下为负（归一化坐标/秒）
        """
        # 击打方向速度（down 触发：向下=正；up 触发：向上=正）
        if self.trigger_dir == 'down':
            strike_vel  = -vel_y   # 向下越快越大
            retract_vel =  vel_y   # 向上为收回
        else:
            strike_vel  =  vel_y
            retract_vel = -vel_y

        # EMA 平滑
        alpha = self.SMOOTH_ALPHA
        self._smooth_vel     = alpha * strike_vel  + (1 - alpha) * self._smooth_vel
        self._smooth_retract = alpha * retract_vel + (1 - alpha) * self._smooth_retract
        sv = self._smooth_vel
        rv = self._smooth_retract

        # 方向连续帧计数
        if strike_vel > 0:
            self._dir_streak = max(0, self._dir_streak) + 1
        else:
            self._dir_streak = min(0, self._dir_streak) - 1

        self._unreliable_streak = 0
        self.history.append((ts_s, norm_y, sv))
        p = g_params

        # ── COOLDOWN ────────────────────────────────────────────────
        if self.state == FSMState.COOLDOWN:
            # 实时追踪收回速度
            if rv > p.onset_lo:
                self._retract_ready = True

            # 快速连击：收回已确认 + 距上次触发超过最短间隔 + 新的快速下击
            elapsed_ms = (ts_s - self.last_fire_ts) * 1000
            if (self._retract_ready
                    and elapsed_ms >= MIN_COOLDOWN_MS
                    and sv > p.onset_hi
                    and self._dir_streak >= 2):
                return self._fire(ts_s)

            if ts_s < self.cooldown_end:
                return None
            # 冷却到期 → 进入 RETRACT（要求确认收回才解锁）
            self.state = FSMState.RETRACT
            self._retract_enter_ts = ts_s
            return None

        # ── RETRACT ─────────────────────────────────────────────────
        if self.state == FSMState.RETRACT:
            # 收回动作检测（速度较低也算，只要方向对）
            if rv > p.onset_lo * 0.4 or self._retract_ready:
                self._hard_reset()   # 收回确认 → 回 IDLE，可重新 ARMED
                return None
            # 超时保护：若长时间静止，自动解锁避免卡死
            if ts_s - self._retract_enter_ts > RETRACT_TIMEOUT_S:
                self._hard_reset()
                return None
            # 还没收回：忽略任何击打速度，等待
            return None

        # ── IDLE → ARMED ────────────────────────────────────────────
        if self.state == FSMState.IDLE:
            if sv > p.onset_lo:
                self.state    = FSMState.ARMED
                self.frame_ts = frame_ts
            return None

        # ── ARMED ───────────────────────────────────────────────────
        if self.state == FSMState.ARMED:
            self.peak_vel = max(self.peak_vel, sv)

            # 反向跳变 → 噪声，重置
            if self._dir_streak <= -JITTER_RESET_N:
                self._hard_reset()
                return None

            # ── Jerk 计算（平滑速度的变化率）──────────────────────────
            # 有意击打：从静止急剧加速 → Jerk 高
            # 无意晃动：速度缓慢变化     → Jerk 低
            # 两者速度峰值可能相近，但上升沿斜率差异显著
            jerk = self._compute_jerk()

            # 升入 PREDICT：速度过下限 AND Jerk 爆发 AND 方向连续确认
            # 不再用 onset_hi 作为唯一门控，改为"速度任意 + 爆发性"双条件
            if (sv > p.onset_lo
                    and jerk > p.jerk_thresh
                    and self._dir_streak >= self.DIR_CONFIRM_N):
                self.state    = FSMState.PREDICT
                self.frame_ts = frame_ts
            # 保留 onset_hi 作为 fallback：极高速度时即使 Jerk 未过阈值也升级
            # （应对极快速的连续击打，此时帧率限制导致 Jerk 计算失真）
            elif sv > p.onset_hi and self._dir_streak >= self.DIR_CONFIRM_N:
                self.state    = FSMState.PREDICT
                self.frame_ts = frame_ts
            elif sv < p.onset_lo * 0.4:
                self._hard_reset()
            return None

        # ── PREDICT ─────────────────────────────────────────────────
        if self.state == FSMState.PREDICT:
            self.peak_vel = max(self.peak_vel, sv)

            if g_predict_mode and sv > 1e-4:
                t_impact = self._predict_impact(norm_y, sv)
                if t_impact is not None and t_impact <= p.system_lat_s * 1.2:
                    return self._fire(ts_s)

            if not g_predict_mode:
                return self._fire(ts_s)

            if len(self.history) >= 2:
                prev_vel = list(self.history)[-2][2]
                if (not self.triggered
                        and self.peak_vel >= p.onset_hi
                        and prev_vel > sv * 1.25
                        and sv < p.onset_hi * 0.6):
                    return self._fire(ts_s)

            if (not self.triggered
                    and self.peak_vel >= p.onset_hi
                    and sv < p.onset_lo * 0.2):
                return self._fire(ts_s)

            return None

        return None

    def _compute_jerk(self) -> float:
        """
        计算当前帧的 Jerk（平滑击打速度的时间变化率，单位：归一化速度/s）。

        物理意义：
          · 有意击打：手从静止突然加速，sv 在 1~2 帧内从 0 跳到高值 → Jerk 高
          · 无意晃动：速度缓慢积累，sv 变化平缓 → Jerk 低
          · 与 onset_hi 配合：onset_hi 拦截高速慢升，Jerk 拦截低速急升

        只返回正向 Jerk（击打方向加速），负值（减速/反向）视为 0。
        """
        if len(self.history) < 2:
            return 0.0
        hist     = list(self.history)
        ts_curr, _, sv_curr = hist[-1]
        ts_prev, _, sv_prev = hist[-2]
        dt = ts_curr - ts_prev
        if dt < 1e-6:
            return 0.0
        return max(0.0, (sv_curr - sv_prev) / dt)

    def _predict_impact(self, norm_y: float, vel: float) -> Optional[float]:
        """
        用历史帧拟合二次多项式，预测到达 surface_y 的剩余时间（秒）。
        若轨迹数据不足，退化为线性估计。
        """
        p = g_params
        if self.trigger_dir == 'down':
            dist = norm_y - p.surface_y   # 还剩多远到达鼓面（向下）
        else:
            dist = p.surface_y - norm_y

        if dist <= 0:
            return 0.0   # 已过鼓面

        if len(self.history) >= 4:
            hist = list(self.history)
            ts_arr = np.array([h[0] for h in hist])
            y_arr  = np.array([h[1] for h in hist])
            ts_arr -= ts_arr[-1]   # 以当前帧为 t=0
            try:
                coeffs = np.polyfit(ts_arr, y_arr, 2)
                # 求解 poly(t) = surface_y
                a, b, c_coef = coeffs
                c_coef -= p.surface_y
                discriminant = b**2 - 4*a*c_coef
                if discriminant >= 0:
                    roots = [(-b + math.sqrt(discriminant))/(2*a),
                             (-b - math.sqrt(discriminant))/(2*a)]
                    pos_roots = [r for r in roots if r > 0]
                    if pos_roots:
                        return min(pos_roots)
            except Exception:
                pass

        # 退化：线性估计
        return dist / vel if vel > 1e-4 else None

    def _fire(self, ts_s: float) -> float:
        self.state           = FSMState.COOLDOWN
        self.cooldown_end    = ts_s + g_params.cooldown_ms / 1000.0
        self.triggered       = True
        self.last_fire_ts    = ts_s
        self._smooth_vel     = 0.0
        self._smooth_retract = 0.0
        self._dir_streak     = 0
        self._retract_ready  = False
        vel_norm = min(self.peak_vel / 0.16, 1.0)
        return vel_norm

# ════════════════════════════════════════════════════════════════════
# §7  延迟统计追踪
# ════════════════════════════════════════════════════════════════════

class LatencyTracker:
    """追踪并统计 frame_read → trigger 的检测延迟（ms）"""
    WINDOW = 60   # 最近 N 次样本

    def __init__(self):
        self._samples: Deque[float] = collections.deque(maxlen=self.WINDOW)

    def record(self, det_lag_ms: float):
        if 0 < det_lag_ms < 300:   # 过滤异常值
            self._samples.append(det_lag_ms)

    def reset(self):
        self._samples.clear()

    @property
    def stats(self) -> dict:
        if not self._samples:
            return dict(min=0, avg=0, max=0, p95=0, n=0)
        arr = np.array(self._samples)
        return dict(
            min = float(arr.min()),
            avg = float(arr.mean()),
            max = float(arr.max()),
            p95 = float(np.percentile(arr, 95)),
            n   = len(arr),
        )

# ════════════════════════════════════════════════════════════════════
# §8  可视化
# ════════════════════════════════════════════════════════════════════

def _pt(lm: NormLandmark, frame_w: int, frame_h: int,
        mid_hip_px: Tuple[int,int], trunk_ref: float) -> Tuple[int,int]:
    """归一化坐标 → 画面像素（x/y 分别乘以帧宽/帧高，消除长宽比误差）"""
    # lm.x 单位 = trunk_ref（基于帧高的 y 差），还原到帧宽像素需乘 frame_w
    # lm.y 单位 = trunk_ref（基于帧高的 y 差），还原到帧高像素需乘 frame_h
    x_px = mid_hip_px[0] - int(lm.x * trunk_ref * frame_w)
    y_px = mid_hip_px[1] - int(lm.y * trunk_ref * frame_h)
    return (
        max(0, min(frame_w - 1, x_px)),
        max(0, min(frame_h - 1, y_px)),
    )

def draw_skeleton(frame: np.ndarray, fd: FrameData,
                  fsm_states: dict, zone_active: dict):
    """在摄像头帧上绘制骨骼、关键点、区域高亮"""
    h, w = frame.shape[:2]
    lm = fd.landmarks

    if LM_LH not in lm or LM_RH not in lm:
        return

    # 用 MediaPipe 实际检测到的髋部中心（原始图像坐标），消除位置偏移
    mid_hip_px = (int(fd.mid_hip_x * w), int(fd.mid_hip_y * h))
    trunk_ref  = fd.trunk_ref      # 用于 x/y 还原的统一比例

    # 骨骼连线
    for (idx_a, idx_b) in SKELETON_SEGS:
        if idx_a not in lm or idx_b not in lm:
            continue
        if lm[idx_a].vis < 0.3 or lm[idx_b].vis < 0.3:
            continue
        pa = _pt(lm[idx_a], w, h, mid_hip_px, trunk_ref)
        pb = _pt(lm[idx_b], w, h, mid_hip_px, trunk_ref)
        cv2.line(frame, pa, pb, C['dim'], 2, cv2.LINE_AA)

    # 关键点圆
    for idx, nlm in lm.items():
        if nlm.vis < 0.4:
            continue
        px = _pt(nlm, w, h, mid_hip_px, trunk_ref)

        # 判断该节点当前是否处于不可靠区域（边界或低置信度）
        near_edge    = (nlm.x_raw < EDGE_MARGIN or nlm.x_raw > 1 - EDGE_MARGIN or
                        nlm.y_raw < EDGE_MARGIN or nlm.y_raw > 1 - EDGE_MARGIN)
        low_vis      = nlm.vis < VIS_TRIGGER
        unreliable   = near_edge or low_vis

        color = C['dim'] if unreliable else C['cyan']
        if idx in (LM_LW, LM_RW, LM_LA, LM_RA):
            ring_color = C['red'] if unreliable else C['amber']
            # 不可靠时用虚线感的红色双环提示
            cv2.circle(frame, px, 14, ring_color, 1, cv2.LINE_AA)
            cv2.circle(frame, px, 10, ring_color, 2, cv2.LINE_AA)
        cv2.circle(frame, px, 5, color, -1, cv2.LINE_AA)

    # FSM 状态圆（腕部旁边显示）
    wrist_lm_map = {'left_wrist': LM_LW, 'right_wrist': LM_RW,
                    'left_ankle': LM_LA, 'right_ankle': LM_RA}
    for limb_id, lm_idx in wrist_lm_map.items():
        if lm_idx not in lm:
            continue
        state = fsm_states.get(limb_id, FSMState.IDLE)
        color = FSM_COLORS[state]
        px = _pt(lm[lm_idx], w, h, mid_hip_px, trunk_ref)
        offset = (-30, -20) if 'left' in limb_id else (30, -20)
        cx = max(15, min(w-15, px[0] + offset[0]))
        cy = max(15, min(h-15, px[1] + offset[1]))
        cv2.circle(frame, (cx, cy), 8, color, -1, cv2.LINE_AA)
        cv2.putText(frame, FSM_LABELS[state][:4],
                    (cx - 12, cy + 16),
                    cv2.FONT_HERSHEY_PLAIN, 0.75, color, 1, cv2.LINE_AA)

def draw_hit_flash(frame: np.ndarray, flash_states: dict, fd: FrameData):
    """击打时在腕部附近绘制高亮光环"""
    h, w = frame.shape[:2]
    mid_hip_px = (int(fd.mid_hip_x * w), int(fd.mid_hip_y * h))
    trunk_ref  = fd.trunk_ref
    lm = fd.landmarks

    lm_map = {'left_wrist': LM_LW, 'right_wrist': LM_RW,
               'left_ankle': LM_LA, 'right_ankle': LM_RA}
    for limb_id, alpha in flash_states.items():
        if alpha <= 0 or limb_id not in lm_map:
            continue
        idx = lm_map[limb_id]
        if idx not in lm:
            continue
        px = _pt(lm[idx], w, h, mid_hip_px, trunk_ref)
        overlay = frame.copy()
        cv2.circle(overlay, px, int(40 * alpha + 10), C['green'], -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha * 0.45, frame, 1 - alpha * 0.45, 0, frame)
        cv2.circle(frame, px, int(40 * alpha + 10), C['green'], 2, cv2.LINE_AA)

def draw_zone_strips(frame: np.ndarray, fd: FrameData,
                     active_zones: Dict[str,str]):
    """在画面左右边缘绘制鼓区指示条"""
    h, w = frame.shape[:2]
    STRIP_W = 28
    STRIP_X_L = 4       # 左边条 X
    STRIP_X_R = w - STRIP_W - 4  # 右边条 X

    # 左腕区域（左边条）
    left_zones = [(zid, zd) for zid, zd in ZONE_DEFS.items()
                  if zd['limb'] == 'left_wrist']
    right_zones = [(zid, zd) for zid, zd in ZONE_DEFS.items()
                   if zd['limb'] == 'right_wrist']

    def draw_strip(zones_list, strip_x, active_zone):
        for zid, zd in zones_list:
            y_min_norm = max(zd['y_min'], -2.0)
            y_max_norm = min(zd['y_max'],  2.5)
            # 映射到屏幕：y=2.5(高)→top, y=-2(低)→bottom
            y_top    = int(h * (1 - (y_max_norm + 2.0) / 4.5))
            y_bottom = int(h * (1 - (y_min_norm + 2.0) / 4.5))
            y_top    = max(0, y_top)
            y_bottom = min(h - 1, y_bottom)
            if y_bottom <= y_top:
                continue
            color = zd['color']
            bright = (zid == active_zone)
            alpha = 0.8 if bright else 0.25
            overlay = frame.copy()
            cv2.rectangle(overlay, (strip_x, y_top), (strip_x + STRIP_W, y_bottom),
                          color, -1)
            cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
            cv2.rectangle(frame, (strip_x, y_top), (strip_x + STRIP_W, y_bottom),
                          color, 1)
            if bright:
                cv2.rectangle(frame, (strip_x-2, y_top-2),
                              (strip_x + STRIP_W + 2, y_bottom + 2), color, 2)
            # 标签
            label_y = (y_top + y_bottom) // 2
            cv2.putText(frame, zd['label'][:6],
                        (strip_x + 2, label_y + 4),
                        cv2.FONT_HERSHEY_PLAIN, 0.65,
                        C['white'] if bright else C['dim'], 1, cv2.LINE_AA)

    draw_strip(left_zones,  STRIP_X_L, active_zones.get('left_wrist'))
    draw_strip(right_zones, STRIP_X_R, active_zones.get('right_wrist'))

def draw_vel_bar(canvas: np.ndarray, x: int, y: int,
                 vel: float, label: str, color):
    """绘制单个速度条（垂直）"""
    BAR_H, BAR_W = 80, 14
    # 背景
    cv2.rectangle(canvas, (x, y), (x + BAR_W, y + BAR_H), C['border'], -1)
    # 填充
    fill_h = int(min(1.0, abs(vel) / 0.16) * BAR_H)
    cv2.rectangle(canvas, (x, y + BAR_H - fill_h), (x + BAR_W, y + BAR_H), color, -1)
    # onset_lo 线
    lo_y = y + BAR_H - int(g_params.onset_lo / 0.16 * BAR_H)
    hi_y = y + BAR_H - int(g_params.onset_hi / 0.16 * BAR_H)
    cv2.line(canvas, (x, lo_y), (x + BAR_W, lo_y), C['amber'], 1)
    cv2.line(canvas, (x, hi_y), (x + BAR_W, hi_y), C['red'],   1)
    cv2.putText(canvas, label, (x - 2, y + BAR_H + 14),
                cv2.FONT_HERSHEY_PLAIN, 0.75, C['dim'], 1, cv2.LINE_AA)

def draw_waveform(canvas: np.ndarray, x: int, y: int, w: int, h: int,
                  history_l: Deque, history_r: Deque, title: str):
    """绘制双腕速度波形（迷你示波器）"""
    cv2.rectangle(canvas, (x, y), (x+w, y+h), C['border'], 1)
    cv2.putText(canvas, title, (x+4, y+12),
                cv2.FONT_HERSHEY_PLAIN, 0.8, C['dim'], 1, cv2.LINE_AA)
    mid_y = y + h // 2
    cv2.line(canvas, (x, mid_y), (x+w, mid_y), C['border'], 1)

    max_vel = 0.20   # 最大速度显示范围
    for hist, col in ((history_l, C['cyan']), (history_r, C['amber'])):
        pts = list(hist)
        n = len(pts)
        if n < 2:
            continue
        prev_pt = None
        for i, v in enumerate(pts):
            px = x + int(i / max(HISTORY_N-1,1) * w)
            pv = max(-max_vel, min(max_vel, v))
            py = mid_y - int(pv / max_vel * (h//2 - 4))
            pt = (px, py)
            if prev_pt:
                cv2.line(canvas, prev_pt, pt, col, 1, cv2.LINE_AA)
            prev_pt = pt

    # onset 阈值线
    for thresh, col in ((g_params.onset_lo, C['amber']), (g_params.onset_hi, C['red'])):
        ty = mid_y - int(thresh / max_vel * (h//2 - 4))
        cv2.line(canvas, (x, ty), (x+w, ty), col, 1)
        ty2 = mid_y + int(thresh / max_vel * (h//2 - 4))
        cv2.line(canvas, (x, ty2), (x+w, ty2), col, 1)

def draw_panel(panel: np.ndarray, lat_tracker: LatencyTracker,
               hit_log: List[dict], vel_hist_l: Deque, vel_hist_r: Deque,
               fsm_states: dict, audio: AudioEngine, fps: float,
               last_fd: Optional[FrameData] = None):
    """绘制右侧信息面板（v2.0: 含姿态数据）"""
    panel[:] = (*C['panel'], 255)[:3]   # 背景色
    ph, pw = panel.shape[:2]
    cx = pw // 2

    # ── PIL 文字渲染（支持中文）──────────────────────────────────────
    _pil = Image.fromarray(panel[:, :, ::-1])  # BGR → RGB
    _draw = ImageDraw.Draw(_pil)

    def txt(s, rx, ry, scale=0.85, color=None, bold=False):
        color = color or C['text']
        size  = max(9, int(scale * 14))
        font  = _cn_font(size + (2 if bold else 0))
        rgb   = (color[2], color[1], color[0])   # BGR → RGB
        _draw.text((rx, ry - size), s, font=font, fill=rgb)

    def htxt(s, ry, scale=0.85, color=None):
        color = color or C['text']
        size  = max(9, int(scale * 14))
        font  = _cn_font(size)
        bbox  = _draw.textbbox((0, 0), s, font=font)
        tw    = bbox[2] - bbox[0]
        txt(s, cx - tw // 2, ry, scale, color)

    # ── 标题 ──────────────────────────────────────────────────────
    htxt('AIRBEAT SPIKE', 22, 1.1, C['cyan'])
    htxt('v2.0 · 姿态门控验证', 38, 0.75, C['dim'])
    cv2.line(panel, (8, 48), (pw-8, 48), C['border'], 1)

    # ── FPS / 模式 ─────────────────────────────────────────────────
    mode_label = ('PREDICT' if g_predict_mode else 'THRESHOLD')
    mode_color = C['green'] if g_predict_mode else C['amber']
    txt(f'FPS  {fps:5.1f}', 10, 66, 0.8, C['dim'])
    txt(f'MODE {mode_label}', 10, 80, 0.8, mode_color)
    txt(f'AUDIO {"OK" if AUDIO_OK else "OFF"}',
        pw-60, 66, 0.8, C['green'] if AUDIO_OK else C['red'])
    cv2.line(panel, (8, 90), (pw-8, 90), C['border'], 1)

    # ── 姿态分析（v2.0 新增）──────────────────────────────────────
    txt('── 手臂姿态 ──', 8, 106, 0.8, C['dim'])
    _dir_cn = {'up': '↑上', 'down': '↓下', 'horizontal': '→横', 'unknown': '？'}
    _zone_cn = {'high': '高区✓', 'mid': '中区✓', 'low': '低区✓', 'none': '无匹配'}
    for i, (side, label) in enumerate([('left', '左臂'), ('right', '右臂')]):
        col_x = 10 + i * (pw // 2)
        txt(f'【{label}】', col_x, 122, 0.78, C['cyan'] if i == 0 else C['amber'])
        if last_fd and side in last_fd.arm_postures:
            ap = last_fd.arm_postures[side]
            # 大臂-躯干角
            txt(f'大臂角 {ap.upper_arm_angle:5.1f}°', col_x, 138, 0.72, C['text'])
            # 肘角
            txt(f'肘  角 {ap.elbow_angle:5.1f}°', col_x, 152, 0.72, C['text'])
            # 小臂方向
            dir_label = _dir_cn.get(ap.forearm_dir, '？')
            txt(f'小臂向 {dir_label}', col_x, 166, 0.72, C['text'])
            # 前臂主导比
            dom_col = C['green'] if ap.forearm_dominance >= PostureAnalyzer.FOREARM_DOMINANCE_MIN else C['red']
            txt(f'臂速比 {ap.forearm_dominance:.1f}', col_x, 180, 0.72, dom_col)
            # 姿态区域判定
            zone_label = _zone_cn.get(ap.posture_zone, '？')
            zone_col = C['green'] if ap.posture_zone != 'none' else C['dim']
            txt(f'姿态→ {zone_label}', col_x, 194, 0.72, zone_col)
        else:
            txt('无数据', col_x, 138, 0.72, C['dim'])
    cv2.line(panel, (8, 208), (pw-8, 208), C['border'], 1)

    # ── 参数显示 ───────────────────────────────────────────────────
    txt('── 触发参数 ──', 8, 224, 0.8, C['dim'])
    txt(f'onset_lo  {g_params.onset_lo:.3f}', 10, 240, 0.75, C['amber'])
    txt(f'onset_hi  {g_params.onset_hi:.3f}', pw//2, 240, 0.75, C['amber'])
    txt(f'jerk_thr  {g_params.jerk_thresh:.1f}', 10, 254, 0.75, C['cyan'])
    txt(f'cooldown  {g_params.cooldown_ms:.0f}ms', pw//2, 254, 0.75, C['amber'])
    cv2.line(panel, (8, 266), (pw-8, 266), C['border'], 1)

    # ── 延迟统计 ───────────────────────────────────────────────────
    s = lat_tracker.stats
    txt('── 延迟统计 ──', 8, 282, 0.78, C['dim'])
    txt(f'avg {s["avg"]:5.1f}ms', 10, 298, 0.75,
        C['green'] if s['avg'] < 30 else C['amber'])
    txt(f'P95 {s["p95"]:5.1f}ms', pw//2, 298, 0.75,
        C['green'] if s['p95'] < 40 else C['red'])
    est_total = s['avg'] + audio.audio_latency_ms
    total_col = C['green'] if est_total < 30 else (C['amber'] if est_total < 50 else C['red'])
    txt(f'总延迟 ~{est_total:.0f}ms (N={s["n"]})', 10, 312, 0.78, total_col, bold=True)
    cv2.line(panel, (8, 324), (pw-8, 324), C['border'], 1)

    # ── FSM 状态 ───────────────────────────────────────────────────
    txt('── FSM 状态 ──', 8, 340, 0.78, C['dim'])
    limb_labels = [('left_wrist','L腕'), ('right_wrist','R腕'),
                   ('left_ankle','L踝'), ('right_ankle','R踝')]
    for i, (lid, label) in enumerate(limb_labels):
        state = fsm_states.get(lid, FSMState.IDLE)
        col   = FSM_COLORS[state]
        rx    = 10 + (i % 2) * (pw//2 - 5)
        ry    = 355 + (i // 2) * 16
        cv2.circle(panel, (rx + 5, ry - 5), 5, col, -1, cv2.LINE_AA)
        txt(f'{label} {FSM_LABELS[state]}', rx + 13, ry, 0.75, col)
    cv2.line(panel, (8, 388), (pw-8, 388), C['border'], 1)

    # ── 速度条 ────────────────────────────────────────────────────
    txt('── 腕速 ──', 8, 404, 0.78, C['dim'])
    lv = list(vel_hist_l)[-1] if vel_hist_l else 0.0
    rv = list(vel_hist_r)[-1] if vel_hist_r else 0.0
    draw_vel_bar(panel, 20,  418, lv, 'L', C['cyan'])
    draw_vel_bar(panel, 50,  418, rv, 'R', C['amber'])
    txt('lo', 72, 448, 0.6, C['amber'])
    txt('hi', 72, 436, 0.6, C['red'])

    # ── 波形图 ────────────────────────────────────────────────────
    wf_y = 505
    cv2.line(panel, (8, wf_y - 8), (pw-8, wf_y - 8), C['border'], 1)
    draw_waveform(panel, 8, wf_y, pw-16, 70, vel_hist_l, vel_hist_r, 'vel history')
    cv2.line(panel, (8, wf_y + 76), (pw-8, wf_y + 76), C['border'], 1)

    # ── 击打日志 ──────────────────────────────────────────────────
    log_y0 = wf_y + 86
    txt('── 击打日志 ──', 8, log_y0, 0.78, C['dim'])
    for i, h in enumerate(reversed(hit_log[-HIT_LOG_N:])):
        ry = log_y0 + 14 + i * 15
        if ry > ph - 55:
            break
        age = time.perf_counter() - h['ts']
        alpha = max(0.3, 1.0 - age / 3.0)
        col = tuple(int(v * alpha) for v in ZONE_DEFS[h['zone']]['color']) if h['zone'] in ZONE_DEFS else C['text']
        txt(f"{h['zone']:<10} v={h['vel']:.2f} {h['det_ms']:.0f}ms",
            10, ry, 0.68, col)

    # ── 操作说明 ──────────────────────────────────────────────────
    cv2.line(panel, (8, ph-52), (pw-8, ph-52), C['border'], 1)
    for i, s_ in enumerate(['Q退出  R重置  C校准',
                             'P切换预判  1-6测试鼓声']):
        txt(s_, 8, ph - 38 + i * 15, 0.72, C['dim'])

    # ── PIL 文字写回 panel ────────────────────────────────────────────
    panel[:] = np.array(_pil)[:, :, ::-1]  # RGB → BGR

# ════════════════════════════════════════════════════════════════════
# §9  主管线
# ════════════════════════════════════════════════════════════════════

class SpikePipeline:
    def __init__(self, camera_id: int, cam_w: int, cam_h: int):
        self.camera_id = camera_id
        self.cam_w     = cam_w
        self.cam_h     = cam_h

        # 子模块
        self.samples    = precompute_samples()
        self.audio      = AudioEngine(self.samples)
        self.normalizer = CoordNormalizer()
        self.zone_res   = ZoneResolver()
        self.lat_track  = LatencyTracker()
        self.posture    = PostureAnalyzer()   # v2.0 姿态分析器

        # 每个肢体的触发器（方向由区域定义决定）
        self.triggers: Dict[str, LimbTrigger] = {
            'left_wrist':  LimbTrigger('left_wrist',  'down'),
            'right_wrist': LimbTrigger('right_wrist', 'down'),
            'left_ankle':  LimbTrigger('left_ankle',  'up'),
            'right_ankle': LimbTrigger('right_ankle', 'up'),
        }

        # 状态
        self.prev_frame: Optional[FrameData] = None
        self.last_fd:    Optional[FrameData] = None   # 最后一帧（供UI读取）
        self.hit_log:    List[dict]          = []
        self.flash_states: Dict[str, float]  = {lid: 0.0 for lid in LIMB_IDS}
        self.fsm_states:   Dict[str, FSMState] = {lid: FSMState.IDLE for lid in LIMB_IDS}
        self.active_zones: Dict[str, str]    = {}
        self.vel_hist_l: Deque[float]        = collections.deque(maxlen=HISTORY_N)
        self.vel_hist_r: Deque[float]        = collections.deque(maxlen=HISTORY_N)

        self.fps_deque: Deque[float] = collections.deque(maxlen=30)
        self.paused   = False

    def run(self):
        self.audio.start()

        # MediaPipe 姿态检测
        _model_path = _ensure_pose_model()
        _base_opts  = _mp_python.BaseOptions(model_asset_path=_model_path)
        _pose_opts  = _mp_vision.PoseLandmarkerOptions(
            base_options                  = _base_opts,
            running_mode                  = _mp_vision.RunningMode.VIDEO,
            num_poses                     = 1,
            min_pose_detection_confidence = 0.6,
            min_pose_presence_confidence  = 0.5,
            min_tracking_confidence       = 0.5,
        )
        mp_pose = _mp_vision.PoseLandmarker.create_from_options(_pose_opts)
        _start_ts_ms = int(time.perf_counter() * 1000)

        cap = cv2.VideoCapture(self.camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cam_h)
        cap.set(cv2.CAP_PROP_FPS,  60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # 关键：禁止积压

        WIN_W = self.cam_w + PANEL_W
        WIN_H = self.cam_h
        cv2.namedWindow('AIRBEAT Spike', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('AIRBEAT Spike', WIN_W, WIN_H)

        # 参数调节窗口
        self._setup_trackbars()

        canvas = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
        panel  = np.zeros((WIN_H, PANEL_W, 3), dtype=np.uint8)

        print(f"\n▶  摄像头启动 | {self.cam_w}×{self.cam_h} | 按 Q 退出\n")

        prev_ts = time.perf_counter()
        while True:
            frame_read_ts = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            # FPS 计算
            now = time.perf_counter()
            self.fps_deque.append(1.0 / max(now - prev_ts, 1e-4))
            prev_ts = now
            fps = sum(self.fps_deque) / len(self.fps_deque)

            # 镜像 + 颜色转换
            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            _ts_ms  = int(time.perf_counter() * 1000) - _start_ts_ms
            _mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = mp_pose.detect_for_video(_mp_img, _ts_ms)

            if not self.paused and results.pose_landmarks:
                fd = self.normalizer.normalize(_LMListAdapter(results.pose_landmarks[0]))
                if fd:
                    if self.prev_frame:
                        fd = self.normalizer.compute_velocities(fd, self.prev_frame)
                    # v2.0: 姿态分析
                    fd = self.posture.analyze(fd)
                    self._process_frame(fd, frame_read_ts)
                    self.prev_frame = fd
                    self.last_fd = fd

                    # 可视化
                    draw_zone_strips(frame, fd, self.active_zones)
                    draw_hit_flash(frame, self.flash_states, fd)
                    draw_skeleton(frame, fd, self.fsm_states, self.active_zones)

            # 衰减高亮
            for lid in self.flash_states:
                self.flash_states[lid] = max(0.0, self.flash_states[lid] - 0.07)

            # 合成最终帧
            draw_panel(panel, self.lat_track, self.hit_log,
                       self.vel_hist_l, self.vel_hist_r,
                       self.fsm_states, self.audio, fps,
                       self.last_fd)
            canvas[:, :self.cam_w] = frame
            canvas[:, self.cam_w:] = panel
            cv2.imshow('AIRBEAT Spike', canvas)

            # 键盘处理
            key = cv2.waitKey(1) & 0xFF
            if not self._handle_key(key):
                break

        self.audio.stop()
        cap.release()
        cv2.destroyAllWindows()
        mp_pose.close()
        print("\n▶  退出。最终延迟统计：")
        s = self.lat_track.stats
        print(f"   检测延迟  avg={s['avg']:.1f}ms  P95={s['p95']:.1f}ms  "
              f"min={s['min']:.1f}ms  max={s['max']:.1f}ms  N={s['n']}")
        print(f"   音频缓冲 ~{self.audio.audio_latency_ms:.1f}ms")
        print(f"   总延迟估算 ~{s['avg']+self.audio.audio_latency_ms:.1f}ms\n")

    # ── 帧处理 ────────────────────────────────────────────────────
    def _process_frame(self, fd: FrameData, frame_read_ts: float):
        for limb_id, trigger in self.triggers.items():
            lm_idx = LIMB_LM[limb_id]
            if lm_idx not in fd.landmarks:
                trigger.force_reset()
                continue
            nlm = fd.landmarks[lm_idx]

            # ── 可靠性检查 ────────────────────────────────────────
            # ① visibility 过低：遮挡/交叠导致检测不可信
            if nlm.vis < VIS_TRIGGER:
                trigger.force_reset()
                continue

            # ② 靠近帧边界：MediaPipe 在边缘外推时误差显著增大
            near_edge = (nlm.x_raw < EDGE_MARGIN or nlm.x_raw > 1 - EDGE_MARGIN or
                         nlm.y_raw < EDGE_MARGIN or nlm.y_raw > 1 - EDGE_MARGIN)
            if near_edge:
                trigger.force_reset()
                continue
            # ─────────────────────────────────────────────────────

            vy = fd.velocities.get(lm_idx, (0.0, 0.0))[1]   # norm y vel

            # 速度历史（用于波形显示）
            if limb_id == 'left_wrist':
                self.vel_hist_l.append(-vy)   # 向下为正
            elif limb_id == 'right_wrist':
                self.vel_hist_r.append(-vy)

            # 区域解析
            zone_id = self.zone_res.resolve(limb_id, nlm.y)
            if zone_id:
                self.active_zones[limb_id] = zone_id

            # FSM 触发
            triggered_vel = trigger.update(fd.ts_s, frame_read_ts, nlm.y, vy)
            self.fsm_states[limb_id] = trigger.state

            if triggered_vel is not None and zone_id:
                # v2.0 姿态门控：检查手臂姿态是否符合该区域要求
                side = 'left' if 'left' in limb_id else 'right'
                posture_ok = self.posture.check_posture_for_zone(zone_id, side, fd)
                # v2.0 前臂主导检查（仅手腕触发器需要）
                forearm_ok = True
                if 'wrist' in limb_id:
                    ap = fd.arm_postures.get(side)
                    if ap and ap.forearm_dominance < PostureAnalyzer.FOREARM_DOMINANCE_MIN:
                        forearm_ok = False

                if not posture_ok or not forearm_ok:
                    # 姿态不符合，抑制触发，重置FSM避免状态残留
                    trigger._hard_reset()
                    continue

                det_lag_ms = (fd.ts_s - frame_read_ts) * 1000
                self.lat_track.record(det_lag_ms)
                sample_id = ZONE_DEFS[zone_id]['sample']
                self.audio.play(sample_id, triggered_vel)
                self.flash_states[limb_id] = 1.0

                hit = dict(zone=zone_id, vel=triggered_vel,
                           det_ms=det_lag_ms, ts=time.perf_counter(),
                           posture=fd.arm_postures.get(side))
                self.hit_log.append(hit)
                if len(self.hit_log) > 200:
                    self.hit_log = self.hit_log[-100:]

                ap_info = fd.arm_postures.get(side)
                dom_str = f"dom={ap_info.forearm_dominance:.1f}" if ap_info else ""
                print(f"  🥁 {zone_id:<12}  vel={triggered_vel:.2f}  "
                      f"det={det_lag_ms:.1f}ms  {dom_str}  "
                      f"mode={'predict' if g_predict_mode else 'thresh'}")

    # ── 键盘 ──────────────────────────────────────────────────────
    def _handle_key(self, key: int) -> bool:
        global g_predict_mode
        if key == ord('q') or key == 27:
            return False
        elif key == ord('r'):
            self.lat_track.reset()
            self.hit_log.clear()
            print("  ↩  统计已重置")
        elif key == ord('c'):
            self.normalizer.recalibrate()
            print("  ↩  躯干长度重新校准（下一帧生效）")
        elif key == ord('p'):
            g_predict_mode = not g_predict_mode
            print(f"  ↩  预判模式: {'开启' if g_predict_mode else '关闭（阈值模式）'}")
        elif key == ord(' '):
            self.paused = not self.paused
            print(f"  ↩  {'暂停' if self.paused else '继续'}")
        elif key in KEY_TO_SAMPLE:
            sid = KEY_TO_SAMPLE[key]
            self.audio.play(sid, 0.75)
            print(f"  ↩  手动播放: {sid}")
        return True

    # ── 滑块设置 ─────────────────────────────────────────────────
    def _setup_trackbars(self):
        """在独立小窗口中创建参数调节滑块"""
        WIN = 'AIRBEAT · 参数调节'
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, 420, 180)

        # onset_lo: trackbar 1~100 → value 0.001~0.100
        def on_lo(v):
            g_params.onset_lo = v * 0.001
            # 确保 lo < hi
            if g_params.onset_lo >= g_params.onset_hi:
                g_params.onset_hi = g_params.onset_lo + 0.005

        # onset_hi: trackbar 1~150 → value 0.001~0.150
        def on_hi(v):
            g_params.onset_hi = max(g_params.onset_lo + 0.005, v * 0.001)

        def on_cool(v):
            g_params.cooldown_ms = float(max(50, v))

        # surface_y: trackbar 0~100, center=50 → -0.50~+0.50
        def on_surf(v):
            g_params.surface_y = (v - 50) * 0.01

        def on_jerk(v):
            g_params.jerk_thresh = max(0.1, v * 0.1)

        cv2.createTrackbar('onset_lo  ×0.001', WIN,
                           int(g_params.onset_lo * 1000), 200, on_lo)
        cv2.createTrackbar('onset_hi  ×0.001', WIN,
                           int(g_params.onset_hi * 1000), 300, on_hi)
        cv2.createTrackbar('jerk_thr  ×0.1',   WIN,
                           int(g_params.jerk_thresh * 10), 80, on_jerk)
        cv2.createTrackbar('cooldown_ms',       WIN,
                           int(g_params.cooldown_ms), 600, on_cool)
        cv2.createTrackbar('surface_y +50×0.01', WIN,
                           int(g_params.surface_y * 100 + 50), 100, on_surf)

        # 显示说明文字（使用 PIL 渲染中文，修复乱码）
        info = np.zeros((260, 420, 3), np.uint8)
        info[:] = C['panel']
        _info_pil = Image.fromarray(info[:, :, ::-1])
        _info_draw = ImageDraw.Draw(_info_pil)
        font_s = _cn_font(12)
        lines = [
            ('── 参数说明 ──', C['cyan']),
            ('onset_lo: 进入ARMED的最低速度', C['dim']),
            ('  速度低于此值的运动会被直接忽略', C['dim']),
            ('onset_hi: 极高速fallback触发阈值', C['dim']),
            ('  即使Jerk不足，速度超此值仍触发', C['dim']),
            ('jerk_thr: 加速度变化率（爆发性）', C['cyan']),
            ('  ↑调高=减少慢速误触  ↓调低=更灵敏', C['dim']),
            ('cooldown: 触发后冷却期(ms)', C['dim']),
            ('surface_y: 虚拟鼓面位置(预判模式)', C['dim']),
            ('', C['dim']),
            ('v2.0 姿态门控: 手臂角度+前臂主导', C['green']),
            ('  仅在正确击打姿态下才触发', C['dim']),
        ]
        for i, (ln, col) in enumerate(lines):
            rgb = (col[2], col[1], col[0])
            _info_draw.text((8, 4 + i * 20), ln, font=font_s, fill=rgb)
        info[:] = np.array(_info_pil)[:, :, ::-1]
        cv2.imshow(WIN, info)

# ════════════════════════════════════════════════════════════════════
# §10  入口
# ════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description='AIRBEAT Spike v2.0')
    ap.add_argument('--camera', type=int, default=0, help='摄像头索引')
    ap.add_argument('--width',  type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    args = ap.parse_args()

    print("""
╔══════════════════════════════════════════════════════════╗
║  AIRBEAT Spike v2.0  —  姿态门控打击乐验证原型          ║
╚══════════════════════════════════════════════════════════╝
    """)

    pipeline = SpikePipeline(args.camera, args.width, args.height)
    pipeline.run()

if __name__ == '__main__':
    main()