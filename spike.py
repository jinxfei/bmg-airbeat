#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════╗
║  AIRBEAT Spike v2.0  —  姿态区域映射 · 8触发区 · 跺脚检测       ║
║                                                                  ║
║  v2 改动要点：                                                   ║
║  · 8触发区: 左/右手各3区(高/中/低) + 左/右脚各1区               ║
║  · 区域判定: 肘腕向量方向角决定高/中/低，不再依赖腕部绝对高度    ║
║    - 高区: 腕在肘上方，肘腕向量与垂直向上夹角 < 阈值(默认40°)   ║
║    - 低区: 腕在肘下方，肘腕向量与垂直向下夹角 < 阈值(默认40°)   ║
║    - 中区: 其余（肘腕向量接近水平）                              ║
║  · 大臂贴身防误触: 肩肘-躯干夹角 < 阈值时乘上提高触发门槛       ║
║  · 脚踏检测: 抬脚+落脚双阶段FSM区分行走与跺脚                   ║
║  · 所有角度/速度参数均可通过参数窗口滑块实时调整                 ║
║                                                                  ║
║  依赖: pip install mediapipe opencv-python sounddevice numpy pillow ║
║  运行: python spike_v2.py                                        ║
║  按键: Q退出  R重置统计  C重新校准  P切换预判模式  Space暂停     ║
║        1-6手动测试鼓声                                            ║
╚══════════════════════════════════════════════════════════════════╝
"""

import sys, os, argparse, time, queue, collections, threading, math, json
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, List, Dict, Tuple, Deque
import functools

import cv2
import mediapipe as mp
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@functools.lru_cache(maxsize=16)
def _cn_font(size: int) -> ImageFont.FreeTypeFont:
    for path in [
        r'C:/Windows/Fonts/msyh.ttc', r'C:/Windows/Fonts/msyhbd.ttc',
        r'C:/Windows/Fonts/simhei.ttf', r'C:/Windows/Fonts/simsun.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/System/Library/Fonts/PingFang.ttc',
        '/Library/Fonts/Arial Unicode MS.ttf',
    ]:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


try:
    import sounddevice as sd
    AUDIO_OK = True
except ImportError:
    AUDIO_OK = False
    print("⚠  sounddevice 未安装，将无音频输出。  pip install sounddevice\n")


# ════════════════════════════════════════════════════════════════════
# §1  常量 & 配置
# ════════════════════════════════════════════════════════════════════

SR         = 44100
AUDIO_BUF  = 128
MAX_VOICES = 24
PANEL_W    = 400
HISTORY_N  = 90
HIT_LOG_N  = 10

# MediaPipe 关键点索引
LM_LS, LM_RS = 11, 12   # 肩
LM_LE, LM_RE = 13, 14   # 肘
LM_LW, LM_RW = 15, 16   # 腕
LM_LH, LM_RH = 23, 24   # 髋
LM_LK, LM_RK = 25, 26   # 膝
LM_LA, LM_RA = 27, 28   # 踝

SKELETON_SEGS = [
    (LM_LS, LM_RS), (LM_LS, LM_LE), (LM_LE, LM_LW),
    (LM_RS, LM_RE), (LM_RE, LM_RW),
    (LM_LS, LM_LH), (LM_RS, LM_RH), (LM_LH, LM_RH),
    (LM_LH, LM_LK), (LM_LK, LM_LA),
    (LM_RH, LM_RK), (LM_RK, LM_RA),
]

# BGR 颜色表
C = dict(
    bg=(10, 15, 22), panel=(14, 20, 30), border=(35, 55, 80),
    cyan=(220, 200, 55), green=(80, 210, 80), amber=(55, 190, 230),
    red=(80, 80, 230), purple=(200, 110, 170), blue=(230, 140, 65),
    dim=(80, 100, 120), text=(200, 215, 232), white=(255, 255, 255),
    orange=(50, 160, 255), gold=(40, 210, 255),
)

# ── 8触发区定义 ────────────────────────────────────────────────────
# 区域分配: 左手3区 + 右手3区 + 左脚 + 右脚
# color: BGR；side/suffix 仅用于逻辑分组，不再有 y_min/y_max
ZONE_DEFS: Dict[str, dict] = {
    # ── 左手 ──
    'left_high':  dict(limb='left_wrist',  sample='crash',     color=(50,  200, 255), label='L HIGH'),
    'left_mid':   dict(limb='left_wrist',  sample='snare',     color=(100, 150, 240), label='L MID'),
    'left_low':   dict(limb='left_wrist',  sample='floor_tom', color=(210, 100, 255), label='L LOW'),
    # ── 右手 ──
    'right_high': dict(limb='right_wrist', sample='hihat',     color=(255, 215,  50), label='R HIGH'),
    'right_mid':  dict(limb='right_wrist', sample='tom',       color=(80,  230, 130), label='R MID'),
    'right_low':  dict(limb='right_wrist', sample='snare',     color=(100, 180, 240), label='R LOW'),
    # ── 脚 ──
    'kick_left':  dict(limb='left_ankle',  sample='kick',      color=(50,  140, 255), label='KICK L'),
    'kick_right': dict(limb='right_ankle', sample='kick',      color=(80,  180, 255), label='KICK R'),
}

LIMB_IDS = ['left_wrist', 'right_wrist', 'left_ankle', 'right_ankle']
LIMB_LM  = {
    'left_wrist':  LM_LW, 'right_wrist': LM_RW,
    'left_ankle':  LM_LA, 'right_ankle': LM_RA,
}

EDGE_MARGIN    = 0.10
VIS_TRIGGER    = 0.65
JITTER_RESET_N = 3

KEY_TO_SAMPLE = {
    ord('1'): 'kick',      ord('2'): 'floor_tom', ord('3'): 'snare',
    ord('4'): 'tom',       ord('5'): 'hihat',     ord('6'): 'crash',
}

# ── MediaPipe Tasks 适配 ───────────────────────────────────────────
def _ensure_pose_model(fn: str = 'pose_landmarker_full.task') -> str:
    if not os.path.exists(fn):
        import urllib.request
        url = ('https://storage.googleapis.com/mediapipe-models/'
               'pose_landmarker/pose_landmarker_full/float16/latest/'
               'pose_landmarker_full.task')
        print('▶  首次运行：下载姿态模型 (~30MB)...', end='', flush=True)
        urllib.request.urlretrieve(url, fn)
        print(' 完成')
    return fn


class _LMListAdapter:
    __slots__ = ('landmark',)
    def __init__(self, lms): self.landmark = lms


# ════════════════════════════════════════════════════════════════════
# §2  鼓声合成（纯数值，无需音频文件）
# ════════════════════════════════════════════════════════════════════

def _synth_kick(sr=SR, dur=0.75):
    n = int(sr * dur); t = np.linspace(0, dur, n, False)
    pitch = 38 + 147 * np.exp(-t * 42)
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    body  = np.sin(phase) * np.exp(-t * 5.0) * 0.90
    body += np.sin(2 * phase) * np.exp(-t * 11) * 0.18
    click = np.random.default_rng(0).standard_normal(n) * np.exp(-t * 220) * 0.40
    rumble = np.sin(2 * np.pi * 52 * t) * np.exp(-t * 2.8) * 0.14
    return np.clip(body + click + rumble, -1, 1).astype(np.float32)

def _synth_snare(sr=SR, dur=0.35):
    n = int(sr * dur); t = np.linspace(0, dur, n, False)
    rng = np.random.default_rng(1)
    body  = np.sin(2*np.pi*180*t)*np.exp(-t*30)*0.28 + np.sin(2*np.pi*330*t)*np.exp(-t*38)*0.14
    crack = rng.standard_normal(n).astype(np.float32)*np.exp(-t*65)*0.55
    wire  = rng.standard_normal(n).astype(np.float32)*np.exp(-t*9)*0.38
    wire_hp = np.concatenate([[0.0], np.diff(wire)]) * 0.55
    return np.clip(body + crack + wire + wire_hp, -1, 1).astype(np.float32)

def _synth_hihat(sr=SR, dur=0.13):
    n = int(sr * dur); t = np.linspace(0, dur, n, False)
    rng = np.random.default_rng(2)
    partials = [(3150,95),(4450,105),(5600,115),(6300,120),(7920,128),(9980,135),(12600,142),(15900,150)]
    sig = np.zeros(n, np.float32)
    for f, d in partials:
        if f < sr / 2: sig += np.sin(2*np.pi*f*t).astype(np.float32)*np.exp(-t*d)*0.13
    noise = rng.standard_normal(n).astype(np.float32)*np.exp(-t*70)*0.35
    return np.clip(sig + noise, -1, 1).astype(np.float32)

def _synth_crash(sr=SR, dur=2.5):
    n = int(sr * dur); t = np.linspace(0, dur, n, False)
    rng = np.random.default_rng(3)
    parts = [(148,1.2),(235,1.8),(373,2.5),(592,3.5),(940,5.0),(1492,8.0),(2369,13),(3760,22),(5970,36),(9477,58)]
    sig = np.zeros(n, np.float32)
    for f, d in parts: sig += np.sin(2*np.pi*f*t).astype(np.float32)*np.exp(-t*d)/len(parts)
    attack = rng.standard_normal(n).astype(np.float32)*np.exp(-t*40)*0.60
    tail   = rng.standard_normal(n).astype(np.float32)*np.exp(-t*3.5)*0.16
    return np.clip(sig*0.55+attack+tail, -1, 1).astype(np.float32)

def _synth_tom(sr=SR, dur=0.52):
    n = int(sr * dur); t = np.linspace(0, dur, n, False)
    pitch = 100 + 190*np.exp(-t*32); phase = 2*np.pi*np.cumsum(pitch)/sr
    body  = np.sin(phase)*np.exp(-t*10)*0.80 + np.sin(2*phase)*np.exp(-t*18)*0.22 + np.sin(3*phase)*np.exp(-t*30)*0.08
    noise = np.random.default_rng(4).standard_normal(n).astype(np.float32)*np.exp(-t*90)*0.20
    return np.clip(body+noise, -1, 1).astype(np.float32)

def _synth_floor_tom(sr=SR, dur=0.80):
    n = int(sr * dur); t = np.linspace(0, dur, n, False)
    pitch = 52 + 38*np.exp(-t*16); phase = 2*np.pi*np.cumsum(pitch)/sr
    body  = np.sin(phase)*np.exp(-t*4.8)*0.88 + np.sin(2*phase)*np.exp(-t*8.0)*0.28
    body += np.sin(2*np.pi*58*t)*np.exp(-t*3.5)*0.15
    noise = np.random.default_rng(5).standard_normal(n).astype(np.float32)*np.exp(-t*50)*0.12
    return np.clip(body+noise, -1, 1).astype(np.float32)

def precompute_samples() -> dict:
    print("▶  合成鼓声样本...", end='', flush=True)
    s = dict(kick=_synth_kick(), snare=_synth_snare(), hihat=_synth_hihat(),
             crash=_synth_crash(), tom=_synth_tom(), floor_tom=_synth_floor_tom())
    print(f" 完成 ({sum(len(v) for v in s.values())/SR*1000:.0f}ms 总时长)")
    return s


# ════════════════════════════════════════════════════════════════════
# §3  音频引擎
# ════════════════════════════════════════════════════════════════════

class _Voice:
    __slots__ = ('sample', 'pos', 'gain', 'active')
    def __init__(self): self.sample = None; self.pos = 0; self.gain = 1.0; self.active = False

class AudioEngine:
    def __init__(self, samples: dict):
        self.samples   = samples
        self.hit_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._voices   = [_Voice() for _ in range(MAX_VOICES)]
        self._stream   = None
        self._enabled  = AUDIO_OK
        self._mix_buf  = np.zeros(AUDIO_BUF, dtype=np.float32)
        self.audio_latency_ms = AUDIO_BUF / SR * 1000

    def start(self):
        if not self._enabled: return
        try:
            self._stream = sd.OutputStream(samplerate=SR, blocksize=AUDIO_BUF,
                                           dtype='float32', channels=2,
                                           callback=self._callback, latency='low')
            self._stream.start()
            self.audio_latency_ms = self._stream.latency * 1000
            print(f"▶  音频引擎启动 | buffer={AUDIO_BUF} | 延迟≈{self.audio_latency_ms:.1f}ms")
        except Exception as e:
            print(f"⚠  音频启动失败: {e}"); self._enabled = False

    def stop(self):
        if self._stream: self._stream.stop(); self._stream.close()

    def play(self, sample_id: str, velocity: float = 0.8):
        self.hit_queue.put_nowait((sample_id, max(0.0, min(1.0, velocity))))

    def _callback(self, outdata, frames, time_info, status):
        buf = self._mix_buf; buf[:] = 0.0
        while True:
            try:
                sid, vel = self.hit_queue.get_nowait()
                smp = self.samples.get(sid)
                if smp is not None:
                    for v in self._voices:
                        if not v.active:
                            v.sample = smp; v.pos = 0; v.gain = 0.2 + vel * 0.8; v.active = True; break
            except queue.Empty: break
        for v in self._voices:
            if not v.active: continue
            remaining = len(v.sample) - v.pos; n = min(frames, remaining)
            buf[:n] += v.sample[v.pos:v.pos+n] * v.gain; v.pos += n
            if v.pos >= len(v.sample): v.active = False
        np.clip(buf, -1.0, 1.0, out=buf)
        outdata[:, 0] = buf
        if outdata.shape[1] > 1: outdata[:, 1] = buf


# ════════════════════════════════════════════════════════════════════
# §4  姿态归一化
# ════════════════════════════════════════════════════════════════════

@dataclass
class NormLandmark:
    x: float = 0.0;  y: float = 0.0;  z: float = 0.0
    vis: float = 0.0; x_raw: float = 0.5; y_raw: float = 0.5

@dataclass
class FrameData:
    ts_s:       float
    landmarks:  Dict[int, NormLandmark] = field(default_factory=dict)
    velocities: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    trunk_len:  float = 1.0
    mid_hip_x:  float = 0.5
    mid_hip_y:  float = 0.58
    trunk_ref:  float = 0.15

class CoordNormalizer:
    def __init__(self): self.trunk_len_cache: Optional[float] = None

    def recalibrate(self): self.trunk_len_cache = None

    def normalize(self, lm_list) -> Optional[FrameData]:
        if not lm_list: return None
        lm = lm_list.landmark
        mid_hip_x = (lm[LM_LH].x + lm[LM_RH].x) / 2
        mid_hip_y = (lm[LM_LH].y + lm[LM_RH].y) / 2
        mid_sh_y  = (lm[LM_LS].y + lm[LM_RS].y) / 2
        trunk = abs(mid_sh_y - mid_hip_y)
        if trunk < 1e-4: return None
        if self.trunk_len_cache is None: self.trunk_len_cache = trunk
        trunk_ref = self.trunk_len_cache
        fd = FrameData(ts_s=time.perf_counter(), trunk_len=trunk,
                       mid_hip_x=mid_hip_x, mid_hip_y=mid_hip_y, trunk_ref=trunk_ref)
        for idx in (LM_LS,LM_RS,LM_LE,LM_RE,LM_LW,LM_RW,
                    LM_LH,LM_RH,LM_LK,LM_RK,LM_LA,LM_RA):
            raw = lm[idx]
            fd.landmarks[idx] = NormLandmark(
                x=(mid_hip_x - raw.x) / trunk_ref,
                y=(mid_hip_y - raw.y) / trunk_ref,
                z=raw.z / trunk_ref,
                vis=raw.visibility,
                x_raw=raw.x, y_raw=raw.y,
            )
        return fd

    def compute_velocities(self, curr: FrameData, prev: FrameData) -> FrameData:
        dt = curr.ts_s - prev.ts_s
        if dt < 1e-6: return curr
        for idx, lm in curr.landmarks.items():
            if idx in prev.landmarks:
                plm = prev.landmarks[idx]
                curr.velocities[idx] = ((lm.x-plm.x)/dt, (lm.y-plm.y)/dt)
        return curr


# ════════════════════════════════════════════════════════════════════
# §5  姿态参数 & 臂部分析器
# ════════════════════════════════════════════════════════════════════

@dataclass
class PostureParams:
    """手臂姿态区域映射参数（全部可通过 UI 调整）"""
    # 肘腕向量角度阈值
    high_angle_thresh:    float = 40.0   # °: 肘腕向量与竖直向上夹角 < 此值 → 高区
    low_angle_thresh:     float = 40.0   # °: 肘腕向量与竖直向下夹角 < 此值 → 低区
    # 大臂贴身检测
    min_upper_arm_angle:  float = 20.0   # °: 大臂-躯干夹角小于此值视为贴身
    close_arm_multiplier: float = 2.5    # ×: 贴身时 onset 阈值的放大倍数
    # 脚踏检测
    stomp_lift_vel:       float = 0.10   # 归一化速度: 抬脚阶段触发阈值
    stomp_down_vel:       float = 0.12   # 归一化速度: 落脚阶段触发阈值
    stomp_max_win_s:      float = 0.50   # s: 抬脚-落脚最大允许间隔
    stomp_cool_ms:        float = 500.0  # ms: 跺脚后冷却时间

g_posture = PostureParams()


class ArmPostureAnalyzer:
    """
    通过肘腕向量方向角确定手臂目标区域（高/中/低）。

    坐标系（归一化，Y向上为正）：
      肘腕向量 (ew_dx, ew_dy)
        - ew_dy > 0: 腕在肘上方
        - ew_dy < 0: 腕在肘下方

    角度定义：
      angle_from_up   = atan2(|ew_dx|, ew_dy)
        0°=正朝上, 90°=水平, 180°=正朝下
      angle_from_down = atan2(|ew_dx|, -ew_dy)
        0°=正朝下, 90°=水平, 180°=正朝上
    """

    @staticmethod
    def analyze(
        wrist:    NormLandmark,
        elbow:    NormLandmark,
        shoulder: NormLandmark,
        hip:      NormLandmark,
        params:   PostureParams,
    ) -> Tuple[str, float, float, float, bool]:
        """
        返回: (zone_suffix, upper_arm_angle°, angle_from_up°, angle_from_down°, arm_is_close)
        zone_suffix: 'high' | 'mid' | 'low'
        """
        # ── 肘腕向量 ───────────────────────────────────────────────
        ew_dx = wrist.x - elbow.x
        ew_dy = wrist.y - elbow.y   # 正 = 腕在肘上方

        # 与竖直向上夹角 (0°=正朝上, 180°=正朝下)
        angle_from_up   = math.degrees(math.atan2(abs(ew_dx), ew_dy))
        # 与竖直向下夹角 (0°=正朝下, 90°=水平)
        angle_from_down = math.degrees(math.atan2(abs(ew_dx), -ew_dy))

        # ── 区域判定 ───────────────────────────────────────────────
        if angle_from_up <= params.high_angle_thresh:
            zone_suffix = 'high'
        elif angle_from_down <= params.low_angle_thresh:
            zone_suffix = 'low'
        else:
            zone_suffix = 'mid'

        # ── 大臂-躯干夹角 ──────────────────────────────────────────
        # 向量: 肩→肘 / 肩→髋
        se_dx = elbow.x - shoulder.x;  se_dy = elbow.y - shoulder.y
        sh_dx = hip.x   - shoulder.x;  sh_dy = hip.y   - shoulder.y
        se_len = math.sqrt(se_dx**2 + se_dy**2) + 1e-6
        sh_len = math.sqrt(sh_dx**2 + sh_dy**2) + 1e-6
        cos_a  = max(-1.0, min(1.0, (se_dx*sh_dx + se_dy*sh_dy) / (se_len * sh_len)))
        upper_arm_angle = math.degrees(math.acos(cos_a))

        arm_is_close = upper_arm_angle < params.min_upper_arm_angle

        return zone_suffix, upper_arm_angle, angle_from_up, angle_from_down, arm_is_close


# ════════════════════════════════════════════════════════════════════
# §6  跺脚检测 FSM
# ════════════════════════════════════════════════════════════════════

class StompState(Enum):
    IDLE     = auto()   # 静止或缓慢移动
    LIFTING  = auto()   # 检测到快速抬脚
    DROPPING = auto()   # 抬脚峰值已过，等待落地冲击
    COOLDOWN = auto()   # 已触发，冷却中

STOMP_STATE_LABEL = {
    StompState.IDLE:     'IDLE',
    StompState.LIFTING:  'LIFT',
    StompState.DROPPING: 'DROP',
    StompState.COOLDOWN: 'COOL',
}
STOMP_STATE_COLOR = {
    StompState.IDLE:     C['dim'],
    StompState.LIFTING:  C['amber'],
    StompState.DROPPING: C['orange'],
    StompState.COOLDOWN: C['green'],
}


class FootStompFSM:
    """
    双阶段跺脚检测：
      IDLE → LIFTING: 踝部向上速度 > stomp_lift_vel
      LIFTING → DROPPING: 速度回落（抬脚峰值已过）
      DROPPING → COOLDOWN(触发): 踝部向下速度 > stomp_down_vel
    区分正常行走（速度较低、间隔较长）。
    """
    def __init__(self, limb_id: str):
        self.limb_id      = limb_id
        self.state        = StompState.IDLE
        self.lift_ts      = 0.0
        self.peak_lift    = 0.0
        self.cooldown_end = 0.0

    def update(self, ts_s: float, vel_y: float, params: PostureParams) -> Optional[float]:
        """vel_y: 归一化速度，向上为正"""
        p = params

        if self.state == StompState.COOLDOWN:
            if ts_s >= self.cooldown_end:
                self.state = StompState.IDLE
            return None

        if self.state == StompState.IDLE:
            if vel_y > p.stomp_lift_vel:
                self.state    = StompState.LIFTING
                self.lift_ts  = ts_s
                self.peak_lift = vel_y
            return None

        if self.state == StompState.LIFTING:
            self.peak_lift = max(self.peak_lift, vel_y)
            if ts_s - self.lift_ts > p.stomp_max_win_s:
                self.state = StompState.IDLE; return None
            # 速度回落 → 峰值已过
            if vel_y < p.stomp_lift_vel * 0.25:
                self.state = StompState.DROPPING
            return None

        if self.state == StompState.DROPPING:
            if ts_s - self.lift_ts > p.stomp_max_win_s:
                self.state = StompState.IDLE; return None
            # 检测到落地冲击
            if vel_y < -p.stomp_down_vel:
                self.state        = StompState.COOLDOWN
                self.cooldown_end = ts_s + p.stomp_cool_ms / 1000.0
                vel_norm = min(abs(vel_y) / (p.stomp_down_vel * 2.0), 1.0)
                return vel_norm
            return None

        return None

    @property
    def label(self) -> str:
        return STOMP_STATE_LABEL.get(self.state, '?')

    @property
    def color(self) -> Tuple[int, int, int]:
        return STOMP_STATE_COLOR.get(self.state, C['dim'])


# ════════════════════════════════════════════════════════════════════
# §7  手腕触发 FSM（含大臂贴身倍率）
# ════════════════════════════════════════════════════════════════════

class FSMState(Enum):
    IDLE=auto(); ARMED=auto(); PREDICT=auto(); TRIGGERED=auto(); COOLDOWN=auto(); RETRACT=auto()

FSM_COLORS = {
    FSMState.IDLE: C['dim'], FSMState.ARMED: C['amber'], FSMState.PREDICT: C['blue'],
    FSMState.TRIGGERED: C['green'], FSMState.COOLDOWN: C['purple'], FSMState.RETRACT: C['red'],
}
FSM_LABELS = {
    FSMState.IDLE:'IDLE', FSMState.ARMED:'ARMD', FSMState.PREDICT:'PRED',
    FSMState.TRIGGERED:'HIT!', FSMState.COOLDOWN:'COOL', FSMState.RETRACT:'RETR',
}

@dataclass
class TriggerParams:
    onset_lo:      float = 0.055
    onset_hi:      float = 0.120
    cooldown_ms:   float = 250.0
    surface_y:     float = -0.15
    system_lat_s:  float = 0.028

g_params = TriggerParams()
g_predict_mode = False

MIN_COOLDOWN_MS   = 80.0
RETRACT_TIMEOUT_S = 0.55


class LimbTrigger:
    HISTORY_LEN  = 8
    SMOOTH_ALPHA = 0.35
    DIR_CONFIRM_N = 3

    def __init__(self, limb_id: str, trigger_dir: str = 'down'):
        self.limb_id      = limb_id
        self.trigger_dir  = trigger_dir
        self.state        = FSMState.IDLE
        self.history: Deque[Tuple[float,float,float]] = collections.deque(maxlen=self.HISTORY_LEN)
        self.cooldown_end       = 0.0
        self.triggered          = False
        self.peak_vel           = 0.0
        self.peak_acceleration  = 0.0
        self.frame_ts           = 0.0
        self._smooth_vel        = 0.0
        self._smooth_retract    = 0.0
        self._smooth_acc        = 0.0
        self._dir_streak        = 0
        self._unreliable_streak = 0
        self.last_fire_ts       = 0.0
        self._retract_ready     = False
        self._retract_enter_ts  = 0.0

    def force_reset(self):
        self._unreliable_streak += 1
        if self.state in (FSMState.ARMED, FSMState.PREDICT):
            if self._unreliable_streak >= 2: self._hard_reset()
        else: self._hard_reset()

    def _hard_reset(self):
        self.state = FSMState.IDLE; self.triggered = False; self.peak_vel = 0.0
        self.peak_acceleration = 0.0
        self._smooth_vel = 0.0; self._smooth_retract = 0.0; self._smooth_acc = 0.0
        self._dir_streak = 0
        self._unreliable_streak = 0; self._retract_ready = False

    def update(self, ts_s: float, frame_ts: float, norm_y: float,
               vel_y: float, close_mult: float = 1.0) -> Optional[float]:
        """
        close_mult: 大臂贴身时传入 > 1 的值，等比提高触发阈值
        """
        if self.trigger_dir == 'down':
            strike_vel = -vel_y; retract_vel = vel_y
        else:
            strike_vel = vel_y;  retract_vel = -vel_y

        alpha = self.SMOOTH_ALPHA
        self._smooth_vel     = alpha * strike_vel  + (1-alpha) * self._smooth_vel
        self._smooth_retract = alpha * retract_vel + (1-alpha) * self._smooth_retract
        sv = self._smooth_vel; rv = self._smooth_retract

        # 计算加速度
        acceleration = 0.0
        if len(self.history) >= 1:
            prev_ts, _, prev_sv = self.history[-1]
            dt = ts_s - prev_ts
            if dt > 1e-6:
                acceleration = (sv - prev_sv) / dt
        self._smooth_acc = alpha * abs(acceleration) + (1-alpha) * self._smooth_acc

        if strike_vel > 0: self._dir_streak = max(0, self._dir_streak) + 1
        else:              self._dir_streak = min(0, self._dir_streak) - 1

        self._unreliable_streak = 0
        self.history.append((ts_s, norm_y, sv))
        p = g_params
        # 有效阈值 = 基础阈值 × 贴身倍率
        eff_lo = p.onset_lo * close_mult
        eff_hi = p.onset_hi * close_mult

        # COOLDOWN
        if self.state == FSMState.COOLDOWN:
            if rv > p.onset_lo: self._retract_ready = True
            elapsed_ms = (ts_s - self.last_fire_ts) * 1000
            if self._retract_ready and elapsed_ms >= MIN_COOLDOWN_MS and sv > eff_hi and self._dir_streak >= 2:
                # 验证是否是有效打击
                if self._validate_strike(sv, self._smooth_acc):
                    return self._fire(ts_s)
            if ts_s < self.cooldown_end: return None
            self.state = FSMState.RETRACT; self._retract_enter_ts = ts_s; return None

        # RETRACT
        if self.state == FSMState.RETRACT:
            if rv > p.onset_lo * 0.4 or self._retract_ready:
                self._hard_reset(); return None
            if ts_s - self._retract_enter_ts > RETRACT_TIMEOUT_S:
                self._hard_reset(); return None
            return None

        # IDLE → ARMED
        if self.state == FSMState.IDLE:
            if sv > eff_lo: 
                self.state = FSMState.ARMED; 
                self.frame_ts = frame_ts
                self.peak_vel = sv
                self.peak_acceleration = self._smooth_acc
            return None

        # ARMED
        if self.state == FSMState.ARMED:
            self.peak_vel = max(self.peak_vel, sv)
            self.peak_acceleration = max(self.peak_acceleration, self._smooth_acc)
            if self._dir_streak <= -JITTER_RESET_N: self._hard_reset(); return None
            if sv > eff_hi and self._dir_streak >= self.DIR_CONFIRM_N:
                self.state = FSMState.PREDICT; self.frame_ts = frame_ts
            elif sv < eff_lo * 0.4: self._hard_reset()
            return None

        # PREDICT
        if self.state == FSMState.PREDICT:
            self.peak_vel = max(self.peak_vel, sv)
            self.peak_acceleration = max(self.peak_acceleration, self._smooth_acc)
            if g_predict_mode and sv > 1e-4:
                t_impact = self._predict_impact(norm_y, sv)
                if t_impact is not None and t_impact <= p.system_lat_s * 1.2:
                    if self._validate_strike(sv, self._smooth_acc):
                        return self._fire(ts_s)
            if not g_predict_mode:
                if self._validate_strike(sv, self._smooth_acc):
                    return self._fire(ts_s)
            if len(self.history) >= 2:
                prev_vel = list(self.history)[-2][2]
                if (not self.triggered and self.peak_vel >= eff_hi
                        and prev_vel > sv * 1.25 and sv < eff_hi * 0.6):
                    if self._validate_strike(sv, self._smooth_acc):
                        return self._fire(ts_s)
            if not self.triggered and self.peak_vel >= eff_hi and sv < eff_lo * 0.2:
                if self._validate_strike(sv, self._smooth_acc):
                    return self._fire(ts_s)
            return None

        return None

    def _validate_strike(self, velocity: float, acceleration: float) -> bool:
        """
        验证是否是有效的打击动作
        """
        # 检查1: 加速度必须足够大
        if acceleration < 0.5:  # 可调整的阈值
            return False
        
        # 检查2: 速度峰值必须明显
        if self.peak_vel < g_params.onset_hi * 1.1:
            return False
        
        # 检查3: 动作持续时间是否合理
        if len(self.history) >= 3:
            duration = self.history[-1][0] - self.history[0][0]
            if duration < 0.05 or duration > 0.5:  # 太快或太慢都可能是误触
                return False
        
        # 检查4: 与上次触发的时间间隔
        time_since_last = time.perf_counter() - self.last_fire_ts
        if time_since_last < 0.1:  # 100ms 内不太可能有两次真正的打击
            return False
        
        # 检查5: 轨迹稳定性
        if not self._check_trajectory_stability():
            return False
        
        # 检查6: 打击模式
        if not self._check_strike_pattern():
            return False
        
        return True

    def _check_trajectory_stability(self) -> bool:
        """
        检查轨迹稳定性，避免无规则的抖动
        """
        if len(self.history) < 4:
            return True  # 数据不足，默认通过
        
        # 计算轨迹的标准差
        positions = [h[1] for h in self.history]
        pos_std = np.std(positions)
        
        # 标准差太大表示轨迹不稳定
        if pos_std > 0.1:  # 可调整的阈值
            return False
        
        return True

    def _check_strike_pattern(self) -> bool:
        """
        检查是否符合典型的打击模式
        打击动作通常有: 加速 -> 峰值 -> 减速 的模式
        """
        if len(self.history) < 5:
            return True  # 数据不足，默认通过
        
        velocities = [h[2] for h in self.history]
        
        # 找到速度峰值的位置
        peak_idx = np.argmax(velocities)
        
        # 峰值应该在动作的中间部分
        if peak_idx < 1 or peak_idx >= len(velocities) - 1:
            return False
        
        # 峰值前应该是加速，峰值后应该是减速
        ascending = all(velocities[i] <= velocities[i+1] for i in range(peak_idx))
        descending = all(velocities[i] >= velocities[i+1] for i in range(peak_idx, len(velocities)-1))
        
        return ascending and descending

    def _predict_impact(self, norm_y: float, vel: float) -> Optional[float]:
        p = g_params
        dist = norm_y - p.surface_y if self.trigger_dir == 'down' else p.surface_y - norm_y
        if dist <= 0: return 0.0
        if len(self.history) >= 4:
            hist = list(self.history)
            ts_arr = np.array([h[0] for h in hist]) - hist[-1][0]
            y_arr  = np.array([h[1] for h in hist])
            try:
                coeffs = np.polyfit(ts_arr, y_arr, 2)
                a, b, c = coeffs; c -= p.surface_y
                disc = b**2 - 4*a*c
                if disc >= 0:
                    roots = [(-b+math.sqrt(disc))/(2*a), (-b-math.sqrt(disc))/(2*a)]
                    pos_roots = [r for r in roots if r > 0]
                    if pos_roots: return min(pos_roots)
            except Exception: pass
        return dist / vel if vel > 1e-4 else None

    def _fire(self, ts_s: float) -> float:
        self.state = FSMState.COOLDOWN
        self.cooldown_end = ts_s + g_params.cooldown_ms / 1000.0
        self.triggered = True; self.last_fire_ts = ts_s
        self._smooth_vel = 0.0; self._smooth_retract = 0.0
        self._dir_streak = 0; self._retract_ready = False
        return min(self.peak_vel / 0.16, 1.0)


# ════════════════════════════════════════════════════════════════════
# §8  延迟追踪
# ════════════════════════════════════════════════════════════════════

class LatencyTracker:
    WINDOW = 60
    def __init__(self): self._samples: Deque[float] = collections.deque(maxlen=self.WINDOW)
    def record(self, ms: float):
        if 0 < ms < 300: self._samples.append(ms)
    def reset(self): self._samples.clear()
    @property
    def stats(self) -> dict:
        if not self._samples: return dict(min=0,avg=0,max=0,p95=0,n=0)
        a = np.array(self._samples)
        return dict(min=float(a.min()), avg=float(a.mean()),
                    max=float(a.max()), p95=float(np.percentile(a,95)), n=len(a))


# ════════════════════════════════════════════════════════════════════
# §8.1  自适应阈值系统
# ════════════════════════════════════════════════════════════════════

class AdaptiveThresholdSystem:
    def __init__(self):
        self.hit_history = []          # 成功的打击记录
        self.false_positive_history = []  # 误触记录
        self.max_history = 100         # 最大历史记录数
    
    def record_hit(self, features):
        """
        记录成功的打击
        features: 包含速度、加速度等特征的字典
        """
        self.hit_history.append(features)
        if len(self.hit_history) > self.max_history:
            self.hit_history.pop(0)
    
    def record_false_positive(self, features):
        """
        记录误触
        """
        self.false_positive_history.append(features)
        if len(self.false_positive_history) > self.max_history // 2:
            self.false_positive_history.pop(0)
    
    def get_adaptive_thresholds(self, limb_id=None):
        """
        获取自适应的阈值
        """
        if len(self.hit_history) < 10:
            return None  # 数据不足，使用默认值
        
        # 基于历史数据计算合适的阈值
        hit_velocities = [h['velocity'] for h in self.hit_history]
        hit_accelerations = [h.get('acceleration', 0) for h in self.hit_history]
        
        mean_vel = np.mean(hit_velocities)
        std_vel = np.std(hit_velocities)
        mean_acc = np.mean(hit_accelerations)
        
        # 计算阈值
        onset_lo = max(0.01, mean_vel - std_vel * 0.5)
        onset_hi = mean_vel + std_vel * 0.5
        
        # 如果有误触记录，调整阈值
        if self.false_positive_history:
            fp_velocities = [h['velocity'] for h in self.false_positive_history]
            fp_accelerations = [h.get('acceleration', 0) for h in self.false_positive_history]
            
            if fp_velocities:
                max_fp_vel = max(fp_velocities)
                onset_lo = max(onset_lo, max_fp_vel * 1.1)  # 确保阈值高于误触的最大速度
            
            if fp_accelerations:
                max_fp_acc = max(fp_accelerations)
                # 可以在这里添加加速度阈值的调整
        
        return {
            'onset_lo': onset_lo,
            'onset_hi': onset_hi
        }
    
    def reset(self):
        """
        重置历史记录
        """
        self.hit_history.clear()
        self.false_positive_history.clear()


# ════════════════════════════════════════════════════════════════════
# §8.2  用户数据收集系统
# ════════════════════════════════════════════════════════════════════

class DataCollector:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
        self.data = []
        self.session_id = f"session_{int(time.time())}"
    
    def record_sample(self, features, label):
        """
        记录一个样本
        features: 特征字典
        label: 标签，1表示有效打击，0表示误触
        """
        sample = {
            'timestamp': time.time(),
            'features': features,
            'label': label
        }
        self.data.append(sample)
    
    def export_data(self):
        """
        导出数据到JSON文件
        """
        if not self.data:
            return None
        
        filename = f"{self.session_id}.json"
        filepath = os.path.join(self.data_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        
        print(f"  💾 数据已导出到: {filepath}")
        return filepath
    
    def get_statistics(self):
        """
        获取数据统计信息
        """
        if not self.data:
            return {}
        
        total = len(self.data)
        hits = sum(1 for s in self.data if s['label'] == 1)
        false_positives = sum(1 for s in self.data if s['label'] == 0)
        
        return {
            'total_samples': total,
            'hits': hits,
            'false_positives': false_positives,
            'hit_ratio': hits / total if total > 0 else 0
        }
    
    def reset(self):
        """
        重置数据
        """
        self.data.clear()
        self.session_id = f"session_{int(time.time())}"


# ════════════════════════════════════════════════════════════════════
# §8.3  简单分类器
# ════════════════════════════════════════════════════════════════════

class StrikeClassifier:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.trained = False
        self.best_model = None
        self.best_score = 0.0
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
            from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
            from sklearn.svm import SVC
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.neighbors import KNeighborsClassifier
            self.available = True
            self.LogisticRegression = LogisticRegression
            self.StandardScaler = StandardScaler
            self.train_test_split = train_test_split
            self.cross_val_score = cross_val_score
            self.GridSearchCV = GridSearchCV
            self.accuracy_score = accuracy_score
            self.classification_report = classification_report
            self.confusion_matrix = confusion_matrix
            self.f1_score = f1_score
            self.SVC = SVC
            self.RandomForestClassifier = RandomForestClassifier
            self.KNeighborsClassifier = KNeighborsClassifier
        except ImportError:
            self.available = False
            print("⚠  scikit-learn 未安装，分类器功能不可用")


# ════════════════════════════════════════════════════════════════════
# §8.4  用户校准向导
# ════════════════════════════════════════════════════════════════════

class CalibrationWizard:
    def __init__(self):
        self.stage = 0
        self.stages = [
            "准备阶段: 请站在摄像头前，保持身体放松",
            "阶段1: 请用左手进行5次有力的打击动作",
            "阶段2: 请用右手进行5次有力的打击动作",
            "阶段3: 请用左脚进行3次跺脚动作",
            "阶段4: 请用右脚进行3次跺脚动作",
            "阶段5: 请进行一些日常动作，如挥手、走路等，测试误触情况",
            "校准完成!"
        ]
        self.current_stage = 0
        self.stage_data = {}
        self.calibration_params = {}
    
    def start_calibration(self):
        """
        开始校准过程
        """
        self.stage = 0
        self.stage_data.clear()
        self.calibration_params.clear()
        print("\n🎯 开始校准向导")
        print("=" * 50)
        print(self.stages[self.stage])
        print("按空格键继续...")
        return self.stages[self.stage]
    
    def next_stage(self):
        """
        进入下一个校准阶段
        """
        self.stage += 1
        if self.stage >= len(self.stages):
            self.calculate_params()
            return "校准完成!"
        
        print(f"\n🎯 {self.stages[self.stage]}")
        print("按空格键继续...")
        return self.stages[self.stage]
    
    def record_data(self, stage, data):
        """
        记录校准数据
        """
        if stage not in self.stage_data:
            self.stage_data[stage] = []
        self.stage_data[stage].append(data)
    
    def calculate_params(self):
        """
        根据校准数据计算参数
        """
        print("\n📊 分析校准数据...")
        
        # 分析左手打击数据
        if 1 in self.stage_data:
            left_data = self.stage_data[1]
            left_velocities = [d['velocity'] for d in left_data]
            left_accelerations = [d['acceleration'] for d in left_data]
            
            if left_velocities:
                avg_left_vel = np.mean(left_velocities)
                std_left_vel = np.std(left_velocities)
                avg_left_acc = np.mean(left_accelerations)
                
                print(f"左手打击 - 平均速度: {avg_left_vel:.3f}, 平均加速度: {avg_left_acc:.3f}")
        
        # 分析右手打击数据
        if 2 in self.stage_data:
            right_data = self.stage_data[2]
            right_velocities = [d['velocity'] for d in right_data]
            right_accelerations = [d['acceleration'] for d in right_data]
            
            if right_velocities:
                avg_right_vel = np.mean(right_velocities)
                std_right_vel = np.std(right_velocities)
                avg_right_acc = np.mean(right_accelerations)
                
                print(f"右手打击 - 平均速度: {avg_right_vel:.3f}, 平均加速度: {avg_right_acc:.3f}")
        
        # 分析跺脚数据
        if 3 in self.stage_data or 4 in self.stage_data:
            stomp_data = []
            if 3 in self.stage_data:
                stomp_data.extend(self.stage_data[3])
            if 4 in self.stage_data:
                stomp_data.extend(self.stage_data[4])
            
            if stomp_data:
                stomp_velocities = [d['velocity'] for d in stomp_data]
                avg_stomp_vel = np.mean(stomp_velocities)
                print(f"跺脚 - 平均速度: {avg_stomp_vel:.3f}")
        
        # 分析误触数据
        if 5 in self.stage_data:
            false_positive_data = self.stage_data[5]
            if false_positive_data:
                fp_velocities = [d['velocity'] for d in false_positive_data]
                max_fp_vel = max(fp_velocities) if fp_velocities else 0
                print(f"误触 - 最大速度: {max_fp_vel:.3f}")
        
        # 计算推荐参数
        self.calibration_params = {
            'onset_lo': 0.055,  # 默认值
            'onset_hi': 0.120,  # 默认值
            'cooldown_ms': 250.0,  # 默认值
            'stomp_lift_vel': 0.10,  # 默认值
            'stomp_down_vel': 0.12,  # 默认值
        }
        
        # 根据数据调整参数
        if 1 in self.stage_data or 2 in self.stage_data:
            all_velocities = []
            if 1 in self.stage_data:
                all_velocities.extend([d['velocity'] for d in self.stage_data[1]])
            if 2 in self.stage_data:
                all_velocities.extend([d['velocity'] for d in self.stage_data[2]])
            
            if all_velocities:
                avg_vel = np.mean(all_velocities)
                std_vel = np.std(all_velocities)
                self.calibration_params['onset_lo'] = max(0.01, avg_vel - std_vel * 0.7)
                self.calibration_params['onset_hi'] = avg_vel - std_vel * 0.3
        
        if 5 in self.stage_data:
            false_positive_data = self.stage_data[5]
            if false_positive_data:
                fp_velocities = [d['velocity'] for d in false_positive_data]
                max_fp_vel = max(fp_velocities) if fp_velocities else 0
                self.calibration_params['onset_lo'] = max(self.calibration_params['onset_lo'], max_fp_vel * 1.1)
        
        print("\n📋 推荐参数:")
        for key, value in self.calibration_params.items():
            print(f"  {key}: {value:.3f}")
        
        print("\n🎯 校准完成! 这些参数已应用到系统中。")
        
        # 应用参数
        g_params.onset_lo = self.calibration_params['onset_lo']
        g_params.onset_hi = self.calibration_params['onset_hi']
        g_params.cooldown_ms = self.calibration_params['cooldown_ms']
        g_posture.stomp_lift_vel = self.calibration_params['stomp_lift_vel']
        g_posture.stomp_down_vel = self.calibration_params['stomp_down_vel']
    
    def is_complete(self):
        """
        检查校准是否完成
        """
        return self.stage >= len(self.stages) - 1


# ════════════════════════════════════════════════════════════════════
# §9  可视化工具
# ════════════════════════════════════════════════════════════════════

def _pt(lm: NormLandmark, w: int, h: int,
        mid_hip_px: Tuple[int,int], trunk_ref: float) -> Tuple[int,int]:
    """归一化坐标 → 画面像素"""
    x_px = mid_hip_px[0] - int(lm.x * trunk_ref * w)
    y_px = mid_hip_px[1] - int(lm.y * trunk_ref * h)
    return (max(0,min(w-1,x_px)), max(0,min(h-1,y_px)))


def draw_zone_strips(frame: np.ndarray,
                     current_zones: Dict[str, str],
                     flash_zones:   Dict[str, float]):
    """
    绘制8触发区指示条：
      左边条 (3区, 上=高/中/低)、右边条 (3区)、底部条 (2区, 左脚/右脚)
    """
    h, w = frame.shape[:2]
    STRIP_W  = 34
    FOOT_H   = 42
    zone_h   = (h - FOOT_H - 4) // 3  # 左右边条每个区高度

    def _draw_rect(x0, y0, x1, y1, color, alpha, label, is_active):
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
        thickness = 2 if is_active else 1
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, thickness)
        mid_y = (y0 + y1) // 2
        cv2.putText(frame, label, (x0+3, mid_y+5),
                    cv2.FONT_HERSHEY_PLAIN, 0.68,
                    C['white'] if is_active else C['dim'], 1, cv2.LINE_AA)

    # ── 左边条 (left_high / left_mid / left_low) ──
    left_order = ['left_high', 'left_mid', 'left_low']
    for i, zid in enumerate(left_order):
        y0 = i * zone_h + 2
        y1 = (i+1) * zone_h - 2
        color = ZONE_DEFS[zid]['color']
        active = current_zones.get('left_wrist') == zid
        flash  = flash_zones.get(zid, 0.0)
        alpha  = max(0.75 if active else 0.18, flash * 0.9)
        _draw_rect(2, y0, STRIP_W, y1, color, alpha, ZONE_DEFS[zid]['label'], active or flash>0.3)

    # ── 右边条 (right_high / right_mid / right_low) ──
    right_order = ['right_high', 'right_mid', 'right_low']
    for i, zid in enumerate(right_order):
        y0 = i * zone_h + 2
        y1 = (i+1) * zone_h - 2
        color = ZONE_DEFS[zid]['color']
        active = current_zones.get('right_wrist') == zid
        flash  = flash_zones.get(zid, 0.0)
        alpha  = max(0.75 if active else 0.18, flash * 0.9)
        x0 = w - STRIP_W - 2; x1 = w - 2
        _draw_rect(x0, y0, x1, y1, color, alpha, ZONE_DEFS[zid]['label'], active or flash>0.3)

    # ── 底部条 (kick_left / kick_right) ──
    half = w // 2
    for zid, bx0, bx1 in [('kick_left', STRIP_W+4, half-2), ('kick_right', half+2, w-STRIP_W-4)]:
        color  = ZONE_DEFS[zid]['color']
        limb   = ZONE_DEFS[zid]['limb']
        active = current_zones.get(limb) in (zid, 'active')
        flash  = flash_zones.get(zid, 0.0)
        alpha  = max(0.7 if active else 0.18, flash * 0.9)
        by0 = h - FOOT_H; by1 = h - 2
        overlay = frame.copy()
        cv2.rectangle(overlay, (bx0, by0), (bx1, by1), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
        cv2.rectangle(frame, (bx0, by0), (bx1, by1), color, 2 if (active or flash>0.3) else 1)
        cxb = (bx0 + bx1) // 2
        cv2.putText(frame, ZONE_DEFS[zid]['label'],
                    (cxb-22, h-14), cv2.FONT_HERSHEY_PLAIN, 0.8,
                    C['white'] if (active or flash>0.3) else C['dim'], 1, cv2.LINE_AA)


def draw_arm_indicators(frame: np.ndarray, fd: FrameData,
                        current_zones: dict, arm_angles: dict,
                        mid_hip_px: Tuple[int,int], trunk_ref: float):
    """
    绘制前臂方向箭头（颜色 = 当前区域）和大臂（颜色 = 是否贴身）。
    前臂箭头超出腕部延伸，直观显示当前指向哪个区域。
    """
    h, w = frame.shape[:2]
    lm = fd.landmarks

    sides = [('left',  LM_LW, LM_LE, LM_LS, LM_LH),
             ('right', LM_RW, LM_RE, LM_RS, LM_RH)]

    for side, wrist_idx, elbow_idx, shoulder_idx, hip_idx in sides:
        if not all(idx in lm for idx in (wrist_idx, elbow_idx, shoulder_idx)):
            continue
        if lm[wrist_idx].vis < 0.4 or lm[elbow_idx].vis < 0.4:
            continue

        limb_id = f'{side}_wrist'
        zone_id = current_zones.get(limb_id, f'{side}_mid')
        zone_color  = ZONE_DEFS.get(zone_id, {}).get('color', C['dim'])

        wrist_px    = _pt(lm[wrist_idx],   w, h, mid_hip_px, trunk_ref)
        elbow_px    = _pt(lm[elbow_idx],   w, h, mid_hip_px, trunk_ref)
        shoulder_px = _pt(lm[shoulder_idx], w, h, mid_hip_px, trunk_ref)

        # 大臂：颜色显示是否贴身
        ua_angle, _, _, _, arm_close = arm_angles.get(limb_id, (90.0, 0.0, 0.0, 0.0, False))
        ua_color = C['red'] if arm_close else C['dim']
        cv2.line(frame, shoulder_px, elbow_px, ua_color, 2, cv2.LINE_AA)

        # 前臂：颜色 = 当前区域
        cv2.line(frame, elbow_px, wrist_px, zone_color, 3, cv2.LINE_AA)

        # 延伸箭头（显示向量方向）
        dx = wrist_px[0] - elbow_px[0]
        dy = wrist_px[1] - elbow_px[1]
        elen = math.sqrt(dx**2 + dy**2) + 1e-6
        ext = 30
        end_x = max(0, min(w-1, int(wrist_px[0] + dx/elen*ext)))
        end_y = max(0, min(h-1, int(wrist_px[1] + dy/elen*ext)))
        cv2.arrowedLine(frame, elbow_px, (end_x, end_y),
                        zone_color, 2, cv2.LINE_AA, tipLength=0.25)

        # 区域标签
        suffix = zone_id.split('_')[-1].upper()
        tx = wrist_px[0] + (12 if side=='right' else -40)
        ty = wrist_px[1] - 8
        cv2.putText(frame, suffix, (max(2,tx), max(12,ty)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, zone_color, 1, cv2.LINE_AA)

        # 贴身警告
        if arm_close:
            sx, sy = shoulder_px
            cv2.circle(frame, (sx, sy), 12, C['red'], 1, cv2.LINE_AA)
            cv2.putText(frame, '!', (sx-4, sy+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, C['red'], 1, cv2.LINE_AA)

        # 显示角度数值（调试用）
        # ew_angle_from_up = arm_angles.get(limb_id, (0,0,0,0,False))[2]
        # cv2.putText(frame, f'{ew_angle_from_up:.0f}°',
        #             (elbow_px[0]-20, elbow_px[1]-12),
        #             cv2.FONT_HERSHEY_PLAIN, 0.75, C['dim'], 1, cv2.LINE_AA)


def draw_skeleton(frame: np.ndarray, fd: FrameData,
                  fsm_states: dict, stomp_states: dict,
                  mid_hip_px: Tuple[int,int], trunk_ref: float):
    """绘制骨骼、关键点、FSM状态圆"""
    h, w = frame.shape[:2]
    lm = fd.landmarks

    # 骨骼线
    for (a, b) in SKELETON_SEGS:
        if a not in lm or b not in lm: continue
        if lm[a].vis < 0.3 or lm[b].vis < 0.3: continue
        cv2.line(frame, _pt(lm[a],w,h,mid_hip_px,trunk_ref),
                        _pt(lm[b],w,h,mid_hip_px,trunk_ref), C['border'], 2, cv2.LINE_AA)

    # 关键点
    for idx, nlm in lm.items():
        if nlm.vis < 0.4: continue
        px = _pt(nlm, w, h, mid_hip_px, trunk_ref)
        near_edge = (nlm.x_raw < EDGE_MARGIN or nlm.x_raw > 1-EDGE_MARGIN or
                     nlm.y_raw < EDGE_MARGIN or nlm.y_raw > 1-EDGE_MARGIN)
        unreliable = near_edge or nlm.vis < VIS_TRIGGER
        color = C['dim'] if unreliable else C['cyan']
        if idx in (LM_LW, LM_RW, LM_LA, LM_RA):
            ring = C['red'] if unreliable else C['amber']
            cv2.circle(frame, px, 13, ring, 1, cv2.LINE_AA)
            cv2.circle(frame, px, 9,  ring, 2, cv2.LINE_AA)
        cv2.circle(frame, px, 5, color, -1, cv2.LINE_AA)

    # FSM 状态小圆（腕部）
    for limb_id, lm_idx in LIMB_LM.items():
        if lm_idx not in lm: continue
        if 'ankle' in limb_id:
            stomp = stomp_states.get(limb_id)
            col   = stomp.color if stomp else C['dim']
            label = stomp.label if stomp else 'IDLE'
        else:
            state = fsm_states.get(limb_id, FSMState.IDLE)
            col   = FSM_COLORS[state]
            label = FSM_LABELS[state]
        px = _pt(lm[lm_idx], w, h, mid_hip_px, trunk_ref)
        off = (-32, -20) if 'left' in limb_id else (32, -20)
        cx = max(15, min(w-15, px[0]+off[0]))
        cy = max(15, min(h-15, px[1]+off[1]))
        cv2.circle(frame, (cx, cy), 7, col, -1, cv2.LINE_AA)
        cv2.putText(frame, label[:4], (cx-12, cy+16),
                    cv2.FONT_HERSHEY_PLAIN, 0.72, col, 1, cv2.LINE_AA)


def draw_hit_flash(frame: np.ndarray, flash_states: dict,
                   fd: FrameData, mid_hip_px, trunk_ref):
    """触发时在关节处绘制光环"""
    h, w = frame.shape[:2]
    lm = fd.landmarks
    for limb_id, alpha in flash_states.items():
        if alpha <= 0: continue
        idx = LIMB_LM.get(limb_id)
        if idx is None or idx not in lm: continue
        px = _pt(lm[idx], w, h, mid_hip_px, trunk_ref)
        overlay = frame.copy()
        cv2.circle(overlay, px, int(42*alpha+8), C['green'], -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha*0.45, frame, 1-alpha*0.45, 0, frame)
        cv2.circle(frame, px, int(42*alpha+8), C['green'], 2, cv2.LINE_AA)


def draw_vel_bar(canvas, x, y, vel, label, color):
    BAR_H, BAR_W = 80, 14
    cv2.rectangle(canvas, (x,y), (x+BAR_W,y+BAR_H), C['border'], -1)
    fill_h = int(min(1.0, abs(vel)/0.16)*BAR_H)
    cv2.rectangle(canvas, (x,y+BAR_H-fill_h), (x+BAR_W,y+BAR_H), color, -1)
    lo_y = y+BAR_H-int(g_params.onset_lo/0.16*BAR_H)
    hi_y = y+BAR_H-int(g_params.onset_hi/0.16*BAR_H)
    cv2.line(canvas,(x,lo_y),(x+BAR_W,lo_y),C['amber'],1)
    cv2.line(canvas,(x,hi_y),(x+BAR_W,hi_y),C['red'],1)
    cv2.putText(canvas,label,(x-2,y+BAR_H+14),cv2.FONT_HERSHEY_PLAIN,0.75,C['dim'],1,cv2.LINE_AA)


def draw_waveform(canvas, x, y, w, h, hl, hr, title):
    cv2.rectangle(canvas,(x,y),(x+w,y+h),C['border'],1)
    cv2.putText(canvas,title,(x+4,y+12),cv2.FONT_HERSHEY_PLAIN,0.8,C['dim'],1,cv2.LINE_AA)
    mid_y = y+h//2; cv2.line(canvas,(x,mid_y),(x+w,mid_y),C['border'],1)
    max_v = 0.20
    for hist, col in ((hl,C['cyan']),(hr,C['amber'])):
        pts = list(hist); n = len(pts)
        if n < 2: continue
        prev = None
        for i,v in enumerate(pts):
            px_ = x+int(i/max(HISTORY_N-1,1)*w)
            pv = max(-max_v,min(max_v,v))
            py_ = mid_y-int(pv/max_v*(h//2-4))
            if prev: cv2.line(canvas,prev,(px_,py_),col,1,cv2.LINE_AA)
            prev=(px_,py_)
    for thresh,col in ((g_params.onset_lo,C['amber']),(g_params.onset_hi,C['red'])):
        ty = mid_y-int(thresh/max_v*(h//2-4))
        cv2.line(canvas,(x,ty),(x+w,ty),col,1)


def draw_panel(panel, lat_tracker, hit_log, vel_hist_l, vel_hist_r,
               fsm_states, stomp_fsms, arm_angles, audio, fps):
    panel[:] = tuple(C['panel'])
    ph, pw = panel.shape[:2]; cx = pw//2

    _pil  = Image.fromarray(panel[:,:,::-1])
    _draw = ImageDraw.Draw(_pil)

    def txt(s, rx, ry, scale=0.85, color=None, bold=False):
        color = color or C['text']
        size  = max(9, int(scale*14))
        font  = _cn_font(size+(2 if bold else 0))
        rgb   = (color[2], color[1], color[0])
        _draw.text((rx, ry-size), s, font=font, fill=rgb)

    def htxt(s, ry, scale=0.85, color=None):
        color = color or C['text']
        size  = max(9, int(scale*14))
        font  = _cn_font(size)
        bbox  = _draw.textbbox((0,0), s, font=font)
        tw    = bbox[2]-bbox[0]
        txt(s, cx-tw//2, ry, scale, color)

    htxt('AIRBEAT SPIKE v2', 22, 1.1, C['cyan'])
    htxt('姿态区域映射 · 8触发区', 38, 0.75, C['dim'])
    cv2.line(panel,(8,46),(pw-8,46),C['border'],1)

    mode_c = C['green'] if g_predict_mode else C['amber']
    txt(f'FPS {fps:5.1f}',  10, 63, 0.8, C['dim'])
    txt(f'MODE {"PREDICT" if g_predict_mode else "THRESH"}', 10, 78, 0.8, mode_c)
    txt(f'AUDIO {"OK" if AUDIO_OK else "OFF"}', pw-65, 63, 0.8,
        C['green'] if AUDIO_OK else C['red'])
    cv2.line(panel,(8,88),(pw-8,88),C['border'],1)

    # ── 触发参数 ──
    txt('── 触发参数 ──', 8, 103, 0.78, C['dim'])
    txt(f'onset_lo  {g_params.onset_lo:.3f}',  10, 118, 0.82, C['amber'])
    txt(f'onset_hi  {g_params.onset_hi:.3f}',  10, 132, 0.82, C['amber'])
    txt(f'cooldown  {g_params.cooldown_ms:.0f}ms', 10, 146, 0.82, C['amber'])
    cv2.line(panel,(8,155),(pw-8,155),C['border'],1)

    # ── 姿态参数 ──
    txt('── 姿态参数 ──', 8, 170, 0.78, C['dim'])
    txt(f'高区角  {g_posture.high_angle_thresh:.0f}°',  10, 185, 0.82, C['blue'])
    txt(f'低区角  {g_posture.low_angle_thresh:.0f}°',   pw//2, 185, 0.82, C['purple'])
    txt(f'大臂阈  {g_posture.min_upper_arm_angle:.0f}°', 10, 200, 0.82, C['red'])
    txt(f'贴身倍  ×{g_posture.close_arm_multiplier:.1f}', pw//2, 200, 0.82, C['red'])
    txt(f'跺脚抬  {g_posture.stomp_lift_vel:.2f}',  10, 215, 0.82, C['gold'])
    txt(f'跺脚落  {g_posture.stomp_down_vel:.2f}',  pw//2, 215, 0.82, C['gold'])
    cv2.line(panel,(8,224),(pw-8,224),C['border'],1)

    # ── 延迟统计 ──
    s = lat_tracker.stats
    txt('── 检测延迟 ──', 8, 239, 0.78, C['dim'])
    txt(f'avg {s["avg"]:5.1f}ms', 10,  254, 0.82, C['green'] if s['avg']<30 else C['amber'])
    txt(f'P95 {s["p95"]:5.1f}ms', 90,  254, 0.82, C['green'] if s['p95']<40 else C['red'])
    txt(f'N={s["n"]}',            pw-48,254, 0.78, C['dim'])
    est = s['avg'] + audio.audio_latency_ms
    col = C['green'] if est<30 else (C['amber'] if est<50 else C['red'])
    txt(f'总延迟估算 ~{est:.0f}ms', 10, 269, 0.9, col, bold=True)
    cv2.line(panel,(8,278),(pw-8,278),C['border'],1)

    # ── FSM 状态 + 臂部角度 ──
    txt('── 手臂状态 ──', 8, 293, 0.78, C['dim'])
    for i, (lid, label) in enumerate([('left_wrist','左腕'),('right_wrist','右腕')]):
        state = fsm_states.get(lid, FSMState.IDLE)
        col   = FSM_COLORS[state]
        rx = 10 + i*(pw//2-5); ry = 308
        cv2.circle(panel, (rx+5, ry-5), 5, col, -1, cv2.LINE_AA)
        txt(f'{label} {FSM_LABELS[state]}', rx+14, ry, 0.75, col)
        # 臂部角度信息
        ua, afu, afd, _, close = arm_angles.get(lid, (90,0,0,0,False))
        close_str = '贴身!' if close else ''
        txt(f'UA={ua:.0f}° EW={afu:.0f}° {close_str}', rx+2, ry+14, 0.70,
            C['red'] if close else C['dim'])

    # ── 脚踏状态 ──
    txt('── 脚踏状态 ──', 8, 350, 0.78, C['dim'])
    for i, (lid, label) in enumerate([('left_ankle','左脚'),('right_ankle','右脚')]):
        fsm = stomp_fsms.get(lid)
        col = fsm.color if fsm else C['dim']
        lbl = fsm.label if fsm else 'IDLE'
        rx = 10 + i*(pw//2-5); ry = 365
        cv2.circle(panel, (rx+5, ry-5), 5, col, -1, cv2.LINE_AA)
        txt(f'{label} {lbl}', rx+14, ry, 0.75, col)
    cv2.line(panel,(8,378),(pw-8,378),C['border'],1)

    # ── 速度条 ──
    txt('── 腕速 ──', 8, 392, 0.78, C['dim'])
    lv = list(vel_hist_l)[-1] if vel_hist_l else 0.0
    rv = list(vel_hist_r)[-1] if vel_hist_r else 0.0
    draw_vel_bar(panel, 20, 404, lv, 'L', C['cyan'])
    draw_vel_bar(panel, 50, 404, rv, 'R', C['amber'])

    # ── 波形 ──
    wf_y = 496
    cv2.line(panel,(8,wf_y-6),(pw-8,wf_y-6),C['border'],1)
    draw_waveform(panel, 8, wf_y, pw-16, 76, vel_hist_l, vel_hist_r, 'wrist vel')
    cv2.line(panel,(8,wf_y+82),(pw-8,wf_y+82),C['border'],1)

    # ── 击打日志 ──
    log_y0 = wf_y + 90
    txt('── 击打日志 ──', 8, log_y0, 0.78, C['dim'])
    for i, hx in enumerate(reversed(hit_log[-HIT_LOG_N:])):
        ry = log_y0 + 13 + i*15
        if ry > ph-10: break
        age  = time.perf_counter() - hx['ts']
        alp  = max(0.3, 1.0 - age/3.0)
        base = ZONE_DEFS.get(hx['zone'],{}).get('color', C['text'])
        col  = tuple(int(v*alp) for v in base)
        txt(f"{hx['zone']:<12} v={hx['vel']:.2f} {hx['det_ms']:.0f}ms",
            10, ry, 0.72, col)

    # ── 操作说明 ──
    cv2.line(panel,(8,ph-52),(pw-8,ph-52),C['border'],1)
    for i,s_ in enumerate(['Q退出  R重置  C校准  P切换预判',
                            'Space暂停  U撤销误触  E导出数据  T训练分类器  W校准向导  1-6测试鼓声']):
        txt(s_, 8, ph-38+i*14, 0.72, C['dim'])

    panel[:] = np.array(_pil)[:,:,::-1]


# ════════════════════════════════════════════════════════════════════
# §10  主管线
# ════════════════════════════════════════════════════════════════════

class SpikePipeline:
    def __init__(self, camera_id: int, cam_w: int, cam_h: int):
        self.camera_id = camera_id; self.cam_w = cam_w; self.cam_h = cam_h

        self.samples    = precompute_samples()
        self.audio      = AudioEngine(self.samples)
        self.normalizer = CoordNormalizer()
        self.lat_track  = LatencyTracker()
        self.analyzer   = ArmPostureAnalyzer()
        self.adaptive_system = AdaptiveThresholdSystem()  # 自适应阈值系统
        self.data_collector = DataCollector()  # 用户数据收集系统
        self.classifier = StrikeClassifier()  # 打击分类器
        self.calibration_wizard = CalibrationWizard()  # 用户校准向导

        # 手腕触发器
        self.triggers: Dict[str, LimbTrigger] = {
            'left_wrist':  LimbTrigger('left_wrist',  'down'),
            'right_wrist': LimbTrigger('right_wrist', 'down'),
        }
        # 跺脚检测器
        self.stomp_fsms: Dict[str, FootStompFSM] = {
            'left_ankle':  FootStompFSM('left_ankle'),
            'right_ankle': FootStompFSM('right_ankle'),
        }

        self.prev_frame:    Optional[FrameData]             = None
        self.hit_log:       List[dict]                      = []
        self.flash_states:  Dict[str, float]                = {lid: 0.0 for lid in LIMB_IDS}
        self.flash_zones:   Dict[str, float]                = {zid: 0.0 for zid in ZONE_DEFS}
        self.fsm_states:    Dict[str, FSMState]             = {lid: FSMState.IDLE for lid in ('left_wrist','right_wrist')}
        self.current_zones: Dict[str, str]                  = {}
        # arm_angles: limb_id → (ua_angle, angle_from_up, angle_from_down, angle_from_down2, arm_is_close)
        self.arm_angles:    Dict[str, Tuple]                = {}

        self.vel_hist_l: Deque[float] = collections.deque(maxlen=HISTORY_N)
        self.vel_hist_r: Deque[float] = collections.deque(maxlen=HISTORY_N)
        self.fps_deque:  Deque[float] = collections.deque(maxlen=30)
        self.paused = False
        self.last_threshold_update = 0.0  # 上次更新阈值的时间
        self.is_calibrating = False  # 是否正在校准
        
        # 尝试加载已训练的模型
        self.classifier.load_model()

    def run(self):
        self.audio.start()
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
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        WIN_W = self.cam_w + PANEL_W; WIN_H = self.cam_h
        cv2.namedWindow('AIRBEAT Spike v2', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('AIRBEAT Spike v2', WIN_W, WIN_H)
        self._setup_trackbars()

        canvas = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
        panel  = np.zeros((WIN_H, PANEL_W,  3), dtype=np.uint8)
        prev_ts = time.perf_counter()

        print(f"\n▶  摄像头启动 | {self.cam_w}×{self.cam_h} | 按 Q 退出\n")

        while True:
            frame_read_ts = time.perf_counter()
            ret, frame = cap.read()
            if not ret: break

            now = time.perf_counter()
            self.fps_deque.append(1.0/max(now-prev_ts,1e-4)); prev_ts = now
            fps = sum(self.fps_deque)/len(self.fps_deque)

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts_ms = int(time.perf_counter()*1000) - _start_ts_ms
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = mp_pose.detect_for_video(mp_img, ts_ms)

            if not self.paused and results.pose_landmarks:
                fd = self.normalizer.normalize(_LMListAdapter(results.pose_landmarks[0]))
                if fd:
                    if self.prev_frame:
                        fd = self.normalizer.compute_velocities(fd, self.prev_frame)
                    self._process_frame(fd, frame_read_ts)
                    self.prev_frame = fd

                    h_f, w_f = frame.shape[:2]
                    mid_hip_px = (int(fd.mid_hip_x*w_f), int(fd.mid_hip_y*h_f))
                    trunk_ref  = fd.trunk_ref

                    draw_zone_strips(frame, self.current_zones, self.flash_zones)
                    draw_hit_flash(frame, self.flash_states, fd, mid_hip_px, trunk_ref)
                    draw_arm_indicators(frame, fd, self.current_zones, self.arm_angles,
                                        mid_hip_px, trunk_ref)
                    draw_skeleton(frame, fd, self.fsm_states, self.stomp_fsms,
                                  mid_hip_px, trunk_ref)

            # 衰减 flash
            for k in self.flash_states:  self.flash_states[k]  = max(0.0, self.flash_states[k]  - 0.07)
            for k in self.flash_zones:   self.flash_zones[k]   = max(0.0, self.flash_zones[k]   - 0.06)

            draw_panel(panel, self.lat_track, self.hit_log,
                       self.vel_hist_l, self.vel_hist_r,
                       self.fsm_states, self.stomp_fsms, self.arm_angles,
                       self.audio, fps)

            canvas[:, :self.cam_w] = frame
            canvas[:, self.cam_w:] = panel
            cv2.imshow('AIRBEAT Spike v2', canvas)

            key = cv2.waitKey(1) & 0xFF
            if not self._handle_key(key): break

        self.audio.stop(); cap.release(); cv2.destroyAllWindows(); mp_pose.close()
        s = self.lat_track.stats
        print(f"\n▶  结果: avg={s['avg']:.1f}ms P95={s['p95']:.1f}ms N={s['n']}")
        print(f"   总延迟估算 ~{s['avg']+self.audio.audio_latency_ms:.1f}ms\n")

    # ── 帧处理核心 ─────────────────────────────────────────────────
    def _process_frame(self, fd: FrameData, frame_read_ts: float):
        lm = fd.landmarks

        # ── 左右手：姿态分析 + 触发检测 ──────────────────────────
        for side in ('left', 'right'):
            wrist_idx    = LM_LW if side == 'left' else LM_RW
            elbow_idx    = LM_LE if side == 'left' else LM_RE
            shoulder_idx = LM_LS if side == 'left' else LM_RS
            hip_idx      = LM_LH if side == 'left' else LM_RH
            limb_id      = f'{side}_wrist'
            trigger      = self.triggers[limb_id]

            # 关键点可用性检查
            if not all(idx in lm for idx in (wrist_idx, elbow_idx, shoulder_idx, hip_idx)):
                trigger.force_reset(); continue

            w_lm = lm[wrist_idx]; e_lm = lm[elbow_idx]
            s_lm = lm[shoulder_idx]; h_lm = lm[hip_idx]

            # 可见度 & 边界检查
            if w_lm.vis < VIS_TRIGGER or e_lm.vis < VIS_TRIGGER:
                trigger.force_reset(); continue
            near_edge = (w_lm.x_raw < EDGE_MARGIN or w_lm.x_raw > 1-EDGE_MARGIN or
                         w_lm.y_raw < EDGE_MARGIN or w_lm.y_raw > 1-EDGE_MARGIN)
            if near_edge:
                trigger.force_reset(); continue

            # ── 姿态分析 → 区域判定 ──────────────────────────────
            zone_suffix, ua_angle, afu, afd, arm_is_close = \
                ArmPostureAnalyzer.analyze(w_lm, e_lm, s_lm, h_lm, g_posture)

            zone_id = f'{side}_{zone_suffix}'
            self.current_zones[limb_id] = zone_id
            self.arm_angles[limb_id]    = (ua_angle, afu, afd, afd, arm_is_close)

            # 速度
            vy = fd.velocities.get(wrist_idx, (0.0, 0.0))[1]
            if side == 'left':  self.vel_hist_l.append(-vy)
            else:               self.vel_hist_r.append(-vy)

            # 大臂贴身时提高触发阈值
            close_mult = g_posture.close_arm_multiplier if arm_is_close else 1.0

            # ── FSM 触发 ─────────────────────────────────────────
            triggered_vel = trigger.update(
                fd.ts_s, frame_read_ts, w_lm.y, vy, close_mult
            )
            self.fsm_states[limb_id] = trigger.state

            if triggered_vel is not None:
                det_lag_ms = (fd.ts_s - frame_read_ts) * 1000
                
                # 记录到自适应系统和数据收集器
                trigger = self.triggers[limb_id]
                features = {
                    'velocity': triggered_vel,
                    'acceleration': trigger.peak_acceleration,
                    'zone': zone_id,
                    'arm_is_close': arm_is_close,
                    'ua_angle': ua_angle,
                    'ew_angle': afu,
                    'ts': time.perf_counter(),
                    'det_lag_ms': det_lag_ms
                }
                
                # 校准模式下记录数据
                if self.is_calibrating:
                    # 根据当前校准阶段记录数据
                    current_stage = self.calibration_wizard.stage
                    if current_stage == 1 and 'left' in zone_id:
                        # 阶段1: 左手打击
                        self.calibration_wizard.record_data(1, features)
                        print(f"  🎯 记录左手打击数据: {len(self.calibration_wizard.stage_data.get(1, []))}/5")
                    elif current_stage == 2 and 'right' in zone_id:
                        # 阶段2: 右手打击
                        self.calibration_wizard.record_data(2, features)
                        print(f"  🎯 记录右手打击数据: {len(self.calibration_wizard.stage_data.get(2, []))}/5")
                else:
                    # 正常模式
                    # 使用分类器进行预测
                    is_valid, confidence = self.classifier.predict(features)
                    if not is_valid:
                        print(f"  🤖 分类器拒绝触发: 置信度={confidence:.2f}")
                        return
                    
                    # 分类器通过，播放声音
                    self.lat_track.record(det_lag_ms)
                    sample_id = ZONE_DEFS[zone_id]['sample']
                    self.audio.play(sample_id, triggered_vel)
                    self.flash_zones[zone_id]  = 1.0
                    self.flash_states[limb_id] = 1.0
                    
                    self.adaptive_system.record_hit(features)
                    self.data_collector.record_sample(features, 1)  # 1表示有效打击

                hit = dict(zone=zone_id, vel=triggered_vel, det_ms=det_lag_ms, ts=time.perf_counter(), features=features)
                self.hit_log.append(hit)
                if len(self.hit_log) > 200: self.hit_log = self.hit_log[-100:]

                # 定期更新自适应阈值（每5秒）
                current_time = time.perf_counter()
                if current_time - self.last_threshold_update > 5.0:
                    thresholds = self.adaptive_system.get_adaptive_thresholds()
                    if thresholds:
                        g_params.onset_lo = thresholds['onset_lo']
                        g_params.onset_hi = thresholds['onset_hi']
                        self.last_threshold_update = current_time

                zone_lbl = ZONE_DEFS[zone_id]['label']
                close_str = ' [贴身]' if arm_is_close else ''
                print(f"  🥁 {zone_lbl:<10} vel={triggered_vel:.2f}  "
                      f"det={det_lag_ms:.1f}ms  ua={ua_angle:.0f}°  ew={afu:.0f}°{close_str}")

        # ── 脚踏检测 ────────────────────────────────────────────
        for side in ('left', 'right'):
            ankle_idx = LM_LA if side == 'left' else LM_RA
            limb_id   = f'{side}_ankle'
            fsm       = self.stomp_fsms[limb_id]

            if ankle_idx not in lm: continue
            a_lm = lm[ankle_idx]
            # 脚部可见度要求可略宽松
            if a_lm.vis < VIS_TRIGGER * 0.75: continue

            vy = fd.velocities.get(ankle_idx, (0.0, 0.0))[1]
            triggered_vel = fsm.update(fd.ts_s, vy, g_posture)

            # 更新当前区域（始终保持激活以便高亮显示 FSM 状态）
            zone_id = f'kick_{side}'
            # 仅在跺脚检测进行中时高亮底部区域
            if fsm.state in (StompState.LIFTING, StompState.DROPPING):
                self.current_zones[limb_id] = zone_id

            if triggered_vel is not None:
                # 校准模式下记录数据
                if self.is_calibrating:
                    # 根据当前校准阶段记录数据
                    current_stage = self.calibration_wizard.stage
                    if current_stage == 3 and 'left' in zone_id:
                        # 阶段3: 左脚跺脚
                        features = {
                            'velocity': triggered_vel,
                            'zone': zone_id,
                            'ts': time.perf_counter()
                        }
                        self.calibration_wizard.record_data(3, features)
                        print(f"  🎯 记录左脚跺脚数据: {len(self.calibration_wizard.stage_data.get(3, []))}/3")
                    elif current_stage == 4 and 'right' in zone_id:
                        # 阶段4: 右脚跺脚
                        features = {
                            'velocity': triggered_vel,
                            'zone': zone_id,
                            'ts': time.perf_counter()
                        }
                        self.calibration_wizard.record_data(4, features)
                        print(f"  🎯 记录右脚跺脚数据: {len(self.calibration_wizard.stage_data.get(4, []))}/3")
                else:
                    # 正常模式
                    self.audio.play('kick', triggered_vel)
                    self.flash_zones[zone_id]  = 1.0
                    self.flash_states[limb_id] = 1.0
                
                hit = dict(zone=zone_id, vel=triggered_vel, det_ms=0.0, ts=time.perf_counter())
                self.hit_log.append(hit)
                print(f"  👟 {ZONE_DEFS[zone_id]['label']:<10} vel={triggered_vel:.2f}")

    # ── 键盘 ───────────────────────────────────────────────────────
    def _handle_key(self, key: int) -> bool:
        global g_predict_mode
        if key in (ord('q'), 27): return False
        elif key == ord('r'):
            self.lat_track.reset(); self.hit_log.clear()
            print("  ↩  统计已重置")
        elif key == ord('c'):
            self.normalizer.recalibrate(); print("  ↩  躯干重新校准")
        elif key == ord('p'):
            g_predict_mode = not g_predict_mode
            print(f"  ↩  预判模式: {'开启' if g_predict_mode else '关闭'}")
        elif key == ord(' '):
            if self.is_calibrating:
                # 校准向导中，进入下一个阶段
                next_stage = self.calibration_wizard.next_stage()
                if self.calibration_wizard.is_complete():
                    self.is_calibrating = False
            else:
                # 正常模式，暂停/继续
                self.paused = not self.paused
                print(f"  ↩  {'暂停' if self.paused else '继续'}")
        elif key == ord('u'):
            # 撤销上次触发（标记为误触）
            if self.hit_log:
                last_hit = self.hit_log.pop()
                # 记录到自适应系统和数据收集器
                if 'features' in last_hit:
                    self.adaptive_system.record_false_positive(last_hit['features'])
                    self.data_collector.record_sample(last_hit['features'], 0)  # 0表示误触
                print(f"  ↩  上次触发已标记为误触: {last_hit['zone']}")
        elif key == ord('e'):
            # 导出数据
            stats = self.data_collector.get_statistics()
            print(f"  📊 数据统计: 总样本={stats.get('total_samples', 0)}, 有效打击={stats.get('hits', 0)}, 误触={stats.get('false_positives', 0)}")
            self.data_collector.export_data()
        elif key == ord('t'):
            # 训练分类器
            print("  🤖 开始训练分类器...")
            success = self.classifier.train(self.data_collector.data)
            if success:
                self.classifier.save_model()
        elif key == ord('w'):
            # 启动校准向导
            print("  🎯 启动校准向导...")
            self.is_calibrating = True
            self.calibration_wizard.start_calibration()
        elif key in KEY_TO_SAMPLE:
            self.audio.play(KEY_TO_SAMPLE[key], 0.75)
        return True

    # ── 参数滑块 ───────────────────────────────────────────────────
    def _setup_trackbars(self):
        WIN1 = 'AIRBEAT · 触发参数'
        WIN2 = 'AIRBEAT · 姿态参数'

        for win, ww, wh in [(WIN1,420,130),(WIN2,420,185)]:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, ww, wh)

        # ── 触发参数窗口 ──
        def on_lo(v):  g_params.onset_lo = v*0.001
        def on_hi(v):  g_params.onset_hi = max(g_params.onset_lo+0.005, v*0.001)
        def on_cd(v):  g_params.cooldown_ms = float(max(50,v))
        def on_sy(v):  g_params.surface_y  = (v-50)*0.01
        cv2.createTrackbar('onset_lo ×0.001', WIN1, int(g_params.onset_lo*1000), 250, on_lo)
        cv2.createTrackbar('onset_hi ×0.001', WIN1, int(g_params.onset_hi*1000), 350, on_hi)
        cv2.createTrackbar('cooldown_ms',      WIN1, int(g_params.cooldown_ms),   700, on_cd)
        cv2.createTrackbar('surface_y +50×0.01', WIN1, int(g_params.surface_y*100+50), 100, on_sy)

        # ── 姿态参数窗口 ──
        def on_high(v): g_posture.high_angle_thresh  = float(v)
        def on_low(v):  g_posture.low_angle_thresh   = float(v)
        def on_ua(v):   g_posture.min_upper_arm_angle = float(v)
        def on_mult(v): g_posture.close_arm_multiplier = max(1.0, v*0.1)
        def on_slift(v):g_posture.stomp_lift_vel = v*0.01
        def on_sdrop(v):g_posture.stomp_down_vel = v*0.01
        def on_swin(v): g_posture.stomp_max_win_s = max(0.1, v*0.05)
        def on_scd(v):  g_posture.stomp_cool_ms  = float(max(100,v))

        cv2.createTrackbar('高区角° (high_thresh)',  WIN2, int(g_posture.high_angle_thresh),  89, on_high)
        cv2.createTrackbar('低区角° (low_thresh)',   WIN2, int(g_posture.low_angle_thresh),   89, on_low)
        cv2.createTrackbar('大臂贴身阈° (ua_min)',   WIN2, int(g_posture.min_upper_arm_angle),60, on_ua)
        cv2.createTrackbar('贴身倍率 ×0.1',          WIN2, int(g_posture.close_arm_multiplier*10), 50, on_mult)
        cv2.createTrackbar('跺脚抬 ×0.01',           WIN2, int(g_posture.stomp_lift_vel*100),  40, on_slift)
        cv2.createTrackbar('跺脚落 ×0.01',           WIN2, int(g_posture.stomp_down_vel*100),  40, on_sdrop)
        cv2.createTrackbar('跺脚窗口 ×0.05s',        WIN2, int(g_posture.stomp_max_win_s/0.05),20, on_swin)
        cv2.createTrackbar('跺脚冷却ms',             WIN2, int(g_posture.stomp_cool_ms),      1200, on_scd)


# ════════════════════════════════════════════════════════════════════
# §11  入口
# ════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description='AIRBEAT Spike v2.0')
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--width',  type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    args = ap.parse_args()

    print("""
╔══════════════════════════════════════════════════════════╗
║  AIRBEAT Spike v2.0  —  姿态区域映射 · 8触发区          ║
╚══════════════════════════════════════════════════════════╝
区域判定逻辑：
  高区 = 肘腕向量与竖直向上夹角 < 高区角阈值 (默认40°)
  低区 = 肘腕向量与竖直向下夹角 < 低区角阈值 (默认40°)
  中区 = 其余情况（接近水平）
  贴身 = 大臂-躯干夹角 < 大臂阈值 (默认20°)，触发阈值提高
  跺脚 = 快速抬脚 → 快速落脚（双阶段检测）
    """)

    SpikePipeline(args.camera, args.width, args.height).run()


if __name__ == '__main__':
    main()
