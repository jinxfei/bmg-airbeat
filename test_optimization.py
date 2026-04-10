#!/usr/bin/env python3
# 测试优化后的触发判定系统

import sys, os, time, collections
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, List, Dict, Tuple, Deque
import numpy as np
import math

# 模拟 FSM 状态
class FSMState(Enum):
    IDLE=auto(); ARMED=auto(); PREDICT=auto(); TRIGGERED=auto(); COOLDOWN=auto(); RETRACT=auto()

# 模拟触发参数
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
JITTER_RESET_N = 3

# 模拟优化后的 LimbTrigger 类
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
        self._smooth_vel = 0.0; self._smooth_retract = 0.0; self._dir_streak = 0
        self._unreliable_streak = 0; self._retract_ready = False

    def update(self, ts_s: float, frame_ts: float, norm_y: float, vel_y: float, close_mult: float = 1.0) -> Optional[float]:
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
        if len(self.history) >= 2:
            prev_ts, _, prev_vel = self.history[-1]
            dt = ts_s - prev_ts
            if dt > 0:
                acceleration = (sv - prev_vel) / dt
        self.peak_acceleration = max(self.peak_acceleration, abs(acceleration))

        if strike_vel > 0: self._dir_streak = max(0, self._dir_streak) + 1
        else:              self._dir_streak = min(0, self._dir_streak) - 1

        self._unreliable_streak = 0
        self.history.append((ts_s, norm_y, sv))
        p = g_params
        eff_lo = p.onset_lo * close_mult
        eff_hi = p.onset_hi * close_mult

        # COOLDOWN
        if self.state == FSMState.COOLDOWN:
            if rv > p.onset_lo: self._retract_ready = True
            elapsed_ms = (ts_s - self.last_fire_ts) * 1000
            if self._retract_ready and elapsed_ms >= MIN_COOLDOWN_MS and sv > eff_hi and self._dir_streak >= 2:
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
            if sv > eff_lo: self.state = FSMState.ARMED; self.frame_ts = frame_ts
            return None

        # ARMED
        if self.state == FSMState.ARMED:
            self.peak_vel = max(self.peak_vel, sv)
            if self._dir_streak <= -JITTER_RESET_N: self._hard_reset(); return None
            if sv > eff_hi and self._dir_streak >= self.DIR_CONFIRM_N:
                self.state = FSMState.PREDICT; self.frame_ts = frame_ts
            elif sv < eff_lo * 0.4: self._hard_reset()
            return None

        # PREDICT
        if self.state == FSMState.PREDICT:
            self.peak_vel = max(self.peak_vel, sv)
            if g_predict_mode and sv > 1e-4:
                t_impact = self._predict_impact(norm_y, sv)
                if t_impact is not None and t_impact <= p.system_lat_s * 1.2:
                    return self._fire(ts_s)
            if not g_predict_mode: return self._fire(ts_s)
            if len(self.history) >= 2:
                prev_vel = list(self.history)[-2][2]
                if (not self.triggered and self.peak_vel >= eff_hi
                        and prev_vel > sv * 1.25 and sv < eff_hi * 0.6):
                    return self._fire(ts_s)
            if not self.triggered and self.peak_vel >= eff_hi and sv < eff_lo * 0.2:
                return self._fire(ts_s)
            return None

        return None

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

    def _validate_strike(self) -> Tuple[bool, float]:
        confidence = 1.0
        
        # 检查1: 加速度必须足够大
        if self.peak_acceleration < 5.0:
            confidence *= 0.5
        
        # 检查2: 速度峰值必须明显
        if self.peak_vel < g_params.onset_hi * 1.2:
            confidence *= 0.6
        
        # 检查3: 动作持续时间是否合理
        if len(self.history) >= 3:
            duration = self.history[-1][0] - self.history[0][0]
            if duration < 0.06 or duration > 0.4:
                confidence *= 0.6
        
        # 检查4: 速度曲线是否符合打击模式（先加速后减速）
        if len(self.history) >= 4:
            velocities = [h[2] for h in self.history]
            mid_idx = len(velocities) // 2
            # 允许一些小的波动
            rising = all(velocities[i] <= velocities[i+1] * 1.1 for i in range(mid_idx))
            falling = all(velocities[i] >= velocities[i+1] * 1.1 for i in range(mid_idx, len(velocities)-1))
            if not (rising and falling):
                confidence *= 0.6
        
        # 检查5: 轨迹的空间一致性
        if len(self.history) >= 4:
            positions = [h[1] for h in self.history]
            if self.trigger_dir == 'down':
                # 必须有明显的向下移动
                total_movement = abs(positions[0] - positions[-1])
                if total_movement < 0.2:
                    confidence *= 0.5
            else:
                total_movement = abs(positions[-1] - positions[0])
                if total_movement < 0.2:
                    confidence *= 0.5
        
        # 检查6: 轨迹的平滑度
        if len(self.history) >= 5:
            positions = [h[1] for h in self.history]
            smoothness = 0
            for i in range(1, len(positions)-1):
                d1 = abs(positions[i] - positions[i-1])
                d2 = abs(positions[i+1] - positions[i])
                if d1 > 0 and d2 > 0:
                    ratio = min(d1/d2, d2/d1)
                    smoothness += ratio
            avg_smoothness = smoothness / (len(positions) - 2) if len(positions) > 2 else 0
            if avg_smoothness < 0.5:
                confidence *= 0.6
        
        # 检查7: 速度峰值位置（应该在动作的前半部分）
        if len(self.history) >= 4:
            velocities = [h[2] for h in self.history]
            peak_idx = velocities.index(max(velocities))
            if peak_idx > len(velocities) * 0.7:
                confidence *= 0.6
        
        return confidence > 0.55, confidence

    def _fire(self, ts_s: float) -> Optional[float]:
        is_valid, confidence = self._validate_strike()
        if not is_valid:
            self._hard_reset()
            return None
        
        self.state = FSMState.COOLDOWN
        self.cooldown_end = ts_s + g_params.cooldown_ms / 1000.0
        self.triggered = True; self.last_fire_ts = ts_s
        self._smooth_vel = 0.0; self._smooth_retract = 0.0
        self._dir_streak = 0; self._retract_ready = False
        trigger_vel = min(self.peak_vel / 0.16, 1.0) * confidence
        return trigger_vel

# 模拟测试
class TestSimulation:
    def __init__(self):
        self.trigger = LimbTrigger('right_wrist', 'down')
        self.ts = 0.0
        self.dt = 1/60  # 60fps
    
    def simulate_strike(self):
        """模拟一个真实的打击动作"""
        print("\n=== 模拟真实打击动作 ===")
        positions = []
        velocities = []
        
        # 生成打击动作的位置和速度
        for i in range(30):
            t = i * self.dt
            # 模拟一个平滑的打击动作：先加速后减速
            if t < 0.1:
                # 开始加速
                pos = 0.5 - t * 5
                vel = -5
            elif t < 0.2:
                # 继续加速
                pos = 0.0 - (t-0.1) * 10
                vel = -10
            else:
                # 减速
                pos = -1.0 + (t-0.2) * 5
                vel = -5 + (t-0.2) * 25
            
            positions.append(pos)
            velocities.append(vel)
            
            self.ts += self.dt
            result = self.trigger.update(self.ts, self.ts, pos, vel)
            if result is not None:
                print(f"  触发成功! 速度: {result:.2f}, 峰值加速度: {self.trigger.peak_acceleration:.2f}")
                return True
        
        print("  未触发")
        return False
    
    def simulate_mistouch(self):
        """模拟一个误触动作"""
        print("\n=== 模拟误触动作 ===")
        positions = []
        velocities = []
        
        # 生成误触动作的位置和速度
        for i in range(30):
            t = i * self.dt
            # 模拟一个缓慢的、不规则的动作
            pos = 0.5 + math.sin(t * 10) * 0.1
            vel = math.cos(t * 10) * 1
            
            positions.append(pos)
            velocities.append(vel)
            
            self.ts += self.dt
            result = self.trigger.update(self.ts, self.ts, pos, vel)
            if result is not None:
                print(f"  误触发! 速度: {result:.2f}, 峰值加速度: {self.trigger.peak_acceleration:.2f}")
                return True
        
        print("  正确识别为误触")
        return False

if __name__ == '__main__':
    print("Testing AIRBEAT Spike Optimization...")
    
    test = TestSimulation()
    
    # 测试真实打击
    strike_success = test.simulate_strike()
    
    # 重置触发器
    test.trigger._hard_reset()
    
    # 测试误触
    mistouch_detected = test.simulate_mistouch()
    
    print("\n=== 测试结果 ===")
    print(f"真实打击识别: {'成功' if strike_success else '失败'}")
    print(f"误触识别: {'成功' if not mistouch_detected else '失败'}")
    
    if strike_success and not mistouch_detected:
        print("\n✓ 优化成功! 系统能够正确识别打击并避免误触。")
    else:
        print("\n✗ 优化需要进一步调整。")
