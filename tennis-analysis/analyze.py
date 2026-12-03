#!/usr/bin/env python3
"""테니스 자세 분석기.

영상 한 개를 넣으면 다음을 만든다.
  - annotated.mp4 : 뼈대와 관절 각도, 스윙 표시가 그려진 영상
  - angles.png    : 프레임별 관절 각도와 손목 속도 그래프
  - swings/       : 스윙별 임팩트 순간 캡처
  - landmarks.csv : 프레임별 관절 좌표 원본
  - summary.json  : 스윙별 수치
  - report.html   : 위 내용을 모은 리포트

사용법:
  python analyze.py my_forehand.mp4 --hand right -o out/
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

# MediaPipe Pose 관절 번호
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 31), (28, 32), (27, 29), (28, 30),
    (15, 19), (16, 20),
]
N_LANDMARKS = 33


# ---------------------------------------------------------------------------
# 1. 포즈 추정
# ---------------------------------------------------------------------------

def ensure_model(kind: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"pose_landmarker_{kind}.task"
    if not path.exists():
        print(f"[모델] {kind} 모델 다운로드 중...")
        urllib.request.urlretrieve(MODEL_URLS[kind], path)
    return path


def extract_pose(video: Path, model_path: Path, max_seconds: float | None):
    """프레임별 2D 이미지 좌표(정규화)와 3D 월드 좌표를 뽑는다."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"영상을 열 수 없습니다: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_seconds:
        total = min(total, int(max_seconds * fps)) if total else int(max_seconds * fps)

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    img_pts, world_pts, vis = [], [], []
    w = h = 0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok or (total and i >= total):
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(image, int(i * 1000 / fps))
            if res.pose_landmarks:
                lm = res.pose_landmarks[0]
                wl = res.pose_world_landmarks[0]
                img_pts.append([[p.x, p.y] for p in lm])
                world_pts.append([[p.x, p.y, p.z] for p in wl])
                vis.append([p.visibility if p.visibility is not None else 1.0 for p in lm])
            else:
                img_pts.append([[np.nan, np.nan]] * N_LANDMARKS)
                world_pts.append([[np.nan, np.nan, np.nan]] * N_LANDMARKS)
                vis.append([0.0] * N_LANDMARKS)
            i += 1
            if i % 30 == 0:
                print(f"\r[포즈] {i}/{total or '?'} 프레임", end="", flush=True)
    cap.release()
    print(f"\r[포즈] {i} 프레임 완료          ")
    if i == 0:
        sys.exit("프레임을 읽지 못했습니다.")
    return (np.array(img_pts, float), np.array(world_pts, float),
            np.array(vis, float), fps, (w, h))


# ---------------------------------------------------------------------------
# 2. 전처리: 결측 보간 + 스무딩
# ---------------------------------------------------------------------------

def smooth_1d(col: np.ndarray, win: int) -> np.ndarray:
    """NaN을 건너뛰는 이동평균."""
    if win <= 1:
        return col
    k = np.ones(win)
    pad = win // 2
    good = ~np.isnan(col)
    num = np.convolve(np.pad(np.where(good, col, 0.0), pad, mode="edge"), k, mode="valid")[:len(col)]
    den = np.convolve(np.pad(good.astype(float), pad, mode="edge"), k, mode="valid")[:len(col)]
    out = num / np.maximum(den, 1e-9)
    out[~good] = np.nan
    return out


def fill_and_smooth(arr: np.ndarray, win: int, max_gap: int) -> np.ndarray:
    """(T, N, D) 배열에서 max_gap 프레임 이하의 짧은 결측만 선형 보간하고 다듬는다.
    사람이 오래 안 보이는 구간은 NaN으로 남겨 가짜 값을 만들지 않는다."""
    T = arr.shape[0]
    t = np.arange(T)
    flat = arr.reshape(T, -1).copy()
    missing = np.isnan(flat[:, 0])
    # 결측 구간 중 짧은 것만 보간 대상으로
    fillable = np.zeros(T, bool)
    i = 0
    while i < T:
        if missing[i]:
            j = i
            while j < T and missing[j]:
                j += 1
            if i > 0 and j < T and j - i <= max_gap:
                fillable[i:j] = True
            i = j
        else:
            i += 1
    good = ~missing
    if good.sum() >= 2:
        for c in range(flat.shape[1]):
            interp = np.interp(t, t[good], flat[good, c])
            flat[fillable, c] = interp[fillable]
    for c in range(flat.shape[1]):
        flat[:, c] = smooth_1d(flat[:, c], win)
    return flat.reshape(arr.shape)


# ---------------------------------------------------------------------------
# 3. 지표 계산
# ---------------------------------------------------------------------------

def angle_3pt(a, b, c):
    """b를 꼭짓점으로 하는 각도(도). 입력은 (T, D)."""
    ba, bc = a - b, c - b
    cos = np.sum(ba * bc, axis=-1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def line_yaw(p_left, p_right):
    """좌우 두 점을 잇는 선의 수평면(x-z) 방향각(도)."""
    d = p_right - p_left
    return np.degrees(np.arctan2(d[:, 2], d[:, 0]))


def compute_metrics(img, world, fps, size, hand):
    w, h = size
    dom = "R" if hand == "right" else "L"
    S, E, W = (R_SHOULDER, R_ELBOW, R_WRIST) if dom == "R" else (L_SHOULDER, L_ELBOW, L_WRIST)
    H, K, A = (R_HIP, R_KNEE, R_ANKLE) if dom == "R" else (L_HIP, L_KNEE, L_ANKLE)
    oH, oK, oA = (L_HIP, L_KNEE, L_ANKLE) if dom == "R" else (R_HIP, R_KNEE, R_ANKLE)

    P = world  # 3D(미터, 엉덩이 중심 원점) — 각도 계산은 3D가 카메라 각도에 덜 민감
    m = {}
    m["elbow"] = angle_3pt(P[:, S], P[:, E], P[:, W])
    m["shoulder"] = angle_3pt(P[:, H], P[:, S], P[:, E])  # 몸통 대비 팔 들림
    m["knee_dom"] = angle_3pt(P[:, H], P[:, K], P[:, A])
    m["knee_other"] = angle_3pt(P[:, oH], P[:, oK], P[:, oA])

    sh_yaw = line_yaw(P[:, L_SHOULDER], P[:, R_SHOULDER])
    hip_yaw = line_yaw(P[:, L_HIP], P[:, R_HIP])
    sep = (sh_yaw - hip_yaw + 180) % 360 - 180
    m["separation"] = np.abs(sep)  # 어깨-골반 꼬임(X-factor)
    m["shoulder_turn"] = sh_yaw

    # 손목 속도: 키(어깨-발목 길이 기준)로 정규화한 '키/초'
    px = img * np.array([w, h])
    mid_sh = (px[:, L_SHOULDER] + px[:, R_SHOULDER]) / 2
    mid_ank = (px[:, L_ANKLE] + px[:, R_ANKLE]) / 2
    body_px = np.nanmedian(np.linalg.norm(mid_sh - mid_ank, axis=1)) * 1.25  # 머리 포함 대략 키
    body_px = body_px if body_px and body_px > 1 else h / 2
    vel = np.full(len(px), np.nan)
    vel[1:] = np.linalg.norm(np.diff(px[:, W], axis=0), axis=1) * fps / body_px
    m["wrist_speed"] = smooth_1d(vel, max(3, int(round(fps * 0.05)) | 1))

    # 타점 높이: 발목=0, 코=1 기준 손목 위치
    nose_y = px[:, NOSE, 1]
    ank_y = mid_ank[:, 1]
    m["contact_height"] = (ank_y - px[:, W, 1]) / np.maximum(ank_y - nose_y, 1)

    # 포핸드/백핸드 추정용: 손목이 몸 중심 기준 어느 쪽에 있나
    sh_vec = px[:, S] - px[:, L_SHOULDER if dom == "R" else R_SHOULDER]
    m["side"] = np.sum((px[:, W] - mid_sh) * sh_vec, axis=1) / (np.linalg.norm(sh_vec, axis=1) ** 2 + 1e-9)
    return m, (S, E, W, K)


# ---------------------------------------------------------------------------
# 4. 스윙 검출
# ---------------------------------------------------------------------------

@dataclass
class Swing:
    index: int
    impact_frame: int
    start_frame: int
    end_frame: int
    time_s: float
    stroke: str
    peak_wrist_speed: float
    elbow_at_impact: float
    shoulder_at_impact: float
    contact_height: float
    min_knee_prep: float
    max_separation: float
    feedback: list[str] = field(default_factory=list)


def detect_swings(m, fps, min_speed, min_gap_s):
    v = m["wrist_speed"]
    gap = max(1, int(min_gap_s * fps))
    peaks = []
    v = np.nan_to_num(v, nan=0.0)
    for i in range(1, len(v) - 1):
        if v[i] >= min_speed and v[i] >= v[i - 1] and v[i] >= v[i + 1]:
            if peaks and i - peaks[-1] < gap:
                if v[i] > v[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)

    swings = []
    for n, f in enumerate(peaks, 1):
        s = max(0, f - int(0.8 * fps))
        e = min(len(v) - 1, f + int(0.5 * fps))
        ch = float(m["contact_height"][f])
        if ch > 1.0:
            stroke = "서브/스매시"
        elif m["side"][f] >= 0:
            stroke = "포핸드"
        else:
            stroke = "백핸드"
        sw = Swing(
            index=n, impact_frame=f, start_frame=s, end_frame=e, time_s=round(f / fps, 2),
            stroke=stroke,
            peak_wrist_speed=round(float(v[f]), 2),
            elbow_at_impact=round(float(m["elbow"][f]), 1),
            shoulder_at_impact=round(float(m["shoulder"][f]), 1),
            contact_height=round(ch, 2),
            min_knee_prep=round(float(np.nanmin(np.minimum(m["knee_dom"][s:f + 1], m["knee_other"][s:f + 1]))), 1),
            max_separation=round(float(np.nanmax(m["separation"][s:f + 1])), 1),
        )
        sw.feedback = feedback(sw)
        swings.append(sw)
    return swings


def feedback(s: Swing) -> list[str]:
    """일반적인 코칭 기준에 따른 참고용 코멘트. 절대 기준이 아님."""
    tips = []
    if s.stroke == "서브/스매시":
        if s.elbow_at_impact < 150:
            tips.append(f"임팩트 때 팔꿈치 각도가 {s.elbow_at_impact:.0f}°로 덜 펴졌습니다. 가장 높은 타점에서 팔을 쭉 뻗어 치는지 확인해 보세요.")
        if s.min_knee_prep > 150:
            tips.append(f"트로피 자세에서 무릎이 {s.min_knee_prep:.0f}°까지만 굽혀졌습니다. 무릎을 더 굽혔다 밀어 올리면 파워에 도움이 됩니다.")
    else:
        if s.elbow_at_impact < 100:
            tips.append(f"임팩트 때 팔꿈치가 {s.elbow_at_impact:.0f}°로 많이 접혀 있습니다. 공이 몸에 너무 붙지 않았는지 확인해 보세요.")
        if s.min_knee_prep > 155:
            tips.append(f"준비 동작에서 무릎 굽힘이 {s.min_knee_prep:.0f}°로 적은 편입니다. 자세를 조금 더 낮추면 안정성이 좋아집니다.")
        if s.max_separation < 15:
            tips.append(f"어깨-골반 꼬임이 최대 {s.max_separation:.0f}°로 작습니다. 테이크백 때 어깨를 더 돌려 보세요.")
        if s.contact_height < 0.35:
            tips.append("타점이 무릎 근처로 낮습니다. 낮은 공이라면 무릎을 더 굽혀 눈높이를 맞춰 보세요.")
    if not tips:
        tips.append("측정한 기준에서 특이점이 없습니다.")
    return tips


# ---------------------------------------------------------------------------
# 5. 출력
# ---------------------------------------------------------------------------

def to_h264(src: Path, dst: Path) -> bool:
    """브라우저에서 재생되도록 ffmpeg로 H.264 변환 (없으면 원본 유지)."""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        return False
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)])
    return r.returncode == 0


def render_video(video, out_path, img, vis, m, joints, swings, fps, size, max_frames):
    S, E, W, K = joints
    w, h = size
    cap = cv2.VideoCapture(str(video))
    tmp = out_path.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    impact = {s.impact_frame: s for s in swings}
    active = {}
    for s in swings:
        for f in range(s.start_frame, s.end_frame + 1):
            active[f] = s
    scale = max(1.0, h / 720)
    th = max(2, int(2 * scale))
    hold_until, hold_swing = -1, None

    for i in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        pts = img[i] * np.array([w, h])
        if not np.isnan(pts).any():
            for a, b in CONNECTIONS:
                cv2.line(frame, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), (255, 255, 255), th + 2, cv2.LINE_AA)
                cv2.line(frame, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), (60, 200, 60), th, cv2.LINE_AA)
            cv2.line(frame, tuple(pts[S].astype(int)), tuple(pts[E].astype(int)), (0, 165, 255), th + 1, cv2.LINE_AA)
            cv2.line(frame, tuple(pts[E].astype(int)), tuple(pts[W].astype(int)), (0, 165, 255), th + 1, cv2.LINE_AA)
            for j in range(11, N_LANDMARKS):
                cv2.circle(frame, tuple(pts[j].astype(int)), th + 1, (40, 40, 220), -1, cv2.LINE_AA)
            put(frame, f"{m['elbow'][i]:.0f}", pts[E] + [8 * scale, -8 * scale], scale)
            put(frame, f"{m['knee_dom'][i]:.0f}", pts[K] + [8 * scale, -8 * scale], scale)

        # 좌상단 정보 패널
        if np.isnan(m["elbow"][i]):
            lines = [f"t={i / fps:5.2f}s", "No pose detected"]
        else:
            lines = [
                f"t={i / fps:5.2f}s",
                f"Elbow {m['elbow'][i]:5.0f} deg",
                f"Knee  {np.nanmin([m['knee_dom'][i], m['knee_other'][i]]):5.0f} deg",
                f"X-factor {m['separation'][i]:4.0f} deg",
                f"Wrist {np.nan_to_num(m['wrist_speed'][i]):4.1f} body/s",
            ]
        s = active.get(i)
        if s:
            lines.append(f"Swing #{s.index} ({stroke_en(s.stroke)})")
        panel_h = int((len(lines) * 26 + 14) * scale)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (int(290 * scale), panel_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
        for k, txt in enumerate(lines):
            cv2.putText(frame, txt, (int(10 * scale), int((28 + 26 * k) * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65 * scale, (255, 255, 255), max(1, int(scale)), cv2.LINE_AA)

        if i in impact:
            hold_until, hold_swing = i + int(0.4 * fps), impact[i]
        if i <= hold_until and hold_swing:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 220, 255), int(6 * scale))
            cv2.putText(frame, "IMPACT", (int(w / 2 - 80 * scale), int(50 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3 * scale, (0, 220, 255), int(3 * scale), cv2.LINE_AA)
        writer.write(frame)
    cap.release()
    writer.release()
    if to_h264(tmp, out_path):
        tmp.unlink()
    else:
        tmp.replace(out_path)


def stroke_en(k):
    return {"포핸드": "Forehand", "백핸드": "Backhand", "서브/스매시": "Serve/Overhead"}[k]


def put(frame, txt, xy, scale):
    x, y = int(xy[0]), int(xy[1])
    cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 0), int(4 * scale), cv2.LINE_AA)
    cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (255, 255, 255), max(1, int(scale)), cv2.LINE_AA)


def save_impact_frames(out_dir, swings, img, size):
    """annotated.mp4에서 임팩트 프레임을 뽑아 선수 주변을 확대해 저장."""
    w, h = size
    d = out_dir / "swings"
    d.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(out_dir / "annotated.mp4"))
    for s in swings:
        cap.set(cv2.CAP_PROP_POS_FRAMES, s.impact_frame)
        ok, frame = cap.read()
        if not ok:
            continue
        pts = img[s.impact_frame] * np.array([w, h])
        pts = pts[~np.isnan(pts).any(axis=1)]
        if len(pts):
            (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            side = max(x1 - x0, y1 - y0) * 1.6 + 40
            side = min(max(side, min(w, h) * 0.25), min(w, h))
            bx = int(np.clip(cx - side / 2, 0, w - side))
            by = int(np.clip(cy - side / 2, 0, h - side))
            crop = frame[by:by + int(side), bx:bx + int(side)]
            frame = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(d / f"swing_{s.index:02d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cap.release()


def plot(out_path, m, swings, fps, min_speed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(m["elbow"])) / fps
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax = axes[0]
    ax.plot(t, m["elbow"], label="Elbow (dominant)", color="#2a6fdb", lw=1.6)
    ax.plot(t, m["shoulder"], label="Shoulder abduction", color="#7a5cc4", lw=1.2)
    ax.set_ylabel("deg"); ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, frameon=False, fontsize=9); ax.set_title("Arm angles", loc="left")
    ax = axes[1]
    ax.plot(t, m["knee_dom"], label="Knee (dominant side)", color="#1f9e6e", lw=1.6)
    ax.plot(t, m["knee_other"], label="Knee (other side)", color="#86c9a8", lw=1.2)
    ax.plot(t, m["separation"], label="Shoulder-hip separation", color="#d9822b", lw=1.2)
    ax.set_ylabel("deg"); ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, frameon=False, fontsize=9); ax.set_title("Lower body & trunk", loc="left")
    ax = axes[2]
    ax.plot(t, m["wrist_speed"], color="#c0392b", lw=1.4, label="Wrist speed")
    ax.axhline(min_speed, color="#999", ls="--", lw=0.8, label="Swing threshold")
    ax.set_ylabel("body heights / s"); ax.set_xlabel("time (s)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, frameon=False, fontsize=9); ax.set_title("Dominant wrist speed", loc="left")
    for s in swings:
        for a in axes:
            a.axvspan(s.start_frame / fps, s.end_frame / fps, color="#f4c542", alpha=0.15, lw=0)
            a.axvline(s.impact_frame / fps, color="#e0a800", lw=1)
        axes[2].annotate(f"#{s.index}", (s.impact_frame / fps, s.peak_wrist_speed),
                         textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def save_csv(out_path, img, world, vis, fps):
    with open(out_path, "w", newline="") as f:
        wr = csv.writer(f)
        header = ["frame", "time_s"]
        for j in range(N_LANDMARKS):
            header += [f"j{j}_x", f"j{j}_y", f"j{j}_wx", f"j{j}_wy", f"j{j}_wz", f"j{j}_vis"]
        wr.writerow(header)
        for i in range(len(img)):
            row = [i, round(i / fps, 4)]
            for j in range(N_LANDMARKS):
                row += [*np.round(img[i, j], 5), *np.round(world[i, j], 5), round(vis[i, j], 3)]
            wr.writerow(row)


def write_report(out_dir, video, swings, fps, n_frames, detect_rate, hand):
    rows = "".join(
        f"<tr><td>#{s.index}</td><td>{s.time_s:.2f}s</td><td>{s.stroke}</td>"
        f"<td>{s.elbow_at_impact:.0f}°</td><td>{s.min_knee_prep:.0f}°</td>"
        f"<td>{s.max_separation:.0f}°</td><td>{s.contact_height:.2f}</td><td>{s.peak_wrist_speed:.1f}</td></tr>"
        for s in swings)
    cards = "".join(
        f"""<article class="card"><img src="swings/swing_{s.index:02d}.jpg" alt="스윙 {s.index} 임팩트">
        <div><h3>스윙 #{s.index} · {s.stroke} <span>{s.time_s:.2f}s</span></h3>
        <ul>{''.join(f'<li>{html.escape(t)}</li>' for t in s.feedback)}</ul></div></article>"""
        for s in swings) or "<p>스윙이 검출되지 않았습니다. <code>--min-speed</code> 값을 낮춰 보세요.</p>"
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>테니스 자세 분석</title>
<style>
:root{{--bg:#f7f7f5;--fg:#1d1d1f;--mut:#6b6b70;--card:#fff;--line:#e3e3e0;--acc:#1f7a4d}}
@media (prefers-color-scheme:dark){{:root{{--bg:#141415;--fg:#ececec;--mut:#9a9aa0;--card:#1e1e20;--line:#2e2e31;--acc:#4cc38a}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}}
main{{max-width:980px;margin:0 auto;padding:24px 16px 64px}}
h1{{margin:0 0 4px;font-size:26px}} .mut{{color:var(--mut)}}
h2{{margin:36px 0 12px;font-size:19px}}
video,img.full{{width:100%;border-radius:10px;background:#000}}
.tbl{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;background:var(--card);border-radius:10px;overflow:hidden}}
th,td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}}
th:nth-child(-n+3),td:nth-child(-n+3){{text-align:left}} th{{font-size:13px;color:var(--mut);font-weight:600}}
.card{{display:grid;grid-template-columns:minmax(0,260px) 1fr;gap:16px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;margin-bottom:12px}}
.card img{{width:100%;border-radius:8px}} .card h3{{margin:4px 0 6px;font-size:16px}} .card h3 span{{color:var(--mut);font-weight:400;font-size:13px}}
.card ul{{margin:0;padding-left:18px}}
@media (max-width:640px){{.card{{grid-template-columns:1fr}}}}
.note{{font-size:13px;color:var(--mut)}}
</style></head><body><main>
<h1>테니스 자세 분석</h1>
<p class="mut">{html.escape(video.name)} · {n_frames}프레임 · {fps:.0f}fps · {'오른손' if hand == 'right' else '왼손'}잡이 · 포즈 검출률 {detect_rate:.0%} · 스윙 {len(swings)}회</p>
<h2>분석 영상</h2><video src="annotated.mp4" controls playsinline></video>
<h2>스윙 요약</h2><div class="tbl"><table>
<tr><th>스윙</th><th>시각</th><th>종류(추정)</th><th>임팩트 팔꿈치</th><th>준비 최소 무릎</th><th>최대 꼬임</th><th>타점 높이</th><th>손목 속도</th></tr>
{rows}</table></div>
<p class="note">타점 높이: 발목=0, 코=1 기준 · 손목 속도: 초당 키의 몇 배 · 꼬임: 어깨선과 골반선의 수평 회전 각도 차이</p>
<h2>스윙별 임팩트와 코멘트</h2>{cards}
<h2>시간별 그래프</h2><img class="full" src="angles.png" alt="관절 각도 그래프">
<p class="note">단일 카메라 영상 기반 추정치입니다. 촬영 각도, 해상도, 가림에 따라 오차가 있으며 코멘트는 일반적인 기준에 따른 참고용입니다.</p>
</main></body></html>"""
    (out_dir / "report.html").write_text(page, encoding="utf-8")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="테니스 자세 분석기")
    ap.add_argument("video", type=Path, help="분석할 영상 파일")
    ap.add_argument("-o", "--out", type=Path, help="결과 폴더 (기본: <영상이름>_analysis)")
    ap.add_argument("--hand", choices=["right", "left"], default="right", help="주로 쓰는 손")
    ap.add_argument("--model", choices=["lite", "full", "heavy"], default="full", help="포즈 모델 크기 (heavy가 가장 정확하고 느림)")
    ap.add_argument("--min-speed", type=float, default=3.0, help="스윙으로 인정할 최소 손목 속도 (키/초)")
    ap.add_argument("--min-gap", type=float, default=1.0, help="스윙 사이 최소 간격(초)")
    ap.add_argument("--smooth", type=int, default=5, help="스무딩 창 크기(프레임)")
    ap.add_argument("--max-seconds", type=float, help="앞부분 N초만 분석")
    args = ap.parse_args()

    out = args.out or args.video.with_name(args.video.stem + "_analysis")
    out.mkdir(parents=True, exist_ok=True)
    model = ensure_model(args.model, Path(__file__).resolve().parent / "models")

    img, world, vis, fps, size = extract_pose(args.video, model, args.max_seconds)
    detected = vis.max(axis=1) > 0
    detect_rate = float(detected.mean())
    if detected.sum() < 2:
        sys.exit("사람의 자세를 거의 찾지 못했습니다. 전신이 보이는 영상인지 확인해 주세요.")

    win = args.smooth if args.smooth % 2 else args.smooth + 1
    max_gap = int(0.3 * fps)
    img_s = fill_and_smooth(img, win, max_gap)
    world_s = fill_and_smooth(world, win, max_gap)

    m, joints = compute_metrics(img_s, world_s, fps, size, args.hand)
    swings = detect_swings(m, fps, args.min_speed, args.min_gap)
    print(f"[분석] 스윙 {len(swings)}회 검출")

    save_csv(out / "landmarks.csv", img, world, vis, fps)
    plot(out / "angles.png", m, swings, fps, args.min_speed)
    render_video(args.video, out / "annotated.mp4", img_s, vis, m, joints, swings, fps, size, len(img))
    save_impact_frames(out, swings, img_s, size)
    (out / "summary.json").write_text(json.dumps({
        "video": str(args.video), "fps": fps, "frames": len(img), "hand": args.hand,
        "pose_detect_rate": round(detect_rate, 3),
        "swings": [asdict(s) for s in swings],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out, args.video, swings, fps, len(img), detect_rate, args.hand)

    print(f"[완료] 결과: {out}/report.html")
    for s in swings:
        print(f"  #{s.index} {s.time_s:6.2f}s {s.stroke:6s} 팔꿈치 {s.elbow_at_impact:5.0f}°  무릎 {s.min_knee_prep:5.0f}°  꼬임 {s.max_separation:4.0f}°")


if __name__ == "__main__":
    main()
