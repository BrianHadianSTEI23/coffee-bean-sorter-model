#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
single_bean_video_inference.py
==============================

Inspeksi real-time green coffee bean (accept vs reject) untuk skenario
**single-bean drop** (biji dijatuhkan / meluncur satu per satu di depan kamera).

Pipeline per frame
------------------
1. Center ROI        : hanya area tengah frame yang dianalisis.
2. Deteksi biji      : background subtraction (MOG2) / frame-diff / Otsu
                       + morfologi -> kontur terbesar >= --min_area.
3. State machine     : WAITING -> TRIGGERED -> COOLDOWN -> WAITING
                       (inferensi tepat SEKALI per biji).
4. Klasifikasi       : MobileNetV3-Large (224x224, normalisasi ImageNet),
                       label 0='accept', 1='reject'.
5. Output            : video .mp4 beranotasi + log .csv per biji.

Preprocessing identik dengan `val_transform_64mp` pada notebook training
(`Deteksi_Cacat_Kopi_SOTA.ipynb`): Resize(224, 224) -> ToTensor -> Normalize.
Opsi `--simulate_13mp` mereplikasi `Simulate13MP` (downscale 0.45x) dari notebook.

Contoh penggunaan (lokal)
-------------------------
    # File video
    python single_bean_video_inference.py \
        --video_path test/drop_test.mp4 \
        --weights_path mobilenet_v3_large_best.pth \
        --output_video outputs/drop_test_inspected.mp4 \
        --output_csv outputs/drop_test_log.csv \
        --min_area 1500 --conf_threshold 0.5 --display

    # Webcam / kamera USB 13 MP (index 0), dengan anti-motion-blur ringan
    python single_bean_video_inference.py --video_path 0 \
        --cam_width 4160 --cam_height 3120 \
        --weights_path mobilenet_v3_large_best.pth \
        --sharpness_boost 0.8 --denoise 5 --display

Contoh penggunaan (Google Colab)
--------------------------------
    !pip -q install opencv-python-headless
    !python single_bean_video_inference.py \
        --video_path /content/drive/MyDrive/riset/drop_test.mp4 \
        --weights_path /content/Coffee_Defect_Models_Result/mobilenet_v3_large_best_stage2.pth \
        --output_video /content/outputs/drop_test_inspected.mp4 \
        --output_csv /content/outputs/drop_test_log.csv
    # (Lihat bagian akhir file ini / README untuk sel Colab lengkap.)

Keyboard (hanya dengan --display): `q` / ESC = berhenti.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

# ----------------------------------------------------------------------------
# Konstanta
# ----------------------------------------------------------------------------
CLASS_NAMES = ("accept", "reject")          # 0 = accept, 1 = reject
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
SIM_13MP_SCALE = 0.45                       # sqrt(13/64) ~ 0.45 (sama dgn notebook)

# Warna BGR
COLOR_ACCEPT = (90, 200, 70)
COLOR_REJECT = (60, 60, 235)
COLOR_WAITING = (190, 190, 190)
COLOR_TRIGGERED = (0, 215, 255)
COLOR_COOLDOWN = (255, 170, 60)
COLOR_BEAN = (255, 255, 0)
COLOR_TEXT = (245, 245, 245)

CSV_COLUMNS = ["event_id", "timestamp_sec", "frame_id", "prediction",
               "confidence", "inference_ms", "p_reject"]


class State(str, Enum):
    WAITING = "WAITING"
    TRIGGERED = "TRIGGERED"
    COOLDOWN = "COOLDOWN"


STATE_COLORS = {
    State.WAITING: COLOR_WAITING,
    State.TRIGGERED: COLOR_TRIGGERED,
    State.COOLDOWN: COLOR_COOLDOWN,
}


# ----------------------------------------------------------------------------
# Data containers
# ----------------------------------------------------------------------------
@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]     # (x1, y1, x2, y2) koordinat frame asli
    area: float                         # luas kontur (piksel frame asli)
    fully_inside: bool                  # True jika biji tidak menyentuh tepi ROI


@dataclass
class Prediction:
    label: str                          # 'accept' / 'reject'
    confidence: float                   # probabilitas kelas terpilih
    p_reject: float                     # probabilitas kelas reject
    inference_ms: float                 # preprocessing + forward pass


@dataclass
class BeanEvent:
    event_id: int
    frame_id: int
    timestamp_sec: float
    prediction: Prediction
    crop: np.ndarray                    # crop BGR (untuk thumbnail)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
SUPPORTED_MODELS = [
    "mobilenet_v3_large",
    "yolov8n_cls",
    "yolo11n_cls",
    "efficientnet_b0",
    "resnet18",
    "resnet50",
    "shufflenet_v2_x1_0",
    "convnext_tiny",
    "vit_b_16",
]


def infer_model_name_from_path(weights_path: str) -> str:
    fname = os.path.basename(weights_path).lower()
    for name in SUPPORTED_MODELS:
        if name in fname or name.replace("_", "-") in fname:
            return name
    return "mobilenet_v3_large"


def build_classifier_model(model_name: str, num_classes: int = 2) -> nn.Module:
    """Membangun arsitektur model yang identik dengan train_green_beans.py."""
    if model_name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "shufflenet_v2_x1_0":
        model = models.shufflenet_v2_x1_0(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        return model
    if model_name == "vit_b_16":
        model = models.vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    if model_name in ("yolov8n_cls", "yolo11n_cls"):
        from train_green_beans import _build_ultralytics_cls
        return _build_ultralytics_cls(model_name, pretrained_imagenet=False, num_classes=num_classes)
    raise ValueError(f"Model tidak dikenali: {model_name}. Pilihan: {SUPPORTED_MODELS}")


def build_mobilenet_v3_large(num_classes: int = 2) -> nn.Module:
    """Alias kompatibilitas untuk MobileNetV3-Large."""
    return build_classifier_model("mobilenet_v3_large", num_classes=num_classes)


def _torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:                     # torch < 1.13 tidak punya weights_only
        return torch.load(path, map_location="cpu")
    except Exception:                     # file berisi nn.Module utuh (pickled)
        return torch.load(path, map_location="cpu", weights_only=False)


def load_model(weights_path: str, device: torch.device, fp16: bool = False,
               model_name: str = "auto") -> nn.Module:
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Bobot model tidak ditemukan: {weights_path}")

    resolved_name = infer_model_name_from_path(weights_path) if model_name == "auto" else model_name
    ckpt = _torch_load(weights_path)
    if isinstance(ckpt, nn.Module):
        model = ckpt
    else:
        state = ckpt
        if isinstance(ckpt, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    state = ckpt[key]
                    break
        # Hilangkan prefix 'module.' (bobot hasil DataParallel)
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        model = build_classifier_model(resolved_name, num_classes=len(CLASS_NAMES))
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Gagal memuat state_dict untuk arsitektur '{resolved_name}'. "
                "Pastikan --model_name sesuai dengan bobot yang dimuat."
            ) from exc

    model.eval().to(device)
    if fp16 and device.type == "cuda":
        model.half()
    return model


class BeanClassifier:
    """Preprocessing (konsisten dgn training) + inferensi satu crop biji."""

    def __init__(self, model: nn.Module, device: torch.device, conf_threshold: float = 0.5,
                 fp16: bool = False, sharpness_boost: float = 0.0, denoise: int = 0,
                 simulate_13mp: bool = False):
        self.model = model
        self.device = device
        self.half = fp16 and device.type == "cuda"
        self.conf_threshold = conf_threshold
        self.sharpness_boost = max(0.0, sharpness_boost)
        self.denoise = max(0, int(denoise))
        self.simulate_13mp = simulate_13mp
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    # -- preprocessing -------------------------------------------------------
    def prepare_image(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Crop BGR -> gambar RGB uint8 224x224 (sebelum normalisasi)."""
        img = crop_bgr
        if self.simulate_13mp:
            h, w = img.shape[:2]
            img = cv2.resize(img, (max(1, int(w * SIM_13MP_SCALE)), max(1, int(h * SIM_13MP_SCALE))),
                             interpolation=cv2.INTER_LINEAR)

        # Resize(224, 224) - INTER_AREA saat downscale (anti-aliasing seperti PIL),
        # INTER_LINEAR saat upscale (bilinear seperti transforms.Resize).
        h, w = img.shape[:2]
        interp = cv2.INTER_AREA if (h > INPUT_SIZE or w > INPUT_SIZE) else cv2.INTER_LINEAR
        img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE), interpolation=interp)

        # Enhancement ringan dilakukan pada resolusi 224 agar latensi tetap rendah
        # walaupun crop dari kamera 13 MP berukuran besar.
        if self.denoise > 0:
            # Bilateral filter: edge-preserving & cepat (~1 ms @224px), cocok real-time.
            img = cv2.bilateralFilter(img, d=5, sigmaColor=self.denoise * 8, sigmaSpace=5)
        if self.sharpness_boost > 0:
            blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2)
            img = cv2.addWeighted(img, 1.0 + self.sharpness_boost, blurred,
                                  -self.sharpness_boost, 0)

        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device)
        t = t.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)      # ToTensor
        t = (t - self.mean) / self.std                                # Normalize
        return t.half() if self.half else t

    # -- inference -----------------------------------------------------------
    @torch.inference_mode()
    def predict(self, crop_bgr: np.ndarray) -> Prediction:
        t0 = time.perf_counter()
        x = self.to_tensor(self.prepare_image(crop_bgr))
        logits = self.model(x)
        probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()   # .cpu() = sinkronisasi GPU
        inference_ms = (time.perf_counter() - t0) * 1000.0

        p_reject = float(probs[1])
        label = "reject" if p_reject >= self.conf_threshold else "accept"
        confidence = p_reject if label == "reject" else 1.0 - p_reject
        return Prediction(label, confidence, p_reject, inference_ms)

    def warmup(self, n: int = 3) -> None:
        dummy = np.full((INPUT_SIZE, INPUT_SIZE, 3), 127, dtype=np.uint8)
        for _ in range(n):
            self.predict(dummy)


# ----------------------------------------------------------------------------
# Deteksi biji di Center ROI
# ----------------------------------------------------------------------------
class BeanDetector:
    """
    Mendeteksi kontur biji terbesar di dalam center ROI.

    method:
      - 'mog2'  : Background subtraction adaptif (default; cocok utk kamera statis).
      - 'diff'  : Selisih terhadap background running-average (cepat & stabil).
      - 'otsu'  : Threshold Otsu (latar belakang kontras & seragam, tanpa warm-up).
    """

    def __init__(self, method: str = "mog2", roi_w: float = 0.5, roi_h: float = 0.6,
                 roi_cx: float = 0.5, roi_cy: float = 0.5,
                 min_area: float = 1500.0, max_area: float = 0.0, proc_scale: float = 1.0,
                 edge_margin: int = 4, polarity: str = "auto", diff_threshold: int = 30,
                 mog2_history: int = 500, mog2_var_threshold: float = 32.0,
                 morph_kernel: int = 5):
        self.method = method
        self.roi_w = float(np.clip(roi_w, 0.05, 1.0))
        self.roi_h = float(np.clip(roi_h, 0.05, 1.0))
        self.roi_cx = float(np.clip(roi_cx, 0.0, 1.0))
        self.roi_cy = float(np.clip(roi_cy, 0.0, 1.0))
        self.min_area = float(min_area)
        self.max_area = float(max_area)
        self.proc_scale = float(np.clip(proc_scale, 0.05, 1.0))
        self.edge_margin = int(edge_margin)
        self.polarity = polarity
        self.diff_threshold = int(diff_threshold)
        k = max(1, int(morph_kernel)) | 1
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=mog2_history, varThreshold=mog2_var_threshold, detectShadows=True)
        self.bg_float: Optional[np.ndarray] = None
        self.roi: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self.last_mask: Optional[np.ndarray] = None

    def set_frame_size(self, width: int, height: int) -> None:
        rw, rh = int(width * self.roi_w), int(height * self.roi_h)
        x1 = int(np.clip(round(width * self.roi_cx - rw / 2.0), 0, max(0, width - rw)))
        y1 = int(np.clip(round(height * self.roi_cy - rh / 2.0), 0, max(0, height - rh)))
        self.roi = (x1, y1, x1 + rw, y1 + rh)

    # -- foreground mask -----------------------------------------------------
    def _update_bg_ref(self, roi_img: np.ndarray, learn: bool) -> None:
        blurred = cv2.GaussianBlur(roi_img, (5, 5), 0)
        if self.bg_float is None:
            self.bg_float = blurred.astype(np.float32)
        elif learn:
            cv2.accumulateWeighted(blurred, self.bg_float, 0.02)

    def _foreground(self, roi_img: np.ndarray, learn: bool) -> np.ndarray:
        if self.method == "mog2":
            self._update_bg_ref(roi_img, learn)
            # learningRate=0 saat biji sedang di-hold agar tidak "terserap" ke background
            fg = self.mog2.apply(roi_img, learningRate=-1 if learn else 0)
            _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)   # buang bayangan (127)
            return mask

        if self.method == "diff":
            blurred = cv2.GaussianBlur(roi_img, (5, 5), 0)
            if self.bg_float is None:
                self.bg_float = blurred.astype(np.float32)
            diff_bgr = cv2.absdiff(blurred, cv2.convertScaleAbs(self.bg_float))
            diff = np.max(diff_bgr, axis=2)
            _, mask = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)
            if learn:
                cv2.accumulateWeighted(blurred, self.bg_float, 0.02)
            return mask

        self._update_bg_ref(roi_img, learn)
        gray = cv2.GaussianBlur(cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        # otsu
        polarity = self.polarity
        if polarity == "auto":
            border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
            polarity = "dark" if np.median(border) >= np.median(gray) else "bright"
        flag = cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
        return mask

    def apply_auto_wb(self, crop: np.ndarray, crop_box: Tuple[int, int, int, int]) -> np.ndarray:
        """Kalibrasi white-balance & eksposur adaptif berbasis referensi latar putih ROI."""
        if self.bg_float is None:
            return crop
        rx1, ry1, rx2, ry2 = self.roi
        rw, rh = max(1, rx2 - rx1), max(1, ry2 - ry1)
        bg_smooth = cv2.GaussianBlur(self.bg_float, (15, 15), 0)
        bg_roi = cv2.resize(bg_smooth, (rw, rh), interpolation=cv2.INTER_LINEAR)

        sx1, sy1, sx2, sy2 = crop_box
        qx1, qy1, qx2, qy2 = sx1 - rx1, sy1 - ry1, sx2 - rx1, sy2 - ry1
        ix1, iy1 = max(qx1, 0), max(qy1, 0)
        ix2, iy2 = min(qx2, rw), min(qy2, rh)
        if ix2 <= ix1 or iy2 <= iy1:
            bg_patch = np.broadcast_to(np.median(bg_roi, axis=(0, 1)), crop.shape).astype(np.float32)
        else:
            bg_patch = bg_roi[iy1:iy2, ix1:ix2]
            top, left, bottom, right = iy1 - qy1, ix1 - qx1, qy2 - iy2, qx2 - ix2
            if top or left or bottom or right:
                bg_patch = cv2.copyMakeBorder(bg_patch, top, bottom, left, right, cv2.BORDER_REPLICATE)
            if bg_patch.shape[:2] != crop.shape[:2]:
                bg_patch = cv2.resize(bg_patch, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)

        bg_mean = float(bg_patch.mean())
        wb_target = 212.0
        pedestal = 135.0
        contrast = 1.0 + 0.35 * float(np.clip((180.0 - bg_mean) / 120.0, 0.0, 1.0))
        gain = ((wb_target + pedestal) / (np.maximum(bg_patch, 10.0) + pedestal)) * contrast
        crop_f = crop.astype(np.float32)
        out = wb_target + (crop_f - bg_patch) * gain

        # Jika terjadi inversi biru ekstrem pada biji yang SELURUH bodinya hitam pekat (Negros,
        # mis. 30nov Reject #4: B - R > 22 DAN kuartil-atas reflektansi Merah mentah p75 < 0.34),
        # gunakan rasio multiplikatif murni agar hitam kopi alami terjaga tanpa pernah terpicu
        # oleh bayangan pada biji pucat/normal (yang memiliki p75 reflektansi Merah ~ 0.48..0.90).
        ch, cw = out.shape[:2]
        core_out = out[ch // 4 : 3 * ch // 4, cw // 4 : 3 * cw // 4]
        fg_mask = core_out.mean(axis=2) < 185.0
        if int(fg_mask.sum()) > 16:
            fg_out = core_out[fg_mask]
            if float(fg_out[:, 0].mean() - fg_out[:, 2].mean()) > 22.0:
                core_raw_r = crop_f[ch // 4 : 3 * ch // 4, cw // 4 : 3 * cw // 4, 2][fg_mask]
                core_bg_r = np.maximum(bg_patch[ch // 4 : 3 * ch // 4, cw // 4 : 3 * cw // 4, 2][fg_mask], 10.0)
                if float(np.percentile(core_raw_r / core_bg_r, 75)) < 0.34:
                    out = crop_f / np.maximum(bg_patch, 10.0) * wb_target
        return np.clip(out, 0, 255).astype(np.uint8)

    # -- main ----------------------------------------------------------------
    def detect(self, frame: np.ndarray, learn: bool = True) -> Optional[Detection]:
        rx1, ry1, rx2, ry2 = self.roi
        roi_img = frame[ry1:ry2, rx1:rx2]
        s = self.proc_scale
        if s < 1.0:
            roi_img = cv2.resize(roi_img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

        mask = self._foreground(roi_img, learn)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open, iterations=1)   # buang debu
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close, iterations=2)  # tutup celah
        self.last_mask = mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        s2 = s * s
        mh, mw = mask.shape[:2]
        m = max(1, int(round(self.edge_margin * s)))

        valid_cnts = []
        best, best_area = None, 0.0
        for c in contours:
            area = cv2.contourArea(c) / s2          # konversi ke piksel frame asli
            if self.max_area > 0 and area > self.max_area:
                continue
            rx, ry, rw_c, rh_c = cv2.boundingRect(c)
            if area >= 0.40 * self.min_area:
                valid_cnts.append((c, area, rx, ry, rw_c, rh_c))
            if area >= self.min_area and area > best_area:
                best, best_area = c, area
        if best is None:
            return None

        x, y, w, h = cv2.boundingRect(best)
        bcx, bcy = x + w * 0.5, y + h * 0.5
        # Urutkan kandidat dari atas ke bawah: jika ada kontur biji asli di atas bayangan lepas
        # (lampu menyorot dari atas sehingga bayangan berada ~30..185 px di bawah biji, mis.
        # Drop #18, #22, #28, #33, #35, #37), selalu kunci kontur paling ATAS (biji fisik).
        valid_cnts.sort(key=lambda item: item[3])
        for uc, u_area, ux, uy, uw, uh in valid_cnts:
            ucx, ucy = ux + uw * 0.5, uy + uh * 0.5
            if (18.0 * s) < (bcy - ucy) < (195.0 * s) and abs(ucx - bcx) < (115.0 * s):
                best, best_area = uc, u_area
                x, y, w, h = ux, uy, uw, uh
                bcx, bcy = ucx, ucy
                break

        # Pisahkan bayangan bulat yang sempat tersambung tipis di bawah biji:
        # - biji vertikal (h > 1.75*w): potong jika pinggang <= 60% lebar puncak
        # - biji horizontal + bayangan bawah (h > 1.15*w): potong jika ada celah sempit <= 35%
        if h > int(1.15 * w) and h >= 16:
            row_w = (mask[y : y + h, x : x + w] > 0).sum(axis=1)
            top_peak = int(row_w[: max(1, int(0.45 * h))].max())
            bot_peak = int(row_w[int(0.55 * h) :].max())
            mid_start = int(0.28 * h)
            mid_slice = row_w[mid_start : int(0.72 * h)]
            if len(mid_slice) > 0 and top_peak > 6 and bot_peak > 6:
                min_idx = int(np.argmin(mid_slice))
                pinch_ratio = 0.60 if h > int(1.75 * w) else 0.35
                if int(mid_slice[min_idx]) <= int(pinch_ratio * min(top_peak, bot_peak)):
                    h = max(8, mid_start + min_idx)

        # Buffer masuk atas (~105 px di resolusi penuh jika tinggi ROI >= 360 px): mencegah
        # bayangan yang berada ~85 px di bawah biji memicu trigger duluan saat bijinya sendiri
        # baru akan masuk melewati garis batas atas ROI.
        top_margin = max(m, int(round(105 * s))) if (mh / s) >= 360 else m
        fully_inside = x > m and y > top_margin and (x + w) < (mw - m) and (y + h) < (mh - m)

        bbox = (int(rx1 + x / s), int(ry1 + y / s), int(rx1 + (x + w) / s), int(ry1 + (y + h) / s))
        return Detection(bbox=bbox, area=best_area, fully_inside=fully_inside)


# ----------------------------------------------------------------------------
# State machine
# ----------------------------------------------------------------------------
class SingleBeanStateMachine:
    """
    WAITING   : ROI menunggu biji. Jika biji masuk sepenuhnya selama
                `trigger_frames` frame berturut-turut -> inferensi SEKALI -> TRIGGERED.
    TRIGGERED : Hasil prediksi ditahan selama biji masih terlihat di ROI.
                Begitu ROI kosong -> COOLDOWN.
    COOLDOWN  : ROI kosong; jika kosong `empty_frames` frame berturut-turut -> WAITING.
                Jika biji (yang sama) muncul lagi -> kembali TRIGGERED tanpa dihitung ulang.
    """

    def __init__(self, trigger_frames: int = 1, empty_frames: int = 4,
                 refractory_frames: int = 0, direction: str = "any", min_motion_px: float = 2.0,
                 max_hold_frames: int = 60):
        self.trigger_frames = max(1, int(trigger_frames))
        self.empty_frames = max(1, int(empty_frames))
        self.refractory_frames = max(0, int(refractory_frames))
        self.direction = direction
        self.min_motion_px = float(min_motion_px)
        self.max_hold_frames = max(10, int(max_hold_frames))
        self.state = State.WAITING
        self.inside_streak = 0
        self.empty_streak = 0
        self.hold_streak = 0
        self.refractory_left = 0
        self.prev_center: Optional[Tuple[float, float]] = None
        self.suppressed = 0                 # jumlah pemicu yang diblokir (pantulan / arah salah)

    @staticmethod
    def _center(det: Detection) -> Tuple[float, float]:
        x1, y1, x2, y2 = det.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def _direction_ok(self, det: Detection) -> bool:
        """True jika biji bergerak sesuai arah luncur (mencegah biji memantul terhitung lagi)."""
        if self.direction == "any":
            return True
        if self.prev_center is None:
            return False
        cx, cy = self._center(det)
        dx, dy = cx - self.prev_center[0], cy - self.prev_center[1]
        m = self.min_motion_px
        return {"down": dy >= m, "up": dy <= -m, "right": dx >= m, "left": dx <= -m}.get(self.direction, True)

    def update(self, det: Optional[Detection]) -> bool:
        """Update state; return True jika inferensi harus dijalankan pada frame ini."""
        if self.refractory_left > 0:
            self.refractory_left -= 1
        direction_ok = self._direction_ok(det) if det is not None else False
        self.prev_center = self._center(det) if det is not None else None

        if self.state == State.WAITING:
            candidate = bool(det and det.fully_inside)
            if candidate and (self.refractory_left > 0 or not direction_ok):
                # Biji memantul / bergerak berlawanan / masih dalam jeda -> abaikan
                if self.inside_streak == 0:
                    self.suppressed += 1
                self.inside_streak = 0
                return False
            self.inside_streak = self.inside_streak + 1 if candidate else 0
            if self.inside_streak >= self.trigger_frames:
                self.state = State.TRIGGERED
                self.inside_streak = 0
                self.empty_streak = 0
                self.hold_streak = 1
                self.refractory_left = self.refractory_frames
                return True
            return False

        if self.state == State.TRIGGERED:
            if det is None:
                self.empty_streak = 1
                self.hold_streak = 0
                self.state = State.WAITING if self.empty_streak >= self.empty_frames else State.COOLDOWN
            else:
                self.hold_streak += 1
                if self.hold_streak >= self.max_hold_frames:
                    # Cegah deadlock jika pencahayaan/kertas bergeser statis di dalam ROI
                    self.state = State.WAITING
                    self.hold_streak = 0
                    self.empty_streak = 0
            return False

        # COOLDOWN
        if det is not None:
            self.state = State.TRIGGERED
            self.empty_streak = 0
        else:
            self.empty_streak += 1
            if self.empty_streak >= self.empty_frames:
                self.state = State.WAITING
                self.empty_streak = 0
        return False


# ----------------------------------------------------------------------------
# Utilitas
# ----------------------------------------------------------------------------
def square_crop(frame: np.ndarray, bbox: Tuple[int, int, int, int],
                pad_ratio: float) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Square crop berpusat di biji dengan padding proporsional (tepi di-replicate)."""
    x1, y1, x2, y2 = bbox
    side = max(8, int(round(max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad_ratio))))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    sx1, sy1 = int(round(cx - side / 2.0)), int(round(cy - side / 2.0))
    sx2, sy2 = sx1 + side, sy1 + side

    H, W = frame.shape[:2]
    ix1, iy1, ix2, iy2 = max(sx1, 0), max(sy1, 0), min(sx2, W), min(sy2, H)
    crop = frame[iy1:iy2, ix1:ix2]
    top, left, bottom, right = iy1 - sy1, ix1 - sx1, sy2 - iy2, sx2 - ix2
    if top or left or bottom or right:
        crop = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return crop.copy(), (sx1, sy1, sx2, sy2)


def open_source(video_path: str, cam_width: int = 0, cam_height: int = 0):
    is_camera = video_path.isdigit()
    if is_camera:
        cap = cv2.VideoCapture(int(video_path))
        if cam_width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_width)
        if cam_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_height)
    else:
        is_stream = video_path.lower().startswith(("rtsp://", "http://", "https://"))
        if not is_stream and not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video tidak ditemukan: {video_path}")
        cap = cv2.VideoCapture(video_path)
        is_camera = is_stream
    if not cap.isOpened():
        raise RuntimeError(f"Tidak dapat membuka sumber video: {video_path}")
    return cap, is_camera


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
class Renderer:
    def __init__(self, out_w: int, out_h: int, src_w: int, src_h: int):
        self.out_w, self.out_h = out_w, out_h
        self.sx, self.sy = out_w / src_w, out_h / src_h
        self.u = max(0.6, min(out_w, out_h) / 720.0)          # skala UI
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.th = max(1, int(round(2 * self.u)))

    def _pt(self, x, y):
        return int(x * self.sx), int(y * self.sy)

    def _panel(self, img, x1, y1, x2, y2, alpha=0.55, color=(20, 20, 20)):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return
        sub = img[y1:y2, x1:x2]
        overlay = np.full_like(sub, color)
        img[y1:y2, x1:x2] = cv2.addWeighted(overlay, alpha, sub, 1 - alpha, 0)

    def _text(self, img, text, org, scale, color=COLOR_TEXT, thick=None):
        thick = thick or self.th
        cv2.putText(img, text, org, self.font, scale * self.u, (0, 0, 0), thick + 1, cv2.LINE_AA)
        cv2.putText(img, text, org, self.font, scale * self.u, color, thick, cv2.LINE_AA)

    def _corner_box(self, img, p1, p2, color, length_ratio=0.12):
        (x1, y1), (x2, y2) = p1, p2
        L = int(min(x2 - x1, y2 - y1) * length_ratio)
        t = self.th + 1
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(img, (cx, cy), (cx + dx * L, cy), color, t, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + dy * L), color, t, cv2.LINE_AA)
        cv2.rectangle(img, p1, p2, color, 1, cv2.LINE_AA)

    def draw(self, frame: np.ndarray, roi, state: State, det: Optional[Detection],
             crop_box, held_event: Optional[BeanEvent], last_event: Optional[BeanEvent],
             counts: dict, fps: float, mask: Optional[np.ndarray]) -> np.ndarray:
        img = frame if (self.sx == 1 and self.sy == 1) else cv2.resize(
            frame, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
        u = self.u
        state_color = STATE_COLORS[state]

        # --- ROI -------------------------------------------------------------
        p1, p2 = self._pt(roi[0], roi[1]), self._pt(roi[2], roi[3])
        self._corner_box(img, p1, p2, state_color)
        self._text(img, f"ROI | {state.value}", (p1[0] + 6, p1[1] - int(10 * u)), 0.6, state_color)

        # --- Bounding box biji ----------------------------------------------
        if det is not None:
            color = COLOR_BEAN
            label = "bean" + ("" if det.fully_inside else " (partial)")
            if held_event is not None:
                pred = held_event.prediction
                color = COLOR_REJECT if pred.label == "reject" else COLOR_ACCEPT
                label = f"#{held_event.event_id} {pred.label.upper()} {pred.confidence:.2f}"
            b1, b2 = self._pt(det.bbox[0], det.bbox[1]), self._pt(det.bbox[2], det.bbox[3])
            cv2.rectangle(img, b1, b2, color, self.th + 1, cv2.LINE_AA)
            (tw, tht), _ = cv2.getTextSize(label, self.font, 0.6 * u, self.th)
            ty = max(tht + 8, b1[1] - 6)
            cv2.rectangle(img, (b1[0], ty - tht - 8), (b1[0] + tw + 10, ty + 4), color, -1)
            cv2.putText(img, label, (b1[0] + 5, ty - 2), self.font, 0.6 * u, (15, 15, 15),
                        self.th, cv2.LINE_AA)
        if crop_box is not None:
            c1, c2 = self._pt(crop_box[0], crop_box[1]), self._pt(crop_box[2], crop_box[3])
            cv2.rectangle(img, c1, c2, (255, 255, 255), 1, cv2.LINE_AA)

        # --- HUD kiri atas --------------------------------------------------
        lh = int(28 * u)
        x0, y0 = int(12 * u), int(12 * u)
        self._panel(img, x0, y0, x0 + int(330 * u), y0 + lh * 8 + int(10 * u), 0.6)
        y = y0 + lh
        self._text(img, "SINGLE-BEAN INSPECTOR", (x0 + 10, y), 0.62, (0, 215, 255))
        y += lh
        self._text(img, f"State   : {state.value}", (x0 + 10, y), 0.55, state_color)
        y += lh
        self._text(img, f"FPS     : {fps:5.1f}", (x0 + 10, y), 0.55)
        y += lh
        lat = f"{last_event.prediction.inference_ms:6.1f} ms" if last_event else "   -"
        self._text(img, f"Latency : {lat}", (x0 + 10, y), 0.55)
        y += lh
        self._text(img, f"Total   : {counts['total']}", (x0 + 10, y), 0.55)
        y += lh
        self._text(img, f"Accept  : {counts['accept']}", (x0 + 10, y), 0.55, COLOR_ACCEPT)
        y += lh
        self._text(img, f"Reject  : {counts['reject']}", (x0 + 10, y), 0.55, COLOR_REJECT)
        y += lh
        rate = 100.0 * counts["reject"] / counts["total"] if counts["total"] else 0.0
        self._text(img, f"Reject% : {rate:5.1f}", (x0 + 10, y), 0.55)

        # --- Banner hasil kanan atas -----------------------------------------
        show_event = held_event or last_event
        if show_event is not None:
            pred = show_event.prediction
            color = COLOR_REJECT if pred.label == "reject" else COLOR_ACCEPT
            bw, bh = int(300 * u), int(118 * u)
            bx2, by1 = self.out_w - int(12 * u), int(12 * u)
            bx1 = bx2 - bw
            alpha = 0.85 if held_event is not None else 0.45
            self._panel(img, bx1, by1, bx2, by1 + bh, alpha, color)
            self._text(img, pred.label.upper(), (bx1 + int(14 * u), by1 + int(48 * u)), 1.25,
                       COLOR_TEXT, self.th + 1)
            self._text(img, f"conf {pred.confidence * 100:5.1f}%  |  {pred.inference_ms:.1f} ms",
                       (bx1 + int(14 * u), by1 + int(80 * u)), 0.5)
            tag = "LIVE" if held_event is not None else "LAST"
            self._text(img, f"bean #{show_event.event_id}  [{tag}]",
                       (bx1 + int(14 * u), by1 + int(106 * u)), 0.5)

            # Thumbnail crop yang diinferensi (kanan bawah)
            ts = int(150 * u)
            thumb = cv2.resize(show_event.crop, (ts, ts), interpolation=cv2.INTER_AREA)
            tx2, ty2 = self.out_w - int(12 * u), self.out_h - int(12 * u)
            tx1, ty1 = tx2 - ts, ty2 - ts
            if tx1 > 0 and ty1 > 0:
                img[ty1:ty2, tx1:tx2] = thumb
                cv2.rectangle(img, (tx1, ty1), (tx2, ty2), color, self.th + 1)
                self._text(img, "model input", (tx1, ty1 - int(8 * u)), 0.45)

        # --- Debug mask (kiri bawah) ----------------------------------------
        if mask is not None:
            ms = int(160 * u)
            mh, mw = mask.shape[:2]
            mw2 = int(ms * mw / max(1, mh))
            m = cv2.cvtColor(cv2.resize(mask, (mw2, ms), interpolation=cv2.INTER_NEAREST),
                             cv2.COLOR_GRAY2BGR)
            mx1, my2 = int(12 * u), self.out_h - int(12 * u)
            my1 = my2 - ms
            if my1 > 0 and mx1 + mw2 < self.out_w:
                img[my1:my2, mx1:mx1 + mw2] = m
                cv2.rectangle(img, (mx1, my1), (mx1 + mw2, my2), state_color, 1)
                self._text(img, "fg mask", (mx1, my1 - int(8 * u)), 0.45)
        return img


# ----------------------------------------------------------------------------
# Pipeline utama
# ----------------------------------------------------------------------------
def run(args: argparse.Namespace) -> dict:
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[INFO] Device         : {device}")

    model = load_model(args.weights_path, device, fp16=args.fp16, model_name=args.model_name)
    classifier = BeanClassifier(model, device, conf_threshold=args.conf_threshold, fp16=args.fp16,
                                sharpness_boost=args.sharpness_boost, denoise=args.denoise,
                                simulate_13mp=args.simulate_13mp)
    classifier.warmup()
    print(f"[INFO] Model dimuat   : {args.weights_path}")

    cap, is_camera = open_source(args.video_path, args.cam_width, args.cam_height)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps != src_fps or src_fps < 1:      # NaN / 0 -> fallback
        src_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_camera else -1
    print(f"[INFO] Sumber         : {args.video_path} ({src_w}x{src_h} @ {src_fps:.1f} fps"
          f"{', ' + str(total_frames) + ' frame' if total_frames > 0 else ''})")

    detector = BeanDetector(method=args.method, roi_w=args.roi_w, roi_h=args.roi_h,
                            roi_cx=args.roi_cx, roi_cy=args.roi_cy,
                            min_area=args.min_area, max_area=args.max_area,
                            proc_scale=args.proc_scale, edge_margin=args.edge_margin,
                            polarity=args.polarity, diff_threshold=args.diff_threshold,
                            morph_kernel=args.morph_kernel)
    detector.set_frame_size(src_w, src_h)
    refractory_frames = int(round(args.refractory_ms / 1000.0 * src_fps))
    max_hold_frames = max(15, int(round(0.65 * src_fps)))
    fsm = SingleBeanStateMachine(trigger_frames=args.trigger_frames,
                                 empty_frames=args.empty_frames,
                                 refractory_frames=refractory_frames,
                                 direction=args.direction,
                                 min_motion_px=args.min_motion_px,
                                 max_hold_frames=max_hold_frames)
    print(f"[INFO] Anti-pantulan  : direction={args.direction}, refractory={args.refractory_ms:.0f} ms "
          f"({refractory_frames} frame)")

    # Output video
    if args.output_width > 0 and args.output_width < src_w:
        out_w = args.output_width
        out_h = int(round(src_h * out_w / src_w)) // 2 * 2
    else:
        out_w, out_h = src_w, src_h
    renderer = Renderer(out_w, out_h, src_w, src_h)
    writer = None
    if args.output_video:
        ensure_parent_dir(args.output_video)
        writer = cv2.VideoWriter(args.output_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                 src_fps, (out_w, out_h))
        if not writer.isOpened():
            raise RuntimeError(f"Tidak dapat membuat video output: {args.output_video}")

    # Output CSV
    ensure_parent_dir(args.output_csv)
    csv_file = open(args.output_csv, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(CSV_COLUMNS)

    if args.save_crops:
        os.makedirs(args.save_crops, exist_ok=True)

    counts = {"total": 0, "accept": 0, "reject": 0}
    last_event: Optional[BeanEvent] = None
    crop_box = None
    frame_id = -1
    fps_ema = 0.0
    t_start = time.perf_counter()
    t_prev = t_start

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1
            if args.max_frames > 0 and frame_id >= args.max_frames:
                break
            if args.exposure_gain != 1.0:
                frame = cv2.convertScaleAbs(frame, alpha=args.exposure_gain, beta=0)

            # 1) Deteksi biji di ROI (background hanya "belajar" saat WAITING)
            det = detector.detect(frame, learn=(fsm.state == State.WAITING))

            # 2) State machine -> inferensi sekali per biji
            if fsm.update(det):
                crop, crop_box = square_crop(frame, det.bbox, args.pad_ratio)
                if args.auto_wb:
                    crop = detector.apply_auto_wb(crop, crop_box)
                if args.bg_replace_gray and detector.last_mask is not None:
                    rx1, ry1, rx2, ry2 = detector.roi
                    roi_mask = detector.last_mask
                    if detector.proc_scale < 1.0:
                        roi_mask = cv2.resize(roi_mask, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_NEAREST)
                    full_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                    full_mask[ry1:ry2, rx1:rx2] = roi_mask
                    cmask, _ = square_crop(cv2.cvtColor(full_mask, cv2.COLOR_GRAY2BGR), det.bbox, args.pad_ratio)
                    mg = cmask[:, :, 0]
                    fl = mg.copy()
                    cv2.floodFill(fl, np.zeros((mg.shape[0] + 2, mg.shape[1] + 2), np.uint8), (0, 0), 255)
                    mg = cv2.bitwise_or(mg, cv2.bitwise_not(fl))
                    alpha = cv2.GaussianBlur(mg.astype(np.float32) / 255.0, (5, 5), 0)[:, :, None]
                    gray_bg = np.full_like(crop, (142, 148, 155), dtype=np.uint8).astype(np.float32)
                    crop = np.clip(crop.astype(np.float32) * alpha + gray_bg * (1.0 - alpha), 0, 255).astype(np.uint8)
                pred = classifier.predict(crop)
                timestamp = (time.perf_counter() - t_start) if is_camera else frame_id / src_fps

                counts["total"] += 1
                counts[pred.label] += 1
                last_event = BeanEvent(counts["total"], frame_id, timestamp, pred, crop)

                csv_writer.writerow([last_event.event_id, f"{timestamp:.3f}", frame_id,
                                     pred.label, f"{pred.confidence:.4f}",
                                     f"{pred.inference_ms:.2f}", f"{pred.p_reject:.4f}"])
                csv_file.flush()
                if args.save_crops:
                    cv2.imwrite(os.path.join(args.save_crops,
                                             f"bean_{last_event.event_id:05d}_{pred.label}.jpg"), crop)
                print(f"[BEAN #{last_event.event_id:04d}] t={timestamp:8.3f}s frame={frame_id:6d} "
                      f"-> {pred.label.upper():6s} conf={pred.confidence:.3f} "
                      f"({pred.inference_ms:.1f} ms)", flush=True)

            if fsm.state == State.WAITING:
                crop_box = None
            held_event = last_event if fsm.state != State.WAITING else None

            # 3) FPS (EMA dari waktu proses per frame)
            now = time.perf_counter()
            inst = 1.0 / max(now - t_prev, 1e-6)
            fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
            t_prev = now

            # 4) Render & tulis
            if writer is not None or args.display:
                vis = renderer.draw(frame, detector.roi, fsm.state, det, crop_box, held_event,
                                    last_event, counts, fps_ema,
                                    detector.last_mask if args.show_mask else None)
                if writer is not None:
                    writer.write(vis)
                if args.display:
                    cv2.imshow("Single-Bean Inspector", vis)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break

            if not is_camera and total_frames > 0 and frame_id % 300 == 0 and frame_id > 0:
                print(f"[INFO] Progress {frame_id}/{total_frames} frame | {fps_ema:.1f} fps", flush=True)
    except KeyboardInterrupt:
        print("\n[INFO] Dihentikan oleh pengguna.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        csv_file.close()
        if args.display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    n_frames = frame_id + 1
    summary = {
        "frames": n_frames,
        "elapsed_sec": elapsed,
        "avg_fps": n_frames / elapsed if elapsed > 0 else 0.0,
        **counts,
        "output_video": args.output_video,
        "output_csv": args.output_csv,
    }
    print("\n" + "=" * 52)
    print(" RINGKASAN INSPEKSI")
    print("=" * 52)
    print(f" Frame diproses : {n_frames} ({summary['avg_fps']:.1f} fps rata-rata)")
    print(f" Total biji     : {counts['total']}")
    print(f" Accept         : {counts['accept']}")
    print(f" Reject         : {counts['reject']}")
    print(f" Diabaikan      : {fsm.suppressed} pemicu (pantulan / arah salah / jeda)")
    if args.output_video:
        print(f" Video output   : {args.output_video}")
    print(f" Log CSV        : {args.output_csv}")
    print("=" * 52)
    return summary


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(
        description="Real-time single-bean drop inspection (accept vs reject) - MobileNetV3-Large",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    io = p.add_argument_group("Input / Output")
    io.add_argument("--video_path", required=True,
                    help="Path video (.mp4/.avi), URL RTSP/HTTP, atau index kamera (mis. '0').")
    io.add_argument("--weights_path",
                    default=os.path.join(base_dir, "models", "03_2026-11-27_model3", "mobilenet_v3_large_best_stage2.pth"),
                    help="Bobot model klasifikasi (.pth state_dict).")
    io.add_argument("--model_name", default="auto", choices=["auto"] + SUPPORTED_MODELS,
                    help="Arsitektur model ('auto' = deteksi otomatis dari nama file bobot).")
    io.add_argument("--output_video",
                    default=os.path.join(base_dir, "outputs", "single_bean_inspected.mp4"),
                    help="Path video output .mp4 ('' untuk tidak menyimpan).")
    io.add_argument("--output_csv",
                    default=os.path.join(base_dir, "outputs", "single_bean_log.csv"),
                    help="Path log CSV per biji.")
    io.add_argument("--output_width", type=int, default=1280,
                    help="Lebar video output (downscale utk 13 MP). 0 = resolusi asli.")
    io.add_argument("--save_crops", default="",
                    help="Folder untuk menyimpan crop tiap biji (opsional, untuk audit).")
    io.add_argument("--display", action="store_true", help="Tampilkan jendela live (lokal).")
    io.add_argument("--show_mask", action="store_true", help="Tampilkan thumbnail foreground mask.")
    io.add_argument("--max_frames", type=int, default=0, help="Batasi jumlah frame (0 = semua).")
    io.add_argument("--cam_width", type=int, default=0, help="Resolusi kamera (mis. 4160 utk 13 MP).")
    io.add_argument("--cam_height", type=int, default=0, help="Resolusi kamera (mis. 3120 utk 13 MP).")

    det = p.add_argument_group("Deteksi & ROI")
    det.add_argument("--method", choices=["mog2", "diff", "otsu"], default="mog2",
                     help="Metode segmentasi foreground.")
    det.add_argument("--roi_w", type=float, default=0.5, help="Lebar ROI (fraksi frame).")
    det.add_argument("--roi_h", type=float, default=0.6, help="Tinggi ROI (fraksi frame).")
    det.add_argument("--roi_cx", type=float, default=0.5, help="Pusat X ROI (fraksi frame, 0.5 = tengah).")
    det.add_argument("--roi_cy", type=float, default=0.5, help="Pusat Y ROI (fraksi frame, 0.5 = tengah).")
    det.add_argument("--min_area", type=float, default=1500,
                     help="Luas minimum kontur biji (piksel frame asli).")
    det.add_argument("--max_area", type=float, default=0,
                     help="Luas maksimum kontur (0 = tanpa batas).")
    det.add_argument("--proc_scale", type=float, default=0.5,
                     help="Skala downscale ROI untuk segmentasi (percepat video 13 MP).")
    det.add_argument("--edge_margin", type=int, default=4,
                     help="Margin (px) dari tepi ROI agar biji dianggap 'masuk sepenuhnya'.")
    det.add_argument("--polarity", choices=["auto", "dark", "bright"], default="auto",
                     help="Untuk 'otsu': biji lebih gelap/terang dari latar.")
    det.add_argument("--diff_threshold", type=int, default=30, help="Ambang untuk metode 'diff'.")
    det.add_argument("--morph_kernel", type=int, default=5, help="Ukuran kernel morphological close.")

    sm = p.add_argument_group("State machine")
    sm.add_argument("--trigger_frames", type=int, default=1,
                    help="Jumlah frame berturut-turut biji utuh di ROI sebelum inferensi.")
    sm.add_argument("--empty_frames", type=int, default=4,
                    help="Jumlah frame ROI kosong sebelum kembali ke WAITING.")
    sm.add_argument("--direction", choices=["any", "down", "up", "left", "right"], default="any",
                    help="Arah luncur biji yang valid. 'down' mengabaikan biji yang memantul ke atas.")
    sm.add_argument("--min_motion_px", type=float, default=2.0,
                    help="Perpindahan minimum (px/frame) searah --direction agar dianggap valid.")
    sm.add_argument("--refractory_ms", type=float, default=0.0,
                    help="Jeda (ms) setelah satu biji dihitung; pemicu baru diabaikan (anti-pantulan).")

    inf = p.add_argument_group("Inferensi")
    inf.add_argument("--conf_threshold", type=float, default=0.5,
                     help="Ambang keputusan P(reject): >= ambang -> REJECT. "
                          "Turunkan (mis. 0.35) untuk sortir yang lebih ketat.")
    inf.add_argument("--pad_ratio", type=float, default=0.15,
                     help="Padding square crop (fraksi sisi terpanjang bbox, per sisi).")
    inf.add_argument("--sharpness_boost", type=float, default=0.0,
                     help="Kekuatan unsharp-mask anti motion blur (0 = off, saran 0.5-1.0).")
    inf.add_argument("--denoise", type=int, default=0,
                     help="Kekuatan denoise bilateral ringan (0 = off, saran 3-7).")
    inf.add_argument("--exposure_gain", type=float, default=1.0,
                     help="Pengali kecerahan digital untuk video shutter cepat yang gelap (mis. 4.0).")
    inf.add_argument("--auto_wb", action="store_true",
                     help="Kalibrasi white-balance & eksposur adaptif berbasis referensi latar putih ROI.")
    inf.add_argument("--bg_replace_gray", action="store_true",
                     help="Ganti latar belakang di luar mask biji dengan abu-abu netral studio.")
    inf.add_argument("--simulate_13mp", action="store_true",
                     help="Simulasikan kamera 13 MP (downscale 0.45x seperti Simulate13MP).")
    inf.add_argument("--device", default="auto", help="'auto', 'cpu', 'cuda', 'cuda:0', ...")
    inf.add_argument("--fp16", action="store_true", help="Inferensi half precision (GPU saja).")

    args = p.parse_args(argv)
    if not 0.0 < args.conf_threshold < 1.0:
        p.error("--conf_threshold harus di antara 0 dan 1.")
    return args


def main(argv=None) -> dict:
    return run(parse_args(argv))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
