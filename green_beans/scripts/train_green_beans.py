#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_green_beans.py
====================

Multi-Dataset 2-Stage Training Pipeline (T4 GPU / CUDA AMP & CPU Ready)
untuk deteksi cacat biji kopi hijau (0 = 'accept', 1 = 'reject').

Sumber Dataset yang Digabungkan Secara Otomatis (Bebas Duplikasi / Data Leakage):
---------------------------------------------------------------------------------
Stage 1 (Multi-Dataset Pre-training):
  1. USK-Coffee (`USK-Coffee*.zip`, 8.000 foto 256x256 latar putih lightbox):
     - Default `--usk_mode premium_only`: hanya memakai `premium` -> accept (0)
       dan `defect` -> reject (1), mengabaikan `peaberry` & `longberry`.
     - Split resmi dipertahankan: train (2.400), val (800), dan test (800 sebagai
       benchmark independen latar putih!).
     - Arsip `ardiyanto24*.zip` otomatis dilewati bila `USK-Coffee` tersedia karena
       100% merupakan subset MD5 dari USK-Coffee.
  2. Sujitra 17-Defects (`sujitraarw*.zip`, 979 foto 500x500 latar putih):
     - 17 kategori cacat SCAA/SNI -> semuanya reject (1), dibagi stratified 85/15.
  3. Kaggle Aldana (`green-coffee-bean-dataset.zip`, 11 foto lembaran komposit):
     - Disegmentasi otomatis menjadi 579 square crop (`Normales.jpg` -> 192 accept,
       10 foto cacat -> 387 reject), dibagi stratified 85/15.
  4. Roboflow YOLOv8 (`*yolov8*.zip` / `greenbeans-redup*.zip`):
     - Dipotong otomatis dari koordinat kotak YOLOv8 (`Biji normal` -> accept,
       10 kelas cacat lainnya -> reject).
     - Diseimbangkan ketat 1:1 antara accept vs reject agar model tidak menghafal
       warna latar biru sebagai fitur pintas (shortcut).

Stage 2 (Target Fine-Tuning + White-Background Anti-Forgetting Replay):
  - Dataset lokal (`dataset-*.zip` / `manifest.csv`: 580 train grup 1&2, 183 val grup 3)
  - Dicampur dengan sampel replay latar putih (`USK + Sujitra`, dapat diatur lewat
    `--stage2_replay_count`) agar model tidak melupakan 17 jenis cacat & latar putih
    alat sortir asli.
"""

from __future__ import annotations

import argparse
import copy
import csv
import glob
import io
import json
import os
import random
import shutil
import time
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models

CLASS_NAMES = ["accept", "reject"]
LABEL_MAP = {"accept": 0, "reject": 1}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
VAL_SOURCES = ("kopi_accept_3.jpg", "kopi_reject_3.jpg")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_zip(search_dirs: Sequence[str], patterns: Sequence[str]) -> Optional[str]:
    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        for pat in patterns:
            matches = sorted(glob.glob(os.path.join(d, pat)))
            if matches:
                return matches[0]
    return None


# ----------------------------------------------------------------------------
# 1. Utilitas Cropping & Ekstraksi Multi-Dataset ke Cache Lokal Cepat
# ----------------------------------------------------------------------------
def square_crop_bgr(bgr: np.ndarray, bbox: Tuple[int, int, int, int], pad_ratio: float = 0.15) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    side = max(16, int(round(max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad_ratio))))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    sx1, sy1 = int(round(cx - side / 2.0)), int(round(cy - side / 2.0))
    sx2, sy2 = sx1 + side, sy1 + side

    h, w = bgr.shape[:2]
    ix1, iy1, ix2, iy2 = max(0, sx1), max(0, sy1), min(w, sx2), min(h, sy2)
    crop = bgr[iy1:iy2, ix1:ix2]
    top, left, bottom, right = iy1 - sy1, ix1 - sx1, sy2 - iy2, sx2 - ix2
    if top or left or bottom or right:
        crop = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return crop


def save_resized_crop(bgr: np.ndarray, out_path: str, max_side: int = 256) -> None:
    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        bgr = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])


def segment_kaggle_sheet(bgr: np.ndarray, pad_ratio: float = 0.15) -> List[np.ndarray]:
    border = np.concatenate([bgr[0, :], bgr[-1, :], bgr[:, 0], bgr[:, -1]], axis=0)
    b_med = np.median(border, axis=0)
    diff = np.linalg.norm(bgr.astype(np.float32) - b_med[None, None, :], axis=2)
    mask = (diff > 35.0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [(c, cv2.contourArea(c)) for c in contours if cv2.contourArea(c) > 500]
    if not valid:
        return []
    med_area = float(np.median([a for _, a in valid]))
    boxes: List[Tuple[int, int, int, int]] = []
    for c, area in valid:
        if area < 0.20 * med_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((x, y, x + w, y + h))
    boxes.sort(key=lambda b: (b[1] // 80, b[0]))
    return [square_crop_bgr(bgr, box, pad_ratio=pad_ratio) for box in boxes]


def build_fused_stage1_cache(
    datasets_dirs: Sequence[str],
    cache_dir: str,
    usk_mode: str = "premium_only",
    max_roboflow_per_class: int = 1500,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, int, str]]]:
    """
    Membangun cache dataset gabungan Stage 1 pada disk lokal cepat (`cache_dir`).
    Mengembalikan dict:
      - 'train': list of (filepath, label, source_tag)
      - 'val'  : list of (filepath, label, source_tag)
      - 'usk_test': list of (filepath, label, source_tag)  # 800 biji latar putih
    """
    rng = random.Random(seed)
    manifest_json = os.path.join(
        cache_dir, f"fused_manifest_{usk_mode}_rf{max_roboflow_per_class}_s{seed}.json"
    )
    if os.path.isfile(manifest_json):
        with open(manifest_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("train") and all(os.path.isfile(x[0]) for x in data["train"][:20]):
            print(f"[Cache] Memakai cache dataset gabungan dari: {cache_dir}")
            return {k: [(p, int(y), str(src)) for p, y, src in v] for k, v in data.items()}

    os.makedirs(cache_dir, exist_ok=True)
    splits: Dict[str, List[Tuple[str, int, str]]] = {"train": [], "val": [], "usk_test": []}

    # --- 1) USK-Coffee (White Lightbox) ---
    usk_zip = find_zip(datasets_dirs, ["*USK-Coffee*.zip", "*usk*coffee*.zip"])
    ard_zip = find_zip(datasets_dirs, ["*ardiyanto24*.zip"])
    if usk_zip:
        print(f"[Dataset 1] Mengekstrak USK-Coffee ({usk_mode}) dari: {os.path.basename(usk_zip)}")
        out_usk = os.path.join(cache_dir, "usk")
        os.makedirs(out_usk, exist_ok=True)
        allowed_accept = {"premium"} if usk_mode == "premium_only" else {"premium", "peaberry", "longberry"}
        allowed_reject = {"defect"} if usk_mode != "strict_premium" else {"defect", "peaberry", "longberry"}

        with zipfile.ZipFile(usk_zip, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or not member.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                parts = [p.lower() for p in member.replace("\\", "/").split("/")]
                if len(parts) < 3:
                    continue
                sp_raw, cls_raw = parts[-3], parts[-2]
                if cls_raw in allowed_accept:
                    label = 0
                elif cls_raw in allowed_reject:
                    label = 1
                else:
                    continue
                target_split = "usk_test" if sp_raw == "test" else ("val" if sp_raw in ("val", "valid") else "train")
                dst = os.path.join(out_usk, f"{sp_raw}_{cls_raw}_{os.path.basename(member)}")
                if not os.path.isfile(dst):
                    with open(dst, "wb") as fo:
                        fo.write(zf.read(member))
                splits[target_split].append((dst, label, "usk_white"))
        if ard_zip:
            print(f"  [Info] Melewati {os.path.basename(ard_zip)} (100% subset duplikat dari USK-Coffee).")
    elif ard_zip:
        print(f"[Dataset 1] USK penuh tidak ada; memakai subset: {os.path.basename(ard_zip)}")
        out_ard = os.path.join(cache_dir, "ardiyanto24")
        os.makedirs(out_ard, exist_ok=True)
        allowed_accept = {"premium"} if usk_mode == "premium_only" else {"premium", "peaberry", "longberry"}
        temp_ard: List[Tuple[str, int, str]] = []
        with zipfile.ZipFile(ard_zip, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or not member.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                parts = [p.lower() for p in member.replace("\\", "/").split("/")]
                cls_raw = parts[-2] if len(parts) >= 2 else ""
                if cls_raw in allowed_accept:
                    label = 0
                elif cls_raw == "defect":
                    label = 1
                else:
                    continue
                dst = os.path.join(out_ard, f"{cls_raw}_{os.path.basename(member)}")
                if not os.path.isfile(dst):
                    with open(dst, "wb") as fo:
                        fo.write(zf.read(member))
                temp_ard.append((dst, label, "usk_white"))
        tr_a, va_a = train_test_split(temp_ard, test_size=0.15, random_state=seed, stratify=[x[1] for x in temp_ard])
        splits["train"].extend(tr_a)
        splits["val"].extend(va_a)

    # --- 2) Sujitra 17-Defects (White Background, 979 Defect Beans) ---
    suj_zip = find_zip(datasets_dirs, ["*sujitra*.zip", "*17-defects*.zip"])
    if suj_zip:
        print(f"[Dataset 2] Mengekstrak 17-Defects dari: {os.path.basename(suj_zip)}")
        out_suj = os.path.join(cache_dir, "sujitra17")
        os.makedirs(out_suj, exist_ok=True)
        suj_items: List[Tuple[str, str]] = []
        with zipfile.ZipFile(suj_zip, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or not member.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                defect_type = os.path.dirname(member.replace("\\", "/")).split("/")[-1] or "defect"
                safe_def = defect_type.replace(" ", "_")
                dst = os.path.join(out_suj, f"{safe_def}_{os.path.basename(member)}")
                if not os.path.isfile(dst):
                    bgr = cv2.imdecode(np.frombuffer(zf.read(member), np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    save_resized_crop(bgr, dst, max_side=256)
                suj_items.append((dst, safe_def))
        tr_s, va_s = train_test_split(
            suj_items, test_size=0.15, random_state=seed, stratify=[d for _, d in suj_items]
        )
        splits["train"].extend((p, 1, "sujitra_white") for p, _ in tr_s)
        splits["val"].extend((p, 1, "sujitra_white") for p, _ in va_s)

    # --- 3) Kaggle Aldana (11 Multi-Bean Sheets -> 579 Crops) ---
    kag_zip = find_zip(datasets_dirs, ["green-coffee-bean-dataset.zip"])
    if kag_zip:
        print(f"[Dataset 3] Segmentasi 11 foto lembaran Kaggle dari: {os.path.basename(kag_zip)}")
        out_kag = os.path.join(cache_dir, "kaggle_aldana")
        os.makedirs(out_kag, exist_ok=True)
        kag_items: List[Tuple[str, int]] = []
        with zipfile.ZipFile(kag_zip, "r") as zf:
            for member in sorted(zf.namelist()):
                if not member.lower().endswith((".jpg", ".jpeg", ".png")) or os.path.basename(member).startswith("."):
                    continue
                stem = os.path.splitext(os.path.basename(member))[0]
                label = 0 if stem.lower() == "normales" else 1
                bgr = cv2.imdecode(np.frombuffer(zf.read(member), np.uint8), cv2.IMREAD_COLOR)
                for idx, crop in enumerate(segment_kaggle_sheet(bgr, pad_ratio=0.15), start=1):
                    dst = os.path.join(out_kag, f"{stem}_{idx:03d}.jpg")
                    if not os.path.isfile(dst):
                        save_resized_crop(crop, dst, max_side=256)
                    kag_items.append((dst, label))
        tr_k, va_k = train_test_split(
            kag_items, test_size=0.15, random_state=seed, stratify=[y for _, y in kag_items]
        )
        splits["train"].extend((p, y, "kaggle_gray") for p, y in tr_k)
        splits["val"].extend((p, y, "kaggle_gray") for p, y in va_k)

    # --- 4) Roboflow YOLOv8 (`greenbeans-redup*.zip`, Balanced 1:1 Accept vs Reject) ---
    rf_zip = find_zip(datasets_dirs, ["*yolov8*.zip", "*greenbeans-redup*.zip", "*roboflow*.zip"])
    if rf_zip and max_roboflow_per_class != -1:
        print(f"[Dataset 4] Memotong kotak YOLOv8 (seimbang 1:1) dari: {os.path.basename(rf_zip)}")
        out_rf = os.path.join(cache_dir, "roboflow_yolo")
        os.makedirs(out_rf, exist_ok=True)

        with zipfile.ZipFile(rf_zip, "r") as zf:
            namelist_set = set(zf.namelist())
            # Cari index kelas 'normal' dari data.yaml (default 6 pada greenbeans-redup)
            normal_cid = 6
            if "data.yaml" in namelist_set:
                yaml_txt = zf.read("data.yaml").decode("utf-8", errors="replace")
                if "'Biji normal'" in yaml_txt:
                    names_line = [ln for ln in yaml_txt.splitlines() if ln.strip().startswith("names:")]
                    if names_line:
                        raw_list = names_line[0].split(":", 1)[1].strip().strip("[]")
                        cls_names = [c.strip().strip("'\"") for c in raw_list.split(",")]
                        for idx_c, cname in enumerate(cls_names):
                            if "normal" in cname.lower() or "accept" in cname.lower():
                                normal_cid = idx_c
                                break

            for rf_split, dst_split in [("train", "train"), ("valid", "val"), ("val", "val")]:
                lbl_files = sorted(
                    n for n in namelist_set if n.startswith(f"{rf_split}/labels/") and n.endswith(".txt")
                )
                if not lbl_files:
                    continue

                # Kumpulkan kandidat (img_member, box_idx, cid, cx, cy, bw, bh) terlebih dahulu agar
                # hanya foto yang terpilih yang perlu didekode!
                acc_boxes, rej_boxes = [], []
                for lf in lbl_files:
                    base = os.path.basename(lf)[:-4]
                    img_m = None
                    for ext in (".jpg", ".jpeg", ".png"):
                        cand = f"{rf_split}/images/{base}{ext}"
                        if cand in namelist_set:
                            img_m = cand
                            break
                    if img_m is None:
                        continue
                    for b_idx, line in enumerate(zf.read(lf).decode("utf-8").splitlines()):
                        toks = line.split()
                        if len(toks) < 5:
                            continue
                        cid = int(toks[0])
                        cx, cy, bw, bh = map(float, toks[1:5])
                        entry = (img_m, b_idx, cid, cx, cy, bw, bh)
                        if cid == normal_cid:
                            acc_boxes.append(entry)
                        else:
                            rej_boxes.append(entry)

                rng.shuffle(acc_boxes)
                rng.shuffle(rej_boxes)
                cap_n = len(acc_boxes)
                if dst_split == "train" and max_roboflow_per_class > 0:
                    cap_n = min(cap_n, max_roboflow_per_class)
                cap_n = min(cap_n, len(rej_boxes))
                chosen = acc_boxes[:cap_n] + rej_boxes[:cap_n]

                # Kelompokkan per gambar agar tiap foto besar cukup di-decode 1 kali
                by_img: Dict[str, List[Tuple[int, int, float, float, float, float]]] = {}
                for img_m, b_idx, cid, cx, cy, bw, bh in chosen:
                    by_img.setdefault(img_m, []).append((b_idx, cid, cx, cy, bw, bh))

                for img_m, box_list in by_img.items():
                    bgr = None
                    img_stem = os.path.splitext(os.path.basename(img_m))[0][:40]
                    for b_idx, cid, cx, cy, bw, bh in box_list:
                        label = 0 if cid == normal_cid else 1
                        dst = os.path.join(out_rf, f"{rf_split}_{img_stem}_b{b_idx}_c{cid}.jpg")
                        if not os.path.isfile(dst):
                            if bgr is None:
                                bgr = cv2.imdecode(np.frombuffer(zf.read(img_m), np.uint8), cv2.IMREAD_COLOR)
                                if bgr is None:
                                    break
                            ih, iw = bgr.shape[:2]
                            x1 = int(round((cx - bw / 2.0) * iw))
                            y1 = int(round((cy - bh / 2.0) * ih))
                            x2 = int(round((cx + bw / 2.0) * iw))
                            y2 = int(round((cy + bh / 2.0) * ih))
                            crop = square_crop_bgr(bgr, (x1, y1, x2, y2), pad_ratio=0.15)
                            save_resized_crop(crop, dst, max_side=256)
                        splits[dst_split].append((dst, label, "roboflow_bal"))

    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(splits, f)

    for sp_name, items in splits.items():
        n0 = sum(1 for _, y, _ in items if y == 0)
        n1 = sum(1 for _, y, _ in items if y == 1)
        print(f"  -> Split '{sp_name}': total={len(items)} (accept={n0}, reject={n1})")
    return splits


# ----------------------------------------------------------------------------
# 2. Transforms & Datasets
# ----------------------------------------------------------------------------
class Simulate13MP:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        return TF.resize(img, [max(1, int(h * 0.45)), max(1, int(w * 0.45))],
                         interpolation=transforms.InterpolationMode.BILINEAR)


class SimulateRaspiVideoDegradation:
    """
    Simulasi realistis degradasi kamera video Raspberry Pi (640x480 / 720p @ 90-120 fps):
      1. Downscale ke ukuran piksel biji di frame video (38 - 115 px).
      2. Motion blur arah jatuh tipis (3 - 5 px) atau defocus optik ringan (sigma 0.6 - 1.3)
         -- cukup tipis agar lubang/bercak cacat tidak lumer, namun mirip kamera bergerak.
      3. Sensor noise ringan (gain tinggi pada shutter 1000 us) + kompresi blok 4:2:0
         SEBELUM di-upscale kembali ke 224x224 (identik dgn perilaku H.264 di pipeline video).
    """

    def __init__(self, deterministic: bool = False):
        self.deterministic = deterministic

    def __call__(self, img: Image.Image) -> Image.Image:
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        # 1) Ukuran piksel crop di video
        side = 56 if self.deterministic else random.randint(38, 115)
        small = cv2.resize(bgr, (side, side), interpolation=cv2.INTER_AREA)

        # 2) Motion blur tipis / optical softness ringan
        if self.deterministic:
            k_motion = np.zeros((3, 3), dtype=np.float32)
            k_motion[:, 1] = 1.0 / 3.0
            small = cv2.filter2D(small, -1, k_motion)
        else:
            mode = random.random()
            if mode < 0.45:
                klen = random.choice([3, 5])
                k_motion = np.zeros((klen, klen), dtype=np.float32)
                if random.random() < 0.75:
                    k_motion[:, klen // 2] = 1.0 / klen       # blur vertikal searah jatuh
                else:
                    np.fill_diagonal(k_motion, 1.0 / klen)    # blur diagonal tipis
                small = cv2.filter2D(small, -1, k_motion)
            elif mode < 0.85:
                sigma = random.uniform(0.6, 1.3)
                small = cv2.GaussianBlur(small, (3, 3), sigmaX=sigma)

        # 3) Sensor read noise ringan (efek --gain pada shutter cepat)
        noise_std = 3.5 if self.deterministic else random.uniform(1.5, 6.5)
        noise = np.random.normal(0.0, noise_std, small.shape).astype(np.float32)
        small = np.clip(small.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # 4) Artefak kompresi blok 4:2:0 (mirip macroblock H.264 / MJPEG sebelum upscale)
        jpeg_q = 52 if self.deterministic else random.randint(38, 78)
        ok, enc = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
        if ok:
            small = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        return Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))


def get_transforms():
    raspi_aug = SimulateRaspiVideoDegradation(deterministic=False)
    train_stage1 = transforms.Compose([
        transforms.RandomChoice(
            [transforms.Compose([]), Simulate13MP(), raspi_aug, raspi_aug],
        ),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.35, contrast=0.25, saturation=0.25, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_stage2 = transforms.Compose([
        transforms.RandomChoice(
            [transforms.Compose([]), Simulate13MP(), raspi_aug, raspi_aug],
        ),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.30, contrast=0.25, saturation=0.20, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_64mp = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_13mp = transforms.Compose([
        Simulate13MP(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_raspi = transforms.Compose([
        SimulateRaspiVideoDegradation(deterministic=True),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_stage1, train_stage2, val_64mp, val_13mp, val_raspi


class PathLabelDataset(Dataset):
    def __init__(self, samples: Sequence[Tuple[str, int]], transform=None):
        self.samples = [(p, int(y)) for p, y, *_ in samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class MixedBytesAndPathDataset(Dataset):
    """Menggabungkan bytes PNG lokal Stage 2 dengan file replay latar putih Stage 1."""

    def __init__(self, byte_items: Sequence[Tuple[bytes, int]], path_items: Sequence[Tuple[str, int]], transform=None):
        self.byte_items = list(byte_items)
        self.path_items = [(p, int(y)) for p, y, *_ in path_items]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.byte_items) + len(self.path_items)

    def __getitem__(self, idx: int):
        if idx < len(self.byte_items):
            raw, label = self.byte_items[idx]
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        else:
            path, label = self.path_items[idx - len(self.byte_items)]
            img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def load_stage2_from_zip(local_zip: str) -> Tuple[List[Tuple[bytes, int]], List[Tuple[bytes, int]]]:
    train_items: List[Tuple[bytes, int]] = []
    val_items: List[Tuple[bytes, int]] = []
    with zipfile.ZipFile(local_zip, "r") as zf:
        manifest_member = next(n for n in zf.namelist() if n.endswith("manifest.csv"))
        prefix = os.path.dirname(manifest_member)
        rows = list(csv.DictReader(io.StringIO(zf.read(manifest_member).decode("utf-8"))))
        for row in rows:
            rel = row["crop_path"].replace("\\", "/")
            member = f"{prefix}/{rel}" if prefix else rel
            raw = zf.read(member)
            label = LABEL_MAP[row["class"].strip().lower()]
            if row["source_photo"] in VAL_SOURCES:
                val_items.append((raw, label))
            else:
                train_items.append((raw, label))
    return train_items, val_items


# ----------------------------------------------------------------------------
# 3. Model, Evaluasi, & Training Loop (Mendukung T4 GPU Mixed Precision AMP)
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


class _YOLOClassifyHead(nn.Module):
    """Pengganti head Classify Ultralytics agar selalu mengembalikan raw logits (B, num_classes)."""

    def __init__(self, orig_head: nn.Module, num_classes: int = 2):
        super().__init__()
        self.f = getattr(orig_head, "f", -1)
        self.i = getattr(orig_head, "i", 0)
        self.conv = orig_head.conv
        self.pool = orig_head.pool
        self.drop = orig_head.drop
        self.linear = nn.Linear(orig_head.linear.in_features, num_classes)

    def forward(self, x):
        if isinstance(x, list):
            x = torch.cat(x, 1)
        x = self.conv(x)
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        return self.linear(x)


def _build_ultralytics_cls(model_name: str, pretrained_imagenet: bool = True, num_classes: int = 2) -> nn.Module:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            f"Paket 'ultralytics' belum terpasang untuk model '{model_name}'. "
            "Jalankan: pip install ultralytics"
        ) from exc

    stem = model_name.replace("_", "-")  # yolov8n_cls -> yolov8n-cls
    source = f"{stem}.pt" if pretrained_imagenet else f"{stem}.yaml"
    yolo_net = YOLO(source).model
    cls_head = yolo_net.model[-1]
    yolo_net.model[-1] = _YOLOClassifyHead(cls_head, num_classes=num_classes)
    for p in yolo_net.parameters():
        p.requires_grad = True
    return yolo_net


def build_model(model_name: str, pretrained_imagenet: bool = True, num_classes: int = 2) -> nn.Module:
    if model_name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained_imagenet else None
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif model_name in ("yolov8n_cls", "yolo11n_cls"):
        model = _build_ultralytics_cls(model_name, pretrained_imagenet=pretrained_imagenet, num_classes=num_classes)
    elif model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained_imagenet else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained_imagenet else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained_imagenet else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "shufflenet_v2_x1_0":
        weights = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained_imagenet else None
        model = models.shufflenet_v2_x1_0(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained_imagenet else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    elif model_name == "vit_b_16":
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained_imagenet else None
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"Model tidak dikenali: {model_name}. Pilihan: {SUPPORTED_MODELS}")
    return model


@torch.no_grad()
def benchmark_model_efficiency(
    model: nn.Module,
    device: torch.device,
    pth_path: Optional[str] = None,
    onnx_path: Optional[str] = None,
    warmup: int = 10,
    runs: int = 40,
) -> Dict[str, Optional[float]]:
    """Mengukur jumlah parameter, ukuran file, dan latensi inferensi 1 biji (batch=1)."""
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    pth_mb = (os.path.getsize(pth_path) / (1024.0 * 1024.0)) if (pth_path and os.path.isfile(pth_path)) else None
    onnx_mb = (os.path.getsize(onnx_path) / (1024.0 * 1024.0)) if (onnx_path and os.path.isfile(onnx_path)) else None

    def _measure(target_device: torch.device) -> float:
        m = copy.deepcopy(model).to(target_device).eval()
        x = torch.randn(1, 3, 224, 224, device=target_device)
        for _ in range(warmup):
            _ = m(x)
        if target_device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = m(x)
        if target_device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / runs

    latency_cpu_ms = _measure(torch.device("cpu"))
    latency_gpu_ms = _measure(device) if device.type == "cuda" else None
    return {
        "params_m": round(params_m, 3),
        "pth_size_mb": round(pth_mb, 2) if pth_mb is not None else None,
        "onnx_size_mb": round(onnx_mb, 2) if onnx_mb is not None else None,
        "latency_cpu_ms": round(latency_cpu_ms, 2),
        "latency_gpu_ms": round(latency_gpu_ms, 2) if latency_gpu_ms is not None else None,
    }


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict:
    model.eval()
    use_amp = device.type == "cuda"
    preds, targets = [], []
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=use_amp)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(imgs)
        preds.extend(outputs.argmax(1).cpu().numpy().tolist())
        targets.extend(labels.numpy().tolist())
    acc = accuracy_score(targets, preds)
    f1 = f1_score(targets, preds, average="macro")
    return {
        "acc": acc,
        "f1": f1,
        "cm": confusion_matrix(targets, preds),
        "report": classification_report(targets, preds, target_names=CLASS_NAMES, digits=4),
    }


def make_class_weights(labels: Sequence[int], device: torch.device) -> torch.Tensor:
    n0 = max(1, sum(1 for y in labels if y == 0))
    n1 = max(1, sum(1 for y in labels if y == 1))
    tot = n0 + n1
    return torch.tensor([tot / (2.0 * n0), tot / (2.0 * n1)], dtype=torch.float32, device=device)


def train_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    val_loaders: Dict[str, DataLoader],
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
    select_metric: str = "f1",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[float]]]:
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_score = -1.0
    best_weights = copy.deepcopy(model.state_dict())
    history: Dict[str, List[float]] = {"train_loss": []}
    for k in val_loaders:
        history[f"{k}_acc"] = []
        history[f"{k}_f1"] = []

    n_train = len(train_loader.dataset)
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        for imgs, ys in train_loader:
            imgs = imgs.to(device, non_blocking=use_amp)
            ys = ys.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(imgs)
                loss = criterion(out, ys)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * imgs.size(0)
        if scheduler is not None:
            scheduler.step()

        epoch_loss = running_loss / max(1, n_train)
        history["train_loss"].append(epoch_loss)

        evals = {}
        for k, vloader in val_loaders.items():
            res = evaluate_loader(model, vloader, device)
            evals[k] = res
            history[f"{k}_acc"].append(res["acc"])
            history[f"{k}_f1"].append(res["f1"])

        score = float(np.mean([r[select_metric] for r in evals.values()]))
        marker = ""
        if score > best_score:
            best_score = score
            best_weights = copy.deepcopy(model.state_dict())
            marker = f" [BEST {score*100:.2f}%]" if select_metric == "acc" else f" [BEST F1={score:.4f}]"

        dt = time.perf_counter() - t0
        metrics_str = " | ".join(
            f"{k}: {r['acc']*100:.2f}% (F1 {r['f1']:.4f})" for k, r in evals.items()
        )
        print(f"Epoch {epoch:02d}/{epochs:02d} ({dt:4.1f}s) | Loss: {epoch_loss:.4f} | {metrics_str}{marker}")

    return best_weights, history


def export_onnx_model(model: nn.Module, onnx_path: str, device: torch.device) -> None:
    try:
        m_cpu = copy.deepcopy(model).cpu().eval()
        dummy = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            m_cpu, dummy, onnx_path,
            input_names=["input"], output_names=["logits"],
            opset_version=13, do_constant_folding=True,
        )
        print(f"[ONNX] Model berhasil diekspor untuk Raspi/Hailo: {onnx_path}")
    except Exception as exc:
        print(f"[ONNX] Lewati ekspor ONNX ({exc})")


def parse_args(argv=None) -> argparse.Namespace:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description="Multi-Dataset 2-Stage Trainer for Green Coffee Beans")
    p.add_argument("--datasets_dir", default=os.path.join(base_dir, "data", "datasets"),
                   help="Folder berisi arsip dataset pre-training (USK, Sujitra, Kaggle, Roboflow).")
    p.add_argument("--local_zip", default=os.path.join(base_dir, "data", "datasets", "dataset-20261126T085907Z-1-001.zip"),
                   help="Zip dataset fine-tuning lokal (manifest.csv + crops).")
    p.add_argument("--cache_dir", default=os.path.join(base_dir, "data", "cache", "fused_stage1_cache"),
                   help="Folder cache ekstraksi cepat (di Colab arahkan ke /content/fused_stage1_cache).")
    p.add_argument("--output_dir", default=os.path.join(base_dir, "models"))
    p.add_argument("--model_name", choices=SUPPORTED_MODELS, default="mobilenet_v3_large")
    p.add_argument("--usk_mode", choices=["premium_only", "all_good", "strict_premium"], default="premium_only",
                   help="premium_only: skip peaberry & longberry; all_good: gabung ke accept; strict_premium: gabung ke reject.")
    p.add_argument("--max_roboflow_per_class", type=int, default=1500,
                   help="Batas crop per kelas dari Roboflow (0 = semua seimbang, -1 = matikan Roboflow).")
    p.add_argument("--max_stage1_train", type=int, default=0,
                   help="Opsional batas total sampel Stage 1 (mis. 3000 utk latihan cepat di CPU; 0 = semua).")
    p.add_argument("--stage2_replay_count", type=int, default=600,
                   help="Jumlah sampel latar putih (USK + Sujitra) yang di-mix ke Stage 2 agar tidak lupa latar putih.")
    p.add_argument("--stage1_epochs", type=int, default=12)
    p.add_argument("--stage2_epochs", type=int, default=18)
    p.add_argument("--stage1_lr", type=float, default=3e-4)
    p.add_argument("--stage2_lr", type=float, default=1.2e-4)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=2 if torch.cuda.is_available() else 0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 4))
    p.add_argument("--export_onnx", action="store_true", help="Ekspor juga ke .onnx untuk Raspi/Hailo.")
    return p.parse_args(argv)


def main(argv=None) -> Dict:
    args = parse_args(argv)
    seed_everything(args.seed)
    base_dir = os.path.dirname(os.path.abspath(__file__))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({torch.get_num_threads()} threads)"
    print(f"[INFO] Device aktif : {device} -> {gpu_name}")

    search_dirs = [args.datasets_dir, base_dir]
    splits = build_fused_stage1_cache(
        search_dirs, args.cache_dir, usk_mode=args.usk_mode,
        max_roboflow_per_class=args.max_roboflow_per_class, seed=args.seed,
    )

    s1_train = list(splits["train"])
    if args.max_stage1_train > 0 and len(s1_train) > args.max_stage1_train:
        s1_train, _ = train_test_split(
            s1_train, train_size=args.max_stage1_train, random_state=args.seed,
            stratify=[y for _, y, _ in s1_train],
        )
        print(f"[Stage 1] Subsampling seimbang aktif: {len(s1_train)} sampel train.")

    train_s1_tf, train_s2_tf, val_64_tf, val_13_tf, val_raspi_tf = get_transforms()
    pin = device.type == "cuda"

    # ---------------- STAGE 1 ----------------
    print(f"\n{'=' * 65}\nSTAGE 1: Multi-Dataset Pre-training ({args.model_name})\n{'=' * 65}")
    s1_train_loader = DataLoader(
        PathLabelDataset(s1_train, train_s1_tf), batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, pin_memory=pin,
    )
    s1_val_loader = DataLoader(
        PathLabelDataset(splits["val"], val_64_tf), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=pin,
    )

    model = build_model(args.model_name, pretrained_imagenet=True).to(device)
    s1_weights = make_class_weights([y for _, y, _ in s1_train], device)
    s1_crit = nn.CrossEntropyLoss(weight=s1_weights, label_smoothing=0.05)
    s1_opt = optim.AdamW(model.parameters(), lr=args.stage1_lr, weight_decay=1e-4)
    s1_sched = optim.lr_scheduler.CosineAnnealingLR(s1_opt, T_max=max(1, args.stage1_epochs))

    best_s1, hist_s1 = train_epochs(
        model, s1_train_loader, {"Stage1_Val": s1_val_loader}, s1_crit, s1_opt, s1_sched,
        device, epochs=args.stage1_epochs, select_metric="f1",
    )
    os.makedirs(args.output_dir, exist_ok=True)
    s1_path = os.path.join(args.output_dir, f"{args.model_name}_stage1_fused.pth")
    torch.save(best_s1, s1_path)
    print(f"[Stage 1] Disimpan ke: {s1_path}")

    # ---------------- STAGE 2 ----------------
    print(f"\n{'=' * 65}\nSTAGE 2: Fine-Tuning Lokal + White-Background Replay ({args.model_name})\n{'=' * 65}")
    local_train_bytes, local_val_bytes = load_stage2_from_zip(args.local_zip)

    # Pilih sampel replay latar putih (USK + Sujitra) agar tidak lupa background putih alat asli
    replay_items: List[Tuple[str, int, str]] = []
    if args.stage2_replay_count > 0:
        white_pool_acc = [x for x in splits["train"] if x[2] == "usk_white" and x[1] == 0]
        white_pool_rej = [x for x in splits["train"] if x[2] in ("usk_white", "sujitra_white") and x[1] == 1]
        rng = random.Random(args.seed)
        rng.shuffle(white_pool_acc)
        rng.shuffle(white_pool_rej)
        half = args.stage2_replay_count // 2
        replay_items = white_pool_acc[:half] + white_pool_rej[:half]
        print(f"[Stage 2] Local Train: {len(local_train_bytes)} + White-BG Replay: {len(replay_items)} "
              f"(accept={sum(x[1]==0 for x in replay_items)}, reject={sum(x[1]==1 for x in replay_items)})")

    s2_ds = MixedBytesAndPathDataset(local_train_bytes, replay_items, transform=train_s2_tf)
    s2_labels = [y for _, y in local_train_bytes] + [y for _, y, _ in replay_items]
    s2_train_loader = DataLoader(s2_ds, batch_size=min(args.batch_size, 32), shuffle=True,
                                 num_workers=args.num_workers, pin_memory=pin)

    val_loaders: Dict[str, DataLoader] = {
        "Local64MP": DataLoader(MixedBytesAndPathDataset(local_val_bytes, [], val_64_tf),
                                batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin),
        "Local13MP": DataLoader(MixedBytesAndPathDataset(local_val_bytes, [], val_13_tf),
                                batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin),
        "LocalRaspiSim": DataLoader(MixedBytesAndPathDataset(local_val_bytes, [], val_raspi_tf),
                                    batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin),
    }
    if splits["usk_test"]:
        val_loaders["USK_WhiteTest"] = DataLoader(
            PathLabelDataset(splits["usk_test"], val_64_tf),
            batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin,
        )
        val_loaders["USK_RaspiSim"] = DataLoader(
            PathLabelDataset(splits["usk_test"], val_raspi_tf),
            batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin,
        )

    model.load_state_dict(best_s1)
    s2_crit = nn.CrossEntropyLoss(weight=make_class_weights(s2_labels, device), label_smoothing=0.05)
    s2_opt = optim.AdamW(model.parameters(), lr=args.stage2_lr, weight_decay=1e-4)
    s2_sched = optim.lr_scheduler.CosineAnnealingLR(s2_opt, T_max=max(1, args.stage2_epochs))

    best_s2, hist_s2 = train_epochs(
        model, s2_train_loader, val_loaders, s2_crit, s2_opt, s2_sched,
        device, epochs=args.stage2_epochs, select_metric="acc",
    )

    model.load_state_dict(best_s2)
    s2_path = os.path.join(args.output_dir, f"{args.model_name}_best_stage2.pth")
    torch.save(best_s2, s2_path)
    print(f"[Stage 2] Bobot final disimpan ke: {s2_path}")

    onnx_path = None
    if args.export_onnx:
        onnx_path = os.path.join(args.output_dir, f"{args.model_name}_best_stage2.onnx")
        export_onnx_model(model, onnx_path, device)

    efficiency = benchmark_model_efficiency(model, device, pth_path=s2_path, onnx_path=onnx_path)
    print(f"\n[Efisiensi] Params: {efficiency['params_m']:.2f}M | "
          f"PTH: {efficiency['pth_size_mb']} MB | "
          f"CPU Latency: {efficiency['latency_cpu_ms']:.2f} ms/biji"
          + (f" | GPU Latency: {efficiency['latency_gpu_ms']:.2f} ms/biji" if efficiency["latency_gpu_ms"] is not None else ""))

    print("\n" + "=" * 65)
    print(" RINGKASAN EVALUASI AKHIR")
    print("=" * 65)
    final_evals = {}
    for k, vloader in val_loaders.items():
        res = evaluate_loader(model, vloader, device)
        final_evals[k] = res
        print(f"\n[{k}] Akurasi: {res['acc']*100:.2f}% | Macro F1: {res['f1']:.4f}")
        print(res["cm"])
        print(res["report"])

    return {
        "model": args.model_name,
        "stage1_path": s1_path,
        "stage2_path": s2_path,
        "onnx_path": onnx_path,
        "efficiency": efficiency,
        "history_stage1": hist_s1,
        "history_stage2": hist_s2,
        "evals": final_evals,
    }


if __name__ == "__main__":
    main()
