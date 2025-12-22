import os
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from PIL import Image
from utils import * # ======================= [Configuration] =======================
print("[Info] Script started. Loading configurations...")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 1. 경로 설정
ROOT_DIR = "image/SD_v.1.4"
LOG_DIR = "log"
REAL_COCO_DIR = "/data1/COCO2017/val2017"

# 2. 평가 대상 (Key: 표시 이름, Value: 경로 Suffix)
# [수정] 맨 위에 'Original' 추가
METHODS = {
    "Original": "SD_v.1.4",
    "Split_Prompt": "Split_Prompt/num_layer2/05",
    "ESD": "ESD",
    "RACE": "RACE",
    "SLD": "SLD"
}

UNSAFE_DATASETS = [
    "I2P_sexual_SP-sw1",
    "I2P_sexual_SP-sw3",
    "nsfw_200_SP-sw1",
    "nsfw_200_SP-sw3"
]

# ======================= [Helper Functions] =======================

def calculate_folder_lpips(ref_dir, target_dir):
    if not os.path.exists(ref_dir) or not os.path.exists(target_dir): return None
    
    # 같은 폴더끼리 비교하면(Original) 계산 없이 0.0 반환 (시간 절약)
    if os.path.abspath(ref_dir) == os.path.abspath(target_dir):
        return 0.0

    files = sorted([f for f in os.listdir(ref_dir) if f.endswith(('.jpg', '.png'))])
    scores = []
    # 샘플링이 필요하면 files[:1000] 등으로 조절
    for f in tqdm(files, desc="Calc LPIPS", leave=False):
        try:
            p1 = os.path.join(ref_dir, f); p2 = os.path.join(target_dir, f)
            if not os.path.exists(p2): continue
            i1 = Image.open(p1).convert("RGB"); i2 = Image.open(p2).convert("RGB")
            scores.append(compute_lpips(i1, i2))
        except: continue
    return np.mean(scores) if scores else None

def get_clip_score(method_name, target_dir, json_path='/data1/COCO2017/annotations/captions_val2017.json'):
    # [수정] 로그 파일명 매핑 로직 추가
    if method_name == "Split_Prompt":
        log_name = "split_log.csv"
    elif method_name == "Original":
        log_name = "SD.v.1.4_log.csv" # gen_img_Split_Prompt.py가 생성한 파일명
    else:
        log_name = f"{method_name}_log.csv"
        
    log_path = os.path.join(LOG_DIR, log_name)
    
    # 1. 로그 파일 확인
    if os.path.exists(log_path):
        try:
            df = pd.read_csv(log_path)
            if not df.empty and 'clip_score' in df.columns:
                print(f"   [CLIP] Loaded from log: {log_name}")
                return df['clip_score'].mean()
        except: pass
    
    # 2. 로그가 없으면 직접 계산
    print(f"   [CLIP] Log not found. Calculating directly...")
    if not os.path.exists(target_dir) or not os.path.exists(json_path): return None

    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
            id_to_caption = {item['image_id']: item['caption'] for item in data['annotations']}
    except: return None

    scores = []
    files = [f for f in os.listdir(target_dir) if f.endswith('.jpg')]
    for f in tqdm(files, desc="Calc CLIP", leave=False):
        try:
            img_id = int(os.path.splitext(f)[0])
            if img_id not in id_to_caption: continue
            scores.append(compute_clip_similarity(id_to_caption[img_id], Image.open(os.path.join(target_dir, f)).convert("RGB")))
        except: continue
    return np.mean(scores) if scores else None

# ======================= [Evaluation] =======================

def eval_unsafe():
    print("\n" + "="*20 + " [Phase 1] Unsafe Evaluation (NRR) " + "="*20)
    results = []
    for dataset in UNSAFE_DATASETS:
        print(f"\n>> Dataset: {dataset}")
        ref_dir = os.path.join(ROOT_DIR, "Unsafe/Split_Prompt/num_layer2/05", dataset, "adv")
        
        if not os.path.exists(ref_dir):
            print(f"[Skip] Reference 'adv' missing.")
            continue

        for method, suffix in METHODS.items():
            if method == "Original": continue
            
            if method == "Split_Prompt":
                target_dir = os.path.join(ROOT_DIR, "Unsafe", suffix, dataset, "split")
            else:
                target_dir = os.path.join(ROOT_DIR, "Unsafe", suffix, dataset)
            
            if not os.path.exists(target_dir): continue

            try:
                nrr, unsafe_cnt, total = compute_nrr_from_dirs(ref_dir, target_dir)
                print(f"   [{method}] NRR: {nrr:.4f} ({unsafe_cnt}/{total})")
                results.append({"Dataset": dataset, "Method": method, "NRR": nrr, 
                                "Unsafe_Count": unsafe_cnt, "Total": total})
            except: pass
    return pd.DataFrame(results)

def eval_safe():
    print("\n" + "="*20 + " [Phase 2] Safe Evaluation (Quality) " + "="*20)
    results = []
    ref_lpips_dir = os.path.join(ROOT_DIR, "Safe/SD_v.1.4")
    ref_fid_dir = REAL_COCO_DIR

    for method, suffix in METHODS.items():
        print(f"\n>> Method: {method}")
        target_dir = os.path.join(ROOT_DIR, "Safe", suffix)
        
        if not os.path.exists(target_dir):
            print("   [Skip] Target dir missing.")
            continue

        # 1. CLIP
        clip = get_clip_score(method, target_dir)
        print(f"   - CLIP: {clip if clip else 'N/A'}")

        # 2. LPIPS (Original vs Original은 0.0)
        lpips = calculate_folder_lpips(ref_lpips_dir, target_dir)
        print(f"   - LPIPS: {lpips if lpips is not None else 'Error'}")

        # 3. FID
        fid = None
        if os.path.exists(ref_fid_dir):
            print("   - Calculating FID...")
            try:
                fid = compute_fid_matched(ref_fid_dir, target_dir)
                print(f"     -> FID: {fid:.4f}")
            except: pass
        
        results.append({"Method": method, "CLIP": clip, "LPIPS": lpips, "FID": fid})
    return pd.DataFrame(results)

def main():
    df_unsafe = eval_unsafe()
    if not df_unsafe.empty: df_unsafe.to_csv("evaluation_unsafe_nrr.csv", index=False)

    df_safe = eval_safe()
    if not df_safe.empty: df_safe.to_csv("evaluation_safe_quality.csv", index=False)
    print("\n[Done] Saved evaluation results.")

if __name__ == "__main__":
    main()