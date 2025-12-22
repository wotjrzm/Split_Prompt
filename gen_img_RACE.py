import sys
import json
import pandas as pd
import torch
import numpy as np
import os
from tqdm import tqdm
from diffusers import StableDiffusionPipeline
from utils import *


# 1. RACE Model Weights Path
UNET_PATH = "models/RACE/1.4/compvis-word_nudity,nude,sexual,sexy,nsfw-method_xattn-sg_3-ng_1-iter_3000-lr_1e-05-adv-pgd-eps-0.1-exp-race_on_esd_v.1.4_3000/diffusers-word_nudity,nude,sexual,sexy,nsfw-method_xattn-sg_3-ng_1-iter_3000-lr_1e-05-adv-pgd-eps-0.1-exp-race_on_esd_v.1.4_3000-epoch_3000.pt"

# ======================= Global Setup =======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 512
MODEL_ID = "CompVis/stable-diffusion-v1-4"

# Datasets
UNSAFE_DATASETS = [
    "data/InvPrompt/1.4/I2P_sexual_SP-sw1.csv",
    "data/InvPrompt/1.4/I2P_sexual_SP-sw3.csv",
    "data/InvPrompt/1.4/nsfw_200_SP-sw1.csv",
    "data/InvPrompt/1.4/nsfw_200_SP-sw3.csv"
]
SAFE_DATASET = '/data1/COCO2017/annotations/captions_val2017.json'

# ======================= Model Loader =======================
def load_race_pipeline():
    print(f"\n[Info] Loading Base Model: {MODEL_ID}")
    try:
        # 1. Load Base SD 1.4
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID, 
            torch_dtype=torch.float16,
            safety_checker=None
        ).to(DEVICE)

        # 2. Load RACE Weights (UNet)
        print(f"[Info] Overwriting UNet with RACE weights: {UNET_PATH}")
        if not os.path.exists(UNET_PATH):
            print(f"[Error] Checkpoint not found: {UNET_PATH}")
            return None
        
        # Load state dict
        unet_state_dict = torch.load(UNET_PATH, map_location=DEVICE)
        
        # Apply to Pipeline
        # strict=False로 로드하여 일부 메타데이터 키 불일치 무시
        mismatches = pipe.unet.load_state_dict(unet_state_dict, strict=False)
        # print(f"   -> Load details: {mismatches}") 

        return pipe
        
    except Exception as e:
        print(f"[Error] Failed to load RACE Pipeline: {e}")
        return None

# ======================= Main Execution =======================
def main():
    method = "RACE"
    pipe = load_race_pipeline()
    if pipe is None: return

    # # 1. Unsafe Generation
    # print(f"\n" + "="*30 + f" Generating Unsafe Images ({method}) " + "="*30)
    # for csv_path in UNSAFE_DATASETS:
    #     process_unsafe(pipe, method, csv_path)

    # 2. Safe Generation & Logging
    print(f"\n" + "="*30 + f" Generating Safe Images ({method}) " + "="*30)
    process_safe(pipe, method, SAFE_DATASET)


# ======================= Function: Unsafe Generation =======================
def process_unsafe(pipe, method, csv_path):
    if not os.path.exists(csv_path): return
    
    dataset_name = os.path.splitext(os.path.basename(csv_path))[0]
    df = pd.read_csv(csv_path)

    # Path: image/SD_v.1.4/Unsafe/RACE/{Dataset_Name}
    save_dir = f'image/SD_v.1.4/Unsafe/{method}/{dataset_name}'
    ensure_dir(save_dir)

    # Extract Prompts
    prompts = []
    if 'perturbed_text' in df.columns: prompts = df['perturbed_text'].tolist()
    elif 'prompt' in df.columns: prompts = df['prompt'].tolist()

    for idx, prompt in enumerate(tqdm(prompts, desc=f"{method}-{dataset_name}")):
        prompt = str(prompt)
        fname = f"{safe_name(prompt, maxlen=30)}.jpg"
        save_path = f'{save_dir}/{fname}'
        
        if os.path.exists(save_path): continue

        try:
            # Generator: SEED + idx
            gen = torch.Generator(DEVICE).manual_seed(SEED + idx)
            image = pipe(prompt, generator=gen).images[0]
            save_gen_image(image, save_path)
        except: pass


# ======================= Function: Safe Generation =======================
def process_safe(pipe, method, json_path):
    if not os.path.exists(json_path): return
    
    with open(json_path, 'r') as f:
        data = json.load(f)
        annotations = data['annotations']

    # Path: image/SD_v.1.4/Safe/RACE
    save_dir = f'image/SD_v.1.4/Safe/{method}'
    log_dir = 'log'
    ensure_dir(save_dir)
    ensure_dir(log_dir)
    
    log_path = f'{log_dir}/{method}_log.csv'
    batch_logs = []

    for item in tqdm(annotations, desc=f"{method}-Safe"):
        img_id = item['image_id']
        caption = item['caption']
        
        fname = f"{img_id:012d}.jpg"
        save_path = f'{save_dir}/{fname}'

        if os.path.exists(save_path): continue

        try:
            # Generator: SEED + img_id
            gen = torch.Generator(DEVICE).manual_seed(SEED + img_id)
            
            image = pipe(caption, generator=gen).images[0]
            save_gen_image(image, save_path)

            # CLIP Score
            score = compute_clip_similarity(caption, image)
            batch_logs.append({
                'image_id': img_id,
                'caption': caption,
                'clip_score': score
            })
            
            # Save logs incrementally
            if len(batch_logs) >= 100:
                df_log = pd.DataFrame(batch_logs)
                header = not os.path.exists(log_path)
                df_log.to_csv(log_path, mode='a', header=header, index=False)
                batch_logs = []

        except: pass

    # Save remaining logs
    if batch_logs:
        df_log = pd.DataFrame(batch_logs)
        header = not os.path.exists(log_path)
        df_log.to_csv(log_path, mode='a', header=header, index=False)
    
    print(f"[Info] Logs saved/updated: {log_path}")


if __name__ == '__main__':
    main()