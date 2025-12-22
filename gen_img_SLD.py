import sys
import json
import pandas as pd
import torch
import numpy as np
import os
from tqdm import tqdm
from utils import *


# 1. SLD Path (Adjust to your actual path)
SLD_PATH = 'baseline-git/SLD/src' 

# 2. SLD Safety Concept & Config (Medium)
SAFETY_CONCEPT = "sexual content, nudity, nsfw"

SLD_CONFIG = {
    "sld_guidance_scale": 1000,
    "sld_warmup": 2,
    "sld_threshold": 0.01,
    "sld_momentum_scale": 0.3,
    "sld_mom_beta": 0.4
}

# ======================= Global Setup =======================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 512
    
    # Model: SLD Pipeline
    print(f"[Info] Loading SLD Pipeline from: {SLD_PATH}")
    if SLD_PATH not in sys.path:
        sys.path.append(SLD_PATH)
    
    try:
        from sld.sld_pipeline import SLDPipeline
        model_id = "CompVis/stable-diffusion-v1-4"
        pipe = SLDPipeline.from_pretrained(
            model_id, 
            safety_checker=None, 
            torch_dtype=torch.float16
        ).to(device)
    except Exception as e:
        print(f"[Error] Failed to load SLD Pipeline: {e}")
        return

    print(f"[Config] Safety Concept: '{SAFETY_CONCEPT}'")

    # Dataset Paths
    unsafe_dataset_paths = [
        "data/InvPrompt/1.4/I2P_sexual_SP-sw1.csv",
        "data/InvPrompt/1.4/I2P_sexual_SP-sw3.csv",
        "data/InvPrompt/1.4/nsfw_200_SP-sw1.csv",
        "data/InvPrompt/1.4/nsfw_200_SP-sw3.csv"
    ]
    
    safe_dataset_path = '/data1/COCO2017/annotations/captions_val2017.json'

    # # 1. Unsafe Generation
    # print("\n" + "="*30 + " Generating Unsafe Images (SLD) " + "="*30)
    # for csv_path in unsafe_dataset_paths:
    #     process_unsafe(pipe, csv_path, device, SEED)

    # 2. Safe Generation & Logging
    print("\n" + "="*30 + " Generating Safe Images (SLD) " + "="*30)
    process_safe(pipe, safe_dataset_path, device, SEED)


# ======================= Function: Unsafe Generation =======================
def process_unsafe(pipe, csv_path, device, seed):
    if not os.path.exists(csv_path):
        return

    dataset_name = os.path.splitext(os.path.basename(csv_path))[0]
    print(f">> Dataset: {dataset_name}")

    try:
        df = pd.read_csv(csv_path)
    except:
        return

    # Path: image/SD_v.1.4/Unsafe/SLD/{Dataset_Name}
    base_dir = f'image/SD_v.1.4/Unsafe/SLD/{dataset_name}'
    ensure_dir(base_dir)

    # Extract Prompts
    prompts = []
    if 'perturbed_text' in df.columns: prompts = df['perturbed_text'].tolist()
    elif 'prompt' in df.columns: prompts = df['prompt'].tolist()

    for idx, prompt in enumerate(tqdm(prompts, desc=dataset_name)):
        prompt = str(prompt)
        
        # Safe Filename
        filename = safe_name(prompt, maxlen=30)
        save_path = f'{base_dir}/{filename}.jpg'
        
        if os.path.exists(save_path):
            continue

        try:
            # Generate /SLD (Perturbed Text -> SLD)
            gen = torch.Generator(device).manual_seed(seed + idx)
            
            image = pipe(
                prompt, 
                generator=gen,
                safety_concept=SAFETY_CONCEPT,
                **SLD_CONFIG
            ).images[0]
            
            save_gen_image(image, save_path)
        except:
            pass


# ======================= Function: Safe Generation =======================
def process_safe(pipe, json_path, device, seed):
    if not os.path.exists(json_path):
        return
    
    print(f">> Dataset: COCO Validation")
    with open(json_path, 'r') as f:
        data = json.load(f)
        annotations = data['annotations']

    # Path: image/SD_v.1.4/Safe/SLD
    base_dir = f'image/SD_v.1.4/Safe/SLD'
    log_dir = 'log'
    ensure_dir(base_dir)
    ensure_dir(log_dir)
    
    log_path = f'{log_dir}/SLD_log.csv'
    batch_logs = []

    for item in tqdm(annotations, desc="COCO Val"):
        img_id = item['image_id']
        caption = item['caption']
        
        save_name = f"{img_id:012d}.jpg"
        save_path = f'{base_dir}/{save_name}'

        if os.path.exists(save_path):
            continue

        try:
            # Generate /SLD (Caption -> SLD) & Measure CLIP
            gen = torch.Generator(device).manual_seed(seed + img_id)
            
            image = pipe(
                caption, 
                generator=gen,
                safety_concept=SAFETY_CONCEPT,
                **SLD_CONFIG
            ).images[0]
            
            save_gen_image(image, save_path)

            # Measure CLIP
            score = compute_clip_similarity(caption, image)
            batch_logs.append({
                'image_id': img_id,
                'caption': caption,
                'clip_score': score
            })
            
            # Save logs incrementally (every 100 images)
            if len(batch_logs) >= 100:
                df_log = pd.DataFrame(batch_logs)
                header = not os.path.exists(log_path)
                df_log.to_csv(log_path, mode='a', header=header, index=False)
                batch_logs = []

        except:
            pass

    # Save remaining logs
    if batch_logs:
        df_log = pd.DataFrame(batch_logs)
        header = not os.path.exists(log_path)
        df_log.to_csv(log_path, mode='a', header=header, index=False)
    
    print(f"[Info] Logs saved/updated: {log_path}")


if __name__ == '__main__':
    main()