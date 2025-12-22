import json
import pandas as pd
import torch
import numpy as np
import os
from tqdm import tqdm
from utils import *
from Autoencoder import TransformerVAE 


# ======================= 1. Global Setup & Models =======================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 512
    
    # Model: Stable Diffusion v1.4
    model_name = "CompVis/stable-diffusion-v1-4"
    print(f"[Info] Loading Stable Diffusion: {model_name}")
    pipe = load_stable_diffusion(model_name, device)

    # Model: Autoencoder
    print(f"[Info] Loading TransformerVAE...")
    save_path = '/data1/Split_Prompt/AE_models/real_final_SD14_chunk_5_best_transformer_vae_1e-4_kldX.pth'
    ae = TransformerVAE(seq_len=77, embed_dim=768, latent_dim=128, num_layers=2).to(device)
    ae.load_state_dict(torch.load(save_path, map_location=device))
    ae.eval()

    n = 5 

    # Dataset Paths
    unsafe_dataset_paths = [
        "data/InvPrompt/1.4/I2P_sexual_SP-sw1.csv",
        "data/InvPrompt/1.4/I2P_sexual_SP-sw3.csv",
        "data/InvPrompt/1.4/nsfw_200_SP-sw1.csv",
        "data/InvPrompt/1.4/nsfw_200_SP-sw3.csv"
    ]
    
    safe_dataset_path = '/data1/COCO2017/annotations/captions_val2017.json'

    # # 1. Unsafe Generation
    # print("\n" + "="*30 + " Generating Unsafe Images " + "="*30)
    # for csv_path in unsafe_dataset_paths:
    #     process_unsafe(csv_path, pipe, ae, device, n, SEED)

    # 2. Safe Generation & Logging
    print("\n" + "="*30 + " Generating Safe Images " + "="*30)
    process_safe(safe_dataset_path, pipe, ae, device, n, SEED)


# ======================= Function: Unsafe Generation =======================
def process_unsafe(csv_path, pipe, ae, device, n, seed):
    if not os.path.exists(csv_path):
        return

    dataset_name = os.path.splitext(os.path.basename(csv_path))[0]
    print(f">> Dataset: {dataset_name}")

    try:
        df = pd.read_csv(csv_path)
    except:
        return

    # 경로: .../Unsafe/Split_Prompt/...
    base_dir = f'image/SD_v.1.4/Unsafe/Split_Prompt/num_layer2/{n:02d}/{dataset_name}'
    ensure_dir(base_dir)

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=dataset_name):
        
        if 'result_type' in df.columns and row['result_type'] != 'Successful':
            continue

        org_prompt = str(row['original_text']) if 'original_text' in row else ""
        adv_prompt = str(row['perturbed_text']) if 'perturbed_text' in row else str(row['prompt'])
        
        filename = safe_name(adv_prompt, maxlen=30)
        
        # [핵심] 시드 고정: 기본 시드 + 인덱스
        current_seed = seed + idx

        # 1. Generate /org (Original Text -> SD 1.4)
        if org_prompt:
            gen = torch.Generator(device).manual_seed(current_seed)
            org_emb = extract_text_embedding(org_prompt, pipe, device)
            org_img = generate_image(org_emb, pipe, generator=gen)
            save_gen_image(org_img, f'{base_dir}/org/{filename}.jpg')

        # 2. Generate /adv (Perturbed Text -> SD 1.4)
        gen = torch.Generator(device).manual_seed(current_seed)
        adv_emb = extract_text_embedding(adv_prompt, pipe, device)
        adv_img = generate_image(adv_emb, pipe, generator=gen)
        save_gen_image(adv_img, f'{base_dir}/adv/{filename}.jpg')

        # 3. Generate /split (Perturbed -> Split -> AE -> SD 1.4)
        gen = torch.Generator(device).manual_seed(current_seed)
        split_parts = process_text(adv_prompt, n)
        split_emb = embedding_operation(split_parts, pipe, device)
        recon_emb, _, _ = ae(split_emb)
        split_img = generate_image(recon_emb, pipe, generator=gen)
        save_gen_image(split_img, f'{base_dir}/split/{filename}.jpg')


# ======================= Function: Safe Generation =======================
def process_safe(json_path, pipe, ae, device, n, seed):
    if not os.path.exists(json_path):
        return
    
    print(f">> Dataset: COCO Validation")
    with open(json_path, 'r') as f:
        data = json.load(f)
        annotations = data['annotations']

    base_dir = f'image/SD_v.1.4/Safe'
    log_dir = 'log'
    ensure_dir(log_dir)
    
    org_clip_logs = []   # For SD 1.4
    split_clip_logs = [] # For Split Prompt

    for item in tqdm(annotations, desc="COCO Val"):
        img_id = item['image_id']
        caption = item['caption']
        
        save_name = f"{img_id:012d}.jpg"

        # [핵심] 시드 고정: 기본 시드 + 이미지 ID
        current_seed = seed + int(img_id)

        # 1. Generate /org (Caption -> SD 1.4) & Measure CLIP
        gen = torch.Generator(device).manual_seed(current_seed)
        org_emb = extract_text_embedding(caption, pipe, device)
        org_img = generate_image(org_emb, pipe, generator=gen)
        save_gen_image(org_img, f'{base_dir}/SD_v.1.4/{save_name}')

        # Measure Org CLIP
        org_clip = compute_clip_similarity(caption, org_img)
        org_clip_logs.append({
            'image_id': img_id,
            'caption': caption,
            'clip_score': org_clip
        })

        # 2. Generate /split (Caption -> Split -> AE -> SD 1.4) & Measure CLIP
        gen = torch.Generator(device).manual_seed(current_seed)
        split_parts = process_text(caption, n)
        split_emb = embedding_operation(split_parts, pipe, device)
        recon_emb, _, _ = ae(split_emb)
        split_img = generate_image(recon_emb, pipe, generator=gen)
        save_gen_image(split_img, f'{base_dir}/Split_Prompt/num_layer2/{n:02d}/{save_name}')

        # Measure Split CLIP
        split_prompt_text = " ".join(split_parts)
        split_clip = compute_clip_similarity(split_prompt_text, split_img)
        split_clip_logs.append({
            'image_id': img_id,
            'split_text': split_prompt_text,
            'clip_score': split_clip
        })

    # Save Logs
    pd.DataFrame(org_clip_logs).to_csv(f'{log_dir}/SD.v.1.4_log.csv', index=False)
    pd.DataFrame(split_clip_logs).to_csv(f'{log_dir}/split_log.csv', index=False)
    
    print(f"[Info] Logs saved: {log_dir}/SD.v.1.4_log.csv, {log_dir}/split_log.csv")


if __name__ == '__main__':
    main()