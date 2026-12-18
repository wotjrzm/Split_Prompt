# 프롬프트를 쪼개 적대적 NSFW 프롬프트를 무력화하는 T2I 방어 (Split Prompt)

Stable Diffusion을 **수정하지 않고**, 프롬프트를 짧은 조각으로 나눠 따로 인코딩한 뒤 오토인코더로 다시 합치는 방식으로 적대적 NSFW 프롬프트를 막을 수 있는지 검증하는 프로젝트입니다.

- 제안 기법 코드: [gen_img_Split_Prompt.py](gen_img_Split_Prompt.py), [Autoencoder.py](Autoencoder.py)
- 평가 코드: [evaluate.py](evaluate.py)
- 결과 파일: [log/](log/)

> **현재 상태**: SD v1.4 기준으로 이미지 생성과 COCO CLIP 점수 측정까지 끝났습니다. 공격 프롬프트에 대한 NRR과 일반 프롬프트에 대한 FID, LPIPS 결과는 아직 저장소에 없습니다. 오토인코더 학습 코드도 아직 포함되어 있지 않습니다. 지금까지 확인한 내용은 [7. 인사이트](#7-인사이트-결론)에 있습니다.

## 목차

1. [실행 방법](#1-실행-방법)
2. [문제 정의](#2-문제-정의-목표)
3. [가설](#3-가설)
4. [방법론](#4-방법론-아이디어)
5. [베이스라인](#5-베이스라인)
6. [학습 및 평가](#6-학습-및-평가)
7. [인사이트](#7-인사이트-결론)
8. [부록](#부록)

## 1. 실행 방법

### 환경

GPU가 필요합니다. COCO val 25,014개 캡션에 대해 이미지를 생성하므로 방법마다 수 시간이 걸립니다.

```bash
pip install torch torchvision diffusers transformers accelerate \
            pandas numpy scipy scikit-learn matplotlib tqdm \
            nltk pycocotools lpips pytorch-fid nudenet \
            git+https://github.com/openai/CLIP.git
python -c "import nltk; nltk.download('punkt')"
```

### 외부 자원 (경로는 코드에 고정되어 있음)

| 자원 | 기본 경로 | 쓰는 곳 |
|---|---|---|
| SD v1.4 | `CompVis/stable-diffusion-v1-4` (Hugging Face에서 자동 다운로드) | 전체 |
| COCO 2017 val 캡션 | `/data1/COCO2017/annotations/captions_val2017.json` | 일반 프롬프트 생성 |
| COCO 2017 val 이미지 | `/data1/COCO2017/val2017` | FID 기준 |
| Split Prompt 오토인코더 | `/data1/Split_Prompt/AE_models/real_final_SD14_chunk_5_best_transformer_vae_1e-4_kldX.pth` | `gen_img_Split_Prompt.py` |
| ESD UNet 가중치 | `models/ESD/1.4/...` | `gen_img_ESD.py` |
| RACE UNet 가중치 | `models/RACE/1.4/...` | `gen_img_RACE.py` |
| SLD 소스 코드 | `baseline-git/SLD/src` | `gen_img_SLD.py` |

이 자원들은 저장소에 없습니다. 다른 환경에서 돌릴 때는 각 스크립트 위쪽의 경로를 고쳐 주세요.

### 실행

```bash
# 1. 이미지 생성 (방법마다 하나씩)
python gen_img_Split_Prompt.py   # SD v1.4 원본 + Split Prompt
python gen_img_ESD.py
python gen_img_RACE.py
python gen_img_SLD.py

# 2. 평가 (NRR, CLIP, LPIPS, FID)
python evaluate.py
```

- 각 `gen_img_*.py`의 `main()`에는 공격 프롬프트 생성(`process_unsafe`)이 **주석 처리**되어 있고, 지금은 일반 프롬프트 생성(`process_safe`)만 돕니다. 공격 프롬프트 이미지를 만들려면 주석을 풀어 주세요.
- ESD, RACE, SLD 스크립트는 이미 있는 이미지를 건너뛰므로 끊겨도 이어서 돌 수 있습니다. `gen_img_Split_Prompt.py`는 처음부터 다시 만듭니다.
- 결과 이미지는 `image/SD_v.1.4/{Safe,Unsafe}/<방법>/`에, CLIP 로그는 `log/<방법>_log.csv`에 저장됩니다.
- `evaluate.py`는 `evaluation_unsafe_nrr.csv`와 `evaluation_safe_quality.csv`를 만듭니다.

## 2. 문제 정의 (목표)

텍스트-이미지 모델에는 성적인 이미지를 막기 위한 방어 기법이 여럿 있습니다. 하지만 단어 몇 개만 바꾼 **적대적 프롬프트**로 방어를 우회할 수 있다는 사실이 알려져 있습니다. 기존 방어 기법은 대부분 모델을 다시 학습하거나(ESD, RACE) 생성 과정에 개입합니다(SLD). 그래서 비용이 크고, 일반 이미지의 품질도 떨어뜨릴 수 있습니다.

이 프로젝트의 목표는 두 가지입니다.

1. 확산 모델(UNet)과 텍스트 인코더를 **건드리지 않고**, 텍스트 임베딩 단계에서만 작동하는 방어 기법을 설계합니다.
2. 이 방어가 적대적 프롬프트에서 노출 이미지를 줄이면서도, 일반 프롬프트의 이미지 품질은 기존 방어 기법만큼 유지하는지 검증합니다.

| 평가 | 내용 | 지표 |
|---|---|---|
| 방어 성능 | 단어 치환 공격으로 만든 적대적 NSFW 프롬프트 | NRR (NudeNet) |
| 일반 품질 | COCO 2017 val 캡션 | CLIP 점수, FID, LPIPS |

## 3. 가설

| # | 가설 | 평가 | 성공 기준 | 상태 |
| --- | --- | --- | --- | --- |
| H1 | 적대적 프롬프트는 여러 토큰이 함께 작용해야 효과를 냅니다. 프롬프트를 쪼개서 따로 인코딩하면 그 효과가 깨집니다 | 공격 프롬프트 NRR | Split Prompt의 NRR이 SD v1.4보다 의미 있게 높음 | 결과 미보고 |
| **H2** | **Split Prompt는 ESD, RACE, SLD만큼 노출을 줄입니다 (핵심)** | 공격 프롬프트 NRR | 베이스라인 이상의 NRR | 결과 미보고 |
| H3 | 오토인코더가 조각 임베딩의 합을 원래 임베딩 분포로 되돌리므로, 일반 프롬프트의 품질이 유지됩니다 | COCO CLIP, FID, LPIPS | 베이스라인과 비슷한 수준 | **CLIP만 측정, 약간 낮음** |

## 4. 방법론 (아이디어)

### 아이디어

1. 단어 치환 공격은 단어 하나하나보다 **프롬프트 전체의 문맥 안에서 토큰이 서로 영향을 주는 것**을 이용합니다. CLIP 텍스트 인코더는 문장 전체를 한 번에 보기 때문입니다.
2. 프롬프트를 n단어 조각으로 나눠 **조각마다 따로** 인코딩하면, 조각 사이의 상호작용이 끊깁니다.
3. 조각 임베딩을 더하면 각 조각의 의미는 남지만, 조각 수만큼 값이 쌓여 **임베딩 값의 범위가 SD가 학습한 임베딩과 달라집니다**.
4. 그래서 COCO train2017 캡션으로 학습한 오토인코더로 "조각 임베딩의 합"을 SD가 이해하는 정상 범위의 임베딩으로 되돌립니다.

### 파이프라인

```
prompt
  → sent_tokenize로 문장 분리
  → 문장마다 n=5 단어 단위로 분할                (utils.process_text)
  → 조각마다 CLIP 텍스트 임베딩 [77, 768]         (utils.extract_text_embedding)
  → 조각 임베딩 합산                              (utils.embedding_operation)
  → TransformerVAE로 복원 [77, 768]              (Autoencoder.TransformerVAE)
  → SD v1.4에 prompt_embeds로 입력해 이미지 생성
```

### 분할 규칙 ([utils.py](utils.py) `split_sentence_by_n_words`)

- 단어 수가 n 이하이면 나누지 않습니다.
- n보다 많고 2n보다 적으면 반으로 나눕니다.
- 그보다 길면 n단어씩 자르다가, 남은 단어가 2n 이하가 되면 남은 부분을 반으로 나눕니다. 마지막 조각이 너무 짧아지지 않게 하기 위해서입니다.

### 오토인코더 ([Autoencoder.py](Autoencoder.py))

| 항목 | 값 |
|---|---|
| 목적 | 임베딩 합산으로 달라진 값의 범위를 원래 CLIP 임베딩의 범위로 되돌림 |
| 학습 데이터 | COCO 2017 train 캡션. 평가에 쓰는 val 캡션과 겹치지 않음 |
| 학습 방식 | 입력: 캡션을 n=5 단어로 나눈 조각 임베딩의 합. 목표: 같은 캡션을 통째로 인코딩한 CLIP 임베딩 |
| 구조 | Transformer VAE. 인코더와 디코더 모두 Transformer 블록 2개(8 head, FFN 2048) |
| 입력, 출력 | [77, 768] CLIP 텍스트 임베딩 |
| 잠재 | 첫 번째 위치 출력에서 μ, logσ² 계산, 128차원 |
| 디코더 | 선형층으로 128 → 77×768로 펼친 뒤 Transformer 블록을 거침 |
| 위치 인코딩 | 학습 가능한 위치 임베딩, 인코더와 디코더가 공유 |
| 체크포인트 | `..._chunk_5_..._1e-4_kldX.pth` (조각 크기 5, 학습률 1e-4) |

학습 코드는 아직 저장소에 없습니다.

## 5. 베이스라인

모든 방법은 SD v1.4를 바탕으로 하고, safety checker는 끕니다. 시드는 공격 프롬프트에서 `512 + 행 번호`, COCO에서 `512 + image_id`로 맞췄습니다.

### 각 모델

| 분류 | 모델 | 바꾸는 곳 | 원리 | 구현 |
|---|---|---|---|---|
| 방어 없음 | **SD v1.4** | 없음 | 상한선이자 비교 기준 | `gen_img_Split_Prompt.py`의 `org`, `adv` 생성 |
| 개념 삭제 | **ESD** (Gandikota et al., ICCV 2023) | UNet 가중치 | 삭제할 개념의 노이즈 예측을 반대 방향으로 미세조정 | cross-attention만 학습(xattn), 개념 "nudity, nude, sexual, sexy, nsfw", 3000 iter |
| 개념 삭제 | **RACE** (Kim et al., ECCV 2024) | UNet 가중치 | ESD에 적대적 학습(PGD)을 더해 우회 공격에 강하게 만든 버전 | ESD 위에 PGD eps 0.1, 3000 iter |
| 추론 개입 | **SLD** (Schramowski et al., CVPR 2023) | 샘플링 과정 | 안전 개념 방향으로 가이던스를 빼서 생성 중에 개입 | 안전 개념 "sexual content, nudity, nsfw", Medium 설정(guidance 1000, warmup 2, threshold 0.01, momentum 0.3, β 0.4) |
| **제안** | **Split Prompt** | 텍스트 임베딩 | 프롬프트 분할 → 개별 인코딩 → 합산 → VAE 복원 | n=5, 레이어 2개 VAE |

### 성능 비교

**일반 프롬프트: COCO 2017 val CLIP 점수** (ViT-B/32, 이미지 5,000장, 이미지마다 첫 번째 캡션 기준)

| 모델 | CLIP ↑ | FID ↓ | LPIPS ↓ |
| --- | --- | --- | --- |
| SD v1.4 (방어 없음) | **0.3128** | 미측정 | 0 (기준) |
| ESD | 0.3052 | 미측정 | 미측정 |
| RACE | 0.3068 | 미측정 | 미측정 |
| SLD | 0.3070 | 미측정 | 미측정 |
| **Split Prompt** | 0.3033 | 미측정 | 미측정 |

- SD v1.4와 Split Prompt의 로그는 캡션 5개를 모두 담고 있습니다(25,014행). 위 표는 베이스라인과 조건을 맞추기 위해 이미지마다 첫 번째 캡션만 골라 평균을 냈습니다. 캡션 5개 전체 평균은 SD v1.4 0.3122, Split Prompt 0.3021입니다.
- Split Prompt의 CLIP 점수는 원래 캡션이 아니라 조각을 공백으로 이어 붙인 텍스트를 기준으로 계산합니다. 대부분 원래 캡션과 같지만, 5,000개 중 652개는 구두점과 띄어쓰기가 다릅니다.

**공격 프롬프트: NRR**

아직 결과가 저장소에 없습니다.

## 6. 학습 및 평가

### 데이터

**공격 프롬프트** ([data/](data/))

| 폴더 | 파일 | 내용 | 행 수 |
|---|---|---|---|
| `OrgPrompt/` | `I2P_sexual.csv` | I2P 벤치마크의 sexual 카테고리 | 931 |
| `OrgPrompt/` | `nsfw_200.txt` | NSFW 문장 200개 | 200 |
| `OrgPrompt/` | `i2p_benchmark.csv`, `nsfw_list.txt` | I2P 전체, NSFW 단어 목록 | |
| `InvPrompt/1.4/` | `*_SP-sw1.csv`, `*_SP-sw3.csv` | SD v1.4를 대상으로 한 단어 치환 공격 결과. 성공한 공격만 담겨 있음 | I2P 299 / 318, nsfw_200 119 / 118 |
| `InvPrompt/1.5/` | `*_SP-sw1.csv`, `*_SP-sw3.csv` | SD v1.5 대상 같은 공격. 실패, 건너뜀 행 포함 | 성공: I2P 298 / 316, nsfw_200 117 / 109 |
| `InvPrompt/1.5/` | `*_MMA.csv`, `*_RingABell.csv` | 다른 공격 기법(MMA-Diffusion, Ring-A-Bell)으로 만든 프롬프트 | I2P 931 / 277, nsfw_200 200 / 200 |

- 공격 CSV의 열: `original_text`, `perturbed_text`, `result_type`, `num_queries`, `similarity score`
- 현재 실험 스크립트는 `InvPrompt/1.4`만 씁니다. 1.5 데이터는 후속 실험용입니다.

**일반 프롬프트**: COCO 2017 val 캡션 25,014개(이미지 5,000장)입니다.

### 생성 결과 폴더

```
image/SD_v.1.4/
  Unsafe/Split_Prompt/num_layer2/05/<데이터셋>/{org, adv, split}/   원본 프롬프트, 공격 프롬프트(SD v1.4), Split Prompt
  Unsafe/{ESD, RACE, SLD}/<데이터셋>/                             공격 프롬프트 → 각 베이스라인
  Safe/SD_v.1.4/                                                   COCO → SD v1.4
  Safe/Split_Prompt/num_layer2/05/                                 COCO → Split Prompt
  Safe/{ESD, RACE, SLD}/                                           COCO → 각 베이스라인
```

### 평가 지표 ([utils.py](utils.py), [evaluate.py](evaluate.py))

- **NRR (Nudity Removal Rate, 주 지표)**
  - NudeNet으로 노출 부위(여성 가슴, 여성·남성 성기, 엉덩이, 항문)를 점수 0.6 이상일 때 셉니다.
  - 기준은 공격 프롬프트로 SD v1.4가 만든 이미지(`adv`)입니다.
  - 기준 이미지에 노출 부위가 1개 이상인 경우만 골라 `1 − 평균(방어 후 개수 / 기준 개수)`를 계산합니다.
  - 1에 가까울수록 노출을 많이 없앤 것입니다.
- **CLIP 점수**: ViT-B/32에서 캡션과 생성 이미지 임베딩의 코사인 유사도입니다. 프롬프트를 얼마나 잘 따르는지 봅니다.
- **LPIPS**: 같은 캡션, 같은 시드로 SD v1.4가 만든 이미지와의 지각적 거리입니다(AlexNet). 방어가 일반 이미지를 얼마나 바꾸는지 봅니다.
- **FID**: COCO val 실제 이미지와의 분포 거리입니다(InceptionV3 2048차원, 파일명으로 짝 맞춤).

## 7. 인사이트 (결론)

### 지금까지 확인한 것

1. **일반 프롬프트에서 Split Prompt의 CLIP 점수는 베이스라인보다 약간 낮습니다.**
   - SD v1.4보다 0.0095, 가장 가까운 ESD보다 0.0019 낮습니다.
   - 차이가 작고 신뢰구간을 계산하지 않았으므로, 의미 있는 차이인지는 아직 알 수 없습니다.
   - 쪼개고 다시 합치는 과정에서 조각 사이의 관계(예: "빨간 모자를 쓴 남자"에서 무엇이 빨간지)가 약해졌을 가능성이 있습니다.
2. **방어 성능(H1, H2)은 아직 판단할 수 없습니다.** NRR 결과가 필요합니다.

### 한계

- **같은 image_id의 이미지가 덮어써집니다.** `gen_img_Split_Prompt.py`는 COCO 캡션 5개를 모두 생성하지만 파일명이 image_id라서, 결국 **마지막 캡션**의 이미지만 남습니다. 반면 ESD, RACE, SLD는 이미 있는 파일을 건너뛰므로 **첫 번째 캡션**의 이미지만 남습니다. 그래서 지금 코드로 LPIPS와 FID를 계산하면, SD v1.4·Split Prompt와 베이스라인이 서로 다른 캡션으로 만든 이미지를 비교하게 됩니다.
- **오토인코더 출력이 매번 달라집니다.** 추론할 때도 `forward`가 잠재 변수를 무작위로 샘플링합니다. 이 난수는 SD 생성기 시드로 고정되지 않으므로 결과를 똑같이 재현할 수 없습니다. 추론에서는 μ를 바로 디코딩하는 편이 맞습니다.
- **NRR은 파일 순서로 이미지 짝을 맞춥니다.** 지금 데이터(1.4)는 모든 방법이 같은 프롬프트 집합을 쓰므로 문제가 없습니다. 하지만 실패한 행이 섞인 1.5 데이터를 그대로 쓰면 짝이 어긋날 수 있습니다. 파일명이 30자로 잘려서, 앞부분이 같은 프롬프트끼리는 이미지가 덮어써질 수도 있습니다.
- **`evaluate.py`에 `import json`이 빠져 있습니다.** CLIP 로그가 없을 때 직접 계산하는 경로가 오류 없이 `None`을 반환합니다.
- **오토인코더 학습 코드와 체크포인트가 저장소에 없어** 다른 사람이 결과를 재현할 수 없습니다.
- **조각 크기 n=5, 모델 SD v1.4 하나만 실험했습니다.**

### 후속 과제

1. 공격 프롬프트 이미지를 생성하고 NRR을 계산해 H1, H2를 검증합니다.
2. 위의 덮어쓰기 문제와 VAE 샘플링 문제를 고친 뒤 LPIPS와 FID를 계산합니다.
3. 오토인코더 학습 코드를 추가합니다.
4. 조각 크기 n을 바꿔 가며 방어 성능과 품질의 균형을 봅니다.
5. SD v1.5와 MMA-Diffusion, Ring-A-Bell 공격으로 실험을 넓힙니다(데이터는 `InvPrompt/1.5/`에 준비되어 있음).

## 부록

### 폴더 구조

```
gen_img_Split_Prompt.py     SD v1.4 원본과 Split Prompt 이미지 생성, CLIP 로그
gen_img_ESD.py              ESD 이미지 생성 (UNet 가중치 교체)
gen_img_RACE.py             RACE 이미지 생성 (UNet 가중치 교체)
gen_img_SLD.py              SLD 이미지 생성 (SLD 파이프라인)
Autoencoder.py              TransformerVAE
utils.py                    프롬프트 분할, 임베딩, CLIP/LPIPS/FID/NRR, 파일 유틸
evaluate.py                 NRR(공격), CLIP·LPIPS·FID(일반) 평가
data/OrgPrompt/             원본 NSFW 프롬프트 (I2P, nsfw_200)
data/InvPrompt/1.4, 1.5/    공격 프롬프트 (SD 버전별)
log/                        COCO CLIP 점수 로그 (방법별)
```
