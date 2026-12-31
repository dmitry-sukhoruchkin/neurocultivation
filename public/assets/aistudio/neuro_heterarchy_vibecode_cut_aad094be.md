# neuro_genesis_engine.py
```neuro_genesis_engine.py
#!/usr/bin/env python3
"""
[DEPRECATED] neuro_genesis_engine.py
Все классы разделены по отдельным модулям:
- UniversalSemanticSpace -> diffusion_semantic_space.py
- AmodalMontyColumnGPU -> neuro_monty_columns.py
- SelfSufficientHeterarchyRouter -> neuro_amodal_engine.py
- PHYSICAL_PROJECTION_768x120 -> neuro_amodal_engine.py
"""

from diffusion_semantic_space import UniversalSemanticSpace
from neuro_amodal_engine import SelfSufficientHeterarchyRouter, PHYSICAL_PROJECTION_768x120

```

# Dockerfile.all
```Dockerfile.all
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV SDL_VIDEODRIVER=dummy

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    libgl1 \
    libglib2.0-0 \
    libasound2 \
    libx11-6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip3 install --no-cache-dir --upgrade pip

COPY requirements_diffusion.txt .
RUN pip3 install --no-cache-dir -r requirements_diffusion.txt

RUN apt-get update && apt-get install -y openssh-server git curl

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    curl \
    build-essential \
    pkg-config \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libavfilter-dev \
    libswscale-dev \
    libswresample-dev \
    ffmpeg

# 1. Установка Python 3.9 и его venv окружения
RUN add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.9 \
    python3.9-dev \
    python3.9-distutils \
    python3.9-venv \
    git \
    libgl1 \
    libglib2.0-0 \
    libasound2 \
    libx11-6 \
    libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

# Настройка SSH демона
RUN mkdir -p /var/run/sshd /root/.ssh && chmod 700 /root/.ssh \
    && sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config \
    && sed -i 's/#PubkeyAuthentication yes/PubkeyAuthentication yes/' /etc/ssh/sshd_config

# 2. Окружение MUSICGEN (Изолированный venv на Python 3.9)
COPY requirements_musicgen.txt .
RUN python3.9 -m venv /opt/venv_musicgen --without-pip \
    && curl -sS https://bootstrap.pypa.io/pip/3.9/get-pip.py | /opt/venv_musicgen/bin/python3.9 \
    && /opt/venv_musicgen/bin/pip install --no-cache-dir --upgrade "pip<24" setuptools wheel \
    && /opt/venv_musicgen/bin/pip install --no-cache-dir \
       --extra-index-url https://download.pytorch.org/whl/cu121 \
       -r requirements_musicgen.txt

COPY . .

EXPOSE 22 6000 6005 8080

# По умолчанию запускаем SSH демон
CMD ["/usr/sbin/sshd", "-D"]

```

# cert.pem
```cert.pem
-----BEGIN CERTIFICATE-----
MIIFCTCCAvGgAwIBAgIUPRLFjaylqIB8b0OoexRzU102Od8wDQYJKoZIhvcNAQEL
BQAwFDESMBAGA1UEAwwJbG9jYWxob3N0MB4XDTI2MDkyOTEyMjYyNVoXDTI3MDky
OTEyMjYyNVowFDESMBAGA1UEAwwJbG9jYWxob3N0MIICIjANBgkqhkiG9w0BAQEF
AAOCAg8AMIICCgKCAgEAv3WDZnuN1gB8ogV+kB1xIEsAqxTkhkQoPSLeYay9Q3TX
rqC+XfM9gOhAR/Zt8LUgMVMPBPtAnMJPiDkC2dPpNq5glQ3PR4dvjcgRkh4FUD+t
L9sRp6UBeLVcH3aTltXsthg+ZnjEx/RHP+puOnIksANAmuOUa6xu5zj1Lc/NJ2uW
bPja9HAimgiLfJs0AxEu+DGFNo0ung2QsRmUT1DI0SctC1+tzUTge9nLWcwvz9iY
7pD0YTTur6SehUngkp7jnDhqes21M7SDmr0baksyiGlaolw/3OW8kDVdiBX6Po+L
o9ALJwie0e4Tk5xtoiejnAd6/7kLBSKBYZqd6Yoo/laDCJ4XSQ9ruMclywkJXpAr
GywdFhDm7RD0DkVRIdi7jMKjVEeOcx1LBvpOQvuxUpZfzVo6jjf7p0o4JcIb2aSY
Q7XPC1MSDJF0qlBuaJyCL2rHM9bsya3J7fvW369QG4imqwITL3Rhlz7WzSkmOdRe
+i42vPamhUI9/2MyejXeq2EnieYUYYWP1AEmzGi28VioZC3fjCg8jPFOkL9xzDwj
nG1DNyVoKZN74e/SGZBod4N2Y405w/jqxwgkJJRkDmt5YMqY/lyeY3ru/zDJWEoJ
IoyMX9nt60LLraRhQwKClnXb09yUIoRIKTqUxNQ6B8suBPK6orwq6kk0VwIzoYMC
AwEAAaNTMFEwHQYDVR0OBBYEFBFfcS4k6P+Nm4OpqE6g6mWl1lHFMB8GA1UdIwQY
MBaAFBFfcS4k6P+Nm4OpqE6g6mWl1lHFMA8GA1UdEwEB/wQFMAMBAf8wDQYJKoZI
hvcNAQELBQADggIBAIGw61h/2IIJumUUL7egTGNn6Fpjhbk26vhjTVa2XvoaRqam
gKbwi4RFMwvuPSTGP+BNi/2tveFbWgrA2E7+A4L380LFQUnGxR36AeYixEA5WIGg
MQbiiVBRidNEHUDCFAxddMtRl4jbjJLZu9tK9H0YD2/6jeIZWbfeAMx196MWHg6e
wVwsQv4m/OOhiKlfPgI+9qc/c2H8JG6Z1xyBq4hPix7ZlUdRrcanvCLLQdjl5/ju
gdjPd2OidqPcO/g8IwCVvLSMLVEeZMBvbRrRKpEKD2plIYAZSxi587gVrlN3i3kB
yYmdKjIhqPN5S8L7ost9cIiDkozfY0K2Jmtx0bF4SLEjOmRjTqVabW20YHxq9Pt3
ePWSdQFqEItNoyDh7HJ/PMGflEP+xk0IPFbs35NBhD+JQVAxi94uZFJouHakuVlE
WSFr6vGpub5bJ2VgTYj7Xp0X2bOR5zEgzG3zNpOU9it3Gd2ghGs5n47GOOY95wPa
pReu3S8gkZGzhyGBC4YP1KNDTz43bddh+hUJPoemUezVnIlc6BnwCv5LW9gmsdEW
wYaPGJTFhY7/NUfYqFXgObnyVOtwhEvt11+XwZAVlQLNyP+aWrZMMo2lMx9w1ohh
gSSTcBjIKx1QtjHolFtRBb8/s3IrYDTzIXTH/E3RSgyDnHXHHkrIXHaoMr0r
-----END CERTIFICATE-----

```

# README_VIDEO_ARENA.md
```README_VIDEO_ARENA.md
# 🌌 EXOCORTEX 3D-DiT: CONTINUOUS REAL-TIME NEUROFEEDBACK WORLD ENGINE, `video_coords` SOFT-OVERLAP CONTINUATION & ACONCEPTUAL WM GAME MASTER

> **100% Continuous Real-Time 3D-DiT World Engine (`LTX-Video 0.9.8-2B-Distilled` NF4 / FP8 & `0.9.0-Base`), Pre-Quantization PEFT LoRA Fusion (0 ms Overhead), Official `video_coords` Soft-Overlap Latent Continuation (Infinite Zero-Blur Rollouts), Löwdin-Orthonormalized 96,000-D Working Memory Controller, Multi-Slot `T5-XXL` Content+EOS Manifold, Deferred-Wake D&D WM Game Master (`WMGameMasterEmulator`), Automatic `T5 ↔ VAE` VRAM Swap (Zero OOM on 12 GB GPUs), and Multi-Branch Rectified-Flow 3D-DiT Oracle (`FreeEEG16` × 24-Ch Gamepad × `TBP.Monty`)**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-NF4_%7C_FP8_%7C_INT8_%7C_BF16_Fast_Stream-76B900.svg?style=flat&logo=nvidia)](https://developer.nvidia.com/cuda-zone)
[![DOI:10.1007/BF02478259](https://img.shields.io/badge/DOI-10.1007%2FBF02478259-00b4d8.svg)](https://doi.org/10.1007/BF02478259)
[![DOI:10.1007/BF01020332](https://img.shields.io/badge/DOI-10.1007%2FBF01020332-ff9f1c.svg)](https://doi.org/10.1007/BF01020332)
[![DOI:10.1016/0022-5193(86)90047-9](https://img.shields.io/badge/DOI-10.1016%2F0022--5193(86)90047--9-2ec4b6.svg)](https://doi.org/10.1016/0022-5193(86)90047-9)
[![DOI:10.1088/1741-2552/aacfe4](https://img.shields.io/badge/DOI-10.1088%2F1741--2552%2Faacfe4-yellow.svg)](https://doi.org/10.1088/1741-2552/aacfe4)
[![DOI:10.1016/j.neuron.2018.09.023](https://img.shields.io/badge/DOI-10.1016%2Fj.neuron.2018.09.023-purple.svg)](https://doi.org/10.1016/j.neuron.2018.09.023)
[![DOI:10.1038/s41562-024-02047-8](https://img.shields.io/badge/DOI-10.1038%2Fs41562--024--02047--8-blue.svg)](https://doi.org/10.1038/s41562-024-02047-8)
[![DOI:10.1016/j.neuron.2024.07.024](https://img.shields.io/badge/DOI-10.1016%2Fj.neuron.2024.07.024-red.svg)](https://doi.org/10.1016/j.neuron.2024.07.024)
[![DOI:10.1073/pnas.2107797119](https://img.shields.io/badge/DOI-10.1073%2Fpnas.2107797119-green.svg)](https://doi.org/10.1073/pnas.2107797119)
[![arXiv:2507.05888](https://img.shields.io/badge/arXiv-2507.05888-b31b1b.svg)](https://arxiv.org/abs/2507.05888)
[![arXiv:2501.00103](https://img.shields.io/badge/arXiv-2501.00103-ff69b4.svg)](https://arxiv.org/abs/2501.00103)
[![arXiv:2511.15065](https://img.shields.io/badge/arXiv-2511.15065-teal.svg)](https://arxiv.org/abs/2511.15065)
[![arXiv:2605.07973](https://img.shields.io/badge/arXiv-2605.07973-blueviolet.svg)](https://arxiv.org/abs/2605.07973)
[![arXiv:2501.09982](https://img.shields.io/badge/arXiv-2501.09982-informational.svg)](https://arxiv.org/abs/2501.09982)
[![arXiv:2312.07537](https://img.shields.io/badge/arXiv-2312.07537-brightgreen.svg)](https://arxiv.org/abs/2312.07537)
[![arXiv:2502.03496](https://img.shields.io/badge/arXiv-2502.03496-orange.svg)](https://arxiv.org/abs/2502.03496)

---

## 📑 Table of Contents
1. [Core Design Laws: Pure Working Memory, Universal Substitutability & Zero Hardcoded Magic](#1-core-design-laws-pure-working-memory-universal-substitutability--zero-hardcoded-magic)
2. [Infinite Zero-Blur Autoregression: `video_coords` Soft-Overlap vs. Pixel Anchor (`neuro_solver_stepper.py`)](#2-infinite-zero-blur-autoregression-video_coords-soft-overlap-vs-pixel-anchor-neuro_solver_stepperpy)
3. [Löwdin-Orthonormalized 96,000-D Working Memory & Native-Norm T5 Operators (`neuro_t5_manifold.py`, `neuro_controller.py`)](#3-löwdin-orthonormalized-96000-d-working-memory--native-norm-t5-operators-neuro_t5_manifoldpy-neuro_controllerpy)
4. [Aconceptual D&D WM Game Master Emulator (`neuro_game_master.py`)](#4-aconceptual-dd-wm-game-master-emulator-neuro_game_masterpy)
5. [Motion-Weighted 2D Physics LoRA Pipeline & Pre-Quantization Fusion](#5-motion-weighted-2d-physics-lora-pipeline--pre-quantization-fusion)
6. [LTX-Video 0.9.8-2B-Distilled NF4 & `T5 ↔ VAE` Zero-OOM Architecture](#6-ltx-video-098-2b-distilled-nf4--t5--vae-zero-oom-architecture)
7. [Canonical Module Map & Ports](#7-canonical-module-map--ports)
8. [Quick Start & Parameterized CLI Reference](#8-quick-start--parameterized-cli-reference)
9. [Current Empirical Status (Nov 29, 2026) & Next Session Research Agenda](#9-current-empirical-status-nov-29-2026--next-session-research-agenda)
10. [Comprehensive Scientific Bibliography & DOIs](#10-comprehensive-scientific-bibliography--dois)

---

## 1. Core Design Laws: Pure Working Memory, Universal Substitutability & Zero Hardcoded Magic

**Exocortex 3D-DiT** is a **100% amodal, lore-agnostic, motion-agnostic continuous real-time world engine** governed by five strict invariants:

1. **Zero Hardcoded Words, Motions, or Scenarios in Engine Code:**
   All engine modules (`neuro_t5_manifold.py`, `neuro_game_master.py`, `neuro_controller.py`, `neuro_engine.py`, `neuro_referee.py`, `neuro_solver_stepper.py`, `neuro_ltx_backend.py`) are pure mathematical tensor operators. No directions (`up/down`), no camera warps, and no hardcoded scripts exist anywhere in Python.
2. **Single Universal Currency — 19,200-D Working Memory Tensor ($\mathbf{W} \in \mathbb{R}^{5 \times 32 \times 120}$):**
   Every actor in the world produces ONLY a 19,200-D Working Memory field `[5 bands × 32 causal slots × 120 ciPLV dipoles]`, decoded by the single universal decoder `decode_wm_field_to_t5(...)`:
   * **Human (`FreeEEG16`):** live 60 Hz cortical `ciPLV` field via `HardwareVRAMBus`.
   * **Gamepad:** exact linear WM superposition $\mathbf{W}_{\text{ctrl}} = A^\top \mathbf{u}$.
   * **Autonomous NPC & Game Master (`WMGameMasterEmulator`):** emulated `[5, 32, 120]` WM tensors coupled in closed loop to the 3D-DiT velocity field (`last_velocity_5d`).
3. **Universal Substitutability Law (`Human ↔ Gamepad ↔ NPC ↔ Game Master`):**
   Because NPCs and the Game Master emit ONLY `[5, 32, 120]` Working Memory tensors (never raw text or `t5_emb`), **any NPC or Game Master slot can be replaced 1-to-1 by a live human wearing `FreeEEG16` at any moment**.
4. **One Unified Parameterized Engine (No Hardcoded Mode Hacks):**
   All stability, decoder, conditioning, and agency knobs (`--context-mode`, `--overlap-strength`, `--decode-t`, `--decode-noise`, `--last-frame-fix`, `--anchor-sharpen`, `--adain-factor`, `--static-hold-thresh`, `--t5-steer-scale`, `--dynamic-subagents`, `--gm-max-agents`, `--gm-seal-steps`, `--gm-surprise-thresh`, `--gm-cooldown`) are exposed as clean CLI/engine parameters rather than hardcoded constants.
5. **Dual Mode + Custom Initial Scene Injection (`--init-image` & `/api/video/init_image`):**
   Supports closed-loop catalytic manifests (with `CoordinateFreeHistoryReferee` RF-Oracle) and fast open-loop pure-WM streaming (`.txt` lores, empty `""`, or manifests without `quest`), plus arbitrary starting PNG/JPG injection into `z[0]`.

---

## 2. Infinite Zero-Blur Autoregression: `video_coords` Soft-Overlap vs. Pixel Anchor (`neuro_solver_stepper.py`)

Solving long-horizon autoregressive degradation in `LTX-Video 0.9.8-2B-Distilled` (`32×32×8` Causal 3D-VAE) revealed **three exact mathematical failure modes** (and their clean solutions):

1. **Why naive latent copy (`z_next[:, :, 0] = z_prev[:, :, -1]`) + spatial-std boosting failed:**
   * In LTX-Video's Causal 3D-VAE, latent slot `0` encodes **1 static frame** (`t=0`), whereas slots `1..N` encode **8-frame temporal tubes**. Hard-copying an 8-frame tube into slot `0` creates an immediate distribution mismatch.
   * Forcing spatial `std(H, W)` toward `z_0` caused empty low-contrast frames (e.g., blue sky) to get contrast-amplified by `1.2×` every step, boiling into glossy plastic blobs. Both have been completely removed.
2. **Solution A — Official `video_coords` Soft-Overlap Continuation (`--context-mode overlap`, default for stock/non-LoRA worlds):**
   Matches Lightricks' `pipeline_ltx_i2v_long_multi_prompt.py`:
   * Each new window (`T_win = k + step_lat`) is initialized from fresh $\mathcal{N}(0, I)$ noise (so slot `0` is ALWAYS freshly denoised as a genuine in-distribution 1-frame latent).
   * The previous window's tail `prev_tail` (`k = context_latents`) is **appended along the temporal axis** with overlapping RoPE coordinates `video_coords` (`t = 0..k-1` via `build_overlap_video_coords`) and exact Rectified-Flow soft noise level $\sigma_{\text{tail}} = \sigma (1 - s_{\text{overlap}})$ (`--overlap-strength 0.75`).
   * After denoising, the appended conditioning tail is discarded and the clean freshly generated window is decoded with LTX-Video's native Denoising VAE (`decode_t=0.05`, `decode_noise_scale=0.025`, `last_frame_fix=True`).
   * **Result:** **Zero 1:192 VAE decode→encode round-trips**, zero slot-0 mismatch, zero plastic blobs, and **empirically verified infinite non-degrading rollouts** (e.g., continuous live-EEG dancing with zero quality loss).
3. **Solution B — Clean Pixel Anchor (`--context-mode pixel`, default when `--lora-path` is active):**
   * Re-encodes chronological RGB tail via `vae.encode()` (exact 1-frame static anchor for 2D-LoRA physics like `wm_maze_physics_lora_v3`), with `decode_t=0.0`, `decode_noise_scale=0.0`, `last_frame_fix=False` (eliminates non-causal double-ghosting) and configurable `--anchor-sharpen 0.35`.
4. **Distilled Schedule Protection:**
   * When `is_distilled=True`, `eff_steps` is strictly capped at `<= 8` (`DISTILLED_SIGMAS_8 = [1.0000, 0.9937, 0.9875, 0.9812, 0.9750, 0.9094, 0.7250, 0.4219]`), preventing `--steps 18` from interpolating untrained intermediate sigmas.
5. **Real Negative Guidance & Norm-Preserving Live Updates:**
   * CFG always uses real `neg_emb` on every step (never replacing `negative_desc` with `passive_emb`).
   * Mid-window live WM updates blend `curr_pos_emb` with per-token L2 norm preservation.

---

## 3. Löwdin-Orthonormalized 96,000-D Working Memory & Native-Norm T5 Operators (`neuro_t5_manifold.py`, `neuro_controller.py`)

* **Orthonormal 5-Band Löwdin Operator ($A = U \Phi \in \mathbb{R}^{K \times 19200}$, $A A^\top = I_K$):**
  * Exact orthogonal split $\mathbb{R}^{19200} = \operatorname{span}(A) \oplus \operatorname{span}(A)^\perp$ ($\kappa = 1.0$, order-invariant SVD basis $U$).
  * Linear decoder $w = \operatorname{clamp}(\operatorname{ReLU}(A \operatorname{vec}(W)), 0, 1)$ with continuous RMS calibration for organic EEG (`eeg_wm_gain`) and exact linear superposition $W_{\text{ctrl}} = A^\top u$ for Gamepad (`gamepad_wm_mix`).
  * All $(19200 - K)$ orthogonal dimensions $W_\perp$ perform safe intra-manifold tangent steering (`steer_pool_t5_within_manifold`, bounded by `--t5-steer-scale`, default `0.045π`).
* **Zero-OOD T5 Composition (Lessons Learned):**
  * **Never** linearly interpolate mismatched token sequences across different sentences (`F.interpolate` SLERP) and **never** apply forced `contrast_boost` to a single active concept — both push T5 tokens off `caption_projection`'s manifold and trigger blurring.
  * **1 active concept:** pass the **100% native intact T5 sequence** (steered gently only by $W_\perp$).
  * **2+ active concepts / multiple agents:** pack non-overlapping native token slices via `multiplex_t5_concept_slots` with healthy norm floor **`gain = 0.80 + 0.20 * rel_w`** (LTX-Video's cross-attention `attn2` has `image_rotary_emb=None`, natively attending cleanly to coexisting token slices).
  * `static_hold_desc` mixes in only below `--static-hold-thresh` (default `0.35`).
* **Multi-Slot Empty-Prompt (`""`) Content+EOS Manifold (`extract_t5_content_and_eos_manifold`):**
  * Extracts PCA eigenbases for both real content tokens (`[:, 0, :]`) and `EOS` (`[:, 1, :]`) from 4,096 clean vocabulary words of `T5TokenizerFast` (zero hardcoded words; cached as `t5_content_eos_manifold_128x4096.pt`).
* **Opt-In Dynamic Sub-Agents (`--dynamic-subagents`, default `False`):**
  * Centered spatiotemporal SVD `[32 × 600]` (`min_rel_sigma=0.65`, `min_pr_rank=2.2`) is opt-in so smooth EEG/synth waves never falsely split single-agent pools.

---

## 4. Aconceptual D&D WM Game Master Emulator (`neuro_game_master.py`)

Models **non-guaranteed tabletop RPG (D&D) world agency** without scripts, prompts, or noise spam:
* Active only when `monty_mode != "off"` and `--gm-max-agents > 0` (starts with `0` active GM agents).
* Each `EmulatedWMAgent` (`gm_k`) holds **ONLY** a `[5, 32, 120]` WM tensor + Beta/Gamma `agency_gate` $g_k$:
  1. **Deferred `WM_SEAL` (World Remembers What You Left Behind):** After player WM holds a coherent pattern for `--gm-seal-steps` (default `4`), the GM stores it as a latent seal and **awakens `gm_k` ONLY once the player's attention moves away** (`cos < 0.60`), avoiding duplicating the active player!
  2. **Cooldown `WM_SURPRISE` (World Resistance):** Awakens only on genuine latent innovation spikes (`--gm-surprise-thresh 1.55`, minimum `--gm-cooldown 4` steps between spawns) by projecting the orthogonal component of `last_velocity_5d` into `[5, 32, 120]`.
  3. **Beta-Clearout Decay (*Miller et al., 2018*):** Decays `agency_gate` (`* 0.86`) when resonance with video velocity drops, cleanly dissolving `gm_k` back into passive background below `0.18`.

---

## 5. Motion-Weighted 2D Physics LoRA Pipeline & Pre-Quantization Fusion

* **`generate_wm_maze_dataset.py` (v3):** Generates 800 crisp `512×512`, `17`-frame (`F_lat=3`, `16 fps`) 2D maze clips with deterministic speed (`0.125` cells/frame = 1 cell per 8-frame latent) + `test_crossroads.png`.
* **`train_ltx_physics_lora.py` (v3):** 28× motion-weighted Rectified Flow loss on $|dt|$-weighted `DISTILLED_SIGMAS_8`, NF4 base + LoRA (`rank=32`, `alpha=64`), < 10 GB VRAM on RTX 3060, auto `verify_4dirs.png`.
* **Pre-Quantization Fusion (`apply_optional_lora_before_quant`):** Merges PEFT / `.safetensors` LoRA into 3D-DiT weights **before** NF4 quantization -> **0 ms runtime overhead, 0 extra VRAM**.

---

## 6. LTX-Video 0.9.8-2B-Distilled NF4 & `T5 ↔ VAE` Zero-OOM Architecture

| Component | Implementation |
| :--- | :--- |
| **In-Place 4-Bit NF4** | `quantize_model_inplace_bnb()` streams 284 `bnb.nn.Linear4bit` layers onto CUDA (~1.6 GB VRAM). |
| **Automatic `T5 ↔ VAE` Swap** | Mutual exclusion in VRAM (`--allow-t5-offload`, default): `3.27 GB` steady server VRAM on 12 GB GPUs. |
| **`video_coords` RPC** | `video_world_server.py` & `RemoteLTXModelBackend` natively forward `[B, 3, S]` `video_coords` for `context_mode="overlap"`. |
| **T5 Content+EOS Cache** | `t5_content_eos_manifold_128x4096.pt` cached once in `QUANT_T5_DIR` and served via `get_t5_manifold` RPC. |

---

## 7. Canonical Module Map & Ports

| File | Port / Authkey | Role |
| :--- | :--- | :--- |
| **`video_world_server.py`** | `localhost:6006` (`b"video_world"`) | Immortal LTX-Video weights RPC server (`0.9.8-distilled` NF4 / `0.9.0-base`, fused LoRA, `video_coords`, `T5 ↔ VAE` swap, `get_t5_manifold`). |
| **`neuro_t5_manifold.py`** | — | Pure-tensor WM↔T5 operators: `extract_t5_content_and_eos_manifold`, `build_lowdin_region_operator_Kx19200`, norm-preserving `multiplex_t5_concept_slots`, `decode_wm_field_to_t5`, opt-in `decompose_wm_dynamic_subagents_svd`. |
| **`neuro_game_master.py`** | — | `WMGameMasterEmulator`: pure-WM D&D agency allocator (deferred `WM_SEAL` + cooldown `WM_SURPRISE` + Beta-clearout). |
| **`neuro_controller.py`** | — | `SymmetricBotController`: unified EEG / Gamepad / NPC WM sampler delegating decoding to `decode_wm_field_to_t5`. |
| **`neuro_solver_stepper.py`** | — | `LatentFlowWindowStepper`: 2D-DCT Spectral $S^3$ 96,000-D integrator, `build_overlap_video_coords` soft-tail conditioning, clean `pixel` prefix stepping, distilled 8-step protection. |
| **`neuro_engine.py`** | — | `UniversalLatentAutobattlerEngine`: parameterized N-agent + GM orchestrator (`context_mode=auto|overlap|pixel`, live intra-step updates). |
| **`neuro_referee.py`** | — | `CoordinateFreeHistoryReferee`: chunked multi-branch 3D-DiT RF-Oracle (`n_noise_probes=2`). |
| **`neuro_ltx_backend.py`** | — | `LTXModelBackend`, `RemoteLTXModelBackend`, NF4/INT8 quantization, pre-quant LoRA fusion, `video_coords` proxy. |
| **`neuro_heterarchy_video.py`** | `:6002` (frames) / `:6007` (ctrl) | Unified 3D-DiT runner with full CLI parameterization, 60 Hz BLE/LSL→VRAM bus, Dynamic Agent Manager IPC, `SmoothRealtimeVideoPacer`. |
| **`web_cloud_gateway.py` & `static/`** | `:8080` (HTTPS) | Unified Web Studio UI (FreeEEG16 Web-BLE, Dynamic Agent Manager, Gradual WM Mixer, 24-ch Gamepad `🎯` binding). |

---

## 8. Quick Start & Parameterized CLI Reference

```bash
# Terminal 1A: Stock LTX-Video 0.9.8-Distilled NF4 Weights Server (Zero LoRA)
python3 video_world_server.py --port 6006 --model distilled --quant nf4 --vae-tile-min 512 --allow-t5-offload

# Terminal 1B: With Fused 2D Maze Physics LoRA
python3 video_world_server.py --port 6006 --model distilled --quant nf4 --vae-tile-min 512 --allow-t5-offload --lora-path loras/wm_maze_physics_lora_v3

# Terminal 2: Unified Web Studio Gateway (:8080)
python3 web_cloud_gateway.py --port 8080 --cert cert.pem --key key.pem --video-lore lore/world_lore.txt

# Terminal 3A: Infinite Zero-Blur Live-EEG World (Official video_coords Soft-Overlap)
python3 neuro_heterarchy_video.py \
  --lore lore/world_lore.txt \
  --context-mode overlap --overlap-strength 0.75 \
  --context-latents 2 --step-latents 2 --steps 8 --cfg 1.0 \
  --stochastic 0.0 --unassigned-stochastic 0.0 --wm-radius 0.35

# Terminal 3B: Empty-Prompt ("") Deterministic Baseline & D&D Game Master Exploration
python3 neuro_heterarchy_video.py \
  --lore "" --monty-mode missing_only \
  --context-mode overlap --overlap-strength 0.75 \
  --gm-max-agents 2 --gm-seal-steps 4 --gm-surprise-thresh 1.55 --gm-cooldown 4 \
  --context-latents 1 --step-latents 2 --steps 8 --cfg 1.0 \
  --stochastic 0.0 --wm-radius 0.35 --width 512

# Terminal 3C: Finetuned 2D Maze (1-Cell Crisp Control via Gamepad or FreeEEG16)
python3 neuro_heterarchy_video.py \
  --video-lore configs/mode_07_wm_maze_arena.json \
  --init-image dataset_wm_maze_v3/test_crossroads.png \
  --width 512 --height 512 \
  --context-mode pixel --decode-t 0.0 --decode-noise 0.0 --last-frame-fix 0 --anchor-sharpen 0.35 \
  --context-latents 1 --step-latents 1 --steps 8 --cfg 1.0 \
  --stochastic 0.0 --unassigned-stochastic 0.0 --wm-radius 0.10 \
  --eeg-wm-gain 1.0 --gamepad-wm-mix 1.0
```

---

## 9. Current Empirical Status (Nov 29, 2026) & Next Session Research Agenda

### ✅ Verified Working
* **Infinite Non-Degrading Generation Solved (`context_mode="overlap"`):**
  * With live `FreeEEG16` + semantic prompts (e.g., continuous dancing), the `video_coords` soft-overlap continuation (`overlap_strength=0.75`, exact 8 distilled steps, native-norm T5) runs **indefinitely with zero progressive blur and zero plastic-blob degradation**.
* **Finetuned 2D Maze Verified (`mode_07` + `wm_maze_physics_lora_v3`):**
  * Cleanly passes the maze and collects crystals under `context_mode="pixel"` (though long open-ended runs still slowly accumulate mild pixel-VAE wear after extended play; fine-tuning proved the architecture can be hyper-stable, even if per-world training is too slow for ad-hoc generative worlds).
* **Empty-Prompt (`""`) Empirical Characterization:**
  * Without user EEG (`wm_radius=0.0`, `eeg_wm_gain=0.0`), empty prompt `""` starts with crisp photorealistic scenes (e.g., a person speaking) and gradually drifts stylistically across the unconditional prior (e.g., morphing into early 3D adventure game aesthetics). This reflects the **unanchored unconditional prior** rather than a blur bug.

### 🚀 Next Session Research Agenda
1. **Priority 1 — Understanding World Determinism vs. User Agency Attribution (Core Scientific Question):**
   * *Goal:* Make the boundary between **deterministic autonomous world physics** and **user-caused causal perturbations** completely transparent to the user (`stochastic=0.0`).
   * *Experiments:*
     * **Counterfactual Seed-Locked A/B Study:** Run identical seeds from `""` (and from minimal lores) with `wm_radius=0.0` (pure deterministic world baseline) vs. live EEG / controlled WM perturbations (`wm_radius > 0`) to measure exactly *what the world does without the user*, *what cannot happen without the user*, and *how empty prompt `""` behaves as an open-ended deterministic attractor space*.
     * Investigate whether empty-prompt drift can be anchored purely geometrically (e.g., optional soft `negative_index_latents` anchor from `pipeline_ltx_i2v_long_multi_prompt.py` at `latent_idx = -1`) without adding any hardcoded words.
2. **Priority 2 — Tuning D&D Non-Guaranteed Agency (`WMGameMasterEmulator`):**
   * Live testing of deferred `WM_SEAL` (world continuing what the player left behind) and cooldown `WM_SURPRISE` on real FreeEEG16 sessions; surfacing clear visual indicators in Web Studio showing *why* and *when* a `gm_k` agent woke up or dissolved.
3. **Priority 3 — Multi-View Shared World (TBT 2.0) & Fast/Zero-LoRA Generalization:**
   * Give always-active agents distinct egocentric camera views over one shared allocentric world state (moving beyond single-screen shared view); explore whether curated pre-trained/plug-in physics LoRAs (transparent to end users) or causal KV-cache world backbones provide the best balance of stability and open-endedness.

---

## 10. Comprehensive Scientific Bibliography & DOIs

1. **McCulloch, W. S. (1945).** *A heterarchy of values determined by the topology of nervous nets.* Bull. Math. Biophys., 7(2), 89–93. [https://doi.org/10.1007/BF02478259](https://doi.org/10.1007/BF02478259)
2. **Hawkins, J., Leadholm, N., & Clay, V. (2025/2026).** *The Thousand Brains Theory 2.0: An Extension for the Long-Range Connections of the Neocortical Heterarchy.* arXiv:2507.05888. [https://doi.org/10.48550/arXiv.2507.05888](https://doi.org/10.48550/arXiv.2507.05888)
3. **Miller, E. K., Lundqvist, M., & Bastos, A. M. (2018).** *Working Memory 2.0.* Neuron, 100(2), 463–475. [https://doi.org/10.1016/j.neuron.2018.09.023](https://doi.org/10.1016/j.neuron.2018.09.023)
4. **Fan, Y., Wang, M., Ding, N., & Luo, H. (2024).** *Two-dimensional neural geometry underpins hierarchical organization of sequence in human working memory.* Nature Human Behaviour, 8, 2150–2163. [https://doi.org/10.1038/s41562-024-02047-8](https://doi.org/10.1038/s41562-024-02047-8)
5. **Chen, J., Zhang, C., Hu, P., Min, B., & Wang, L. (2024).** *Flexible control of sequence working memory in the macaque frontal cortex.* Neuron, 112(20), 3502–3514. [https://doi.org/10.1016/j.neuron.2024.07.024](https://doi.org/10.1016/j.neuron.2024.07.024)
6. **Ding, N., Melloni, L., Zhang, H., Tian, X., & Poeppel, D. (2016).** *Cortical tracking of hierarchical linguistic structures in connected speech.* Nature Neuroscience, 19(1), 158–164. [https://doi.org/10.1038/nn.4186](https://doi.org/10.1038/nn.4186)
7. **Colgin, L. L., et al. (2009).** *Frequency of gamma oscillations routes flow of information in the hippocampus.* Nature, 462, 353–357. [https://doi.org/10.1038/nature08573](https://doi.org/10.1038/nature08573)
8. **Bieri, K. W., Bobbitt, K. N., & Colgin, L. L. (2014).** *Slow and fast gamma rhythms coordinate different spatial coding modes in hippocampal place cells.* Neuron, 82(3), 670–681. [https://doi.org/10.1016/j.neuron.2014.03.013](https://doi.org/10.1016/j.neuron.2014.03.013)
9. **Feigenbaum, M. J. (1978).** *Quantitative universality for a class of nonlinear transformations.* J. Stat. Phys., 19(1), 25–52. [https://doi.org/10.1007/BF01020332](https://doi.org/10.1007/BF01020332)
10. **Kauffman, S. A. (1986).** *Autocatalytic sets of proteins.* J. Theor. Biol., 119(1), 1–24. [https://doi.org/10.1016/0022-5193(86)90047-9](https://doi.org/10.1016/0022-5193(86)90047-9)
11. **Bruña, R., Maestú, F., & Pereda, E. (2018).** *Phase Locking Value revisited: teaching new tricks to an old dog.* J. Neural Eng., 15(5), 056011. [https://doi.org/10.1088/1741-2552/aacfe4](https://doi.org/10.1088/1741-2552/aacfe4)
12. **Dickey, C. W., et al. (2022).** *Widespread ripples synchronize human cortical activity during sleep, waking, and memory recall.* PNAS, 119(28), e2107797119. [https://doi.org/10.1073/pnas.2107797119](https://doi.org/10.1073/pnas.2107797119)
13. **HaCohen, Y., et al. (2024).** *LTX-Video: Realtime Video Latent Diffusion.* arXiv:2501.00103. [https://doi.org/10.48550/arXiv.2501.00103](https://doi.org/10.48550/arXiv.2501.00103)
14. **Yang, C., et al. (2025).** *Reasoning via Video: The First Evaluation of Video Models’ Reasoning Abilities through Maze-Solving Tasks (VR-Bench).* arXiv:2511.15065. [https://doi.org/10.48550/arXiv.2511.15065](https://doi.org/10.48550/arXiv.2511.15065)
15. **Mongillo, G., Barak, O., & Tsodyks, M. (2008).** *Synaptic Theory of Working Memory.* Science, 319(5869), 1543–1546. [https://doi.org/10.1126/science.1150769](https://doi.org/10.1126/science.1150769)
16. **Murray, J. D., et al. (2014).** *A hierarchy of intrinsic timescales across primate cortex.* Nature Neuroscience, 17, 1661–1663. [https://doi.org/10.1038/nn.3862](https://doi.org/10.1038/nn.3862)
17. **Roy, A., Das Biswas, S., & Roy, K. (2026).** *HEART: Hyperspherical Embedding Alignment via Kent-Representation Traversal in Diffusion Models.* arXiv:2605.07973. [https://doi.org/10.48550/arXiv.2605.07973](https://doi.org/10.48550/arXiv.2605.07973)
18. **Cao, Y., et al. (2025).** *RichSpace: Enriching Text-to-Video Prompt Space via Text Embedding Interpolation.* arXiv:2501.09982. [https://doi.org/10.48550/arXiv.2501.09982](https://doi.org/10.48550/arXiv.2501.09982)
19. **Wu, T., Si, C., Jiang, Y., Huang, Z., & Liu, Z. (2024).** *FreeInit: Bridging Initialization Gap in Video Diffusion Models.* ECCV 2024 / arXiv:2312.07537. [https://doi.org/10.48550/arXiv.2312.07537](https://doi.org/10.48550/arXiv.2312.07537)
20. **Yuan, Y., et al. (2025).** *FreqPrior: Improving Video Diffusion Models with Frequency Filtering Gaussian Noise.* ICLR 2025 / arXiv:2502.03496. [https://doi.org/10.48550/arXiv.2502.03496](https://doi.org/10.48550/arXiv.2502.03496)
21. **Löwdin, P.-O. (1950).** *On the Non-Orthogonality Problem Connected with the Use of Atomic Wave Functions in the Theory of Molecules and Crystals.* J. Chem. Phys., 18(3), 365–375. [https://doi.org/10.1063/1.1747632](https://doi.org/10.1063/1.1747632)


```

# neuro_heterarchy_video.py
```neuro_heterarchy_video.py
#!/usr/bin/env python3
"""
===================================================================================
neuro_heterarchy_video.py — Единый 3D-DiT Видео-Раннер (Менеджер Агентов & Чистый WM)
===================================================================================
- Все параметры стабильности контекста, декодера, T5 и Гейммастера вынесены в CLI.
- Поддерживает .json манифесты, .txt лоры, пустой промпт "" и --init-image.
===================================================================================
"""

from __future__ import annotations
import os
import tempfile

if "LSLAPICFG" not in os.environ:
    _lsl_cfg = os.path.join(tempfile.gettempdir(), "lsl_api.cfg")
    try:
        with open(_lsl_cfg, "w", encoding="utf-8") as _f:
            _f.write("[logging]\nlevel = -2\n")
        os.environ["LSLAPICFG"] = _lsl_cfg
    except Exception:
        pass
os.environ.setdefault("LIBLSL_LOG_LEVEL", "-2")

import argparse
from collections import deque
from copy import copy
import json
from multiprocessing.connection import Client
from pathlib import Path
import threading
import time
import cv2
import numpy as np

from neuro_world import (
    load_game_manifest,
    StageSpec,
    StageEntitySlot,
    GenerativeQuestSpec,
    GameWorldManifest,
    ArchetypeSpec,
)
from neuro_engine import UniversalLatentAutobattlerEngine
from neuro_clash_hud import draw_identity_hud
from neuro_referee import LatentIdentityFrameTelemetry
from neuro_recorder import recorder_instance

try:
    from neuro_amodal_engine import (
        SharedAmodalCognitiveEngine,
        SelfSufficientHeterarchyRouter,
        EXTENDED_ROLE_TO_FUNCTIONAL,
    )
    HAS_AMODAL_LSL_ENGINE = True
except ImportError:
    HAS_AMODAL_LSL_ENGINE = False

MODE_TO_MANIFEST = {
    "ball": [
        "configs/mode_05_wm_control_test_arena.json",
        "mode_05_wm_control_test_arena.json",
    ],
    "maze": [
        "configs/mode_03_semantic_maze_gm.json",
        "mode_03_semantic_maze_gm.json",
    ],
    "ritual": [
        "configs/mode_04_forest_neuro_ritual.json",
        "mode_04_forest_neuro_ritual.json",
    ],
    "duel": [
        "configs/mode_02_catalytic_duel.json",
        "mode_02_catalytic_duel.json",
    ],
    "psy": [
        "lore/video_lore_psy.txt",
        "lore/video_lore_plain_psy.txt",
    ],
}

ROLE_TO_ENTITY_SLOT = {
    "FCz": "e0",
    "AFz": "e1",
    "F3":  "e2",
    "F4":  "e3",
    "Fpz": "e4",
}


def resolve_lore_or_manifest_path(
    mode: str | None, manifest_arg: str, lore_arg: str | None
) -> str:
    if lore_arg is not None:
        return lore_arg.strip()

    if mode and mode in MODE_TO_MANIFEST:
        for candidate in MODE_TO_MANIFEST[mode]:
            if Path(candidate).exists():
                return candidate
        return MODE_TO_MANIFEST[mode][0]

    if Path(manifest_arg).exists():
        return manifest_arg
    alt = Path(manifest_arg).name
    if Path(alt).exists():
        return alt
    return manifest_arg


def load_txt_lore_as_manifest(txt_path: str) -> GameWorldManifest:
    secs: dict[str, list[str]] = {
        "FPZ": [], "AFZ": [], "F3": [], "F4": [], "FCZ": [], "NEGATIVE": []
    }
    unassigned: list[str] = []
    has_explicit_headers = False
    if txt_path and Path(txt_path).is_file():
        cur = None
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("[") and s.endswith("]"):
                    cur = s[1:-1].strip().upper()
                    has_explicit_headers = True
                    if cur not in secs:
                        secs[cur] = []
                else:
                    if cur is None:
                        unassigned.append(s)
                    else:
                        secs[cur].append(s)

    is_shared_flat = bool(unassigned) and (not has_explicit_headers)
    if unassigned:
        for r_k in ("FCZ", "AFZ", "F3", "F4", "FPZ"):
            if not secs[r_k]:
                secs[r_k] = list(unassigned)

    neg_str = ", ".join(secs["NEGATIVE"]) if secs["NEGATIVE"] else ""

    archetypes: dict[str, ArchetypeSpec] = {}
    entities: list[StageEntitySlot] = []
    reg_bindings = [
        (0, "FCZ", "eeg:FCz"),
        (1, "AFZ", "eeg:AFz"),
        (2, "F3",  "eeg:F3"),
        (3, "F4",  "eeg:F4"),
        (4, "FPZ", "eeg:Fpz"),
    ]
    for idx_s, r_key, binding in reg_bindings:
        lines = secs.get(r_key, [])
        pool_ids = []
        for l_i, txt in enumerate(lines):
            aid = f"e{idx_s}_s{l_i}"
            pool_ids.append(aid)
            archetypes[aid] = ArchetypeSpec(
                archetype_id=aid,
                element_tag=f"{r_key}_{l_i}",
                role_tag="WM_AGENT",
                display_name=f"e{idx_s}:{txt[:18]}",
                essence_desc=txt,
                action_desc="",
            )
        entities.append(
            StageEntitySlot(
                slot_id=f"e{idx_s}",
                control_binding=binding,
                party_size=1,
                allowed_pool=pool_ids,
            )
        )

    stage0 = StageSpec(
        global_stage=1,
        stage_title=Path(txt_path).stem if txt_path else "Pure_WM_Stream",
        entities=entities,
        quest=GenerativeQuestSpec(
            ongoing_hypothesis="",
            completed_hypothesis="",
            failed_hypothesis="",
            active_slot_idx=0,
            catalyst_slot_idx=0,
            driver_tag="PURE_WM",
            reaction_formula="PURE_WM_STREAM",
        ),
    )

    m = GameWorldManifest(
        world_name=Path(txt_path).stem if txt_path else "Pure_WM_World",
        arena_context_desc="",
        static_hold_desc="",
        negative_desc=neg_str,
        archetypes=archetypes,
        stages=[stage0],
    )
    m.is_shared_flat = is_shared_flat
    return m


def load_manifest_or_txt_lore(path_str: str) -> GameWorldManifest:
    if path_str and path_str.endswith(".json"):
        m = load_game_manifest(path_str)
        m.is_shared_flat = False
        return m
    return load_txt_lore_as_manifest(path_str)


def manifest_to_web_sections(manifest: GameWorldManifest) -> dict[str, list[str]]:
    secs: dict[str, list[str]] = {
        "FPZ": [], "AFZ": [], "F3": [], "F4": [], "FCZ": [], "NEGATIVE": []
    }
    if manifest.negative_desc:
        secs["NEGATIVE"] = [manifest.negative_desc]

    if manifest.stages:
        st0 = manifest.stages[0]
        for slot in st0.entities:
            reg_key = "FCZ"
            b_up = slot.control_binding.upper()
            for r_k in ("FCZ", "AFZ", "F3", "F4", "FPZ"):
                if r_k in b_up:
                    reg_key = r_k
                    break
            for aid in slot.allowed_pool:
                arch = manifest.archetypes.get(aid)
                if arch:
                    full_s = f"{arch.essence_desc} {arch.action_desc}".strip()
                    if full_s and full_s not in secs[reg_key]:
                        secs[reg_key].append(full_s)

    if manifest.arena_context_desc and not secs["FPZ"]:
        secs["FPZ"].append(manifest.arena_context_desc)
    return secs


def apply_web_sections_to_manifest(
    manifest: GameWorldManifest, sections: dict[str, list[str]]
):
    if "NEGATIVE" in sections:
        neg_list = [s.strip() for s in sections.get("NEGATIVE", []) if s.strip()]
        manifest.negative_desc = ", ".join(neg_list) if neg_list else ""

    manifest.arena_context_desc = ""

    reg_specs = [
        (0, "FCZ", "eeg:FCz"),
        (1, "AFZ", "eeg:AFz"),
        (2, "F3",  "eeg:F3"),
        (3, "F4",  "eeg:F4"),
        (4, "FPZ", "eeg:Fpz"),
    ]

    for st in manifest.stages:
        while len(st.entities) < 5:
            next_i = len(st.entities)
            _, _, def_bind = reg_specs[next_i]
            st.entities.append(
                StageEntitySlot(
                    slot_id=f"e{next_i}",
                    control_binding=def_bind,
                    party_size=1,
                    allowed_pool=[],
                )
            )

    total_remaining = 0
    for idx_s, reg_key, _ in reg_specs:
        if reg_key not in sections:
            continue
        prefix_key = f"e{idx_s}_s"
        for old_k in [k for k in list(manifest.archetypes.keys()) if k.startswith(prefix_key)]:
            manifest.archetypes.pop(old_k, None)

        lines = [s.strip() for s in sections.get(reg_key, []) if s.strip()]
        new_pool_ids = []
        for l_idx, line_txt in enumerate(lines):
            aid = f"e{idx_s}_s{l_idx}"
            new_pool_ids.append(aid)
            manifest.archetypes[aid] = ArchetypeSpec(
                archetype_id=aid,
                element_tag=f"{reg_key}_{l_idx}",
                role_tag="WM_AGENT",
                display_name=f"e{idx_s}:{line_txt[:18]}",
                essence_desc=line_txt,
                action_desc="",
            )
        total_remaining += len(new_pool_ids)
        for st in manifest.stages:
            st.entities[idx_s].allowed_pool = list(new_pool_ids)

    if total_remaining == 0:
        manifest.static_hold_desc = ""


def build_agents_snapshot(
    runner: UniversalLatentAutobattlerEngine,
    manifest_obj: GameWorldManifest | None = None,
) -> list[dict]:
    m = manifest_obj or runner.manifest
    if not m.stages:
        return []
    st0 = m.stages[0]
    live_by_id = {a["slot_id"]: a for a in getattr(runner, "latest_agents_state", [])}
    out = []
    for idx, slot in enumerate(st0.entities):
        sid = slot.slot_id or f"e{idx}"
        eff_bind = runner._get_effective_binding(slot, idx)
        concepts = []
        for aid in slot.allowed_pool:
            arch = m.archetypes.get(aid)
            if arch:
                txt = f"{arch.essence_desc} {arch.action_desc}".strip()
                if txt:
                    concepts.append(txt)
        prev = live_by_id.get(sid, {})
        out.append(
            {
                "slot_id": sid,
                "binding": eff_bind,
                "region": prev.get("region", eff_bind.split(":")[-1] if ":" in eff_bind else "FCz"),
                "active": bool(prev.get("active", False)),
                "source_tag": str(prev.get("source_tag", eff_bind)),
                "concepts": concepts,
                "probs": list(prev.get("probs", [])),
                "active_indices": list(prev.get("active_indices", [])),
            }
        )
    for a in getattr(runner, "latest_agents_state", []):
        if str(a.get("slot_id", "")).startswith("gm_"):
            out.append(a)
    return out


def apply_agent_manage(runner: UniversalLatentAutobattlerEngine, payload: dict):
    action = str(payload.get("action", "")).strip().lower()
    slot_id = str(payload.get("slot_id", "")).strip()
    binding = str(payload.get("binding", "eeg:FCz")).strip()
    m = runner.manifest
    if not m.stages:
        return

    if action == "set_binding" and slot_id:
        for st in m.stages:
            for sl in st.entities:
                if sl.slot_id == slot_id:
                    sl.control_binding = binding
        runner.source_mode_overrides.pop(slot_id, None)
        if slot_id in runner.entity_controllers:
            runner.entity_controllers[slot_id].source_mode = binding
        print(f"🤖 [AGENT MANAGER] {slot_id} -> binding={binding}", flush=True)

    elif action == "add_agent":
        existing_ids = {sl.slot_id for sl in m.stages[0].entities}
        idx = len(m.stages[0].entities)
        while f"e{idx}" in existing_ids:
            idx += 1
        new_id = f"e{idx}"
        init_pool = []
        if runner.is_shared_flat_lore and m.stages[0].entities:
            for l_i, aid0 in enumerate(m.stages[0].entities[0].allowed_pool):
                a0 = m.archetypes.get(aid0)
                if a0:
                    new_aid = f"{new_id}_s{l_i}"
                    init_pool.append(new_aid)
                    m.archetypes[new_aid] = ArchetypeSpec(
                        archetype_id=new_aid,
                        element_tag=f"{new_id}_{l_i}",
                        role_tag="WM_AGENT",
                        display_name=f"{new_id}:{a0.essence_desc[:18]}",
                        essence_desc=a0.essence_desc,
                        action_desc=a0.action_desc,
                    )
        for st in m.stages:
            st.entities.append(
                StageEntitySlot(
                    slot_id=new_id,
                    control_binding=binding or "npc:AFz",
                    party_size=1,
                    allowed_pool=list(init_pool),
                )
            )
        print(f"➕ [AGENT MANAGER] Добавлен агент {new_id} ({binding or 'npc:AFz'})", flush=True)

    elif action == "remove_agent" and slot_id:
        if len(m.stages[0].entities) <= 1:
            return
        for st in m.stages:
            st.entities = [sl for sl in st.entities if sl.slot_id != slot_id]
        runner.entity_controllers.pop(slot_id, None)
        runner.source_mode_overrides.pop(slot_id, None)
        for k in [k for k in list(m.archetypes.keys()) if k.startswith(f"{slot_id}_")]:
            m.archetypes.pop(k, None)
        print(f"🗑️ [AGENT MANAGER] Удалён агент {slot_id}", flush=True)


def apply_agent_concepts(runner: UniversalLatentAutobattlerEngine, payload: dict):
    slot_id = str(payload.get("slot_id", "e0")).strip()
    action = str(payload.get("action", "add")).strip().lower()
    concept = str(payload.get("concept", "")).strip()
    apply_all = bool(payload.get("apply_all", False))
    m = runner.manifest
    if not m.stages:
        return

    if slot_id.upper() == "NEGATIVE":
        cur_neg = [x.strip() for x in m.negative_desc.split(",") if x.strip()]
        if action == "add" and concept and concept not in cur_neg:
            cur_neg.append(concept)
        elif action == "remove" and concept in cur_neg:
            cur_neg.remove(concept)
        elif action == "clear":
            cur_neg = []
        m.negative_desc = ", ".join(cur_neg)
        return

    m.arena_context_desc = ""
    target_slot_ids = [sl.slot_id for sl in m.stages[0].entities] if apply_all else [slot_id]

    for sid in target_slot_ids:
        cur_texts = []
        target_slot_obj = next((sl for sl in m.stages[0].entities if sl.slot_id == sid), None)
        if target_slot_obj is None:
            continue
        for aid in target_slot_obj.allowed_pool:
            arch = m.archetypes.get(aid)
            if arch:
                txt = f"{arch.essence_desc} {arch.action_desc}".strip()
                if txt:
                    cur_texts.append(txt)

        if action == "add" and concept and concept not in cur_texts:
            cur_texts.append(concept)
        elif action == "remove" and concept in cur_texts:
            cur_texts.remove(concept)
        elif action == "clear":
            cur_texts = []

        for old_k in [k for k in list(m.archetypes.keys()) if k.startswith(f"{sid}_s")]:
            m.archetypes.pop(old_k, None)

        new_pool_ids = []
        for l_i, txt in enumerate(cur_texts):
            aid = f"{sid}_s{l_i}"
            new_pool_ids.append(aid)
            m.archetypes[aid] = ArchetypeSpec(
                archetype_id=aid,
                element_tag=f"{sid}_{l_i}",
                role_tag="WM_AGENT",
                display_name=f"{sid}:{txt[:18]}",
                essence_desc=txt,
                action_desc="",
            )
        for st in m.stages:
            for sl in st.entities:
                if sl.slot_id == sid:
                    sl.allowed_pool = list(new_pool_ids)

    if all(len(sl.allowed_pool) == 0 for sl in m.stages[0].entities):
        m.static_hold_desc = ""


def build_compact_telemetry(telem: dict) -> dict:
    win_map = {}
    for k, v in telem.get("wm_524288d_choice_debug", {}).items():
        ch = v.get("chosen", {})
        if ch:
            c_id, c_pct = next(iter(ch.items()))
            short_id = c_id.split("_", 1)[-1] if "_" in c_id else c_id
            win_map[k] = f"{short_id}:{int(round(c_pct))}%"

    br_map = {
        k.replace("CAT(", "").replace(")", ""): int(round(v))
        for k, v in telem.get("reaction_branch_competition_128d", {}).items()
    }
    chaos = telem.get("feigenbaum_chaos_metrics", {})
    oracle = telem.get("quest_oracle_metrics", {})
    rt = telem.get("realtime_pacing", {})

    return {
        "step": telem.get("step"),
        "t": telem.get("t"),
        "stg": telem.get("global_stage"),
        "ctx": telem.get("context_mode"),
        "gm": telem.get("gm_active_count", 0),
        "drv": telem.get("driver_tag"),
        "dS": oracle.get("quest_progress_pct"),
        "P+": oracle.get("prob_completed_peak_pct"),
        "r": round(float(chaos.get("feigenbaum_r", 3.57)), 3),
        "cat_res": chaos.get("catalytic_resonance_pct"),
        "win": win_map,
        "branches": br_map,
        "rtf": rt.get("ema_rtf"),
        "spd": rt.get("play_speed"),
        "ms": int(round(float(rt.get("gen_ms", 0)))),
    }


def draw_minimal_rtf_banner(
    frame_rgb: np.ndarray,
    rtf: float,
    play_speed: float,
    gen_ms: float,
    raw_video_ms: float,
    q_sec: float,
    ctx_lat: int,
    telem: LatentIdentityFrameTelemetry | None,
) -> np.ndarray:
    canvas = frame_rgb.copy()
    h, w, _ = canvas.shape
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 22), (8, 12, 18), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    font = cv2.FONT_HERSHEY_SIMPLEX
    diff_ms = gen_ms - raw_video_ms
    if rtf >= 1.0:
        headroom_pct = int(round((rtf - 1.0) * 100.0))
        status_col = (80, 255, 140)
        rtf_txt = f"RTF:{rtf:.2f}x (+{headroom_pct}%)"
    else:
        lag_pct = int(round((1.0 - rtf) * 100.0))
        status_col = (255, 200, 60) if rtf >= 0.55 else (255, 110, 90)
        rtf_txt = f"RTF:{rtf:.2f}x (SPD {play_speed:.2f}x | +{diff_ms:.0f}ms / -{lag_pct}%)"

    d_str = f" | dS:{telem.quest_progress_pct:.0f}% r:{telem.feigenbaum_r:.3f}" if telem else ""
    line = f"{rtf_txt} | Gen:{gen_ms:.0f}ms Buf:{q_sec:.1f}s{d_str} [H:HUD]"
    cv2.putText(canvas, line[:92], (6, 15), font, 0.25, status_col, 1, cv2.LINE_AA)
    return canvas


class SmoothRealtimeVideoPacer(threading.Thread):

    def __init__(
        self,
        gateway_port: int,
        width: int,
        height: int,
        monochrome: bool,
        show_window: bool = False,
        hud_mode: str = "off",
        manifest: GameWorldManifest | None = None,
        game_mode: str = "strict_ko",
        context_latents: int = 1,
        runner: UniversalLatentAutobattlerEngine | None = None,
    ):
        super().__init__(daemon=True)
        self.gateway_port = gateway_port
        self.width = width
        self.height = height
        self.monochrome = monochrome
        self.show_window = show_window
        self.hud_mode = hud_mode.lower()
        self.manifest = manifest
        self.game_mode = game_mode
        self.context_latents = context_latents
        self.runner = runner

        self.frame_queue: deque = deque(maxlen=160)
        self.hud_traj_history: list[LatentIdentityFrameTelemetry] = []
        self.prev_tail_clean_rgb: np.ndarray | None = None
        self.prev_quest_pct: float = 0.0
        self.prev_cat_res_pct: float = 75.0

        self.lock = threading.Lock()
        self.running = True

        self.ema_gen_sec = 0.90
        self.ema_rtf = 1.05
        self.play_speed = 1.00
        self.frame_seq_id = 0
        self.last_gen_ms = 900.0
        self.last_raw_video_ms = 1000.0
        self.actual_steps = 8
        self.gateway_conn = None

    def reset_visual_blend(self):
        with self.lock:
            self.frame_queue.clear()
            self.prev_tail_clean_rgb = None
            self.prev_quest_pct = 0.0
            self.hud_traj_history.clear()

    def cycle_hud_mode(self):
        order = ["off", "minimal", "full"]
        idx = (order.index(self.hud_mode) + 1) % len(order) if self.hud_mode in order else 0
        self.hud_mode = order[idx]
        print(f"🖥️ [HUD MODE] {self.hud_mode.upper()}", flush=True)

    def push_generated_batch(
        self,
        clean_rgb_frames: list[np.ndarray],
        traj: list[LatentIdentityFrameTelemetry],
        stage: StageSpec,
        active_parties: list[list[str]],
        attempt_num: int,
        gen_ms: float,
        actual_steps: int,
    ):
        if not clean_rgb_frames:
            return
        gen_sec = max(0.05, gen_ms / 1000.0)
        raw_video_sec = len(clean_rgb_frames) / 16.0
        inst_rtf = raw_video_sec / gen_sec

        with self.lock:
            self.last_gen_ms = gen_ms
            self.last_raw_video_ms = raw_video_sec * 1000.0
            self.actual_steps = actual_steps
            self.ema_gen_sec = 0.65 * self.ema_gen_sec + 0.35 * gen_sec
            self.ema_rtf = 0.65 * self.ema_rtf + 0.35 * inst_rtf

            frames_work = [f.copy() for f in clean_rgb_frames]
            if self.prev_tail_clean_rgb is not None and len(frames_work) >= 2:
                frames_work[0] = cv2.addWeighted(self.prev_tail_clean_rgb, 0.22, frames_work[0], 0.78, 0.0)
            self.prev_tail_clean_rgb = clean_rgb_frames[-1].copy()

            target_out_frames = int(np.clip(round(self.ema_gen_sec * 16.0), len(frames_work), len(frames_work) * 3))
            self.play_speed = round(len(frames_work) / max(1.0, float(target_out_frames)), 2)

            base_telem = traj[-1]
            target_q_pct = float(base_telem.quest_progress_pct)
            target_c_pct = float(base_telem.catalytic_resonance_pct)
            start_q_pct = self.prev_quest_pct if target_q_pct >= self.prev_quest_pct else 0.0
            start_c_pct = self.prev_cat_res_pct

            n_src = len(frames_work)
            for k in range(target_out_frames):
                frac = k / float(max(1, target_out_frames - 1))
                pos = frac * (n_src - 1)
                i0 = int(np.floor(pos))
                i1 = min(n_src - 1, i0 + 1)
                alpha = float(pos - i0)
                interp_rgb = frames_work[i0] if (alpha <= 0.01 or i0 == i1) else cv2.addWeighted(frames_work[i0], 1.0 - alpha, frames_work[i1], alpha, 0.0)

                smooth_t = copy(base_telem)
                smooth_t.quest_progress_pct = round(start_q_pct + (target_q_pct - start_q_pct) * frac, 1)
                smooth_t.catalytic_resonance_pct = round(start_c_pct + (target_c_pct - start_c_pct) * frac, 1)
                smooth_trans = list(base_telem.entity_transition_pcts)
                if 0 <= stage.quest.active_slot_idx < len(smooth_trans):
                    smooth_trans[stage.quest.active_slot_idx] = smooth_t.quest_progress_pct
                smooth_t.entity_transition_pcts = smooth_trans

                self.frame_queue.append((interp_rgb, smooth_t, stage, list(active_parties), attempt_num))

            self.prev_quest_pct = 0.0 if target_q_pct >= 95.0 else target_q_pct
            self.prev_cat_res_pct = target_c_pct
            while len(self.frame_queue) > 48:
                self.frame_queue.popleft()

    def _render_hud_on_clean_frame(self, clean_rgb, telem, stage, parties, attempt_num, q_sec):
        if self.hud_mode == "off" or telem is None or stage is None or self.manifest is None:
            return clean_rgb
        if self.hud_mode == "minimal":
            return draw_minimal_rtf_banner(
                clean_rgb, self.ema_rtf, self.play_speed, self.last_gen_ms,
                self.last_raw_video_ms, q_sec, self.context_latents, telem,
            )
        self.hud_traj_history.append(telem)
        if len(self.hud_traj_history) > 64:
            self.hud_traj_history.pop(0)
        with_full_hud = draw_identity_hud(
            clean_rgb, self.hud_traj_history, len(self.hud_traj_history) - 1,
            stage, parties, self.manifest, attempt_num, self.game_mode, monochrome=False,
        )
        return draw_minimal_rtf_banner(
            with_full_hud, self.ema_rtf, self.play_speed, self.last_gen_ms,
            self.last_raw_video_ms, q_sec, self.context_latents, telem,
        )

    def run(self):
        pg, screen, joystick = None, None, None
        local_keys_held: dict[str, float] = {}
        win_w, win_h = max(768, self.width * 2), max(512, self.height * 2)

        if self.show_window:
            try:
                if os.environ.get("SDL_VIDEODRIVER") == "dummy":
                    del os.environ["SDL_VIDEODRIVER"]
                import pygame
                pygame.init()
                pygame.joystick.init()
                if pygame.joystick.get_count() > 0:
                    joystick = pygame.joystick.Joystick(0)
                    joystick.init()
                screen = pygame.display.set_mode((win_w, win_h), pygame.HWSURFACE | pygame.DOUBLEBUF)
                pygame.display.set_caption("Exocortex 3D-DiT World")
                pg = pygame
            except Exception as e:
                print(f"⚠️ [Pygame Window Warning]: {e}")
                pg = None

        last_item = None
        while self.running:
            t_tick = time.perf_counter()
            if pg is not None:
                key_to_ch = {
                    pg.K_w: "LS_UP", pg.K_s: "LS_DOWN", pg.K_a: "LS_LEFT", pg.K_d: "LS_RIGHT",
                    pg.K_UP: "RS_UP", pg.K_DOWN: "RS_DOWN", pg.K_LEFT: "RS_LEFT", pg.K_RIGHT: "RS_RIGHT",
                    pg.K_1: "BTN_A", pg.K_2: "BTN_B", pg.K_3: "BTN_X", pg.K_4: "BTN_Y",
                }
                changed_local = False
                for event in pg.event.get():
                    if event.type == pg.QUIT:
                        self.running = False
                        os._exit(0)
                    elif event.type == pg.KEYDOWN:
                        if event.key == pg.K_h: self.cycle_hud_mode()
                        elif event.key in key_to_ch:
                            local_keys_held[key_to_ch[event.key]] = 1.0
                            changed_local = True
                    elif event.type == pg.KEYUP:
                        if event.key in key_to_ch:
                            local_keys_held.pop(key_to_ch[event.key], None)
                            changed_local = True
                if joystick is not None and self.runner is not None:
                    try:
                        dz = 0.12
                        ax0, ax1 = float(joystick.get_axis(0)), float(joystick.get_axis(1))
                        ax2 = float(joystick.get_axis(2)) if joystick.get_numaxes() > 2 else 0.0
                        ax3 = float(joystick.get_axis(3)) if joystick.get_numaxes() > 3 else 0.0
                        joy_ch = dict(local_keys_held)
                        if ax1 < -dz: joy_ch["LS_UP"] = min(1.0, (-ax1 - dz) / (1.0 - dz))
                        if ax1 > dz:  joy_ch["LS_DOWN"] = min(1.0, (ax1 - dz) / (1.0 - dz))
                        if ax0 < -dz: joy_ch["LS_LEFT"] = min(1.0, (-ax0 - dz) / (1.0 - dz))
                        if ax0 > dz:  joy_ch["LS_RIGHT"] = min(1.0, (ax0 - dz) / (1.0 - dz))
                        if ax3 < -dz: joy_ch["RS_UP"] = min(1.0, (-ax3 - dz) / (1.0 - dz))
                        if ax3 > dz:  joy_ch["RS_DOWN"] = min(1.0, (ax3 - dz) / (1.0 - dz))
                        if ax2 < -dz: joy_ch["RS_LEFT"] = min(1.0, (-ax2 - dz) / (1.0 - dz))
                        if ax2 > dz:  joy_ch["RS_RIGHT"] = min(1.0, (ax2 - dz) / (1.0 - dz))
                        self.runner.set_gamepad_channels(joy_ch)
                    except Exception:
                        pass
                elif changed_local and self.runner is not None:
                    self.runner.set_gamepad_channels(local_keys_held)

            with self.lock:
                q_len = len(self.frame_queue)
                if q_len > 0:
                    last_item = self.frame_queue.popleft()
                gen_ms, act_steps = self.last_gen_ms, self.actual_steps

            if last_item is None:
                time.sleep(0.015)
                continue

            clean_rgb, telem, stg, parties, att_num = last_item
            display_rgb = self._render_hud_on_clean_frame(clean_rgb, telem, stg, parties, att_num, q_len / 16.0)

            if pg is not None and screen is not None:
                try:
                    surf = pg.image.frombuffer(display_rgb.tobytes(), (display_rgb.shape[1], display_rgb.shape[0]), "RGB")
                    if (display_rgb.shape[1], display_rgb.shape[0]) != (win_w, win_h):
                        surf = pg.transform.smoothscale(surf, (win_w, win_h))
                    screen.blit(surf, (0, 0))
                    pg.display.flip()
                except Exception:
                    pass

            if self.gateway_conn is None and self.gateway_port > 0:
                try:
                    self.gateway_conn = Client(("localhost", self.gateway_port), authkey=b"canvas")
                except Exception:
                    self.gateway_conn = None

            if self.gateway_conn is not None:
                try:
                    bgr = cv2.cvtColor(display_rgb, cv2.COLOR_RGB2BGR)
                    _, enc_jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    self.frame_seq_id += 1
                    self.gateway_conn.send({
                        "frame_id": self.frame_seq_id, "ts": time.time(), "gen_ms": gen_ms,
                        "fps": round(16.0 * self.play_speed, 1), "actual_steps": act_steps,
                        "w": self.width, "h": self.height, "use_taesd": False,
                        "use_color": not self.monochrome, "jpg": enc_jpg.tobytes(),
                    })
                    if recorder_instance.is_recording:
                        recorder_instance.push_frame(bgr, {"dag_log_parts": [stg.quest.driver_tag if stg else "3D_DIT"]})
                except Exception:
                    self.gateway_conn = None

            target_dt = 0.055 if q_len > 16 else (0.0625 if q_len > 3 else 0.075)
            elapsed = time.perf_counter() - t_tick
            if target_dt > elapsed:
                time.sleep(target_dt - elapsed)


def start_live_lsl_to_vram_bus_thread(pacer: SmoothRealtimeVideoPacer, users_arg: str = "", monty_mode: str = "off"):
    if not HAS_AMODAL_LSL_ENGINE:
        return None, None
    router = SelfSufficientHeterarchyRouter(users_arg)
    amodal_engine = SharedAmodalCognitiveEngine(
        router=router, gamma_max=100.0, strength_low=0.06, strength_high=0.92,
        cross_region_bleed=0.65, monty_mode=monty_mode,
    )

    def _lsl_loop():
        while pacer.running:
            try:
                amodal_engine.step(0.016)
            except Exception:
                pass
            time.sleep(0.016)

    threading.Thread(target=_lsl_loop, daemon=True).start()
    print(f"🧠 [LIVE BLE/LSL -> VRAM BUS] 60 Гц конвейер запущен (monty_mode={monty_mode})!")
    return router, amodal_engine


def start_web_studio_control_bridge(
    runner: UniversalLatentAutobattlerEngine,
    pacer: SmoothRealtimeVideoPacer,
    video_ctrl_port: int,
    initial_manifest_path: str,
    router=None,
    amodal_engine=None,
):
    ctrl_lock = threading.Lock()
    ctrl_conn = None
    active_lore_path = initial_manifest_path

    def _send_sync_locked(lore_label: str, manifest_obj: GameWorldManifest):
        if ctrl_conn is None:
            return
        try:
            ctrl_conn.send({
                "cmd": "sync_from_video_runner",
                "lore_file": lore_label,
                "sections": manifest_to_web_sections(manifest_obj),
                "agents": build_agents_snapshot(runner, manifest_obj),
                "is_shared_flat_lore": bool(getattr(manifest_obj, "is_shared_flat", False)),
                "concept_bindings": dict(runner.concept_bindings_by_region),
                "eeg_wm_gain": runner.eeg_wm_gain,
                "gamepad_wm_mix": runner.gamepad_wm_mix,
                "monty_mode": runner.monty_mode,
                "stochastic": runner.stochastic,
                "unassigned_stochastic": runner.unassigned_stochastic,
                "wm_radius": runner.wm_radius,
                "hud_mode": pacer.hud_mode,
                "context_latents": runner.context_lat_frames,
                "step_latents": runner.step_lat_frames,
                "steps": runner.steps,
                "cfg_scale": runner.cfg_scale,
            })
        except Exception:
            pass

    def _listener_loop():
        nonlocal ctrl_conn, active_lore_path
        while pacer.running:
            try:
                if ctrl_conn is None and video_ctrl_port > 0:
                    c = Client(("localhost", video_ctrl_port), authkey=b"video_ctrl")
                    with ctrl_lock:
                        ctrl_conn = c
                        _send_sync_locked(active_lore_path, runner.manifest)
                    print(f"🌐 [WEB STUDIO BRIDGE] Подключено к web_cloud_gateway (порт {video_ctrl_port})!")

                has_msg, msg = False, None
                with ctrl_lock:
                    if ctrl_conn is not None and ctrl_conn.poll(0.02):
                        msg = ctrl_conn.recv()
                        has_msg = True

                if has_msg and isinstance(msg, dict):
                    cmd = msg.get("cmd")
                    if cmd == "update_video_config":
                        cfg = msg.get("config", {})
                        if "monty_mode" in cfg:
                            m_str = str(cfg["monty_mode"]).strip().lower()
                            runner.monty_mode = m_str
                            if amodal_engine is not None:
                                amodal_engine.set_monty_mode(m_str)
                        if "stochastic" in cfg:
                            runner.stochastic = float(np.clip(float(cfg["stochastic"]), 0.0, 1.0))
                        if "unassigned_stochastic" in cfg:
                            runner.unassigned_stochastic = float(np.clip(float(cfg["unassigned_stochastic"]), 0.0, 1.0))
                        if "wm_radius" in cfg:
                            runner.wm_radius = float(np.clip(float(cfg["wm_radius"]), 0.02, 0.85))
                        elif "geodesic_lock" in cfg:
                            runner.wm_radius = float(np.clip(float(cfg["geodesic_lock"]), 0.02, 0.85))
                        if "eeg_wm_gain" in cfg:
                            runner.eeg_wm_gain = float(np.clip(float(cfg["eeg_wm_gain"]), 0.0, 1.0))
                        if "gamepad_wm_mix" in cfg:
                            runner.gamepad_wm_mix = float(np.clip(float(cfg["gamepad_wm_mix"]), 0.0, 1.0))
                        if "concept_bindings" in cfg and isinstance(cfg["concept_bindings"], dict):
                            runner.set_concept_bindings(cfg["concept_bindings"])
                        if "hud_mode" in cfg:
                            pacer.hud_mode = str(cfg["hud_mode"]).lower()
                        if "context_latents" in cfg:
                            runner.context_lat_frames = max(1, min(3, int(cfg["context_latents"])))
                            pacer.context_latents = runner.context_lat_frames
                        if "step_latents" in cfg:
                            runner.step_lat_frames = max(1, min(3, int(cfg["step_latents"])))
                        elif "num_frames" in cfg:
                            runner.step_lat_frames = max(1, (int(cfg["num_frames"]) - 1) // 8)
                        if "steps" in cfg:
                            runner.steps = max(3, min(20, int(cfg["steps"])))
                        if "cfg_scale" in cfg:
                            runner.cfg_scale = float(np.clip(float(cfg["cfg_scale"]), 1.0, 6.0))
                        if "context_mode" in cfg:
                            runner.context_mode = str(cfg["context_mode"]).strip().lower()
                        if "latent_std_stab" in cfg:
                            runner.latent_std_stab = float(np.clip(float(cfg["latent_std_stab"]), 0.0, 0.85))
                        if "anchor_sharpen" in cfg:
                            runner.anchor_sharpen = float(np.clip(float(cfg["anchor_sharpen"]), 0.0, 1.0))
                        if "gm_max_agents" in cfg:
                            runner.game_master.max_gm_agents = max(0, int(cfg["gm_max_agents"]))
                    elif cmd == "set_gamepad_input":
                        if "eeg_wm_gain" in msg:
                            runner.eeg_wm_gain = float(np.clip(float(msg["eeg_wm_gain"]), 0.0, 1.0))
                        if "gamepad_wm_mix" in msg:
                            runner.gamepad_wm_mix = float(np.clip(float(msg["gamepad_wm_mix"]), 0.0, 1.0))
                        if "concept_bindings" in msg and isinstance(msg["concept_bindings"], dict):
                            runner.set_concept_bindings(msg["concept_bindings"])
                        if "channels" in msg and isinstance(msg["channels"], dict):
                            runner.set_gamepad_channels(msg["channels"])
                        else:
                            runner.set_gamepad_input(
                                lx=float(msg.get("lx", 0.0)), ly=float(msg.get("ly", 0.0)),
                                rx=float(msg.get("rx", 0.0)), ry=float(msg.get("ry", 0.0)),
                                manual_idx=int(msg.get("manual_idx", -1)), target_slot=str(msg.get("target_slot", "*")),
                            )
                    elif cmd == "manage_agent":
                        p_copy = dict(msg)
                        runner.request_agent_manage(lambda r, p=p_copy: apply_agent_manage(r, p))
                    elif cmd == "update_agent_concepts":
                        p_copy = dict(msg)
                        runner.request_agent_manage(lambda r, p=p_copy: apply_agent_concepts(r, p))
                    elif cmd == "update_lore_sections":
                        secs = msg.get("sections", {})
                        if isinstance(secs, dict):
                            secs_copy = {k: list(v) for k, v in secs.items() if isinstance(v, list)}
                            runner.request_lore_sections_update(lambda m, s=secs_copy: apply_web_sections_to_manifest(m, s))
                    elif cmd == "switch_lore":
                        l_file = str(msg.get("lore_file", "")).strip()
                        secs = msg.get("sections")
                        if l_file and Path(l_file).exists():
                            new_manifest = load_manifest_or_txt_lore(l_file)
                            active_lore_path = l_file
                            runner.request_manifest_switch(new_manifest, label=l_file)
                            with ctrl_lock:
                                _send_sync_locked(active_lore_path, new_manifest)
                        elif not l_file:
                            empty_manifest = load_txt_lore_as_manifest("")
                            active_lore_path = ""
                            runner.request_manifest_switch(empty_manifest, label="FREE_DRIFT")
                            with ctrl_lock:
                                _send_sync_locked("", empty_manifest)
                        elif isinstance(secs, dict):
                            secs_copy = {k: list(v) for k, v in secs.items() if isinstance(v, list)}
                            runner.request_lore_sections_update(lambda m, s=secs_copy: apply_web_sections_to_manifest(m, s))
                            runner.request_reset_genesis()
                    elif cmd == "set_init_image":
                        raw_bytes = msg.get("image_bytes")
                        if raw_bytes:
                            runner.request_init_image_bytes(raw_bytes)
                    elif cmd == "reset_genesis":
                        runner.request_reset_genesis()
                        if amodal_engine is not None:
                            amodal_engine.reset_seals()
                    elif cmd == "set_device_mapping":
                        s_name = str(msg.get("stream_name", "")).strip()
                        r_val = str(msg.get("role", "FCz")).strip()
                        u_val = str(msg.get("user", "User1")).strip()
                        if router is not None and s_name:
                            router.set_device_mapping(s_name, r_val, u_val)
                        if r_val and r_val.upper() not in ("NONE", "OFF", "UNASSIGNED"):
                            func_r = EXTENDED_ROLE_TO_FUNCTIONAL.get(r_val, "FCz") if HAS_AMODAL_LSL_ENGINE else r_val
                            target_slot = ROLE_TO_ENTITY_SLOT.get(func_r, "e0")
                            runner.set_entity_source(target_slot, f"eeg:{func_r}")
                            if runner.eeg_wm_gain < 0.05:
                                runner.eeg_wm_gain = 1.0
                    elif cmd == "start_recording":
                        recorder_instance.start_session(session_name=msg.get("session_name"))
                    elif cmd == "stop_recording":
                        recorder_instance.stop_session()
                else:
                    time.sleep(0.02)
            except Exception:
                with ctrl_lock:
                    ctrl_conn = None
                time.sleep(0.5)

    threading.Thread(target=_listener_loop, daemon=True).start()

    def push_telemetry_to_web(telem: dict, fps: float, gen_ms: float):
        with ctrl_lock:
            if ctrl_conn is not None:
                try:
                    q_metrics = telem.get("quest_oracle_metrics", {})
                    c_metrics = telem.get("feigenbaum_chaos_metrics", {})
                    ctrl_conn.send({
                        "cmd": "video_telemetry",
                        "fps": round(fps, 1),
                        "gen_ms": round(gen_ms, 1),
                        "rtf": round(pacer.ema_rtf, 2),
                        "play_speed": pacer.play_speed,
                        "feigenbaum_r": round(float(c_metrics.get("feigenbaum_r", 3.72)), 3),
                        "reaction_formula": telem.get("reaction_formula", ""),
                        "branch_scores": telem.get("reaction_branch_competition_128d", {}),
                        "debug_tokens": f"[{telem.get('context_mode','?')}|GM:{telem.get('gm_active_count',0)}] {telem.get('active_entities', '')}",
                        "fpz_meta_charge": round(float(c_metrics.get("catalytic_resonance_pct", 50.0)) / 100.0, 3),
                        "afz_stage_progress": round(float(q_metrics.get("quest_progress_pct", 0.0)) / 100.0, 3),
                        "monty_loss": 0.015,
                        "persistence": round(float(c_metrics.get("catalytic_resonance_pct", 80.0)) / 100.0, 2),
                        "surprise": round(abs(float(c_metrics.get("feigenbaum_r", 3.7)) - 3.57), 2),
                        "monty_mode": runner.monty_mode,
                        "stochastic": runner.stochastic,
                        "unassigned_stochastic": runner.unassigned_stochastic,
                        "wm_radius": runner.wm_radius,
                        "eeg_wm_gain": runner.eeg_wm_gain,
                        "gamepad_wm_mix": runner.gamepad_wm_mix,
                        "hud_mode": pacer.hud_mode,
                        "context_latents": runner.context_lat_frames,
                        "step_latents": runner.step_lat_frames,
                        "steps": runner.steps,
                        "cfg_scale": runner.cfg_scale,
                        "sections": manifest_to_web_sections(runner.manifest),
                        "agents": telem.get("agents", build_agents_snapshot(runner)),
                        "is_shared_flat_lore": bool(runner.is_shared_flat_lore),
                        "active_concept_idx": telem.get("active_concept_idx", runner.active_concept_idx_by_region),
                        "active_concept_indices": telem.get("active_concept_indices", runner.active_concept_indices_by_region),
                        "region_choice_probs": telem.get("region_choice_probs", runner.region_choice_probs),
                        "concept_bindings": telem.get("concept_bindings", runner.concept_bindings_by_region),
                    })
                except Exception:
                    pass

    return push_telemetry_to_web


def main():
    parser = argparse.ArgumentParser(description="Unified 3D-DiT Video Heterarchy Runner")
    parser.add_argument("--mode", type=str, default="ball", choices=["ball", "maze", "ritual", "duel", "psy"])
    parser.add_argument("--manifest", type=str, default="configs/mode_05_wm_control_test_arena.json")
    parser.add_argument("--video-lore", "--lore", dest="video_lore", type=str, default=None, help="Путь к .json / .txt или '' для пустого промпта")
    parser.add_argument("--init-image", type=str, default="")
    parser.add_argument("--users", type=str, default="")
    parser.add_argument("--entity-source", "--wm-source", dest="entity_source", type=str, default="auto")
    parser.add_argument("--monty-mode", type=str, default="off", choices=["off", "missing_only", "full"])
    parser.add_argument("--stochastic", type=float, default=0.0)
    parser.add_argument("--unassigned-stochastic", type=float, default=0.0)
    parser.add_argument("--wm-radius", type=float, default=0.35)
    parser.add_argument("--eeg-wm-gain", type=float, default=1.0)
    parser.add_argument("--gamepad-wm-mix", type=float, default=1.0)

    # Вынесенные параметры стабильности, декодера, T5 и Гейммастера:
    parser.add_argument("--context-mode", type=str, default="auto", choices=["auto", "overlap", "pixel"], help="auto (pixel с LoRA, overlap без LoRA) | overlap | pixel")
    parser.add_argument("--overlap-strength", type=float, default=0.75, help="Сила мягкого video_coords overlap-хвоста (0.50..0.85)")
    parser.add_argument("--decode-t", type=float, default=None, help="Timestep Denoising VAE (None = авто: 0.05 для overlap, 0.0 для pixel)")
    parser.add_argument("--decode-noise", type=float, default=None, help="Шум декодера VAE (None = авто: 0.025 для overlap, 0.0 для pixel)")
    parser.add_argument("--last-frame-fix", type=int, default=-1, choices=[-1, 0, 1], help="Повтор последнего латента в VAE (-1 = авто: 1 для overlap, 0 для pixel)")
    parser.add_argument("--anchor-sharpen", type=float, default=0.35, help="Компенсация ФНЧ-мыла перед VAE.encode в pixel-режиме (0.0 = выкл)")
    parser.add_argument("--adain-factor", type=float, default=0.0, help="Опциональный объёмный AdaIN (0.0 = выкл)")
    parser.add_argument("--static-hold-thresh", type=float, default=0.35, help="Порог подмешивания static_hold_desc при слабом стике")
    parser.add_argument("--t5-steer-scale", type=float, default=0.045, help="Макс. угол ортогонального T5-подруливания W_perp (в долях pi)")
    parser.add_argument("--dynamic-subagents", action="store_true", default=False, help="Разрешить SVD-расщепление 1 региона на субагентов")
    parser.add_argument("--gm-max-agents", type=int, default=2, help="Макс. число динамических агентов Гейммастера (0 = выкл)")
    parser.add_argument("--gm-seal-steps", type=int, default=4, help="Шагов удержания WM для латентной печати WM_SEAL")
    parser.add_argument("--gm-surprise-thresh", type=float, default=1.55, help="Порог всплеска инновации видео для WM_SURPRISE")
    parser.add_argument("--gm-cooldown", type=int, default=4, help="Мин. интервал шагов между пробуждениями GM")

    parser.add_argument("--hud", type=str, default="off", choices=["off", "minimal", "full"])
    parser.add_argument("--no-hud", action="store_true", default=False)
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--context-latents", type=int, default=1)
    parser.add_argument("--step-latents", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--monochrome", action="store_true", default=False)
    parser.add_argument("--show-window", action="store_true", default=False)
    parser.add_argument("--game-mode", type=str, default="strict_ko", choices=["strict_ko", "sudden_death"])
    parser.add_argument("--max-overtime-chunks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hours", type=float, default=5.0)
    parser.add_argument("--gateway-port", type=int, default=6002)
    parser.add_argument("--video-ctrl-port", type=int, default=6007)
    parser.add_argument("--video-port", "--battle-server-port", dest="video_port", type=int, default=6006)
    parser.add_argument("--local", action="store_true", default=False)
    parser.add_argument("--save-mp4", type=str, default="neuro_video_rollout.mp4")
    parser.add_argument("--no-save", action="store_true", default=False)
    args = parser.parse_args()

    eff_hud_mode = "off" if args.no_hud else args.hud
    resolved_manifest = resolve_lore_or_manifest_path(args.mode, args.manifest, args.video_lore)
    manifest = load_manifest_or_txt_lore(resolved_manifest)

    save_path = "" if args.no_save else args.save_mp4
    compact_log_path = "telemetry_compact.jsonl"

    eff_lff_arg = None if args.last_frame_fix < 0 else bool(args.last_frame_fix)
    runner = UniversalLatentAutobattlerEngine(
        manifest=manifest,
        width=args.width,
        height=args.height,
        game_mode=args.game_mode,
        max_overtime_chunks=args.max_overtime_chunks,
        steps=args.steps,
        cfg_scale=args.cfg,
        seed=args.seed,
        video_server_port=args.video_port,
        force_local=args.local,
        monochrome=args.monochrome,
        context_lat_frames=args.context_latents,
        step_lat_frames=args.step_latents,
        stochastic=args.stochastic,
        wm_radius=args.wm_radius,
        context_mode=args.context_mode,
        overlap_strength=args.overlap_strength,
        decode_t=args.decode_t,
        decode_noise_scale=args.decode_noise,
        last_frame_fix=eff_lff_arg,
        anchor_sharpen=args.anchor_sharpen,
        adain_factor=args.adain_factor,
        static_hold_thresh=args.static_hold_thresh,
        t5_steer_scale=args.t5_steer_scale,
        allow_dynamic_subagents=args.dynamic_subagents,
        gm_max_agents=args.gm_max_agents,
        gm_seal_steps=args.gm_seal_steps,
        gm_surprise_thresh=args.gm_surprise_thresh,
        gm_cooldown_steps=args.gm_cooldown,
    )
    runner.monty_mode = str(args.monty_mode).strip().lower()
    runner.unassigned_stochastic = float(np.clip(args.unassigned_stochastic, 0.0, 1.0))
    runner.is_shared_flat_lore = bool(getattr(manifest, "is_shared_flat", False))
    runner.eeg_wm_gain = float(np.clip(args.eeg_wm_gain, 0.0, 1.0))
    runner.gamepad_wm_mix = float(np.clip(args.gamepad_wm_mix, 0.0, 1.0))

    if args.init_image and Path(args.init_image).is_file():
        with open(args.init_image, "rb") as f_img:
            runner.set_init_image_bytes(f_img.read())

    if args.entity_source and args.entity_source.strip().lower() != "auto":
        if "=" in args.entity_source:
            for pair in args.entity_source.split(","):
                if "=" in pair:
                    slot_k, src_v = pair.split("=", 1)
                    runner.set_entity_source(slot_k.strip(), src_v.strip())
        else:
            runner.set_all_entities_source(args.entity_source.strip())

    show_win = bool(args.show_window) and not bool(args.headless)
    pacer = SmoothRealtimeVideoPacer(
        gateway_port=args.gateway_port,
        width=runner.width,
        height=runner.height,
        monochrome=runner.monochrome,
        show_window=show_win,
        hud_mode=eff_hud_mode,
        manifest=manifest,
        game_mode=args.game_mode,
        context_latents=runner.context_lat_frames,
        runner=runner,
    )
    pacer.start()

    router, amodal_engine = start_live_lsl_to_vram_bus_thread(pacer, args.users, monty_mode=runner.monty_mode)
    push_web_telem = start_web_studio_control_bridge(
        runner=runner, pacer=pacer, video_ctrl_port=args.video_ctrl_port,
        initial_manifest_path=resolved_manifest, router=router, amodal_engine=amodal_engine,
    )

    video_writer = None
    if not args.no_save and save_path:
        video_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), 16.0, (runner.width, runner.height))

    start_time = time.time()
    compact_ring: deque[str] = deque(maxlen=200)

    try:
        while (time.time() - start_time) < args.hours * 3600.0:
            clean_frames, traj, gen_ms, fps, tag, telemetry = runner.execute_turn_step()
            pacer.manifest = runner.manifest
            if runner.consume_visual_reset_flag():
                pacer.reset_visual_blend()
            cur_stage = runner.manifest.stages[runner.curr_idx]

            pacer.push_generated_batch(
                clean_frames, traj, cur_stage, runner.active_entity_parties,
                runner.maneuver_phase + 1, gen_ms, runner.steps,
            )

            raw_vid_ms = len(clean_frames) / 16.0 * 1000.0
            telemetry["realtime_pacing"] = {
                "gen_ms": round(gen_ms, 1),
                "raw_video_ms": round(raw_vid_ms, 1),
                "inst_rtf": round(raw_vid_ms / max(1.0, gen_ms), 2),
                "ema_rtf": round(pacer.ema_rtf, 2),
                "play_speed": pacer.play_speed,
                "lag_ms": round(gen_ms - raw_vid_ms, 1),
            }
            push_web_telem(telemetry, fps=16.0 * pacer.play_speed, gen_ms=gen_ms)

            compact_line = json.dumps(build_compact_telemetry(telemetry), ensure_ascii=False)
            compact_ring.append(compact_line)
            with open(compact_log_path, "w", encoding="utf-8") as cf:
                cf.write("\n".join(compact_ring) + "\n")

            if video_writer is not None:
                for idx_f, rgb in enumerate(clean_frames):
                    out_rgb = pacer._render_hud_on_clean_frame(
                        rgb, traj[min(idx_f, len(traj) - 1)], cur_stage,
                        runner.active_entity_parties, runner.maneuver_phase + 1, 0.0,
                    )
                    video_writer.write(cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))

            print(f"⚡ {compact_line}", flush=True)

    except KeyboardInterrupt:
        print("\n🛑 Stopped by user.")
    finally:
        pacer.running = False
        if amodal_engine is not None:
            amodal_engine.stop()
        if video_writer is not None:
            video_writer.release()


if __name__ == "__main__":
    main()

```

# run_local_musicgen_docker_compose.sh
```run_local_musicgen_docker_compose.sh
#!/bin/bash
source venv/bin/activate
export all_proxy=""

docker compose -f docker-compose.musicgen.yml up

```

# neuro_build_push_all.sh
```neuro_build_push_all.sh
export all_proxy=""

# 1. Авторизация в Docker Hub (если не логинились ранее)
docker login

# 2. Сборка с BuildKit (сборка займёт несколько минут из-за компиляции wheels)
DOCKER_BUILDKIT=1 docker build \
    -f Dockerfile.all \
    -t neuroidss/neuro_heterarchy_all:latest .

# 3. Пуш единого образа в реестр
docker push neuroidss/neuro_heterarchy_all:latest


# ── Diffusion (Python 3.10, оригинальный) ──────────────────────
#docker push neuroidss/neuro_heterarchy_diffusion:latest

# ── MusicGen (Python 3.9) ──────────────────────────────────────
#docker push neuroidss/neuro_heterarchy_musicgen:latest

```

# Dockerfile.video
```Dockerfile.video
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV SDL_VIDEODRIVER=dummy

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    curl \
    openssh-server \
    libgl1 \
    libglib2.0-0 \
    libasound2 \
    libx11-6 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /var/run/sshd /root/.ssh && chmod 700 /root/.ssh \
    && sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config \
    && sed -i 's/#PubkeyAuthentication yes/PubkeyAuthentication yes/' /etc/ssh/sshd_config

WORKDIR /app

RUN pip3 install --no-cache-dir --upgrade pip
COPY requirements_video.txt .
RUN pip3 install --no-cache-dir -r requirements_video.txt

RUN pip3 install --no-cache-dir bitsandbytes accelerate

COPY . .

EXPOSE 22 6002 6006 8080

CMD ["/usr/sbin/sshd", "-D"]

```

# music_hud.py
```music_hud.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: COMPLETE PREFRONTAL MUSIC HUD (TBT 2.0 INSTRUMENTATION)
===================================================================================
"""

from __future__ import annotations
import math
import colorsys
import numpy as np
import pygame
import torch

WIDTH, HEIGHT = 1800, 960

class GPUDynamicGraph:
    def __init__(self, max_nodes=16, cx=1340, cy=280, width=820, height=440, device="cuda"):
        self.max_nodes, self.cx, self.cy = max_nodes, cx, cy
        self.half_w, self.half_h = width * 0.46, height * 0.44
        self.device = device
        angles = torch.linspace(0, 2.0 * math.pi, max_nodes + 1, device=device)[:max_nodes]
        self.pos = torch.stack([self.cx + torch.cos(angles) * (self.half_w * 0.55), self.cy + torch.sin(angles) * (self.half_h * 0.55)], dim=-1)
        self.vel = torch.zeros((max_nodes, 2), device=device)
        self.radii_gpu = torch.full((max_nodes,), 22.0, device=device, dtype=torch.float32)
        self.center_t = torch.tensor([self.cx, self.cy], device=device)

    def update_physics(self, active_count, causal_flow_np, dt=0.016):
        flow_sub = torch.from_numpy(causal_flow_np[:active_count, :active_count]).to(self.device)
        net_lead = torch.sum(flow_sub, dim=1) - torch.sum(flow_sub, dim=0)
        self.radii_gpu[:active_count] = torch.clamp(20.0 + net_lead * 35.0, 16.0, 38.0)

        for _ in range(2):
            p_sub = self.pos[:active_count]
            diff = p_sub.unsqueeze(1) - p_sub.unsqueeze(0)
            dist_sq = torch.sum(diff**2, dim=-1).clamp(min=25.0)
            dist = torch.sqrt(dist_sq)

            repulsion = (diff / (dist_sq.unsqueeze(-1) * dist.unsqueeze(-1))) * 5500.0
            rep_force = torch.sum(torch.nan_to_num(repulsion), dim=1)
            flow_w = torch.clamp(torch.abs(flow_sub), 0.0, 1.0).unsqueeze(-1)
            attr_force = torch.sum(diff * flow_w * 0.45, dim=1)
            grav_force = (self.center_t - p_sub) * 0.04

            total = rep_force + attr_force + grav_force
            self.vel[:active_count] = (self.vel[:active_count] + total * (dt * 2.0)) * 0.78
            self.pos[:active_count] += self.vel[:active_count] * (dt * 2.0)
            self.pos[:active_count, 0] = torch.clamp(self.pos[:active_count, 0], self.cx - self.half_w, self.cx + self.half_w)
            self.pos[:active_count, 1] = torch.clamp(self.pos[:active_count, 1], self.cy - self.half_h, self.cy + self.half_h)

        return self.pos.cpu().numpy(), self.radii_gpu[:active_count].cpu().numpy()

class DeltaSpiralHistory:
    def __init__(self, max_rings=5):
        self.max_rings = max_rings
        self.rings = []

    def push(self, total_sectors, concepts_in_sectors):
        self.rings.insert(0, (total_sectors, list(concepts_in_sectors[:total_sectors])))
        if len(self.rings) > self.max_rings: self.rings.pop()

    def render(self, screen, cx, cy, R_max, R_core, dl_phase, total_sectors, current_concepts, concept_colors, is_active_sec):
        dr = (R_max - R_core) / float(self.max_rings + 1)
        r_out_live = R_max
        r_in_live = R_max - dr + 2.0
        sec_w = (2.0 * math.pi) / float(total_sectors)

        for s_i in range(total_sectors):
            a_start = -math.pi * 0.5 + s_i * sec_w
            a_end = a_start + sec_w
            is_active = (s_i == is_active_sec)
            c_id = current_concepts[s_i % len(current_concepts)] if len(current_concepts) > 0 else 0
            c_rgb = concept_colors[c_id % len(concept_colors)]
            arc_pts = []
            for st in range(9):
                ang = a_start + (a_end - a_start) * (st / 8)
                arc_pts.append((cx + math.cos(ang) * r_out_live, cy + math.sin(ang) * r_out_live))
            for st in range(8, -1, -1):
                ang = a_start + (a_end - a_start) * (st / 8)
                arc_pts.append((cx + math.cos(ang) * r_in_live, cy + math.sin(ang) * r_in_live))

            surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            pygame.draw.polygon(surf, (c_rgb[0], c_rgb[1], c_rgb[2], 255 if is_active else 180), arc_pts)
            screen.blit(surf, (0, 0))
            pygame.draw.polygon(screen, (255, 255, 255) if is_active else (40, 55, 70), arc_pts, 2 if is_active else 1)

        dl_norm = (dl_phase + math.pi) % (2.0 * math.pi)
        hand_ang = -math.pi * 0.5 + dl_norm
        hx = cx + math.cos(hand_ang) * (R_max + 6)
        hy = cy + math.sin(hand_ang) * (R_max + 6)
        pygame.draw.line(screen, (0, 255, 255), (cx, cy), (hx, hy), 3)
        pygame.draw.circle(screen, (10, 14, 20), (cx, cy), int(R_core) - 2)

class NeuroMusicHUD:
    def __init__(self, initial_minimal: bool = False, device="cuda"):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.HWSURFACE | pygame.DOUBLEBUF)
        pygame.display.set_caption("NeuroCanvas: Multi-Region MusicGen Heterarchy HUD (TBT 2.0)")
        self.clock = pygame.time.Clock()
        self.font_b = pygame.font.SysFont("consolas", 14, bold=True)
        self.font_s = pygame.font.SysFont("consolas", 11)
        self.font_large = pygame.font.SysFont("consolas", 18, bold=True)
        self.show_minimal = initial_minimal
        self.selected_dev_idx = 0
        self.concept_colors = []
        self.waveform_buf = np.zeros(2048, dtype=np.float32)
        self.spiral = DeltaSpiralHistory(max_rings=5)
        self.gpu_graph = GPUDynamicGraph(device=device)

    def poll_events(self, num_devices: int):
        dt = self.clock.tick(60) / 1000.0
        commands = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT: raise KeyboardInterrupt
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_h: self.show_minimal = not self.show_minimal
                elif event.key == pygame.K_r: commands.append(("reset_seals", None))
                elif event.key == pygame.K_c: commands.append(("flush_audio", None))
                elif event.key == pygame.K_TAB:
                    if num_devices > 0:
                        self.selected_dev_idx = (self.selected_dev_idx + 1) % num_devices

                # Переключение ролей устройства в реальном времени
                elif event.key == pygame.K_1: commands.append(("set_role", (self.selected_dev_idx, "AFz")))
                elif event.key == pygame.K_2: commands.append(("set_role", (self.selected_dev_idx, "F3")))
                elif event.key == pygame.K_3: commands.append(("set_role", (self.selected_dev_idx, "F4")))
                elif event.key == pygame.K_4: commands.append(("set_role", (self.selected_dev_idx, "FCz")))
                elif event.key == pygame.K_5: commands.append(("set_role", (self.selected_dev_idx, "Fpz")))
                elif event.key == pygame.K_0: commands.append(("set_role", (self.selected_dev_idx, None)))

                # Регулировка параметров на лету
                elif event.key == pygame.K_RIGHTBRACKET: commands.append(("adj_param", ("target_block", +0.2)))
                elif event.key == pygame.K_LEFTBRACKET:  commands.append(("adj_param", ("target_block", -0.2)))
                elif event.key in [pygame.K_EQUALS, pygame.K_PLUS]: commands.append(("adj_param", ("temp", +0.1)))
                elif event.key in [pygame.K_MINUS, pygame.K_UNDERSCORE]: commands.append(("adj_param", ("temp", -0.1)))

        return dt, commands

    def push_pcm(self, pcm_chunk: np.ndarray):
        if pcm_chunk is not None and len(pcm_chunk) > 0:
            self.waveform_buf = np.concatenate((self.waveform_buf, pcm_chunk))[-2048:]

    def render(self, telemetry: dict, rtf: float = 1.0, dt: float = 0.016, runtime_cfg: dict = None):
        if not self.concept_colors:
            num_c = max(16, telemetry.get("active_vocab_size", 16))
            for i in range(num_c):
                hue = (i * 0.618033988749895) % 1.0
                r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
                self.concept_colors.append((int(r * 255), int(g * 255), int(b * 255)))

        self.screen.fill((8, 12, 18))
        dag_parts = telemetry.get("dag_log_parts", ["MUSIC"])
        cfg = runtime_cfg or {}

        # 1. Верхняя панель FPZ (The Drop & Epistemic Horizon)
        top_bar = pygame.Rect(370, 8, 512, 32)
        pygame.draw.rect(self.screen, (16, 22, 32), top_bar, border_radius=4)
        fpz_act = telemetry.get("fpz_active", False)
        if fpz_act:
            tens = telemetry.get("fpz_tension", 0.0)
            txt = f"Fpz [ПЛАН Б: {telemetry.get('fpz_concept', '')}]: {' '.join(dag_parts[:3])}"
            self.screen.blit(self.font_b.render(txt, True, (255, 100, 220)), (380, 12))
            bar_w = int(np.clip(tens, 0.0, 1.0) * 80)
            pygame.draw.rect(self.screen, (30, 40, 50), (790, 14, 80, 10), border_radius=2)
            col_t = (255, 80, 80) if tens > 0.45 else (100, 255, 180)
            pygame.draw.rect(self.screen, col_t, (790, 14, bar_w, 10), border_radius=2)
        else:
            self.screen.blit(self.font_b.render("Fpz: [ОТКЛЮЧЕН / АВТО-РЕЖИМ]", True, (70, 80, 95)), (380, 12))

        # 2. Центральная панель — Осциллограмма и параметры
        cx, cy, cw, ch = 370, 45, 512, 384
        pygame.draw.rect(self.screen, (12, 15, 22), (cx, cy, cw, ch), border_radius=8)
        pygame.draw.rect(self.screen, (40, 60, 90), (cx, cy, cw, ch), 2, border_radius=8)
        self.screen.blit(self.font_large.render("MUSICGEN LIVE REACTOR (32 kHz)", True, (0, 255, 200)), (cx + 15, cy + 12))

        stat_line1 = f"RTF: {rtf:4.2f}x | Block: {cfg.get('target_block', 2.4):.2f}s | Speed: {cfg.get('current_speed', 1.0):.2f}x"
        stat_line2 = f"Temp: {cfg.get('temp', 1.0):.2f} | TopK: {cfg.get('top_k', 250)} | Buffer: {cfg.get('target_buffer_count', 2)}"
        self.screen.blit(self.font_s.render(stat_line1, True, (0, 255, 255)), (cx + 15, cy + 34))
        self.screen.blit(self.font_s.render(stat_line2, True, (255, 200, 100)), (cx + 15, cy + 48))

        w_rect = (cx + 15, cy + 68, cw - 30, 132)
        pygame.draw.rect(self.screen, (6, 8, 12), w_rect)
        pygame.draw.rect(self.screen, (25, 35, 50), w_rect, 1)
        mid_y = w_rect[1] + w_rect[3] // 2
        pygame.draw.line(self.screen, (30, 45, 60), (w_rect[0], mid_y), (w_rect[0] + w_rect[2], mid_y), 1)

        step = len(self.waveform_buf) / float(w_rect[2])
        pts = []
        for i in range(w_rect[2]):
            v = self.waveform_buf[int(i * step)]
            pts.append((w_rect[0] + i, int(mid_y - v * 55)))
        if len(pts) > 1:
            pygame.draw.lines(self.screen, (0, 255, 220), False, pts, 2)

        # 3. Левая панель — Слоты активного региона и World Seals
        px, py = 20, 45
        pygame.draw.rect(self.screen, (14, 18, 26), (px, py, 330, 555), border_radius=8)
        p_role = telemetry.get("primary_role", "НЕТ")
        pygame.draw.rect(self.screen, (0, 255, 200), (px, py, 330, 555), 1, border_radius=8)
        self.screen.blit(self.font_large.render(f"{p_role} СЛОТЫ", True, (0, 255, 200)), (px + 15, py + 10))

        names = telemetry.get("slot_names", [])
        indices = telemetry.get("slot_indices", [])
        n_sec = telemetry.get("total_clock_sectors", 8)
        cur_sec = telemetry.get("current_clock_sec", 0)
        stabs = telemetry.get("slot_stabilities", [])
        seals = telemetry.get("sealed_mask", [])

        row_h = max(24, int(390 / max(1, n_sec)))
        for s in range(n_sec):
            sy = py + 52 + s * row_h
            name = names[s] if s < len(names) else ""
            c_id = indices[s] if s < len(indices) else 0
            is_seal = seals[s] if s < len(seals) else False
            c_rgb = (255, 140, 50) if is_seal else self.concept_colors[c_id % len(self.concept_colors)]
            pygame.draw.rect(self.screen, (20, 35, 45), (px + 10, sy, 310, row_h - 2), border_radius=4)
            pygame.draw.rect(self.screen, c_rgb, (px + 10, sy, 310, row_h - 2), 1, border_radius=4)
            self.screen.blit(self.font_b.render(f"{'🔒' if is_seal else '●'}S{s+1} {name[:12]}", True, c_rgb), (px + 14, sy + 3))

            stab_w = int(stabs[s] * 50) if s < len(stabs) else 0
            pygame.draw.rect(self.screen, (30, 45, 40), (px + 185, sy + 6, 50, 7), border_radius=2)
            pygame.draw.rect(self.screen, (80, 255, 160), (px + 185, sy + 6, stab_w, 7), border_radius=2)

        # 4. Правая верхняя панель — 89.5 Гц Каузальный Граф Дики (ciPLV)
        gx, gy, gw, gh = 910, 45, 860, 555
        pygame.draw.rect(self.screen, (12, 16, 24), (gx, gy, gw, gh), border_radius=8)
        c_flow = telemetry.get("causal_flow_np")
        if c_flow is not None:
            pygame.draw.rect(self.screen, (100, 180, 255), (gx, gy, gw, gh), 1, border_radius=8)
            self.screen.blit(self.font_large.render(f"89.5 Гц РИППЛЫ ДИКИ: КАУЗАЛЬНЫЙ ГРАФ (S={n_sec})", True, (100, 180, 255)), (gx + 20, gy + 15))
            live_pos, dynamic_radii = self.gpu_graph.update_physics(n_sec, c_flow, dt=dt)

            for i in range(n_sec):
                for j in range(n_sec):
                    if i != j and c_flow[i, j] > 0.015:
                        pygame.draw.line(self.screen, (40, 140, 200), (int(live_pos[i][0]), int(live_pos[i][1])), (int(live_pos[j][0]), int(live_pos[j][1])), 2)

            for s in range(n_sec):
                pt = (int(live_pos[s][0]), int(live_pos[s][1]))
                name = names[s] if s < len(names) else ""
                c_id = indices[s] if s < len(indices) else 0
                c_rgb = self.concept_colors[c_id % len(self.concept_colors)]
                nr = int(dynamic_radii[s])
                pygame.draw.circle(self.screen, c_rgb, pt, nr)
                pygame.draw.circle(self.screen, (255, 255, 255), pt, nr, 2)
                txt = self.font_b.render(name[:8], True, (10, 20, 30))
                self.screen.blit(txt, (pt[0] - txt.get_width() // 2, pt[1] - 8))

        # 5. Нижняя панель — Мультирегиональная диагностика (F3, F4, FCz, AFz)
        by = 620
        pygame.draw.rect(self.screen, (10, 14, 20), (20, by, 1750, 310), border_radius=8)
        pygame.draw.rect(self.screen, (40, 60, 80), (20, by, 1750, 310), 1, border_radius=8)

        # 5.1 AFz Дельта-туннель
        dl_phase = telemetry.get("dl_phase", 0.0)
        self.screen.blit(self.font_b.render("AFz [ТОНАЛЬНЫЙ ТОР 𝕋²]", True, (0, 255, 200)), (35, by + 12))
        if telemetry.get("is_delta_tick", False):
            self.spiral.push(n_sec, indices)
        self.spiral.render(self.screen, 170, by + 160, 115, 26, dl_phase, n_sec, indices, self.concept_colors, cur_sec)

        # 5.2 F3/F4 2D SWM Ранги (Fan 2024 / Patel SSIRH)
        f3f4_x = 350
        f3_act, f4_act = telemetry.get("f3_active", False), telemetry.get("f4_active", False)
        f3_lbl = f"F3 [{telemetry.get('f3_concept','')[:8]}]" if f3_act else "F3 [НЕТ]"
        f4_lbl = f"F4 [{telemetry.get('f4_concept','')[:8]}]" if f4_act else "F4 [НЕТ]"
        self.screen.blit(self.font_b.render(f"{f3_lbl} | {f4_lbl}", True, (255, 200, 100)), (f3f4_x, by + 12))

        pad_x, pad_y, pad_sz = f3f4_x + 10, by + 45, 190
        pygame.draw.rect(self.screen, (18, 24, 36), (pad_x, pad_y, pad_sz, pad_sz), border_radius=6)
        pygame.draw.rect(self.screen, (60, 80, 110), (pad_x, pad_y, pad_sz, pad_sz), 1, border_radius=6)
        pygame.draw.line(self.screen, (40, 55, 75), (pad_x, pad_y + pad_sz//2), (pad_x + pad_sz, pad_y + pad_sz//2), 1)
        pygame.draw.line(self.screen, (40, 55, 75), (pad_x + pad_sz//2, pad_y), (pad_x + pad_sz//2, pad_y + pad_sz), 1)
        self.screen.blit(self.font_s.render("Локальный (L)", True, (120, 140, 160)), (pad_x + 5, pad_y + pad_sz - 16))
        self.screen.blit(self.font_s.render("Глобал (G)", True, (120, 140, 160)), (pad_x + 5, pad_y + 4))

        if f3_act:
            xl, yg = telemetry.get("f3_x_local", 0.0), telemetry.get("f3_y_global", 0.0)
            puck_x = int(pad_x + (pad_sz / 2.0) + (xl * (pad_sz / 2.0) * 0.85))
            puck_y = int(pad_y + (pad_sz / 2.0) - (yg * (pad_sz / 2.0) * 0.85))
            r_sync = telemetry.get("f3_kuramoto", 0.0)
            puck_col = (int(100 + 155 * r_sync), int(255 * (1.0 - r_sync * 0.5)), 120)
            pygame.draw.circle(self.screen, puck_col, (puck_x, puck_y), 8)
            pygame.draw.circle(self.screen, (255, 255, 255), (puck_x, puck_y), 9, 1)

        # 5.3 FCz 4D Кинематический Гироскоп Грува
        fcz_x = 750
        fcz_act = telemetry.get("fcz_active", False)
        if fcz_act:
            self.screen.blit(self.font_b.render(f"FCz [ГРУВ: {telemetry.get('fcz_concept','')[:8]}]", True, (100, 255, 120)), (fcz_x, by + 12))
            rcx, rcy = fcz_x + 100, by + 140
            pygame.draw.circle(self.screen, (20, 30, 42), (rcx, rcy), 70)
            pygame.draw.circle(self.screen, (40, 60, 80), (rcx, rcy), 70, 1)
            lx, ly = telemetry.get("fcz_lx", 0.0), telemetry.get("fcz_ly", 0.0)
            ry_val = telemetry.get("fcz_ry", 0.0)
            v_col = (100, 255, 120) if ry_val >= 0 else (100, 180, 255)
            pygame.draw.line(self.screen, v_col, (rcx, rcy), (int(rcx + lx * 60), int(rcy - ly * 60)), 3)
            pygame.draw.circle(self.screen, (255, 255, 255), (int(rcx + lx * 60), int(rcy - ly * 60)), 4)
            self.screen.blit(self.font_s.render(f"Опережение ry: {ry_val:+.2f}", True, v_col), (fcz_x + 35, by + 235))
        else:
            self.screen.blit(self.font_b.render("FCz: [ОТКЛЮЧЕН]", True, (70, 80, 95)), (fcz_x, by + 12))
            pygame.draw.circle(self.screen, (16, 20, 28), (fcz_x + 100, by + 140), 70, 1)

        # 5.4 Палитра активных музыкальных тем
        pal_x = 1050
        self.screen.blit(self.font_b.render(f"АКТИВНЫЙ МУЗЫКАЛЬНЫЙ ЛОР ({len(self.concept_colors)} ТЕМ):", True, (100, 180, 255)), (pal_x, by + 12))
        for i in range(min(8, n_sec)):
            name = names[i] if i < len(names) else ""
            c_id = indices[i] if i < len(indices) else 0
            c_col = self.concept_colors[c_id % len(self.concept_colors)]
            cx_b = pal_x + (i % 4) * 175
            cy_b = by + 45 + (i // 4) * 85
            pygame.draw.rect(self.screen, (20, 28, 40), (cx_b, cy_b, 165, 70), border_radius=6)
            pygame.draw.rect(self.screen, c_col, (cx_b, cy_b, 165, 70), 1, border_radius=6)
            self.screen.blit(self.font_b.render(f"S{i+1}: {name[:11]}", True, c_col), (cx_b + 8, cy_b + 26))

        # Строка переключения
        hot_s = f"👉 [TAB] Dev {self.selected_dev_idx} | Роли: [1]AFz [2]F3 [3]F4 [4]FCz [5]Fpz [0]ВЫКЛ | [ [ ] ] Чанк | - = Темп"
        self.screen.blit(self.font_s.render(hot_s, True, (0, 255, 200)), (25, HEIGHT - 20))
        pygame.display.flip()

    def close(self):
        pygame.quit()

```

# music_render_logic.py
```music_render_logic.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: REALTIME B=1 MUSIC RENDER LOGIC (ANTI-GARGLE & FLOAT32 ENCODEC)
===================================================================================
- EnCodec (`compression_model`) всегда остаётся в float32 (как в оригинальном
  AudioCraft) — исключены насыщения/трески LSTM в fp16.
- Сохранена полная энтропия сэмплинга (1.0 * g_det_base, без сжатия температуры
  в 0.65x) + добавлен мягкий детектор зацикливания кодбуков c2/c3 (период 1..4
  кадра >= 5 шагов подряд), мгновенно прерывающий акустическое "булькание" за 20 мс.
===================================================================================
"""

from __future__ import annotations
from typing import Optional, Tuple, List
import time
import numpy as np
import torch
import torch.nn.functional as F

from audiocraft.models import MusicGen
from audiocraft.models.lm import LMModel
from audiocraft.modules.transformer import set_efficient_attention_backend

from neuro_vram_bus import HardwareVRAMBus
from musicgen_fast_kernels import (
    DEVICE,
    apply_audiocraft_fast_patches,
    prepare_lm_fast_weights,
    encode_clean_64_t5,
    set_active_t5_embeds,
    invalidate_cross_attention_cache,
    ExactStreamingEncodecDecoder,
)

SAMPLE_RATE = 32000
FRAME_RATE = 50
MIN_BLOCK_SEC = 1.0 / float(FRAME_RATE)  # 0.02s (1 токен = 20 мс)
MAX_IN_DIST_KV_POS = 1200                # 24 сек внутри 30-сек (1500) окна обучения MusicGen


class NeuroMusicRenderer:
    def __init__(self, model_name: str = "facebook/musicgen-small",
                 stochastic: float = 0.0, unassigned_stochastic: float = 1.0,
                 wm_radius: float = 0.25, run_benchmark: bool = True):
        self.device = DEVICE
        self.model_name = model_name
        self.stochastic = float(np.clip(stochastic, 0.0, 1.0))
        self.unassigned_stochastic = float(np.clip(unassigned_stochastic, 0.0, 1.0))
        self.wm_radius = float(np.clip(wm_radius, 0.0, 1.0))

        apply_audiocraft_fast_patches()
        set_efficient_attention_backend('torch')

        self.mg: Optional[MusicGen] = None
        self.t5_cond = None
        self.proj_120_to_768: Optional[torch.Tensor] = None
        self.global_svd_bases_64x768: Optional[torch.Tensor] = None
        self.empty_embed_t: Optional[torch.Tensor] = None
        self.empty_embed_64x768: Optional[np.ndarray] = None

        self.stream_decoder: Optional[ExactStreamingEncodecDecoder] = None
        self.vram_bus = HardwareVRAMBus()

        self.current_diag_seq: Optional[torch.Tensor] = None
        self.pending_stream_token: Optional[torch.Tensor] = None
        self._stream_ctx = None
        self._stream_active: bool = False
        self.stream_kv_pos: int = 0
        self.smooth_wm_drift: Optional[torch.Tensor] = None
        self.absolute_token_step: int = 0
        self.cached_tokenized = None
        self.current_block = 0.16
        self.ema_rtf = 1.8

        g_proj = torch.Generator(device=self.device).manual_seed(777)
        self.wm_600_to_4x50 = F.normalize(
            torch.randn((4, 600, 50), generator=g_proj, device=self.device, dtype=torch.float32),
            p=2, dim=1
        )

        g_det = torch.Generator(device=self.device).manual_seed(424242)
        u_det = torch.empty((8192, 4, 50), device=self.device, dtype=torch.float32).uniform_(
            1e-6, 1.0 - 1e-6, generator=g_det
        )
        self.det_gumbel_table = (-torch.log(-torch.log(u_det))).contiguous()
        self._cb_idx_4 = torch.arange(4, device=self.device, dtype=torch.long)
        self._cb_delay_4 = torch.arange(4, device=self.device, dtype=torch.long)

        self.last_profile = {
            "t5_ms": 0.0,
            "lm_loop_ms": 0.0,
            "per_step_ms": 0.0,
            "encodec_ms": 0.0,
            "steps_count": 0,
            "ctx_tokens": 0
        }

        self._load_model(model_name, is_initial=True)
        if run_benchmark:
            self.run_startup_diagnostics()

    def _close_lm_streaming(self):
        if self._stream_active and self._stream_ctx is not None:
            try:
                self._stream_ctx.__exit__(None, None, None)
            except Exception:
                pass
        self._stream_ctx = None
        self._stream_active = False
        self.stream_kv_pos = 0

    def _open_lm_streaming(self, lm: LMModel):
        self._close_lm_streaming()
        self._stream_ctx = lm.streaming()
        self._stream_ctx.__enter__()
        self._stream_active = True
        self.stream_kv_pos = 0

    def _load_model(self, model_name: str, is_initial: bool = False):
        self._close_lm_streaming()
        if self.mg is not None:
            del self.mg
            torch.cuda.empty_cache()

        self.model_name = model_name
        self.mg = MusicGen.get_pretrained(model_name, device=self.device)
        self.mg.lm.eval()
        self.mg.compression_model.eval()
        if self.device.type == 'cuda':
            self.mg.lm.to(torch.float16)
            # EnCodec (LSTM + ConvTranspose) должен оставаться в float32 против треска/насыщения:
            self.mg.compression_model.to(torch.float32)

        prepare_lm_fast_weights(self.mg.lm)
        self.t5_cond = self.mg.lm.condition_provider.conditioners['description']
        self.stream_decoder = ExactStreamingEncodecDecoder(
            self.mg.compression_model, pad_tokens=32, lookahead_tokens=8
        )
        self.cached_tokenized = None
        self.reset_stream()

        if is_initial:
            raw_emb = self.t5_cond.t5.shared.weight.detach().to(torch.float32)
            mean_tok_norm = float(torch.norm(raw_emb, p=2, dim=-1).mean().item())
            norm_emb = raw_emb / (torch.norm(raw_emb, dim=-1, keepdim=True) + 1e-7)
            _, _, V_all = torch.pca_lowrank(norm_emb, q=120)
            self.proj_120_to_768 = V_all[:, :120].T.contiguous().to(self.device)
            self.global_svd_bases_64x768 = (
                F.normalize(V_all[:, :64].T.contiguous(), p=2, dim=-1) * mean_tok_norm
            ).to(self.device)

            with torch.inference_mode(), self.t5_cond.autocast:
                self.empty_embed_t = encode_clean_64_t5(self.t5_cond, "")
                self.empty_embed_64x768 = self.empty_embed_t.cpu().numpy()

    def switch_model(self, new_model_name: str) -> str:
        clean_name = str(new_model_name or "facebook/musicgen-small").strip()
        print(f"🔄 [MUSIC-RENDERER] Смена модели на: {clean_name}...", flush=True)
        self._load_model(clean_name, is_initial=False)
        return clean_name

    def reset_stream(self):
        self._close_lm_streaming()
        self.current_diag_seq = None
        self.pending_stream_token = None
        self.absolute_token_step = 0
        if self.stream_decoder:
            self.stream_decoder.reset()
        self.ema_rtf = 1.8
        self.current_block = 0.16

    @torch.no_grad()
    def encode_lore_prompts(self, prompts: List[str]) -> dict:
        cleaned = [str(p).strip() for p in prompts if str(p).strip()]
        encoded_bases = []
        with torch.inference_mode(), self.t5_cond.autocast:
            for p in cleaned:
                encoded_bases.append(encode_clean_64_t5(self.t5_cond, p).cpu().numpy())
        return {
            'status': 'ok',
            'c_bases': encoded_bases,
            'empty_embed': self.empty_embed_64x768,
            'global_svd_bases': self.global_svd_bases_64x768.cpu().numpy(),
            'proj_120_to_768': self.proj_120_to_768.cpu().numpy()
        }

    @torch.no_grad()
    def _build_full_rank_wm_bias_4xK(
        self,
        wm_5x5x32x120: torch.Tensor,
        active_codebook_mask_4: Optional[torch.Tensor],
        k_eff: int,
        dt_sec: float,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w_f = wm_5x5x32x120 if (wm_5x5x32x120.device == device and wm_5x5x32x120.dtype == torch.float32) else wm_5x5x32x120.to(device=device, dtype=torch.float32)
        lerp_alpha = float(min(0.35, max(0.01, dt_sec * 0.25)))
        if self.smooth_wm_drift is None or self.smooth_wm_drift.shape != w_f.shape:
            self.smooth_wm_drift = w_f.clone()
        else:
            self.smooth_wm_drift.lerp_(w_f, lerp_alpha)

        dyn_wm = w_f - self.smooth_wm_drift * 0.85
        wm_energy_t = torch.norm(dyn_wm)
        sig_gate_t = torch.tanh(wm_energy_t * 5.0)

        dyn_5x32x600 = dyn_wm.permute(0, 2, 1, 3).reshape(5, 32, 600)

        if active_codebook_mask_4 is not None:
            m4 = active_codebook_mask_4.to(device=device, dtype=torch.float32)
            reg_act_5 = torch.stack([m4[0], m4[3], m4[1], m4[2], m4[0]], dim=0)
        else:
            reg_act_5 = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)

        has_any = torch.any(reg_act_5 > 0.5)
        reg_act_5 = torch.where(has_any, reg_act_5, torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0], device=device))

        reg_w_5 = torch.where(reg_act_5 > 0.5, torch.tensor(3.0, device=device), torch.tensor(0.35, device=device))
        reg_w_5 = (reg_w_5 / reg_w_5.sum()).view(5, 1, 1)

        global_32x600 = torch.sum(dyn_5x32x600 * reg_w_5, dim=0)
        cb0_32x600 = global_32x600 * 0.65 + (dyn_5x32x600[0] * 0.5 + dyn_5x32x600[4] * 0.5) * 0.35
        cb1_32x600 = global_32x600 * 0.65 + dyn_5x32x600[2] * 0.35
        cb2_32x600 = global_32x600 * 0.65 + dyn_5x32x600[3] * 0.35
        cb3_32x600 = global_32x600 * 0.65 + dyn_5x32x600[1] * 0.35
        cb_4x600 = torch.stack([cb0_32x600, cb1_32x600, cb2_32x600, cb3_32x600], dim=0).mean(dim=1)

        raw_bias_4xK = torch.bmm(cb_4x600.unsqueeze(1), self.wm_600_to_4x50[:, :, :k_eff]).squeeze(1)
        b_std = raw_bias_4xK.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
        norm_bias_4xK = (raw_bias_4xK - raw_bias_4xK.mean(dim=-1, keepdim=True)) / b_std
        return norm_bias_4xK.contiguous(), sig_gate_t

    @torch.no_grad()
    def _detect_buzz_loop(self, recent_seq: torch.Tensor) -> bool:
        """
        Детектирует акустическое булькание/треск (точный повтор коротких циклов периода 1..4
        в верхних кодбуках c2 и c3 на протяжении >= 5 шагов подряд).
        """
        if recent_seq.shape[-1] < 12:
            return False
        tail = recent_seq[0, 2:4, -12:]  # [2, 12]
        for p in (1, 2, 3, 4):
            # Проверяем последние 5 токенов на совпадение с шагом t-p в обоих кодбуках c2 и c3
            if torch.all(tail[:, -5:] == tail[:, -5 - p : -p]):
                return True
        return False

    @torch.no_grad()
    def step_continuous_diagonal_stream(
        self,
        conditions: list,
        gen_frames: int,
        ctx_frames: int,
        temp: float = 1.0,
        top_k: int = 250,
        stochastic: float = 0.0,
        unassigned_stochastic: float = 1.0,
        wm_radius: float = 0.25,
        wm_5x5x32x120: Optional[torch.Tensor] = None,
        active_codebook_mask_4: Optional[torch.Tensor] = None,
        deterministic_seed_lock: bool = False
    ) -> torch.Tensor:
        lm: LMModel = self.mg.lm
        t_start_t5 = time.perf_counter()
        device = next(iter(lm.parameters())).device

        if conditions:
            if self.cached_tokenized is None:
                self.cached_tokenized = lm.condition_provider.tokenize(conditions)
            invalidate_cross_attention_cache(lm)
            cfg_conditions = lm.condition_provider(self.cached_tokenized)
            cross_attn_src = cfg_conditions['description'][0]
        else:
            cross_attn_src = None

        if not hasattr(lm, '_fused_head_w_T'):
            prepare_lm_fast_weights(lm)

        self.last_profile["t5_ms"] = (time.perf_counter() - t_start_t5) * 1000.0
        t_start_lm = time.perf_counter()

        B, K = 1, lm.num_codebooks
        special_id = lm.special_token_id
        k_eff = max(1, min(int(top_k), 50))
        inv_temp = 1.0 / max(0.05, float(temp))
        stoch_act = float(np.clip(stochastic, 0.0, 1.0))
        stoch_unass = float(np.clip(unassigned_stochastic, 0.0, 1.0))
        rad = float(np.clip(wm_radius, 0.0, 1.0))

        if active_codebook_mask_4 is not None:
            cb_mask = active_codebook_mask_4.to(device=device, dtype=torch.float32).view(1, 4, 1)
            has_any_cb = torch.any(cb_mask > 0.5)
            eff_mask = torch.where(has_any_cb, torch.clamp(cb_mask + 0.75, 0.0, 1.0), torch.tensor(1.0, device=device))
            cb_stoch_1x4x1 = eff_mask * stoch_act + (1.0 - eff_mask) * stoch_unass
        else:
            cb_stoch_1x4x1 = torch.full((1, 4, 1), stoch_act, device=device, dtype=torch.float32)

        min_stoch = min(stoch_act, stoch_unass)
        gen_frames = max(1, int(gen_frames))
        keep_ctx = max(16, int(ctx_frames))

        wm_bias_4xK = None
        sig_gate_t = None
        if wm_5x5x32x120 is not None and min_stoch < 0.999:
            wm_bias_4xK, sig_gate_t = self._build_full_rank_wm_bias_4xK(
                wm_5x5x32x120, active_codebook_mask_4, k_eff,
                dt_sec=float(gen_frames) / float(FRAME_RATE), device=device
            )

        is_first_boot = (self.current_diag_seq is None) or (self.pending_stream_token is None)
        lookahead_extra = self.stream_decoder.lookahead_tokens if self.stream_decoder is not None else 8

        fused_emb_w = lm._fused_emb_weight
        emb_offsets = lm._emb_offsets
        head_w_T = lm._fused_head_w_T
        head_b = lm._fused_head_b

        if is_first_boot:
            self._open_lm_streaming(lm)
            steps_to_run = gen_frames + lookahead_extra + 4
            work_seq = torch.full((B, K, steps_to_run + 1), special_id, dtype=torch.long, device=device)
            start_step = 1
            self.last_profile["ctx_tokens"] = 0
        else:
            if (not self._stream_active) or (self.stream_kv_pos + gen_frames > MAX_IN_DIST_KV_POS):
                self._open_lm_streaming(lm)
                ctx_slice = self.current_diag_seq[..., -keep_ctx:]
                prefill_seq = ctx_slice[..., :-1]
                if prefill_seq.shape[-1] > 0:
                    prefill_in = F.embedding(prefill_seq + emb_offsets, fused_emb_w).sum(dim=1)
                    _ = lm.transformer(prefill_in, cross_attention_src=cross_attn_src)
                    self.stream_kv_pos = int(prefill_seq.shape[-1])
                self.pending_stream_token = ctx_slice[..., -1:].contiguous()

            self.last_profile["ctx_tokens"] = self.stream_kv_pos
            work_seq = torch.zeros((B, K, 1 + gen_frames), dtype=torch.long, device=device)
            work_seq[..., 0:1] = self.pending_stream_token
            start_step = 1
            steps_to_run = gen_frames

        total_seq_len = work_seq.shape[-1]

        for offset in range(start_step, total_seq_len):
            curr_abs_t = self.absolute_token_step
            curr_sequence = work_seq[..., offset - 1:offset]
            input_ = F.embedding(curr_sequence + emb_offsets, fused_emb_w).sum(dim=1)

            out = lm.transformer(input_, cross_attention_src=cross_attn_src)
            self.stream_kv_pos += 1
            if lm.out_norm is not None:
                out = lm.out_norm(out)

            out_last = out[:, -1, :].unsqueeze(0).expand(4, B, -1)
            if head_b is not None:
                logits = torch.baddbmm(head_b.unsqueeze(1), out_last, head_w_T)
            else:
                logits = torch.bmm(out_last, head_w_T)

            logits = logits.permute(1, 0, 2)
            if temp > 0.0:
                top_logits, top_indices = torch.topk(logits * inv_temp, k=k_eff, dim=-1)

                t_cb = (curr_abs_t - self._cb_delay_4).clamp(min=0) % 8192
                if deterministic_seed_lock:
                    g_rand = self.det_gumbel_table[t_cb, self._cb_idx_4, :k_eff].unsqueeze(0).to(top_logits.dtype)
                else:
                    u_rand = torch.empty_like(top_logits).uniform_(1e-6, 1.0 - 1e-6)
                    g_rand = -torch.log(-torch.log(u_rand))

                if min_stoch >= 0.999 or wm_bias_4xK is None:
                    score = top_logits + g_rand
                else:
                    # Сохраняем полную энтропию Gumbel (1.0 * g_det_base), не сжимая температуру!
                    g_det_base = self.det_gumbel_table[t_cb, self._cb_idx_4, :k_eff].unsqueeze(0).to(top_logits.dtype)
                    wm_bias = wm_bias_4xK.unsqueeze(0).to(top_logits.dtype)
                    eff_mod = (rad * sig_gate_t).to(top_logits.dtype)
                    det_carrier = g_det_base + wm_bias * (0.40 * eff_mod)
                    s_mask = cb_stoch_1x4x1.to(top_logits.dtype)
                    score = top_logits + (s_mask * g_rand) + ((1.0 - s_mask) * det_carrier)

                # Анти-цикл от "ьрьрьрьр" булькания: если верхние кодбуки застряли в 1..4-шаговой петле,
                # сбиваем петлю свежим случайным сэмплом (не затрагивая тесты с deterministic_seed_lock):
                if (not deterministic_seed_lock) and (offset >= 12 or self.current_diag_seq is not None):
                    hist_check = work_seq[..., :offset] if offset >= 12 else (
                        torch.cat([self.current_diag_seq[..., -12:], work_seq[..., 1:offset]], dim=-1)
                        if self.current_diag_seq is not None else work_seq[..., :offset]
                    )
                    if self._detect_buzz_loop(hist_check):
                        u_esc = torch.empty_like(top_logits).uniform_(1e-6, 1.0 - 1e-6)
                        g_esc = -torch.log(-torch.log(u_esc))
                        last_toks = hist_check[:, :, -1:]
                        rep_mask = (top_indices == last_toks).to(top_logits.dtype)
                        score = top_logits + g_esc - rep_mask * 5.0

                sample_idx = torch.argmax(score, dim=-1, keepdim=True)
                next_token = torch.gather(top_indices, -1, sample_idx)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            if is_first_boot and offset < 4:
                for k_i in range(K):
                    if offset <= k_i:
                        next_token[:, k_i, :] = special_id

            work_seq[..., offset:offset + 1] = next_token
            self.absolute_token_step += 1

        lm_ms = (time.perf_counter() - t_start_lm) * 1000.0
        self.last_profile["lm_loop_ms"] = lm_ms
        self.last_profile["steps_count"] = max(1, steps_to_run)
        self.last_profile["per_step_ms"] = lm_ms / max(1, steps_to_run)

        self.pending_stream_token = work_seq[..., -1:].contiguous()

        if is_first_boot:
            self.current_diag_seq = work_seq[..., -1500:].contiguous()
            n_extract = steps_to_run - 4
        else:
            new_toks = work_seq[..., 1:]
            self.current_diag_seq = torch.cat([self.current_diag_seq, new_toks], dim=-1)[..., -1500:].contiguous()
            n_extract = gen_frames

        seq_len_hist = self.current_diag_seq.shape[-1]
        s_start = seq_len_hist - n_extract

        c0 = self.current_diag_seq[:, 0, s_start - 3: seq_len_hist - 3]
        c1 = self.current_diag_seq[:, 1, s_start - 2: seq_len_hist - 2]
        c2 = self.current_diag_seq[:, 2, s_start - 1: seq_len_hist - 1]
        c3 = self.current_diag_seq[:, 3, s_start:     seq_len_hist]
        ready_audio_codes = torch.stack([c0, c1, c2, c3], dim=1).clamp(0, lm.card - 1)
        return ready_audio_codes

    def adapt_block_and_pacing(
        self,
        gen_time: float,
        raw_audio_duration: float,
        current_block: float,
        user_target_block: float,
        queue_sec: float,
        queue_chunks: int = 0,
        target_buffer_count: int = 2,
        safety_factor: float = 1.0
    ) -> Tuple[float, float, float]:
        gen_time = max(gen_time, 0.001)
        real_rtf = raw_audio_duration / gen_time
        self.ema_rtf = self.ema_rtf * 0.70 + real_rtf * 0.30
        eff_rtf = min(real_rtf, self.ema_rtf)

        target_buf = max(1, int(target_buffer_count))
        play_speed = 1.0

        if user_target_block <= 0.0:
            max_auto_block = 0.80
            if queue_chunks >= target_buf + 1 and real_rtf > 1.25:
                shrink = 0.85 if real_rtf > 1.60 else 0.92
                current_block = max(MIN_BLOCK_SEC, current_block * shrink)
            elif queue_chunks == 0 or real_rtf < 0.95:
                grow_step = max(MIN_BLOCK_SEC, current_block * 0.25)
                current_block = min(max_auto_block, current_block + grow_step)

            current_block = float(np.clip(current_block, MIN_BLOCK_SEC, max_auto_block))
        else:
            current_block = max(MIN_BLOCK_SEC, float(user_target_block))

        if eff_rtf < 0.90:
            margin = 0.92 if queue_chunks < target_buf else 0.96
            target_speed = (eff_rtf * margin) / max(0.5, float(safety_factor))
            play_speed = float(np.clip(target_speed, 0.40, 1.0))
        else:
            play_speed = 1.0

        return current_block, real_rtf, play_speed

    @torch.no_grad()
    def generate_step(self, msg: dict) -> Tuple[dict, float]:
        t0 = time.perf_counter()
        embeds_np = msg.get('t5_embeds')
        wm_np = msg.get('wm_5x5x32x120')
        cb_mask_np = msg.get('active_codebook_mask_4')
        user_target_block = float(msg.get('block_sec', 0.0))
        context_sec = float(msg.get('context_sec', 3.6))
        temp = float(msg.get('temp', 1.0))
        top_k = int(msg.get('top_k', 250))
        safety_factor = float(msg.get('safety_factor', 1.0))
        queue_sec = float(msg.get('queue_sec', 0.0))
        queue_chunks = int(msg.get('queue_chunks', 0))
        target_buffer_count = int(msg.get('target_buffer_count', 2))
        is_reset = bool(msg.get('is_reset', False))
        lock_speed = bool(msg.get('lock_speed', False))

        stoch = float(msg.get('stochastic', self.stochastic))
        unass_stoch = float(msg.get('unassigned_stochastic', self.unassigned_stochastic))
        rad = float(msg.get('wm_radius', self.wm_radius))

        self.vram_bus.try_attach_to_existing_vram()
        has_vram_bus = (self.vram_bus.attached_pid > 0)

        if embeds_np is not None:
            set_active_t5_embeds(torch.from_numpy(embeds_np).to(self.device))
        elif has_vram_bus:
            set_active_t5_embeds(self.vram_bus.live_music_64x768)

        if wm_np is not None:
            wm_tensor = torch.from_numpy(wm_np).to(self.device, dtype=torch.float32)
        elif has_vram_bus:
            wm_tensor = self.vram_bus.wm_field_5x5x32x120
        else:
            wm_tensor = None

        cb_mask_t = None
        if cb_mask_np is not None:
            cb_mask_t = torch.tensor(cb_mask_np, dtype=torch.float32, device=self.device)

        if is_reset:
            self.reset_stream()
            self.current_block = max(MIN_BLOCK_SEC, user_target_block) if user_target_block > 0.0 else 0.16

        if user_target_block > 0.0:
            self.current_block = max(MIN_BLOCK_SEC, user_target_block)

        gen_tokens = max(1, int(round(self.current_block * FRAME_RATE)))
        ctx_frames = max(16, int(round(context_sec * FRAME_RATE)))
        attributes = [self.mg._prepare_tokens_and_attributes([""], None)[0][0]]

        with torch.inference_mode(), self.mg.autocast:
            ready_codes = self.step_continuous_diagonal_stream(
                conditions=attributes,
                gen_frames=gen_tokens,
                ctx_frames=ctx_frames,
                temp=temp,
                top_k=top_k,
                stochastic=stoch,
                unassigned_stochastic=unass_stoch,
                wm_radius=rad,
                wm_5x5x32x120=wm_tensor,
                active_codebook_mask_4=cb_mask_t
            )

        # EnCodec декодирование строго в float32 вне fp16 autocast:
        with torch.inference_mode():
            t_enc = time.perf_counter()
            pcm_tensor = self.stream_decoder.decode_exact_tokens(ready_codes)
            pcm_clean = torch.tanh(pcm_tensor * 0.95)
            self.last_profile["encodec_ms"] = (time.perf_counter() - t_enc) * 1000.0

        raw_audio_len = gen_tokens / float(FRAME_RATE)
        gen_time = time.perf_counter() - t0

        if lock_speed:
            real_rtf = raw_audio_len / max(gen_time, 0.001)
            play_speed = 1.0
        else:
            self.current_block, real_rtf, play_speed = self.adapt_block_and_pacing(
                gen_time=gen_time,
                raw_audio_duration=raw_audio_len,
                current_block=self.current_block,
                user_target_block=user_target_block,
                queue_sec=queue_sec,
                queue_chunks=queue_chunks,
                target_buffer_count=target_buffer_count,
                safety_factor=safety_factor
            )

        if play_speed < 0.995 and not lock_speed:
            orig_samples = pcm_clean.shape[-1]
            stretched_samples = max(orig_samples, int(round(orig_samples / play_speed)))
            pcm_stretched = F.interpolate(
                pcm_clean.float(), size=stretched_samples, mode='linear', align_corners=False
            )
            pcm = pcm_stretched[0, 0].cpu().numpy()
        else:
            pcm = pcm_clean[0, 0].cpu().float().numpy()

        resp = {
            'pcm': pcm,
            'gen_time': gen_time,
            'audio_len': len(pcm) / float(SAMPLE_RATE),
            'rtf': real_rtf,
            'play_speed': play_speed,
            'actual_block': raw_audio_len
        }
        return resp, 0.0

    def run_startup_diagnostics(self):
        print("\n" + "=" * 90)
        print("🔬 [ТЕСТ ИНВАРИАНТНОСТИ И СТЫКОВКИ БЛОКОВ: 0.1s x 12 VS 1.2s x 1]")
        print("=" * 90)
        set_active_t5_embeds(self.empty_embed_t)
        self.cached_tokenized = None
        attributes = [self.mg._prepare_tokens_and_attributes([""], None)[0][0]]

        self.reset_stream()
        tokens_small_list = []
        pcm_small_list = []
        for _ in range(12):
            with torch.inference_mode(), self.mg.autocast:
                toks = self.step_continuous_diagonal_stream(
                    attributes, gen_frames=5, ctx_frames=360,
                    stochastic=1.0, deterministic_seed_lock=True
                )
            tokens_small_list.append(toks)
            with torch.inference_mode():
                pcm_small_list.append(self.stream_decoder.decode_exact_tokens(toks))
        full_tokens_small = torch.cat(tokens_small_list, dim=-1)
        full_pcm_small = torch.cat(pcm_small_list, dim=-1)[0, 0]

        self.reset_stream()
        with torch.inference_mode(), self.mg.autocast:
            full_tokens_large = self.step_continuous_diagonal_stream(
                attributes, gen_frames=60, ctx_frames=360,
                stochastic=1.0, deterministic_seed_lock=True
            )
        with torch.inference_mode():
            full_pcm_large = self.stream_decoder.decode_exact_tokens(full_tokens_large)[0, 0]

        is_exact_tokens = torch.equal(full_tokens_small, full_tokens_large)
        min_len = min(len(full_pcm_small), len(full_pcm_large))
        seam_indices = [k * 3200 for k in range(1, 12)]
        max_seam_err = max(
            float(torch.max(torch.abs(full_pcm_small[idx - 16:idx + 16] - full_pcm_large[idx - 16:idx + 16])).item())
            for idx in seam_indices if idx + 16 <= min_len
        )

        print(f"👉 1. Токены (0.1s x 12 vs 1.2s x 1):                {'✅ 100% ПОБИТОВО ИДЕНТИЧНО' if is_exact_tokens else '❌ РАЗЛИЧАЮТСЯ'}")
        print(f"👉 2. Погрешность волны PCM на 11 стыках блоков:     max_err = {max_seam_err:.5f} {'✅ БЕЗ СКЛЕЕК' if max_seam_err < 0.05 else '⚠️ ЗАМЕТЕН СТЫК'}")
        print("-" * 90)
        print(f"{'Режим (Block / Context)':<28} | {'CtxТок':<6} | {'Шагов':<6} | {'LM Loop':<9} | {'1 Шаг':<8} | {'EnCodec':<7} | {'ЧИСТЫЙ RTF'}")
        print("-" * 90)

        for b_sec, c_sec in [(0.02, 3.6), (0.10, 3.6), (0.20, 3.6), (0.50, 3.6), (1.20, 3.6)]:
            self.reset_stream()
            gen_f = max(1, int(round(b_sec * FRAME_RATE)))
            ctx_f = max(16, int(round(c_sec * FRAME_RATE)))
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode(), self.mg.autocast:
                codes = self.step_continuous_diagonal_stream(attributes, gen_frames=gen_f, ctx_frames=ctx_f, stochastic=self.stochastic)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            t_enc0 = time.perf_counter()
            with torch.inference_mode():
                _ = self.stream_decoder.decode_exact_tokens(codes)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            enc_ms = (time.perf_counter() - t_enc0) * 1000.0
            total_s = time.perf_counter() - t0
            rtf = (gen_f / float(FRAME_RATE)) / total_s
            print(
                f"Block {b_sec:4.2f}s / Ctx {c_sec:4.2f}s    | "
                f"{self.last_profile['ctx_tokens']:<6d} | "
                f"{self.last_profile['steps_count']:<6d} | "
                f"{self.last_profile['lm_loop_ms']:6.1f} ms | "
                f"{self.last_profile['per_step_ms']:5.2f} ms | "
                f"{enc_ms:4.1f} ms | "
                f"👉 {rtf:5.2f}x"
            )
        print("=" * 90 + "\n", flush=True)
        self.reset_stream()

```

# train_ltx_physics_lora.py
```train_ltx_physics_lora.py
#!/usr/bin/env python3
"""
train_ltx_physics_lora.py (v3) — Обучение LoRA для LTX-Video 0.9.8-2B-Distilled с:
  1) Motion-Weighted Rectified Flow Loss (25x-40x вес на реально движущихся токенах -> шарик НЕ растворяется!).
  2) |dt|-взвешенная выборка DISTILLED_SIGMAS_8 (84% обучения идёт в активные шаги 0.975 -> 0.422).
  3) Автоматический визуальный тест всех 4 направлений (verify_4dirs.png) сразу после обучения!
"""

from __future__ import annotations
import argparse
import gc
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import (
    AutoencoderKLLTXVideo,
    FlowMatchEulerDiscreteScheduler,
    LTXVideoTransformer3DModel,
)
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, BitsAndBytesConfig, T5EncoderModel

from neuro_ltx_backend import (
    DISTILLED_CKPT_FILENAME,
    DISTILLED_SIGMAS_8,
    MODEL_REPO,
    QUANT_T5_DIR,
    is_saved_t5_valid,
    quantize_model_inplace_bnb,
)

# Веса пропорциональны реальному размеру шага Эйлера |dt| в LTX 0.9.8-Distilled!
DISTILLED_SIGMA_WEIGHTS = [0.04, 0.04, 0.04, 0.04, 0.12, 0.22, 0.24, 0.26]


def load_video_rgb_tensor(video_path: Path, max_frames: int) -> torch.Tensor:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Empty video: {video_path}")
    arr = np.stack(frames, axis=0)
    tsf = 8
    valid_n = ((arr.shape[0] - 1) // tsf) * tsf + 1
    arr = arr[:valid_n]
    vid = torch.from_numpy(arr).float().permute(3, 0, 1, 2).unsqueeze(0)
    return vid / 127.5 - 1.0


@torch.no_grad()
def phase1_preencode_dataset(
    dataset_dir: Path,
    cache_dir: Path,
    ckpt_path: str,
    device: torch.device,
    dtype: torch.dtype,
    max_frames: int = 17,
):
    lat_dir = cache_dir / "latents"
    txt_dir = cache_dir / "text"
    lat_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        json.loads(line)
        for line in (dataset_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    unique_prompts = sorted({r["prompt"] for r in rows})
    prompt_to_file = {p: txt_dir / f"prompt_{i:03d}.pt" for i, p in enumerate(unique_prompts)}
    missing_prompts = [p for p, f in prompt_to_file.items() if not f.exists()]

    if missing_prompts:
        print(f"📝 [PHASE 1A] Кодирование {len(missing_prompts)} промптов через T5-XXL...")
        if is_saved_t5_valid(QUANT_T5_DIR):
            tok = AutoTokenizer.from_pretrained(str(QUANT_T5_DIR))
            t5 = T5EncoderModel.from_pretrained(
                str(QUANT_T5_DIR), torch_dtype=dtype, device_map="cuda", low_cpu_mem_usage=True
            ).eval()
        else:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True
            )
            tok = AutoTokenizer.from_pretrained(MODEL_REPO, subfolder="tokenizer")
            t5 = T5EncoderModel.from_pretrained(
                MODEL_REPO, subfolder="text_encoder", quantization_config=bnb_cfg,
                torch_dtype=dtype, device_map="cuda", low_cpu_mem_usage=True
            ).eval()

        for p in missing_prompts:
            inp = tok([p], padding="max_length", max_length=128, truncation=True, add_special_tokens=True, return_tensors="pt")
            ids = inp.input_ids.to(device)
            msk = inp.attention_mask.bool().to(device)
            emb = t5(ids, attention_mask=msk)[0].to(torch.float16).cpu()
            torch.save({"embeds": emb, "mask": msk.cpu(), "text": p}, str(prompt_to_file[p]))

        del t5, tok
        gc.collect()
        torch.cuda.empty_cache()

    missing_vids = [
        (i, r) for i, r in enumerate(rows) if not (lat_dir / f"clip_{i:05d}.pt").exists()
    ]
    if missing_vids:
        print(f"🎬 [PHASE 1B] Кодирование {len(missing_vids)} видео в латенты 3D-VAE...")
        vae = AutoencoderKLLTXVideo.from_single_file(ckpt_path, torch_dtype=dtype).to(device).eval()
        lat_mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(device=device, dtype=torch.float32)
        lat_std = vae.latents_std.view(1, -1, 1, 1, 1).to(device=device, dtype=torch.float32)
        scale_f = float(vae.config.scaling_factor)

        for i, r in missing_vids:
            vid_t = load_video_rgb_tensor(dataset_dir / r["video"], max_frames=max_frames).to(device=device, dtype=dtype)
            enc = vae.encode(vid_t)
            raw_z = enc.latent_dist.mode() if hasattr(enc, "latent_dist") else enc.latents
            z0 = ((raw_z.float() - lat_mean) * scale_f / lat_std).to(torch.float16).cpu()
            torch.save(
                {"z0": z0, "prompt_file": str(prompt_to_file[r["prompt"]]), "action": r["action"]},
                str(lat_dir / f"clip_{i:05d}.pt"),
            )
            if (i + 1) % 100 == 0:
                print(f"   ... закодировано {i + 1}/{len(rows)}", flush=True)

        del vae
        gc.collect()
        torch.cuda.empty_cache()

    return sorted(lat_dir.glob("clip_*.pt")), prompt_to_file


def pack_latents_p1(z_5d: torch.Tensor) -> torch.Tensor:
    return z_5d.permute(0, 2, 3, 4, 1).flatten(1, 3).contiguous()


def unpack_latents_p1(z_3d: torch.Tensor, f: int, h: int, w: int) -> torch.Tensor:
    b = z_3d.size(0)
    return z_3d.reshape(b, f, h, w, -1).permute(0, 4, 1, 2, 3).contiguous()


def sample_dt_weighted_sigma(rng: random.Random) -> float:
    base_s = rng.choices(DISTILLED_SIGMAS_8, weights=DISTILLED_SIGMA_WEIGHTS, k=1)[0]
    return float(np.clip(base_s + rng.uniform(-0.01, 0.01), 0.15, 1.0))


@torch.no_grad()
def run_4dir_verification_grid(
    transformer: torch.nn.Module,
    ckpt_path: str,
    test_img_path: Path,
    prompt_to_file: dict[str, Path],
    out_png_path: Path,
    device: torch.device,
    dtype: torch.dtype,
):
    if not test_img_path.exists():
        return
    print("🔬 [VERIFY] Запуск встроенной проверки UP / DOWN / LEFT / RIGHT (8 шагов)...", flush=True)
    transformer.eval()
    gc.collect()
    torch.cuda.empty_cache()

    vae = AutoencoderKLLTXVideo.from_single_file(ckpt_path, torch_dtype=dtype).to(device).eval()
    lat_mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(device=device, dtype=torch.float32)
    lat_std = vae.latents_std.view(1, -1, 1, 1, 1).to(device=device, dtype=torch.float32)
    scale_f = float(vae.config.scaling_factor)

    bgr0 = cv2.imread(str(test_img_path))
    rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB)
    vid0 = torch.from_numpy(rgb0).float().permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=device, dtype=dtype) / 127.5 - 1.0
    enc0 = vae.encode(vid0)
    raw0 = enc0.latent_dist.mode() if hasattr(enc0, "latent_dist") else enc0.latents
    z_anchor = (raw0.float() - lat_mean) * scale_f / lat_std  # [1, 128, 1, H_lat, W_lat]

    _, c_lat, _, h_lat, w_lat = z_anchor.shape
    f_lat = 3  # 1 якорь + 2 будущих латента (17 кадров = 1.0с)
    rope_scale = (8.0 / 16.0, 32.0, 32.0)

    action_map = {
        "UP":    "move upward, ball glides up.",
        "DOWN":  "move downward, ball glides down.",
        "LEFT":  "move leftward, ball glides left.",
        "RIGHT": "move rightward, ball glides right.",
    }

    tiles = []
    start_tile = bgr0.copy()
    cv2.putText(start_tile, "START (t=0)", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    tiles.append(start_tile)

    for label, p_txt in action_map.items():
        if p_txt not in prompt_to_file:
            continue
        pd = torch.load(str(prompt_to_file[p_txt]), map_location="cpu")
        p_emb = pd["embeds"].to(device=device, dtype=dtype)
        p_msk = pd["mask"].to(device=device, dtype=torch.bool)

        sched = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=False, shift=1.0, shift_terminal=None)
        sched.set_timesteps(sigmas=DISTILLED_SIGMAS_8, device=device)

        gen = torch.Generator(device=device).manual_seed(42)
        lat_5d = torch.randn((1, c_lat, f_lat, h_lat, w_lat), generator=gen, device=device, dtype=torch.float32)
        lat_5d[:, :, :1] = z_anchor

        cond_m = torch.zeros((1, 1, f_lat, h_lat, w_lat), device=device, dtype=torch.float32)
        cond_m[:, :, :1] = 1.0
        cond_packed = pack_latents_p1(cond_m).squeeze(-1)

        for t in sched.timesteps:
            t_tok = t.expand(1).unsqueeze(-1).float() * (1.0 - cond_packed)
            v_pred = transformer(
                hidden_states=pack_latents_p1(lat_5d).to(dtype),
                encoder_hidden_states=p_emb,
                timestep=t_tok,
                encoder_attention_mask=p_msk,
                num_frames=f_lat,
                height=h_lat,
                width=w_lat,
                rope_interpolation_scale=rope_scale,
                return_dict=False,
            )[0].float()
            v_5d = unpack_latents_p1(v_pred, f_lat, h_lat, w_lat)
            pred_fut = sched.step(v_5d[:, :, 1:], t, lat_5d[:, :, 1:], return_dict=False)[0].float()
            lat_5d = torch.cat([z_anchor, pred_fut], dim=2)

        denorm = (lat_5d * lat_std / scale_f + lat_mean).to(dtype=vae.dtype)
        denorm = torch.cat([denorm, denorm[:, :, -1:].contiguous()], dim=2)
        vt = torch.tensor([0.05], device=device, dtype=denorm.dtype) if getattr(vae.config, "timestep_conditioning", False) else None
        dec = vae.decode(denorm, vt, return_dict=False)[0][:, :, :-8]
        last_rgb = ((dec[0, :, -1].permute(1, 2, 0).float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()
        last_bgr = cv2.cvtColor(last_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(last_bgr, f"{label} (t=1.0s)", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(last_bgr)

    grid_img = np.concatenate(tiles, axis=1)
    cv2.imwrite(str(out_png_path), grid_img)
    print(f"🖼️ [VERIFY] Сохранена проверка 4 направлений: {out_png_path}", flush=True)
    del vae
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Train Motion-Weighted 2D Physics LoRA (v3) for LTX-Video 0.9.8-2B")
    parser.add_argument("--dataset-dir", type=str, default="dataset_wm_maze_v3")
    parser.add_argument("--cache-dir", type=str, default="cache_wm_maze_v3")
    parser.add_argument("--out-lora", type=str, default="loras/wm_maze_physics_lora_v3")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=17)
    parser.add_argument("--motion-weight", type=float, default=28.0, help="Вес движущихся токенов против статичного фона")
    parser.add_argument("--nf4", action="store_true", default=True)
    parser.add_argument("--no-nf4", dest="nf4", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    ckpt_path = hf_hub_download(repo_id=MODEL_REPO, filename=DISTILLED_CKPT_FILENAME)

    sample_files, prompt_to_file = phase1_preencode_dataset(
        Path(args.dataset_dir), Path(args.cache_dir), ckpt_path, device, dtype, max_frames=args.max_frames
    )
    print(f"📦 [PHASE 2] Загрузка LTXVideoTransformer3DModel (nf4={args.nf4}, samples={len(sample_files)})...")

    transformer = LTXVideoTransformer3DModel.from_single_file(ckpt_path, torch_dtype=dtype)
    if args.nf4:
        quantize_model_inplace_bnb(transformer, quant_mode="nf4", compute_dtype=dtype, device=device)
    else:
        transformer.to(device)

    transformer.requires_grad_(False)
    transformer.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.0,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0", "net.0.proj", "net.2"],
    )
    transformer = get_peft_model(transformer, lora_cfg)
    transformer.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in transformer.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
    )

    prompt_ram_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    rope_scale = (8.0 / 16.0, 32.0, 32.0)

    global_step = 0
    transformer.train()

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(sample_files)
        epoch_loss = 0.0
        epoch_motion_mse = 0.0
        optimizer.zero_grad(set_to_none=True)

        for idx, fpath in enumerate(sample_files):
            item = torch.load(str(fpath), map_location="cpu")
            z0 = item["z0"].to(device=device, dtype=torch.float32)  # [1, 128, F_lat, H_lat, W_lat]
            p_file = item["prompt_file"]
            if p_file not in prompt_ram_cache:
                pd = torch.load(p_file, map_location="cpu")
                prompt_ram_cache[p_file] = (
                    pd["embeds"].to(device=device, dtype=dtype),
                    pd["mask"].to(device=device, dtype=torch.bool),
                )
            p_emb, p_msk = prompt_ram_cache[p_file]

            _, c_lat, f_lat, h_lat, w_lat = z0.shape
            n_cond = 1

            eps = torch.randn_like(z0)
            sigma_future = sample_dt_weighted_sigma(rng)
            sigma_cond = rng.uniform(0.0, 0.03) if rng.random() < 0.35 else 0.0

            sigma_5d = torch.full((1, 1, f_lat, h_lat, w_lat), sigma_future, device=device, dtype=torch.float32)
            sigma_5d[:, :, :n_cond] = sigma_cond

            z_noisy = (1.0 - sigma_5d) * z0 + sigma_5d * eps
            v_target = eps - z0

            z_in_packed = pack_latents_p1(z_noisy).to(dtype).detach().requires_grad_(True)
            t_per_token = pack_latents_p1(sigma_5d * 1000.0).squeeze(-1)

            v_pred_packed = transformer(
                hidden_states=z_in_packed,
                encoder_hidden_states=p_emb,
                timestep=t_per_token,
                encoder_attention_mask=p_msk,
                num_frames=f_lat,
                height=h_lat,
                width=w_lat,
                rope_interpolation_scale=rope_scale,
                return_dict=False,
            )[0].float()

            v_target_packed = pack_latents_p1(v_target)

            # MOTION-WEIGHTED LOSS (100% аконцептуально!):
            # Выделяем токены, где в обучающем клипе реально происходит движение (старт + финиш объекта),
            # чтобы 99% статичных стен НЕ забивали градиент и шарик не растворялся в чёрном!
            motion_fut = (z0[:, :, n_cond:] - z0[:, :, :1]).pow(2).mean(dim=1, keepdim=True).sqrt()
            m_std = motion_fut.std(unbiased=False)
            if float(m_std.item()) > 1e-4:
                m_thresh = motion_fut.mean() + 1.2 * m_std
                m_core = (motion_fut > m_thresh).float()
                f_m = m_core.shape[2]
                m_dil = F.max_pool2d(m_core.view(f_m, 1, h_lat, w_lat), kernel_size=3, stride=1, padding=1).view(1, 1, f_m, h_lat, w_lat)
                fut_weights = 1.0 + args.motion_weight * (0.65 * m_dil + 0.35 * m_core)
            else:
                fut_weights = torch.ones((1, 1, f_lat - n_cond, h_lat, w_lat), device=device, dtype=torch.float32)

            weight_5d = torch.zeros((1, 1, f_lat, h_lat, w_lat), device=device, dtype=torch.float32)
            weight_5d[:, :, n_cond:] = fut_weights
            weight_packed = pack_latents_p1(weight_5d)  # [1, S, 1]

            sq_err_tok = (v_pred_packed - v_target_packed).pow(2).mean(dim=-1, keepdim=True)
            loss = (sq_err_tok * weight_packed).sum() / (weight_packed.sum() + 1e-6)

            (loss / float(args.grad_accum)).backward()
            epoch_loss += float(loss.item())
            if float(m_std.item()) > 1e-4:
                m_mask_5d = torch.zeros((1, 1, f_lat, h_lat, w_lat), device=device, dtype=torch.float32)
                m_mask_5d[:, :, n_cond:] = m_core
                m_mask_p = pack_latents_p1(m_mask_5d)
                epoch_motion_mse += float(((sq_err_tok * m_mask_p).sum() / (m_mask_p.sum() + 1e-6)).item())

            if (idx + 1) % args.grad_accum == 0 or (idx + 1) == len(sample_files):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in transformer.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        avg_l = epoch_loss / max(1, len(sample_files))
        avg_m = epoch_motion_mse / max(1, len(sample_files))
        print(
            f"⚡ [Epoch {epoch:02d}/{args.epochs}] step={global_step} | Weighted Loss={avg_l:.5f} | Ball-Motion MSE={avg_m:.5f}",
            flush=True,
        )

    out_dir = Path(args.out_lora)
    out_dir.mkdir(parents=True, exist_ok=True)
    transformer.save_pretrained(str(out_dir))
    print(f"✅ LoRA (v3) сохранён в: {out_dir}")

    # Автоматически генерируем визуальный отчёт всех 4 направлений (START | UP | DOWN | LEFT | RIGHT)
    run_4dir_verification_grid(
        transformer=transformer,
        ckpt_path=ckpt_path,
        test_img_path=Path(args.dataset_dir) / "test_crossroads.png",
        prompt_to_file=prompt_to_file,
        out_png_path=out_dir / "verify_4dirs.png",
        device=device,
        dtype=dtype,
    )


if __name__ == "__main__":
    main()

```

# neuro_heterarchy_diffusion.sh
```neuro_heterarchy_diffusion.sh
source venv/bin/activate

export all_proxy=""

#python neuro_heterarchy_diffusion.py --lore lore/world_lore_psy.txt --deterministic --users "User1:FCz=0"
python neuro_heterarchy_diffusion.py --lore lore/world_lore_psy.txt --stochastic --users "User1:FCz=0"


```

# neuro_heterarchy_musicgen.py
```neuro_heterarchy_musicgen.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: REAL-TIME MUSICGEN RUNNER (GEODESIC T5 CONE & SMOOTH STREAM)
===================================================================================
- Проекция рабочей памяти на T5 выполнена как чистый ортогональный поворот по сфере
  (cos(theta)*base + sin(theta)*tangent_unit), что исключает взаимное гашение
  вектора base_64 и уход в вырожденную область T5.
===================================================================================
"""

from __future__ import annotations
from typing import Optional, List, Tuple
import math
import os
import sys
import time
import json
import queue
import argparse
import threading
import numpy as np
from pathlib import Path
from multiprocessing.connection import Client
import torch
import torch.nn.functional as F

try:
    os.setpriority(os.PRIO_PROCESS, 0, -20)
except Exception:
    pass

CURRENT_DIR = Path(__file__).resolve().parent
for p in [CURRENT_DIR, CURRENT_DIR / "src", CURRENT_DIR.parent / "src"]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from neuro_heterarchy_core import DEVICE
from neuro_genesis_engine import SelfSufficientHeterarchyRouter, PHYSICAL_PROJECTION_768x120
from music_genesis_engine import UniversalMusicSemanticSpace
from neuro_vram_bus import (
    HardwareVRAMBus,
    BAND_DELTA,
    BAND_THETA,
    BAND_BETA,
    BAND_GAMMA,
    BAND_RIPPLES,
    MONTY_CODE_TO_STR,
)
from neuro_amodal_engine import SharedAmodalCognitiveEngine

SAMPLE_RATE = 32000
audio_playback_queue = queue.Queue(maxsize=100)
stop_playback = threading.Event()

queued_samples_lock = threading.Lock()
queued_samples_total = 0


@torch.no_grad()
def project_amodal_bus_to_musicgen_gpu(bus: HardwareVRAMBus, semantic: UniversalMusicSemanticSpace,
                                       target_block: float, target_context: float,
                                       base_temp: float, base_top_k: int, cfg_coef: float,
                                       strength_low: float, strength_high: float,
                                       stochastic: float = 0.0,
                                       unassigned_stochastic: float = 1.0,
                                       wm_radius: float = 0.25,
                                       need_ui_telemetry: bool = False):
    meta_cpu = bus.meta_64[:28].cpu().tolist()
    n_sec = max(2, int(meta_cpu[1]))
    fcz_pers_t = bus.meta_64[6]
    max_surp_t = bus.meta_64[7]
    monty_mode_code = int(round(meta_cpu[27]))
    monty_mode_str = MONTY_CODE_TO_STR.get(monty_mode_code, "missing_only")

    active_drive_t = torch.clamp(fcz_pers_t * 0.70 + torch.clamp(max_surp_t, max=1.0) * 0.30, 0.0, 1.0)
    dyn_str_t = torch.clamp(strength_low + (strength_high - strength_low) * active_drive_t, strength_low, 0.98)
    dyn_str = float(strength_low + (strength_high - strength_low) * min(1.0, max(0.0, meta_cpu[6] * 0.70 + min(1.0, meta_cpu[7]) * 0.30)))

    order = bus.slot_order_16[:n_sec].long()
    norm_coords = bus.slot_norm_coord_16[:n_sec]
    c_flow = bus.causal_flow_16x16[:n_sec, :n_sec]
    amodal_64 = bus.amodal_manifold_77x768[1:65]
    wm_field = bus.wm_field_5x5x32x120
    proj_T = PHYSICAL_PROJECTION_768x120.T

    stoch_act = float(np.clip(stochastic, 0.0, 1.0))
    stoch_unass = float(np.clip(unassigned_stochastic, 0.0, 1.0))
    eff_radius = float(np.clip(wm_radius, 0.0, 1.0))

    m_afz = 1.0 if meta_cpu[21 + 0] > 0.5 else (0.0 if monty_mode_str == "off" else 1.0)
    m_fcz = 1.0 if meta_cpu[21 + 1] > 0.5 else (0.0 if monty_mode_str == "off" else 1.0)
    m_f3  = 1.0 if meta_cpu[21 + 2] > 0.5 else (0.0 if monty_mode_str == "off" else 1.0)
    m_f4  = 1.0 if meta_cpu[21 + 3] > 0.5 else (0.0 if monty_mode_str == "off" else 1.0)
    m_fpz = 1.0 if meta_cpu[21 + 4] > 0.5 else (0.0 if monty_mode_str == "off" else 1.0)

    if not any(x > 0.5 for x in (m_afz, m_fcz, m_f3, m_f4, m_fpz)):
        m_fcz = 1.0

    full_5x160x120 = wm_field[[4, 0, 2, 3, 1]].reshape(5, 160, 120)
    dyn_5x160x120 = full_5x160x120 - full_5x160x120.mean(dim=1, keepdim=True) * 0.85
    w_5 = torch.tensor(
        [3.0 if x > 0.5 else 0.35 for x in (m_fpz, m_afz, m_f3, m_f4, m_fcz)],
        device=DEVICE, dtype=torch.float32
    ).view(5, 1, 1)
    weighted_160x120 = torch.sum(dyn_5x160x120 * (w_5 / w_5.sum()), dim=0)
    full_160x768 = torch.matmul(weighted_160x120, proj_T)
    direct_wm_64 = F.adaptive_avg_pool1d(full_160x768.T.unsqueeze(0), 64).squeeze(0).T

    if monty_mode_str == "off":
        raw_wave_64 = direct_wm_64
    elif monty_mode_str == "missing_only":
        raw_wave_64 = direct_wm_64 * 0.65 + amodal_64 * 0.35
    else:
        raw_wave_64 = direct_wm_64 * 0.35 + amodal_64 * 0.65

    wm_gain_act = 1.0 - stoch_act
    wm_gain_unass = (1.0 - stoch_unass) if monty_mode_str == "off" else (wm_gain_act * (0.45 if monty_mode_str == "missing_only" else 0.75))

    any_act = 1.0 if any(x > 0.5 for x in (m_afz, m_fcz, m_f3, m_f4, m_fpz)) else 0.0
    s_fpz = wm_gain_act if m_fpz > 0.5 else max(wm_gain_unass, wm_gain_act * 0.65 * any_act)
    s_afz = wm_gain_act if m_afz > 0.5 else max(wm_gain_unass, wm_gain_act * 0.65 * any_act)
    s_f3  = wm_gain_act if m_f3  > 0.5 else max(wm_gain_unass, wm_gain_act * 0.65 * any_act)
    s_f4  = wm_gain_act if m_f4  > 0.5 else max(wm_gain_unass, wm_gain_act * 0.65 * any_act)
    s_fcz = wm_gain_act if m_fcz > 0.5 else max(wm_gain_unass, wm_gain_act * 0.65 * any_act)

    reg_wm_scale_64 = torch.zeros((64, 1), dtype=torch.float32, device=DEVICE)
    reg_wm_scale_64[0:4]   = s_fpz
    reg_wm_scale_64[4:20]  = s_afz
    reg_wm_scale_64[20:36] = s_f3
    reg_wm_scale_64[36:52] = s_f4
    reg_wm_scale_64[52:64] = s_fcz

    max_wm_scale = max(s_fpz, s_afz, s_f3, s_f4, s_fcz)

    with semantic.lock:
        c_bases_copy = list(semantic.c_bases)
        words_copy = list(semantic.words)
        n_bases = min(len(c_bases_copy), len(words_copy))

        if n_bases == 0:
            base_64 = semantic.last_active_embed.clone()
            clean_norms = torch.norm(base_64, p=2, dim=-1, keepdim=True).clamp(min=1.0)
            v_aff = semantic.global_svd_bases[:64]
            slot_idx_gpu = torch.zeros(n_sec, dtype=torch.long, device=DEVICE)
        else:
            slot_idx_gpu = torch.clamp((norm_coords * n_bases).long(), 0, n_bases - 1)
            root_s = order[0] % n_sec
            root_c_idx = int(slot_idx_gpu[root_s].item()) % n_bases
            base_64 = c_bases_copy[root_c_idx].clone()
            clean_norms = torch.norm(base_64, p=2, dim=-1, keepdim=True).clamp(min=1.0)

            afz_scale = s_afz * eff_radius
            if n_bases > 1 and n_sec > 1 and afz_scale > 0.01:
                child_s = order[1] % n_sec
                child_c_idx = int(slot_idx_gpu[child_s].item()) % n_bases
                if child_c_idx != root_c_idx:
                    t_child = c_bases_copy[child_c_idx]
                    dot = torch.sum(t_child * base_64, dim=-1, keepdim=True) / (torch.sum(base_64 ** 2, dim=-1, keepdim=True) + 1e-7)
                    ortho = F.normalize(t_child - dot * base_64, p=2, dim=-1) * clean_norms
                    is_sup = (c_flow[root_s, child_s] >= 0.03).float()
                    base_64[4:20].add_((ortho[4:20] * is_sup * 0.30 + t_child[4:20] * (1.0 - is_sup) * 0.20) * afz_scale)

            v_aff = semantic.get_concept_affordances_svd(root_c_idx, max_bases=64)

        if max_wm_scale <= 0.001 or eff_radius <= 0.001:
            final_64 = base_64
        else:
            coords = torch.matmul(raw_wave_64, v_aff.T)
            proj_vec = torch.matmul(coords, v_aff)
            # Ортогонализуем к base_64: чистый касательный поворот на сфере T5 без гашения якоря!
            dot_b = torch.sum(proj_vec * base_64, dim=-1, keepdim=True) / (torch.sum(base_64 ** 2, dim=-1, keepdim=True) + 1e-6)
            tangent = proj_vec - dot_b * base_64
            t_norm = torch.norm(tangent, p=2, dim=-1, keepdim=True)
            tangent_unit = torch.where(
                t_norm > 1e-5,
                (tangent / (t_norm + 1e-6)) * clean_norms,
                torch.zeros_like(base_64)
            )
            theta_64x1 = (eff_radius * 0.35 * math.pi * dyn_str_t) * reg_wm_scale_64
            final_64 = torch.cos(theta_64x1) * base_64 + torch.sin(theta_64x1) * tangent_unit
            final_64 = F.normalize(final_64, p=2, dim=-1) * clean_norms

    temp = float(base_temp)
    top_k = int(base_top_k)

    active_cb_mask_4 = [float(max(m_fpz, m_afz)), float(m_f3), float(m_f4), float(m_fcz)]

    telemetry = {
        "dyn_strength": round(dyn_str, 3),
        "is_drop": False,
        "monty_mode": monty_mode_str,
        "active_codebook_mask_4": active_cb_mask_4
    }
    if need_ui_telemetry:
        indices = [int(i) % max(1, n_bases) for i in slot_idx_gpu.tolist()]
        names = [words_copy[i].upper() for i in indices] if n_bases > 0 else ["СВОБОДНЫЙ_ДРЕЙФ"] * n_sec
        root_name = names[int(order[0].item()) % n_sec]
        telemetry.update({
            "primary_role": "AFz", "primary_active": True,
            "total_clock_sectors": n_sec, "current_clock_sec": int(meta_cpu[2]) % n_sec,
            "slot_names": names, "slot_indices": indices,
            "sealed_mask": [bool(x > 0.5) for x in bus.slot_seals_16[:n_sec].tolist()],
            "slot_stabilities": bus.slot_stabs_16[:n_sec].cpu().numpy(),
            "causal_flow_np": c_flow.cpu().numpy(),
            "dag_log_parts": [root_name],
            "dl_phase": float(meta_cpu[3]), "is_delta_tick": bool(meta_cpu[4] > 0.5),
            "active_vocab_size": n_bases,
            "fpz_active": True, "fpz_tension": float(meta_cpu[16]), "fpz_concept": root_name,
            "f3_active": True, "f3_concept": root_name,
            "f3_x_local": float(meta_cpu[9]), "f3_y_global": float(meta_cpu[10]), "f3_kuramoto": float(meta_cpu[11]),
            "f4_active": True, "f4_concept": root_name, "f4_entropy": float(active_drive_t.item()),
            "fcz_active": True, "fcz_concept": root_name,
            "fcz_lx": float(meta_cpu[12]), "fcz_ly": float(meta_cpu[13]),
            "fcz_rx": float(meta_cpu[14]), "fcz_ry": float(meta_cpu[15]),
        })
    return final_64, target_block, target_context, temp, top_k, cfg_coef, telemetry


def map_working_memory_to_music_field_gpu(bus: HardwareVRAMBus, semantic: UniversalMusicSemanticSpace,
                                          target_block: float, target_context: float,
                                          base_temp: float, base_top_k: int, cfg_coef: float,
                                          strength_low: float, strength_high: float,
                                          stochastic: float = 0.0,
                                          unassigned_stochastic: float = 0.0,
                                          wm_radius: float = 0.15,
                                          need_ui_telemetry: bool = False):
    final_64, b_sec, c_sec, t_val, k_val, cfg_c, telem = project_amodal_bus_to_musicgen_gpu(
        bus, semantic, target_block, target_context, base_temp, base_top_k, cfg_coef,
        strength_low, strength_high, stochastic, unassigned_stochastic, wm_radius, need_ui_telemetry
    )
    return final_64, bus.wm_field_5x5x32x120, b_sec, c_sec, t_val, k_val, cfg_c, telem


def push_audio_chunk_zero_drop(pcm: np.ndarray, max_chunks: int = 2):
    global queued_samples_total
    if pcm is None or len(pcm) == 0:
        return
    with queued_samples_lock:
        while audio_playback_queue.qsize() > max(1, max_chunks):
            try:
                old = audio_playback_queue.get_nowait()
                queued_samples_total = max(0, queued_samples_total - len(old))
            except Exception:
                break
        audio_playback_queue.put(pcm)
        queued_samples_total += len(pcm)


def pop_audio_chunk(timeout: float = 0.5) -> Optional[np.ndarray]:
    global queued_samples_total
    try:
        chunk = audio_playback_queue.get(timeout=timeout)
        with queued_samples_lock:
            queued_samples_total = max(0, queued_samples_total - len(chunk))
        return chunk
    except queue.Empty:
        return None


def get_local_queue_stats() -> Tuple[float, int]:
    with queued_samples_lock:
        return float(queued_samples_total) / float(SAMPLE_RATE), int(audio_playback_queue.qsize())


def audio_playback_worker(target_buf=1):
    import sounddevice as sd
    while audio_playback_queue.qsize() < target_buf and not stop_playback.is_set():
        time.sleep(0.02)
    try:
        with sd.RawOutputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32', latency='high') as stream:
            while not stop_playback.is_set():
                chunk = pop_audio_chunk(timeout=0.5)
                if chunk is not None:
                    stream.write(np.ascontiguousarray(chunk).tobytes())
    except Exception as e:
        print(f"⚠️ [Audio Player Note]: {e}", flush=True)


class AsyncMusicWorker(threading.Thread):
    def __init__(self, conn, runtime_cfg, semantic, router=None, amodal_engine=None, gateway_port=6003, enable_local_audio=True):
        super().__init__(daemon=True)
        self.conn = conn
        self.cfg = runtime_cfg
        self.semantic = semantic
        self.router = router
        self.amodal_engine = amodal_engine
        self.enable_local_audio = enable_local_audio
        self.running = True
        self.lock = threading.Lock()
        self.has_conditioning = False
        self.latest_embeds = None
        self.latest_cb_mask_4 = [1.0, 1.0, 1.0, 1.0]
        self.block_sec = runtime_cfg['target_block']
        self.context_sec = runtime_cfg['target_context']
        self.temp = runtime_cfg['temp']
        self.top_k = runtime_cfg['top_k']
        self.cfg_coef = runtime_cfg['cfg_coef']
        self.stochastic = float(runtime_cfg.get('stochastic', 0.0))
        self.unassigned_stochastic = float(runtime_cfg.get('unassigned_stochastic', 1.0))
        self.wm_radius = float(runtime_cfg.get('wm_radius', 0.15))
        self.is_drop = False
        self.gateway_conn = None
        self.gateway_port = gateway_port
        self.latest_pcm = np.zeros(0, dtype=np.float32)
        self.rtf = 1.0
        self.play_speed = 1.0
        self.actual_block = 0.18
        self.gateway_queue_sec = 0.0
        self.gateway_queue_chunks = 0
        self.latest_dyn_strength = runtime_cfg['strength_low']

    def update_conditioning(self, embeds, block_sec, context_sec, temp, top_k, cfg_coef, is_drop, dyn_strength, cb_mask_4=None):
        with self.lock:
            self.has_conditioning = True
            self.latest_embeds = embeds
            if cb_mask_4 is not None:
                self.latest_cb_mask_4 = cb_mask_4
            self.block_sec = block_sec
            self.context_sec = context_sec
            self.temp = temp
            self.top_k = top_k
            self.cfg_coef = cfg_coef
            self.latest_dyn_strength = dyn_strength
            if is_drop:
                self.is_drop = True

    def _apply_new_concepts(self, new_concepts: List[str]):
        cleaned = [str(x).strip() for x in new_concepts if str(x).strip()]
        self.conn.send({'cmd': 'init_lore', 'prompts': cleaned})
        enc_resp = self.conn.recv()
        with self.semantic.lock:
            if self.semantic.c_bases and not cleaned:
                self.semantic.last_active_embed = self.semantic.c_bases[0].clone()
            self.semantic.c_bases = [
                torch.tensor(b, dtype=torch.float32, device=DEVICE)
                for b in enc_resp['c_bases']
            ]
            self.semantic.words = list(cleaned)
            self.semantic.rebuild_norm_vocab()
        print(f"🎵 [MUSIC LORE ОБНОВЛЕН] ({len(self.semantic.words)}): {self.semantic.words}", flush=True)

    def flush(self):
        global queued_samples_total
        with self.lock:
            self.is_drop = True
        with queued_samples_lock:
            while not audio_playback_queue.empty():
                try:
                    audio_playback_queue.get_nowait()
                except Exception:
                    break
            queued_samples_total = 0

    def _drain_gateway_messages(self):
        if self.gateway_conn is None:
            return
        try:
            while self.gateway_conn.poll(0.0):
                inc = self.gateway_conn.recv()
                if isinstance(inc, dict):
                    cmd = inc.get('cmd')
                    if cmd == 'update_config':
                        new_cfg = inc.get('config', {})
                        new_m = new_cfg.get('model')
                        old_m = self.cfg.get('model', 'facebook/musicgen-small')
                        if 'monty_mode' in new_cfg and self.amodal_engine is not None:
                            m_str = str(new_cfg['monty_mode']).strip().lower()
                            if m_str != self.amodal_engine.monty_mode:
                                self.amodal_engine.set_monty_mode(m_str)
                        with self.lock:
                            self.cfg.update(new_cfg)
                            if 'stochastic' in new_cfg:
                                self.stochastic = float(np.clip(float(new_cfg['stochastic']), 0.0, 1.0))
                                self.cfg['stochastic'] = self.stochastic
                            if 'unassigned_stochastic' in new_cfg:
                                self.unassigned_stochastic = float(np.clip(float(new_cfg['unassigned_stochastic']), 0.0, 1.0))
                                self.cfg['unassigned_stochastic'] = self.unassigned_stochastic
                            if 'wm_radius' in new_cfg:
                                self.wm_radius = float(np.clip(float(new_cfg['wm_radius']), 0.0, 1.0))
                                self.cfg['wm_radius'] = self.wm_radius
                        if new_m and new_m != old_m:
                            self.conn.send({'cmd': 'switch_model', 'model': new_m})
                            self.conn.recv()
                            self._apply_new_concepts(self.semantic.words)
                    elif cmd == 'set_device_mapping':
                        s_name = str(inc.get('stream_name', '')).strip()
                        r_val = str(inc.get('role', 'FCz')).strip()
                        u_val = str(inc.get('user', 'User1')).strip()
                        if self.router is not None and s_name:
                            self.router.set_device_mapping(s_name, r_val, u_val)
                    elif cmd == 'set_device_role':
                        new_role = str(inc.get('role', 'FCz')).strip()
                        if self.router is not None:
                            self.router.set_role(0, new_role)
                    elif cmd == 'update_concepts':
                        gw_concepts = inc.get('concepts', [])
                        if inc.get('is_initial_sync') and not gw_concepts and self.semantic.words:
                            self.gateway_conn.send({
                                'cmd': 'sync_from_runner',
                                'concepts': list(self.semantic.words),
                                'rtf': self.rtf
                            })
                        else:
                            self._apply_new_concepts(gw_concepts)
                    elif cmd == 'gateway_buffer_stat':
                        self.gateway_queue_sec = float(inc.get('buffer_sec', 0.0))
                        self.gateway_queue_chunks = int(inc.get('buffer_chunks', 0))
        except Exception:
            self.gateway_conn = None

    def run(self):
        while self.running:
            self._drain_gateway_messages()

            with self.lock:
                ready = self.has_conditioning
                emb = self.latest_embeds
                cb_mask_4 = list(self.latest_cb_mask_4)
                b_sec = float(self.cfg.get('target_block', 0.0))
                c_sec = float(self.cfg.get('target_context', 3.6))
                t_buf_cnt = int(self.cfg.get('target_buffer_count', 2))
                t_val = self.temp
                k_val = self.top_k
                cfg_c = float(self.cfg.get('cfg_coef', 1.0))
                safety = float(self.cfg.get('speed_safety_factor', 1.0))
                drop_val = self.is_drop
                dyn_str = self.latest_dyn_strength
                stoch_val = float(self.cfg.get('stochastic', self.stochastic))
                unass_stoch_val = float(self.cfg.get('unassigned_stochastic', self.unassigned_stochastic))
                rad_val = float(self.cfg.get('wm_radius', self.wm_radius))
                self.is_drop = False

            if not ready:
                time.sleep(0.01)
                continue

            if self.enable_local_audio:
                q_sec, q_chunks = get_local_queue_stats()
            else:
                q_sec, q_chunks = self.gateway_queue_sec, self.gateway_queue_chunks

            try:
                req = {
                    'cmd': 'generate_step',
                    't5_embeds': emb,
                    'active_codebook_mask_4': cb_mask_4,
                    'block_sec': b_sec,
                    'context_sec': c_sec,
                    'target_buffer_count': t_buf_cnt,
                    'temp': t_val,
                    'top_k': k_val,
                    'cfg_coef': cfg_c,
                    'safety_factor': safety,
                    'queue_sec': q_sec,
                    'queue_chunks': q_chunks,
                    'is_reset': drop_val,
                    'stochastic': stoch_val,
                    'unassigned_stochastic': unass_stoch_val,
                    'wm_radius': rad_val
                }

                self.conn.send(req)
                resp = self.conn.recv()
                if 'pcm' in resp:
                    pcm = resp['pcm']
                    self.rtf = float(resp.get('rtf', 1.0))
                    self.play_speed = float(resp.get('play_speed', 1.0))
                    self.actual_block = float(resp.get('actual_block', 0.18))
                    self.cfg['current_speed'] = self.play_speed
                    self.cfg['actual_block'] = self.actual_block
                    with self.lock:
                        self.latest_pcm = pcm

                    if self.enable_local_audio:
                        push_audio_chunk_zero_drop(pcm, max_chunks=t_buf_cnt)

                    if self.gateway_conn is None:
                        try:
                            self.gateway_conn = Client(('localhost', self.gateway_port), authkey=b'audio')
                            with self.semantic.lock:
                                if self.semantic.words:
                                    self.gateway_conn.send({
                                        'cmd': 'sync_from_runner',
                                        'concepts': list(self.semantic.words),
                                        'rtf': self.rtf
                                    })
                        except Exception:
                            self.gateway_conn = None

                    if self.gateway_conn is not None:
                        try:
                            self.gateway_conn.send({
                                'cmd': 'audio_chunk',
                                'pcm': pcm.tobytes(),
                                'rtf': self.rtf,
                                'play_speed': self.play_speed,
                                'actual_block': self.actual_block,
                                'dyn_strength': dyn_str
                            })
                            self._drain_gateway_messages()
                        except Exception:
                            self.gateway_conn = None

            except Exception:
                time.sleep(0.05)


def parse_initial_music_concepts(lore_file: Optional[str], concepts_cli: Optional[str]) -> List[str]:
    custom_words = []
    if concepts_cli is not None:
        if concepts_cli.strip().lower() not in ["none", ""]:
            custom_words = [w.strip() for w in concepts_cli.split(",") if w.strip()]
        return custom_words

    if lore_file is not None and lore_file.strip() == "":
        return []

    candidate_files = [lore_file] if lore_file else ["lore/music_lore_psy.txt", "lore/music_lore.txt", "music_lore.txt"]
    for fpath in candidate_files:
        if fpath and os.path.exists(fpath):
            if fpath.endswith('.json'):
                with open(fpath, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                    custom_words = [str(x).strip() for x in (d if isinstance(d, list) else d.keys()) if str(x).strip()]
            else:
                with open(fpath, 'r', encoding='utf-8') as f:
                    custom_words = [
                        line.strip() for line in f
                        if line.strip() and not line.startswith('#') and not (line.strip().startswith('[') and line.strip().endswith(']'))
                    ]
            break
    return custom_words


def main():
    parser = argparse.ArgumentParser(description="NeuroCanvas Dynamic MusicGen Heterarchy")
    parser.add_argument('--lore', '--concepts-file', dest='lore_file', type=str, default=None)
    parser.add_argument('--concepts', type=str, default=None)
    parser.add_argument('--users', type=str, default=None)
    parser.add_argument('--gamma-max', type=float, default=100.0)
    parser.add_argument('--seal-thresh', type=float, default=1.0)
    parser.add_argument('--headless', action='store_true', default=False)
    parser.add_argument('--minimal-ui', action='store_true', default=False)
    parser.add_argument('--mode', type=str, default="semantic", choices=["semantic", "turbo"])
    parser.add_argument('--gateway-port', type=int, default=6003)

    parser.add_argument('--monty-mode', type=str, default="missing_only", choices=["off", "missing_only", "full"])
    parser.add_argument('--no-monty', action='store_true', default=False)

    parser.add_argument('--stochastic', type=float, default=0.0,
                        help="Стохастика активных регионов (0.0 = 100% управление мозгом [Дефолт], 1.0 = отключение управления)")
    parser.add_argument('--unassigned-stochastic', type=float, default=1.0,
                        help="Стохастика пустых регионов (1.0 = живой базовый псайтранс, 0.0 = детерминизм)")
    parser.add_argument('--wm-radius', type=float, default=0.15,
                        help="Радиус области концепта в нестохастическом режиме (0.05..0.50)")

    parser.add_argument('--target-block', type=float, default=0.0)
    parser.add_argument('--target-context', type=float, default=3.6)
    parser.add_argument('--target-buffer-count', type=int, default=2)
    parser.add_argument('--speed-safety-factor', type=float, default=1.0)
    parser.add_argument('--temp', type=float, default=1.0)
    parser.add_argument('--top-k', type=int, default=250)
    parser.add_argument('--cfg-coef', type=float, default=1.0)

    parser.add_argument('--strength-low', type=float, default=0.25)
    parser.add_argument('--strength-high', type=float, default=0.80)
    parser.add_argument('--ema-smooth', type=float, default=0.20)
    args = parser.parse_args()

    init_monty_mode = "off" if args.no_monty else args.monty_mode
    init_stoch = float(np.clip(args.stochastic, 0.0, 1.0))
    init_unass_stoch = float(np.clip(args.unassigned_stochastic, 0.0, 1.0))
    init_wm_radius = float(np.clip(args.wm_radius, 0.0, 1.0))

    runtime_config = {
        'target_block': args.target_block,
        'target_context': args.target_context,
        'target_buffer_count': args.target_buffer_count,
        'speed_safety_factor': args.speed_safety_factor,
        'temp': args.temp,
        'top_k': args.top_k,
        'cfg_coef': args.cfg_coef,
        'strength_low': args.strength_low,
        'strength_high': args.strength_high,
        'ema_smooth': args.ema_smooth,
        'current_speed': 1.0,
        'actual_block': 0.18,
        'monty_mode': init_monty_mode,
        'stochastic': init_stoch,
        'unassigned_stochastic': init_unass_stoch,
        'wm_radius': init_wm_radius
    }

    enable_local_sound = not args.headless
    enable_pygame_hud = (not args.headless) and (not args.minimal_ui)

    conn = None
    while conn is None:
        try:
            conn = Client(('localhost', 6005), authkey=b'music')
        except Exception:
            time.sleep(0.5)

    words = parse_initial_music_concepts(args.lore_file, args.concepts)
    conn.send({'cmd': 'init_lore', 'prompts': words})
    resp = conn.recv()

    semantic = UniversalMusicSemanticSpace(
        words=words,
        c_bases=resp['c_bases'],
        proj_120_to_768=resp['proj_120_to_768'],
        empty_embed=resp.get('empty_embed'),
        global_svd_bases=resp.get('global_svd_bases')
    )
    router = SelfSufficientHeterarchyRouter(args.users)

    amodal_engine = SharedAmodalCognitiveEngine(
        router=router,
        gamma_max=args.gamma_max,
        strength_low=args.strength_low,
        strength_high=args.strength_high,
        monty_mode=init_monty_mode
    )

    hud = None
    if enable_pygame_hud:
        from music_hud import NeuroMusicHUD
        hud = NeuroMusicHUD(device=DEVICE)

    if enable_local_sound:
        threading.Thread(target=audio_playback_worker, args=(runtime_config['target_buffer_count'],), daemon=True).start()

    worker = AsyncMusicWorker(
        conn, runtime_config, semantic=semantic, router=router, amodal_engine=amodal_engine,
        gateway_port=args.gateway_port, enable_local_audio=enable_local_sound
    )
    worker.start()

    smoothed_t5 = (semantic.c_bases[0] if semantic.c_bases else semantic.empty_embed).clone()
    last_term_print = 0.0

    try:
        while True:
            dt = 0.016 if hud else 0.05
            if hud:
                dt, commands = hud.poll_events(16)
                for cmd, payload in commands:
                    if cmd == "set_role":
                        router.set_role(payload[0], payload[1])
                    elif cmd == "reset_seals":
                        amodal_engine.reset_seals()
                    elif cmd == "flush_audio":
                        worker.flush()
                    elif cmd == "adj_param":
                        p_name, delta = payload
                        if p_name == "target_block":
                            runtime_config['target_block'] = float(np.clip(runtime_config['target_block'] + delta, 0.0, 4.0))
                        elif p_name == "temp":
                            runtime_config['temp'] = float(np.clip(runtime_config['temp'] + delta, 0.3, 1.8))

            bus, has_live = amodal_engine.step(dt)
            if not has_live:
                time.sleep(0.05)
                continue

            cur_stoch = float(runtime_config.get('stochastic', 0.0))
            cur_unass_stoch = float(runtime_config.get('unassigned_stochastic', 1.0))
            cur_wm_radius = float(runtime_config.get('wm_radius', 0.15))

            target_out, b_sec, c_sec, t_val, k_val, cfg_c, telem = project_amodal_bus_to_musicgen_gpu(
                bus, semantic,
                target_block=runtime_config['target_block'],
                target_context=runtime_config['target_context'],
                base_temp=runtime_config['temp'],
                base_top_k=runtime_config['top_k'],
                cfg_coef=runtime_config['cfg_coef'],
                strength_low=runtime_config['strength_low'],
                strength_high=runtime_config['strength_high'],
                stochastic=cur_stoch,
                unassigned_stochastic=cur_unass_stoch,
                wm_radius=cur_wm_radius,
                need_ui_telemetry=(hud is not None or args.minimal_ui)
            )

            if cur_stoch >= 0.999 and cur_unass_stoch >= 0.999:
                smoothed_t5.copy_(target_out)
            else:
                cur_ema_param = float(runtime_config.get('ema_smooth', 0.20))
                ema_alpha = float(np.clip(dt / max(0.04, cur_ema_param), 0.02, 0.60))
                target_norms = torch.norm(target_out, p=2, dim=-1, keepdim=True).clamp(min=1.0)
                smoothed_t5.mul_(1.0 - ema_alpha).add_(target_out, alpha=ema_alpha)
                smoothed_t5 = F.normalize(smoothed_t5, p=2, dim=-1) * target_norms

            bus.live_music_64x768.copy_(smoothed_t5)
            has_ipc = (bus.is_owner or bus.attached_pid > 0)
            worker.update_conditioning(
                None if has_ipc else smoothed_t5.cpu().numpy(),
                b_sec, c_sec, t_val, k_val, cfg_c,
                telem.get("is_drop", False),
                telem.get("dyn_strength", runtime_config['strength_low']),
                cb_mask_4=telem.get("active_codebook_mask_4")
            )

            if hud:
                with worker.lock:
                    pcm_chunk = worker.latest_pcm
                hud.push_pcm(pcm_chunk)
                hud.render(telem, rtf=worker.rtf, dt=dt, runtime_cfg=runtime_config)
            elif args.minimal_ui:
                now = time.time()
                if now - last_term_print >= 0.4:
                    last_term_print = now
                    dag_str = " ".join(telem.get("dag_log_parts", ["DRIFT"])[:4])
                    q_s, q_c = get_local_queue_stats()
                    sys.stdout.write(
                        f"\r🎵 [MINIMAL-UI | Stoch:{cur_stoch:.2f}(Unass:{cur_unass_stoch:.2f}) | Rad:{cur_wm_radius:.2f}] "
                        f"RTF:{worker.rtf:4.2f}x | Speed:{worker.play_speed:4.2f}x | "
                        f"Blk:{worker.actual_block:4.2f}s | Buf:{q_s:3.1f}s({q_c}) | {dag_str}      "
                    )
                    sys.stdout.flush()
                time.sleep(0.05)
            else:
                time.sleep(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        stop_playback.set()
        worker.running = False
        amodal_engine.stop()
        if hud:
            hud.close()


if __name__ == '__main__':
    main()

```

# neuro_heterarchy_diffusion.py
```neuro_heterarchy_diffusion.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: ZERO-REDUCTION REGIONAL DIFFUSION RUNNER (ACTIVE REGION DOMINANCE)
===================================================================================
"""

from __future__ import annotations
from typing import Optional
import sys
import argparse
import time
import cv2
import torch
import torch.nn.functional as F
import numpy as np
import threading
from pathlib import Path
from multiprocessing.connection import Client

CURRENT_DIR = Path(__file__).resolve().parent
for p in [CURRENT_DIR, CURRENT_DIR / "src", CURRENT_DIR.parent / "src"]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from neuro_heterarchy_core import DEVICE
from diffusion_semantic_space import UniversalSemanticSpace
from neuro_amodal_engine import (
    SharedAmodalCognitiveEngine,
    SelfSufficientHeterarchyRouter,
    PHYSICAL_PROJECTION_768x120,
)
from neuro_vram_bus import (
    HardwareVRAMBus,
    MONTY_CODE_TO_STR,
    universal_full_rank_manifold_step,
)
from neuro_recorder import recorder_instance

ipc_lock = threading.Lock()
CORE_REGIONS = ["FPZ", "AFZ", "F3", "F4", "FCZ"]


@torch.no_grad()
def project_amodal_bus_to_diffusion_gpu(bus: HardwareVRAMBus, semantic: UniversalSemanticSpace,
                                        strength_low: float, burst_strength: float,
                                        stochastic: float = 0.0,
                                        unassigned_stochastic: float = 1.0,
                                        wm_radius: float = 0.25,
                                        need_ui_telemetry: bool = False) -> tuple[torch.Tensor, float, dict]:
    # Читаем мета-вектор одним срезом (1 транзакция вместо 15 отдельных .item()):
    meta_cpu = bus.meta_64[:28].cpu().tolist()
    n_sec = max(2, int(meta_cpu[1]))
    fcz_pers_t = bus.meta_64[6]
    max_surp_t = bus.meta_64[7]
    gamma_gate_t = bus.meta_64[26]
    monty_mode_code = int(round(meta_cpu[27]))
    monty_mode_str = MONTY_CODE_TO_STR.get(monty_mode_code, "missing_only")

    c_flow = bus.causal_flow_16x16[:n_sec, :n_sec]
    wm_field = bus.wm_field_5x5x32x120
    proj_T = PHYSICAL_PROJECTION_768x120.T

    # Батчевая развертка всех 5 регионов (FPZ=4, AFZ=0, F3=2, F4=3, FCZ=1) параллельно одним ядром GPU:
    full_5x160x120 = wm_field[[4, 0, 2, 3, 1]].reshape(5, 160, 120)
    dyn_5x160x120 = full_5x160x120 - full_5x160x120.mean(dim=1, keepdim=True) * 0.85
    full_5x160x768 = torch.matmul(dyn_5x160x120, proj_T)  # [5, 160, 768]
    pooled_5x77x768 = F.adaptive_avg_pool1d(full_5x160x768.transpose(1, 2), 77).transpose(1, 2)
    reg_waves_77x768 = {
        r_name: pooled_5x77x768[i] for i, r_name in enumerate(CORE_REGIONS)
    }

    stoch_act = float(np.clip(stochastic, 0.0, 1.0))
    stoch_unass = float(np.clip(unassigned_stochastic, 0.0, 1.0))
    eff_radius = float(np.clip(wm_radius, 0.0, 1.0))

    m_afz = 1.0 if meta_cpu[21 + 0] > 0.5 else (0.0 if monty_mode_str == "off" else 1.0)
    m_fcz = 1.0 if meta_cpu[21 + 1] > 0.5 else (0.0 if monty_mode_str == "off" else 1.0)
    m_f3  = 1.0 if meta_cpu[21 + 2] > 0.5 else (0.0 if monty_mode_str == "off" else 1.0)
    m_f4  = 1.0 if meta_cpu[21 + 3] > 0.5 else (0.0 if monty_mode_str == "off" else 1.0)
    m_fpz = 1.0 if meta_cpu[21 + 4] > 0.5 else (0.0 if monty_mode_str == "off" else 1.0)

    active_flags_5 = [m_afz, m_fcz, m_f3, m_f4, m_fpz]
    if not any(x > 0.5 for x in active_flags_5):
        m_fcz = 1.0
        active_flags_5[1] = 1.0

    reg_active_map = {
        "FPZ": m_fpz > 0.5,
        "AFZ": m_afz > 0.5,
        "F3":  m_f3  > 0.5,
        "F4":  m_f4  > 0.5,
        "FCZ": m_fcz > 0.5,
    }
    reg_stoch_map = {
        r: (stoch_act if reg_active_map[r] else stoch_unass)
        for r in CORE_REGIONS
    }

    reg_weights = {
        r: (3.0 if reg_active_map[r] else 0.35)
        for r in CORE_REGIONS
    }
    w_sum = sum(reg_weights.values())
    reg_weights = {r: v / w_sum for r, v in reg_weights.items()}

    with semantic.lock:
        words_copy = list(semantic.words)
        labels = [w.upper() for w in words_copy] if words_copy else ["EMPTY_MANIFOLD"]
        global_bank = (
            torch.stack([semantic.get_77_embedding_gpu(w) for w in words_copy], dim=0)
            if words_copy else semantic.empty_embed.unsqueeze(0)
        )
        K = global_bank.shape[0]

        composed_77 = torch.zeros((77, 768), dtype=torch.float32, device=DEVICE)
        for r in CORE_REGIONS:
            r_bank = semantic.region_banks.get(r, global_bank)
            r_stoch = reg_stoch_map[r]
            r_w = reg_weights[r]
            r_wm_77 = reg_waves_77x768[r]

            if r_stoch >= 0.999 or eff_radius <= 0.001:
                composed_77.add_(r_bank[0] * r_w)
            else:
                r_out_77, _, _, _ = universal_full_rank_manifold_step(
                    anchor_bank_KxLxD=r_bank,
                    wm_tensor_LxD=r_wm_77,
                    gain_gamma=eff_radius,
                    stochastic=r_stoch,
                    temp=0.35,
                    preserve_bos_token=True,
                )
                composed_77.add_(r_out_77 * r_w)

        ref_norms = torch.norm(global_bank[0], p=2, dim=-1, keepdim=True).clamp(min=1e-4)
        target_77 = F.normalize(composed_77, p=2, dim=-1) * ref_norms

        z_slots_norm = F.normalize(bus.z_slots_16x768[:n_sec] + 1e-6, p=2, dim=-1)
        slot_sims = torch.mm(z_slots_norm, semantic.norm_vocab[:K].T)
        slot_indices = [int(i) % K for i in torch.argmax(slot_sims, dim=-1).tolist()]
        slot_names = [labels[i] for i in slot_indices]

    active_drive_val = min(1.0, max(0.0, meta_cpu[6] * 0.55 + min(1.0, meta_cpu[7]) * 0.25 + meta_cpu[26] * 0.20))
    dyn_str = float(min(0.95, max(strength_low, strength_low + (burst_strength - strength_low) * active_drive_val * eff_radius)))

    root_label = labels[0]
    telemetry = {
        "dyn_strength": dyn_str,
        "gamma_gate": float(meta_cpu[26]),
        "monty_mode": monty_mode_str,
        "active_region_flags": active_flags_5,
        "dag_log_parts": [root_label],
    }
    if need_ui_telemetry:
        telemetry.update({
            "primary_role": "AFz", "primary_active": True,
            "ladder_stage": 4,
            "monty_loss": round(float(meta_cpu[8]), 5),
            "persistence": round(float(meta_cpu[6]), 3),
            "surprise": round(float(meta_cpu[7]), 3),
            "regions_telemetry": {},
            "total_clock_sectors": n_sec, "current_clock_sec": int(meta_cpu[2]) % n_sec,
            "slot_names": slot_names, "slot_indices": slot_indices,
            "sealed_mask": [bool(x > 0.5) for x in bus.slot_seals_16[:n_sec].tolist()],
            "slot_stabilities": bus.slot_stabs_16[:n_sec].cpu().numpy(),
            "causal_flow_np": c_flow.cpu().numpy(),
            "dl_phase": float(meta_cpu[3]), "is_delta_tick": bool(meta_cpu[4] > 0.5),
            "active_vocab_size": len(words_copy),
            "fpz_active": True, "fpz_tension": float(meta_cpu[16]), "fpz_concept": root_label,
            "f3_active": True, "f3_concept": root_label,
            "f3_x_local": float(meta_cpu[9]), "f3_y_global": float(meta_cpu[10]),
            "f3_kuramoto": float(meta_cpu[11]), "f3_slot_names": slot_names,
            "f4_active": True, "f4_concept": root_label, "f4_entropy": active_drive_val,
            "fcz_active": True, "fcz_concept": root_label,
            "fcz_lx": float(meta_cpu[12]), "fcz_ly": float(meta_cpu[13]),
            "fcz_rx": float(meta_cpu[14]), "fcz_ry": float(meta_cpu[15]),
        })
    return target_77, dyn_str, telemetry


def map_working_memory_to_visual_field_gpu(bus: HardwareVRAMBus, semantic: UniversalSemanticSpace,
                                           strength_low: float, burst_strength: float,
                                           stochastic: float = 0.0,
                                           unassigned_stochastic: float = 0.0,
                                           wm_radius: float = 0.25,
                                           need_ui_telemetry: bool = False):
    target_77, dyn_str, telemetry = project_amodal_bus_to_diffusion_gpu(
        bus, semantic, strength_low, burst_strength, stochastic, unassigned_stochastic, wm_radius, need_ui_telemetry
    )
    return target_77, bus.wm_field_5x5x32x120, dyn_str, telemetry


@torch.no_grad()
def apply_color_surgery_and_blend_gpu(new_rgb_np: np.ndarray, prev_gpu: Optional[torch.Tensor],
                                      use_color: bool, world_context: float) -> tuple[np.ndarray, torch.Tensor]:
    cur_t = torch.from_numpy(new_rgb_np).to(DEVICE, dtype=torch.float32)
    if prev_gpu is None or prev_gpu.shape != cur_t.shape:
        return new_rgb_np, cur_t

    if use_color:
        mu = torch.mean(cur_t, dim=(0, 1))
        target_g = 0.5 * (mu[0] + mu[2])
        excess_g = torch.relu(mu[1] - target_g)
        cur_t[:, :, 1] -= excess_g

        green_bleed = cur_t[:, :, 1] * 0.015
        cur_t[:, :, 1] -= green_bleed
        cur_t[:, :, 0] += green_bleed * 0.5
        cur_t[:, :, 2] += green_bleed * 0.5

        mu_t = torch.mean(cur_t, dim=(0, 1), keepdim=True)
        std_t = torch.std(cur_t, dim=(0, 1), keepdim=True) + 1e-5
        std_s = torch.std(prev_gpu, dim=(0, 1), keepdim=True) + 1e-5
        t_std = std_t * 0.85 + std_s * 0.15
        cur_t = (cur_t - mu_t) * (t_std / std_t) + mu_t

    if world_context > 0.01:
        keep = min(0.55, max(0.0, float(world_context)))
        cur_t = cur_t * (1.0 - keep) + prev_gpu * keep

    cur_t = torch.clamp(cur_t, 0.0, 255.0)
    out_np = cur_t.to(torch.uint8).cpu().numpy()
    return out_np, cur_t


class AsyncDiffusionWorker(threading.Thread):
    def __init__(self, conn, initial_h=384, initial_w=512, use_taesd=True, use_color=True,
                 is_sdxl=False, inference_steps=0, stochastic: float = 0.0,
                 unassigned_stochastic: float = 1.0, wm_radius: float = 0.25, seed: int = 0):
        super().__init__(daemon=True)
        self.conn = conn
        self.img_h = initial_h
        self.img_w = initial_w
        self.use_taesd = use_taesd
        self.use_color = use_color
        self.is_sdxl = is_sdxl
        self.target_steps = inference_steps
        self.actual_steps = 2 if inference_steps == 0 else inference_steps
        self.guidance_scale = 1.35
        self.world_context = 0.18
        self.target_fps = 10.0
        self.stochastic_level = float(np.clip(stochastic, 0.0, 1.0))
        self.unassigned_stochastic = float(np.clip(unassigned_stochastic, 0.0, 1.0))
        self.wm_radius = float(np.clip(wm_radius, 0.0, 1.0))
        self.seed = int(seed)

        self.display_rgb = np.zeros((self.img_h, self.img_w, 3), dtype=np.uint8)
        self.prev_gpu_frame: Optional[torch.Tensor] = None
        self.has_conditioning = False
        self.latest_embeds = None
        self.latest_wm_5x5x32x120 = None
        self.strength = 0.60
        self.running = True
        self.lock = threading.Lock()
        self.gateway_conn = None
        self.fps = 0.0
        self.gen_ms = 0.0
        self.frame_seq_id = 0
        self.latest_telemetry = {}

    def update_conditioning(self, prompt_embeds_np, strength: float, telemetry: dict, wm_5x5x32x120_np=None):
        with self.lock:
            self.has_conditioning = True
            self.latest_embeds = prompt_embeds_np
            self.latest_wm_5x5x32x120 = wm_5x5x32x120_np
            self.strength = float(np.clip(strength, 0.30, 0.95))
            if telemetry:
                self.latest_telemetry = telemetry

    def flush(self):
        with self.lock:
            self.display_rgb.fill(0)
            self.prev_gpu_frame = None

    def get_canvas(self):
        with self.lock:
            return self.display_rgb

    def run(self):
        times = []
        internal_rgb = np.zeros((self.img_h, self.img_w, 3), dtype=np.uint8)
        while self.running:
            with self.lock:
                ready = self.has_conditioning
                embeds = self.latest_embeds
                wm_np = self.latest_wm_5x5x32x120
                s_val = self.strength
                t_steps = self.target_steps
                a_steps = self.actual_steps
                cfg = self.guidance_scale
                base_w_ctx = self.world_context
                t_fps = self.target_fps
                req_w, req_h = self.img_w, self.img_h
                u_taesd = self.use_taesd
                u_color = self.use_color
                stoch_val = float(self.stochastic_level)
                unass_stoch_val = float(self.unassigned_stochastic)
                rad_val = float(self.wm_radius)
                cur_seed = self.seed
                telem = self.latest_telemetry
                if np.max(self.display_rgb) > 0:
                    internal_rgb = self.display_rgb

            if not ready:
                time.sleep(0.003)
                continue

            if internal_rgb.shape[:2] != (req_h, req_w):
                internal_rgb = cv2.resize(internal_rgb, (req_w, req_h), interpolation=cv2.INTER_LINEAR)
                self.prev_gpu_frame = None

            steps_to_run = a_steps if t_steps <= 0 else t_steps
            eff_s = float(np.clip(s_val, 0.30, 0.95))
            dyn_w_ctx = float(np.clip(base_w_ctx, 0.0, 0.60))
            reg_flags = telem.get("active_region_flags", [0.0, 1.0, 0.0, 0.0, 0.0])

            try:
                t0 = time.perf_counter()
                req = {
                    'cmd': 'generate',
                    'image_np': internal_rgb,
                    'prompt_embeds': embeds,
                    'strength': eff_s,
                    'num_inference_steps': steps_to_run,
                    'guidance_scale': cfg,
                    'use_taesd': u_taesd,
                    'stochastic': stoch_val,
                    'unassigned_stochastic': unass_stoch_val,
                    'wm_radius': rad_val,
                    'active_region_flags': reg_flags,
                    'seed': cur_seed
                }
                if wm_np is not None:
                    req['wm_5x5x32x120'] = wm_np

                with ipc_lock:
                    self.conn.send(req)
                    resp = self.conn.recv()

                gen_dt = time.perf_counter() - t0

                if isinstance(resp, np.ndarray):
                    if resp.shape[:2] != (req_h, req_w):
                        resp = cv2.resize(resp, (req_w, req_h))

                    internal_rgb, self.prev_gpu_frame = apply_color_surgery_and_blend_gpu(
                        resp, self.prev_gpu_frame, u_color, dyn_w_ctx
                    )

                    target_dt = 1.0 / max(1.0, t_fps)
                    if t_steps <= 0:
                        if gen_dt < target_dt * 0.68 and a_steps < 6:
                            a_steps += 1
                        elif gen_dt > target_dt * 1.15 and a_steps > 2:
                            a_steps -= 1

                    with self.lock:
                        self.display_rgb = internal_rgb
                        self.actual_steps = a_steps if t_steps <= 0 else t_steps
                        self.gen_ms = gen_dt * 1000.0
                        self.frame_seq_id += 1
                        cur_fid = self.frame_seq_id

                    if self.gateway_conn is None:
                        try:
                            self.gateway_conn = Client(('localhost', 6002), authkey=b'canvas')
                        except Exception:
                            self.gateway_conn = None

                    bgr = cv2.cvtColor(internal_rgb, cv2.COLOR_RGB2BGR)
                    if self.gateway_conn is not None:
                        try:
                            _, enc_jpg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                            self.gateway_conn.send({
                                'frame_id': cur_fid,
                                'ts': time.time(),
                                'gen_ms': self.gen_ms,
                                'fps': self.fps,
                                'actual_steps': self.actual_steps,
                                'w': req_w,
                                'h': req_h,
                                'use_taesd': u_taesd,
                                'use_color': u_color,
                                'jpg': enc_jpg.tobytes()
                            })
                        except Exception:
                            try:
                                self.gateway_conn.close()
                            except Exception:
                                pass
                            self.gateway_conn = None

                    if recorder_instance.is_recording:
                        recorder_instance.push_frame(bgr, telem)

                    times.append(gen_dt)
                    if len(times) > 5:
                        times.pop(0)
                    self.fps = 1.0 / (np.mean(times) + 1e-6)
            except Exception:
                time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description="NeuroCanvas 100% GPU Diffusion Runner")
    parser.add_argument('--lore', '--concepts-file', dest='lore_file', type=str, default=None)
    parser.add_argument('--concepts', type=str, default=None)
    parser.add_argument('--vocab-ratio', type=float, default=1.0)
    parser.add_argument('--vocab-size', type=int, default=None)
    parser.add_argument('--users', type=str, default=None)
    parser.add_argument('--sps', type=int, default=250, choices=[250, 500])
    parser.add_argument('--gamma-max', type=float, default=100.0)
    parser.add_argument('--monty-mode', type=str, default="missing_only", choices=["off", "missing_only", "full"])
    parser.add_argument('--no-monty', action='store_true', default=False)
    parser.add_argument('--mode', type=str, default="lcm", choices=["lcm", "turbo", "sdxl-turbo", "sdxl"])
    parser.add_argument('--speed', type=str, default="fast", choices=["fast", "quality"])
    parser.add_argument('--steps', type=int, default=0)
    parser.add_argument('--no-taesd', action='store_true', default=False)
    parser.add_argument('--no-color', action='store_true', default=False)
    parser.add_argument('--stochastic', type=float, default=0.0)
    parser.add_argument('--unassigned-stochastic', type=float, default=1.0)
    parser.add_argument('--wm-radius', type=float, default=0.25,
                        help="Радиус области концепта в нестохастическом режиме (0.05..0.80)")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--strength-low', type=float, default=0.55)
    parser.add_argument('--strength-high', type=float, default=0.85)
    parser.add_argument('--burst-strength', type=float, default=0.85)
    parser.add_argument('--burst-duration', type=float, default=1.2)
    parser.add_argument('--ema-smooth', type=float, default=0.08)
    parser.add_argument('--seal-thresh', type=float, default=1.0)
    parser.add_argument('--seal-cycles', type=int, default=4)
    parser.add_argument('--decay-cycles', type=int, default=2)
    parser.add_argument('--refresh-cycles', type=int, default=2)
    parser.add_argument('--headless', action='store_true', default=False)
    parser.add_argument('--minimal-ui', action='store_true', default=False)
    args = parser.parse_args()

    init_monty_mode = "off" if args.no_monty else args.monty_mode
    init_taesd = not args.no_taesd
    init_color = init_taesd if not args.no_color else False
    init_stoch = float(np.clip(args.stochastic, 0.0, 1.0))
    init_unass_stoch = float(np.clip(args.unassigned_stochastic, 0.0, 1.0))
    init_wm_radius = float(np.clip(args.wm_radius, 0.0, 1.0))

    conn = None
    is_sdxl = False
    while conn is None:
        try:
            conn = Client(('localhost', 6000), authkey=b'brain')
            with ipc_lock:
                init_msg = {'cmd': 'init_mode', 'mode': args.mode, 'use_taesd': init_taesd, 'stochastic': init_stoch}
                conn.send(init_msg)
                resp = conn.recv()
            is_sdxl = resp.get('is_sdxl', False)
        except Exception:
            time.sleep(0.5)

    target_k = args.vocab_size if args.vocab_size is not None else (int(49400 * args.vocab_ratio) if args.vocab_ratio < 1.0 else None)
    semantic = UniversalSemanticSpace(lore_file=args.lore_file, concepts_cli=args.concepts, target_k=target_k)
    router = SelfSufficientHeterarchyRouter(args.users)

    amodal_engine = SharedAmodalCognitiveEngine(
        router=router,
        gamma_max=args.gamma_max,
        strength_low=args.strength_low,
        strength_high=args.burst_strength,
        monty_mode=init_monty_mode
    )

    hud = None
    if not args.headless:
        from neuro_hud import NeuroCanvasHUD
        hud = NeuroCanvasHUD(initial_minimal=args.minimal_ui, device=DEVICE)

    canvas_w, canvas_h = (512, 384) if is_sdxl else ((448, 336) if args.speed == "fast" else (512, 384))
    worker = AsyncDiffusionWorker(
        conn, initial_h=canvas_h, initial_w=canvas_w,
        use_taesd=init_taesd, use_color=init_color,
        is_sdxl=is_sdxl, inference_steps=args.steps,
        stochastic=init_stoch, unassigned_stochastic=init_unass_stoch,
        wm_radius=init_wm_radius, seed=args.seed
    )
    worker.start()

    init_word = semantic.words[0] if semantic.words else ""
    smoothed_target = semantic.get_77_embedding_gpu(init_word).clone()
    current_ema_smooth = args.ema_smooth
    strength_low = args.strength_low
    burst_strength = args.burst_strength

    ctrl_conn = None
    ctrl_lock = threading.Lock()

    def control_listener_thread():
        nonlocal current_ema_smooth, strength_low, burst_strength, ctrl_conn
        while worker.running:
            try:
                if ctrl_conn is None:
                    new_c = Client(('localhost', 6004), authkey=b'diff_ctrl')
                    with ctrl_lock:
                        ctrl_conn = new_c
                        with semantic.lock:
                            if semantic.words:
                                ctrl_conn.send({
                                    'cmd': 'sync_from_runner',
                                    'concepts': list(semantic.words)
                                })

                has_msg = False
                with ctrl_lock:
                    if ctrl_conn is not None and ctrl_conn.poll(0.02):
                        msg = ctrl_conn.recv()
                        has_msg = True

                if has_msg:
                    cmd = msg.get('cmd')
                    if cmd == 'update_concepts':
                        new_words = msg.get('concepts', [])
                        if msg.get('is_initial_sync') and not new_words and semantic.words:
                            with ctrl_lock:
                                if ctrl_conn is not None:
                                    ctrl_conn.send({
                                        'cmd': 'sync_from_runner',
                                        'concepts': list(semantic.words)
                                    })
                        else:
                            semantic.update_concepts_on_the_fly(new_words)
                    elif cmd == 'set_device_mapping':
                        s_name = str(msg.get('stream_name', '')).strip()
                        r_val = str(msg.get('role', 'FCz')).strip()
                        u_val = str(msg.get('user', 'User1')).strip()
                        if s_name:
                            router.set_device_mapping(s_name, r_val, u_val)
                    elif cmd == 'set_device_role':
                        new_role = str(msg.get('role', 'FCz')).strip()
                        router.set_role(0, new_role)
                    elif cmd == 'update_params':
                        p = msg.get('params', {})
                        if 'monty_mode' in p:
                            amodal_engine.set_monty_mode(str(p['monty_mode']))
                        if 'mode' in p and p['mode'] != args.mode:
                            new_mode = str(p['mode'])
                            with ipc_lock:
                                conn.send({'cmd': 'init_mode', 'mode': new_mode, 'use_taesd': worker.use_taesd, 'stochastic': worker.stochastic_level})
                                resp = conn.recv()
                            args.mode = new_mode
                            with worker.lock:
                                worker.is_sdxl = resp.get('is_sdxl', False)
                        with worker.lock:
                            if 'stochastic' in p:
                                worker.stochastic_level = float(np.clip(float(p['stochastic']), 0.0, 1.0))
                            if 'unassigned_stochastic' in p:
                                worker.unassigned_stochastic = float(np.clip(float(p['unassigned_stochastic']), 0.0, 1.0))
                            if 'wm_radius' in p:
                                worker.wm_radius = float(np.clip(float(p['wm_radius']), 0.0, 1.0))
                            if 'seed' in p:
                                worker.seed = int(p['seed'])
                            if 'steps' in p:
                                worker.target_steps = max(0, min(8, int(p['steps'])))
                                if worker.target_steps > 0:
                                    worker.actual_steps = worker.target_steps
                            if 'guidance_scale' in p:
                                worker.guidance_scale = max(0.0, min(3.0, float(p['guidance_scale'])))
                            if 'world_context' in p:
                                worker.world_context = max(0.0, min(0.65, float(p['world_context'])))
                            if 'resolution' in p:
                                res_str = str(p['resolution'])
                                if 'x' in res_str:
                                    rw, rh = [int(x) for x in res_str.split('x')]
                                    worker.img_w = max(256, min(1024, (rw // 8) * 8))
                                    worker.img_h = max(192, min(768, (rh // 8) * 8))
                            if 'use_taesd' in p:
                                worker.use_taesd = bool(p['use_taesd'])
                                worker.use_color = worker.use_taesd if 'use_color' not in p else bool(p['use_color'])
                            elif 'use_color' in p:
                                worker.use_color = bool(p['use_color'])
                        if 'strength_low' in p:
                            strength_low = max(0.30, min(0.85, float(p['strength_low'])))
                        if 'strength_high' in p:
                            burst_strength = max(strength_low + 0.05, min(0.95, float(p['strength_high'])))
                        if 'ema_smooth' in p:
                            current_ema_smooth = max(0.02, min(0.50, float(p['ema_smooth'])))
                    elif cmd == 'start_recording':
                        recorder_instance.start_session(session_name=msg.get('session_name'))
                    elif cmd == 'stop_recording':
                        recorder_instance.stop_session()
                    elif cmd == 'flush':
                        worker.flush()
                else:
                    time.sleep(0.01)
            except Exception:
                with ctrl_lock:
                    ctrl_conn = None
                time.sleep(0.5)

    threading.Thread(target=control_listener_thread, daemon=True).start()

    last_telem_t = 0.0
    last_loop_t = time.perf_counter()

    try:
        while True:
            now_p = time.perf_counter()
            dt = float(np.clip(now_p - last_loop_t, 0.004, 0.10))
            last_loop_t = now_p
            t_now = time.time()

            if hud:
                dt, commands = hud.poll_events(16)
                for cmd, payload in commands:
                    if cmd == "set_role":
                        router.set_role(payload[0], payload[1])
                    elif cmd == "reset_seals":
                        amodal_engine.reset_seals()
                        hud.spiral.rings.clear()
                    elif cmd == "flush_canvas":
                        worker.flush()
            else:
                time.sleep(0.008)

            bus, _ = amodal_engine.step(dt)

            need_telem = (hud is not None) or ((t_now - last_telem_t) >= 0.15) or recorder_instance.is_recording
            target_77, dyn_str, telemetry = project_amodal_bus_to_diffusion_gpu(
                bus, semantic, strength_low=strength_low, burst_strength=burst_strength,
                stochastic=worker.stochastic_level,
                unassigned_stochastic=worker.unassigned_stochastic,
                wm_radius=worker.wm_radius,
                need_ui_telemetry=need_telem
            )

            if worker.stochastic_level >= 0.999 and worker.unassigned_stochastic >= 0.999:
                smoothed_target.copy_(target_77)
            else:
                ema = float(np.clip(dt / max(0.015, current_ema_smooth), 0.08, 0.85))
                smoothed_target.mul_(1.0 - ema).add_(target_77, alpha=ema)
            bus.live_clip_77x768.copy_(smoothed_target)

            if (t_now - last_telem_t) >= 0.15 and need_telem:
                last_telem_t = t_now
                with ctrl_lock:
                    if ctrl_conn is not None:
                        try:
                            puck = [telemetry.get("f3_x_local", 0.0), telemetry.get("f3_y_global", 0.0)]
                            active_w = telemetry.get("dag_log_parts", [""])[0]
                            ctrl_conn.send({
                                "cmd": "telemetry",
                                "puck": puck,
                                "active_thought": active_w,
                                "dyn_strength": dyn_str,
                                "fps": round(worker.fps, 1),
                                "gen_ms": round(worker.gen_ms, 1),
                                "actual_steps": worker.actual_steps,
                                "resolution": f"{worker.img_w}x{worker.img_h}",
                                "use_taesd": worker.use_taesd,
                                "use_color": worker.use_color,
                                "world_context": worker.world_context,
                                "stochastic": round(worker.stochastic_level, 2),
                                "unassigned_stochastic": round(worker.unassigned_stochastic, 2),
                                "wm_radius": round(worker.wm_radius, 2),
                                "ladder_stage": 4,
                                "monty_loss": telemetry.get("monty_loss", 0.0),
                                "persistence": telemetry.get("persistence", 0.0),
                                "surprise": telemetry.get("surprise", 0.0),
                                "monty_mode": telemetry.get("monty_mode", amodal_engine.monty_mode),
                                "regions": {},
                                "gpu_sat_mask": [False] * 16
                            })
                        except Exception:
                            ctrl_conn = None

            has_ipc = (bus.is_owner or bus.attached_pid > 0)
            worker.update_conditioning(
                None if has_ipc else smoothed_target.unsqueeze(0).cpu().numpy(),
                dyn_str,
                telemetry,
                wm_5x5x32x120_np=None if has_ipc else bus.wm_field_5x5x32x120.detach().cpu().numpy()
            )

            if hud:
                hud.render(worker.get_canvas(), telemetry, fps=worker.fps, dt=dt)

    except KeyboardInterrupt:
        pass
    finally:
        worker.running = False
        recorder_instance.stop_session()
        amodal_engine.stop()
        if hud:
            hud.close()


if __name__ == '__main__':
    main()

```

# requirements_musicgen.txt
```requirements_musicgen.txt
thinc>=8.2.0,<8.3.0
spacy>=3.7.0,<3.8.0
fastapi
uvicorn
torch==2.1.0
torchaudio
scipy
transformers==4.35.2
audiocraft==1.3.0
accelerate
xformers
numpy<2.0
sounddevice
sentence-transformers==2.3.1
pylsl
pygame

```

# web_cloud_gateway.sh
```web_cloud_gateway.sh
source venv/bin/activate

export all_proxy=""

python web_cloud_gateway.py --cert ./cert.pem --key ./key.pem
#python web_cloud_gateway.py 8080


```

# music_genesis_engine.py
```music_genesis_engine.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: FULL-DIMENSIONAL [64 x 768] MONTY SDR HETERARCHY FOR MUSICGEN
===================================================================================
- Исправлен "уход в область без смыслов": в get_concept_affordances_svd отбрасываются
  вырожденные направления с сингулярным значением S <= 1e-3 * S[0]; недостающие
  оси дополняются реальными PCA-модами словаря T5 (global_svd_bases) через QR.
===================================================================================
"""

from __future__ import annotations
from typing import Optional
import threading
import numpy as np
import torch
import torch.nn.functional as F

from neuro_heterarchy_core import DEVICE


def _scale_to_t5(delta: torch.Tensor, ref_norms: torch.Tensor) -> torch.Tensor:
    d_norm = torch.norm(delta, p=2, dim=-1, keepdim=True)
    gate = torch.tanh(d_norm / 2.5)
    return F.normalize(delta, p=2, dim=-1) * ref_norms * gate


def _project_into_svd_manifold(wave_Nx768: torch.Tensor, v_aff_Mx768: torch.Tensor, ref_norms: torch.Tensor) -> torch.Tensor:
    coords = torch.matmul(wave_Nx768, v_aff_Mx768.T)
    projected = torch.matmul(coords, v_aff_Mx768)
    return _scale_to_t5(projected, ref_norms)


class UniversalMusicSemanticSpace:
    def __init__(self, words: list[str], c_bases: list[np.ndarray],
                 proj_120_to_768: np.ndarray,
                 empty_embed: Optional[np.ndarray] = None,
                 global_svd_bases: Optional[np.ndarray] = None):
        self.lock = threading.RLock()
        self.words = [w.strip() for w in words if w.strip()]
        self.c_bases = [torch.tensor(b, dtype=torch.float32, device=DEVICE) for b in c_bases]
        self.proj_120_to_768 = F.normalize(
            torch.tensor(proj_120_to_768, dtype=torch.float32, device=DEVICE), p=2, dim=0
        )

        if empty_embed is not None:
            self.empty_embed = torch.tensor(empty_embed, dtype=torch.float32, device=DEVICE)
        elif self.c_bases:
            self.empty_embed = self.c_bases[0].clone()
        else:
            self.empty_embed = torch.zeros((64, 768), dtype=torch.float32, device=DEVICE)

        if global_svd_bases is not None:
            self.global_svd_bases = F.normalize(
                torch.tensor(global_svd_bases, dtype=torch.float32, device=DEVICE), p=2, dim=-1
            )
        else:
            self.global_svd_bases = F.normalize(self.proj_120_to_768[:64], p=2, dim=-1)

        self.last_active_embed = (self.c_bases[0] if self.c_bases else self.empty_embed).clone()
        self.affordance_cache = {}
        self.rebuild_norm_vocab()

    def rebuild_norm_vocab(self):
        with self.lock:
            n_b = len(self.c_bases)
            if n_b == 0:
                raw = self.last_active_embed.mean(dim=0, keepdim=True)
                self.norm_vocab = F.normalize(raw, p=2, dim=-1)
                self.affordance_cache.clear()
                return

            raw = torch.stack([b.mean(dim=0) for b in self.c_bases], dim=0)
            if n_b == 1:
                self.norm_vocab = F.normalize(raw, p=2, dim=-1)
            else:
                mu = torch.mean(raw, dim=0, keepdim=True)
                std = torch.std(raw - mu, dim=0, keepdim=True, unbiased=False) + 1e-6
                self.norm_vocab = F.normalize((raw - mu) / std, p=2, dim=-1)
            self.affordance_cache.clear()

    def get_concept_affordances_svd(self, concept_idx: int, k_neighbors: int = 16, max_bases: int = 64) -> torch.Tensor:
        with self.lock:
            n_items = len(self.c_bases)
            if n_items == 0:
                return self.global_svd_bases[:max_bases]

            safe_idx = concept_idx % n_items
            cache_key = (safe_idx, max_bases)
            if cache_key in self.affordance_cache:
                return self.affordance_cache[cache_key]

            base_64 = self.c_bases[safe_idx]
            tokens_centered = base_64 - base_64.mean(dim=0, keepdim=True)

            if n_items > 1:
                target = self.norm_vocab[safe_idx:safe_idx + 1]
                sims = torch.mm(target, self.norm_vocab.T).squeeze(0)
                _, topk = torch.topk(sims, min(k_neighbors, n_items))
                neighbors_centered = (self.norm_vocab[topk] - target) * 2.0
                combined_manifold = torch.cat([F.normalize(tokens_centered, p=2, dim=-1), neighbors_centered], dim=0)
            else:
                combined_manifold = F.normalize(tokens_centered, p=2, dim=-1)

            _, S, V = torch.linalg.svd(combined_manifold, full_matrices=False)
            if S.numel() > 0 and float(S[0].item()) > 1e-6:
                valid_k = max(1, int(torch.sum(S > (S[0] * 1e-3)).item()))
            else:
                valid_k = 0

            local_valid = V[:min(valid_k, max_bases)]
            if local_valid.shape[0] < max_bases:
                # Заполняем недостающие направления только реальными осями словаря T5,
                # исключая мусорное нуль-пространство SVD при коротких промптах:
                vocab_axes = F.normalize(self.global_svd_bases, p=2, dim=-1)
                merged = torch.cat([local_valid, vocab_axes], dim=0) if local_valid.shape[0] > 0 else vocab_axes
                q_mat, _ = torch.linalg.qr(merged.T, mode="reduced")
                tangent = F.normalize(q_mat.T[:max_bases].clone(), p=2, dim=-1)
            else:
                tangent = F.normalize(local_valid[:max_bases].clone(), p=2, dim=-1)

            self.affordance_cache[cache_key] = tangent
            return tangent

    def decode_slots(self, z_slots_768: torch.Tensor):
        with self.lock:
            n_b = len(self.c_bases)
            w_len = min(len(self.words), n_b)
            if w_len == 0:
                sims = torch.zeros((z_slots_768.shape[0], 1), device=DEVICE)
                return sims, torch.ones_like(sims), ["СВОБОДНЫЙ_ДРЕЙФ"] * z_slots_768.shape[0], [0] * z_slots_768.shape[0]
            if w_len == 1:
                sims = torch.ones((z_slots_768.shape[0], 1), device=DEVICE)
                return sims, sims, [self.words[0].upper()] * z_slots_768.shape[0], [0] * z_slots_768.shape[0]

            z_norm = F.normalize(z_slots_768, p=2, dim=-1)
            sims = torch.mm(z_norm, self.norm_vocab[:w_len].T)
            top = torch.argmax(sims, dim=-1)
            names = [self.words[int(i) % w_len].upper() for i in top]
            indices = [int(i) % w_len for i in top]
            return sims, torch.softmax(sims / 0.04, dim=-1), names, indices

```

# neuro_controller.py
```neuro_controller.py
#!/usr/bin/env python3
"""
neuro_controller.py — Унифицированный контроллер Рабочей Памяти (Человек / Геймпад / NPC)
=========================================================================================
- Все чистые T5/SVD операторы в neuro_t5_manifold.py.
- Любой источник (EEG, Gamepad, NPC) формирует ТОЛЬКО 19,200-D тензор WM [5, 32, 120]
  и декодируется единым decode_wm_field_to_t5 без OOD-искажений.
=========================================================================================
"""

from __future__ import annotations
import math
import torch
import torch.nn.functional as F

from neuro_world import ArchetypeSpec, StageEntitySlot
from neuro_vram_bus import HardwareVRAMBus
from neuro_t5_manifold import (
    CORTICAL_DYNAMICS_PROFILE,
    DEFAULT_REGION_BINDINGS,
    multiplex_t5_concept_slots,
    decompose_wm_dynamic_subagents_svd,
    synthesize_empty_t5_from_kent_manifold,
    steer_pool_t5_within_manifold,
    build_lowdin_region_operator_Kx19200,
    get_canonical_concept_wm_basis_Kx5x32x120,
    synthesize_region_gamepad_wm_5x32x120,
    decode_wm_field_to_t5,
)

CORTICAL_REGION_REGISTRY: dict[str, tuple[int, str, float, float]] = {
    "FCZ": (1, "FCz", 0.080, 0.25),
    "F3":  (2, "F3",  0.350, 0.55),
    "F4":  (3, "F4",  0.350, 0.55),
    "AFZ": (0, "AFz", 0.850, 0.70),
    "FPZ": (4, "Fpz", 2.500, 0.82),
    "CZ":  (1, "Cz",  0.045, 0.18),
    "PZ":  (2, "Pz",  0.022, 0.10),
    "OZ":  (3, "Oz",  0.010, 0.05),
}

ALL_GAMEPAD_CHANNELS = (
    "LS_UP", "LS_DOWN", "LS_LEFT", "LS_RIGHT",
    "RS_UP", "RS_DOWN", "RS_LEFT", "RS_RIGHT",
    "LT", "RT", "LB", "RB",
    "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT",
    "BTN_A", "BTN_B", "BTN_X", "BTN_Y",
    "L3", "R3", "BACK", "START",
)


class SymmetricBotController:

    def __init__(
        self,
        bot_id: str,
        archetypes: dict[str, ArchetypeSpec] | None = None,
        source_mode: str = "eeg:FCz",
        stochastic: float = 0.0,
        wm_radius: float = 0.35,
        static_hold_thresh: float = 0.35,
        t5_steer_scale: float = 0.045,
        allow_dynamic_subagents: bool = False,
    ):
        self.bot_id = bot_id
        self.archetypes = archetypes or {}
        self.source_mode = str(source_mode)
        self.stochastic = float(stochastic)
        self.unassigned_stochastic: float = 0.0
        self.monty_mode: str = "off"
        self.wm_radius = float(wm_radius)
        self.static_hold_thresh = float(static_hold_thresh)
        self.t5_steer_scale = float(t5_steer_scale)
        self.allow_dynamic_subagents = bool(allow_dynamic_subagents)

        self.eeg_wm_gain: float = 1.0
        self.gamepad_wm_mix: float = 1.0
        self.pool_size_hint: int = 4
        self.gamepad_channels: dict[str, float] = {}
        self.concept_bindings_by_region: dict[str, list[str]] = {
            k: list(v) for k, v in DEFAULT_REGION_BINDINGS.items()
        }
        self.t5_manifold: dict[str, torch.Tensor] | None = None

        self.vram_bus = HardwareVRAMBus()
        self.attempt_num: int = 1
        self.last_stage_id: int = -1

        self.phase_clock_5x32x120: torch.Tensor | None = None
        self.autonomous_wm_field_5x32x120: torch.Tensor | None = None
        self.latest_full_wm_5x5x32x120: torch.Tensor | None = None
        self.latest_region_wm_19200: torch.Tensor | None = None
        self.latest_region_wm_5x32x120: torch.Tensor | None = None
        self.latest_region_wm_perp_5x32x120: torch.Tensor | None = None
        self.latest_source_tag: str = "IDLE"
        self.latest_effective_subagents: int = 1

        self._lowdin_cache_key: tuple | None = None
        self._last_A_Kx19200: torch.Tensor | None = None

        self.npc_logits_K: torch.Tensor | None = None
        self.last_chosen_idx: int = -1

    def is_npc_binding(self) -> bool:
        m = self.source_mode.upper()
        return m.startswith("NPC") or m.startswith("MONTY") or ":NPC" in m

    def is_off_binding(self) -> bool:
        return self.source_mode.strip().upper() in ("OFF", "NONE", "DISABLED", "")

    def _get_region_specs(self) -> tuple[int, str, float, float]:
        mode_clean = self.source_mode.upper()
        for k, val in CORTICAL_REGION_REGISTRY.items():
            if k in mode_clean:
                return val
        return CORTICAL_REGION_REGISTRY["FCZ"]

    def _has_active_bound_gamepad(self) -> bool:
        if self.gamepad_wm_mix <= 0.01 or not self.gamepad_channels:
            return False
        _, reg_name, _, _ = self._get_region_specs()
        r_up = reg_name.upper()
        bindings = (self.concept_bindings_by_region or {}).get(r_up, DEFAULT_REGION_BINDINGS.get(r_up, []))
        for b_str in bindings:
            clean_b = str(b_str).strip().upper()
            if not clean_b or clean_b == "NONE":
                continue
            sub_keys = [s.strip() for s in clean_b.split("+") if s.strip()]
            if sub_keys and all(float(self.gamepad_channels.get(sk, 0.0)) > 0.04 for sk in sub_keys):
                return True
        return False

    @torch.no_grad()
    def is_slot_active_for_concepts(
        self,
        has_any_live_eeg: bool,
        is_primary_fallback: bool,
        device: torch.device,
    ) -> tuple[bool, str]:
        if self.is_off_binding():
            self.latest_source_tag = "OFF"
            return False, "OFF"

        reg_idx, reg_name, _, _ = self._get_region_specs()
        mode_low = self.source_mode.strip().lower()

        if self.is_npc_binding():
            if self.monty_mode == "off":
                self.latest_source_tag = f"NPC_OFF:{reg_name}"
                return False, f"NPC_PAUSED(Monty=OFF):{reg_name}"
            return True, f"NPC_WM:{reg_name}"

        if mode_low == "gamepad":
            if self._has_active_bound_gamepad():
                return True, f"GP_WM:{reg_name}"
            self.latest_source_tag = "GP_IDLE"
            return False, "GP_IDLE"

        is_phys_here = False
        self.vram_bus.try_attach_to_existing_vram()
        if self.vram_bus.attached_pid > 0:
            is_flag = float(self.vram_bus.meta_64[21 + reg_idx].item()) > 0.5
            wm_peak = float(self.vram_bus.wm_field_5x5x32x120[reg_idx].abs().max().item())
            if is_flag and wm_peak > 1e-4:
                is_phys_here = True

        if is_phys_here and self.eeg_wm_gain > 0.01:
            return True, f"EEG_VRAM:{reg_name}"
        if self._has_active_bound_gamepad():
            return True, f"GP_WM:{reg_name}"
        if self.monty_mode != "off":
            return True, f"MONTY_OP:{reg_name}"
        if (not has_any_live_eeg) and is_primary_fallback and self.eeg_wm_gain > 0.01:
            return True, f"SYNTH_WM:{reg_name}"

        self.latest_source_tag = f"IDLE:{reg_name}"
        return False, f"IDLE:{reg_name}"

    @torch.no_grad()
    def observe_oracle_feedback(self, reward_scalar: float):
        if not self.is_npc_binding() or self.npc_logits_K is None:
            return
        k_len = self.npc_logits_K.numel()
        if 0 <= self.last_chosen_idx < k_len:
            r_clamped = float(max(-1.0, min(1.0, reward_scalar)))
            self.npc_logits_K[self.last_chosen_idx] += 0.65 * r_clamped
            self.npc_logits_K.mul_(0.92)
            self.npc_logits_K.clamp_(-3.5, 3.5)

    @torch.no_grad()
    def inject_dit_velocity_feedback(self, dit_velocity_5d: torch.Tensor | None):
        if dit_velocity_5d is None or self.latest_region_wm_5x32x120 is None or not self.is_npc_binding():
            return
        dev = self.latest_region_wm_5x32x120.device
        _, _, _, inertia = self._get_region_specs()
        v_flat = dit_velocity_5d.to(device=dev, dtype=torch.float32).reshape(1, 1, -1)
        v_19200 = F.adaptive_avg_pool1d(v_flat, 19200).view(5, 32, 120)
        v_norm = (v_19200 - v_19200.mean()) / v_19200.std(unbiased=False).clamp(min=1e-5)

        cur_w = (
            self.autonomous_wm_field_5x32x120
            if self.autonomous_wm_field_5x32x120 is not None
            else self.latest_region_wm_5x32x120
        )
        rot_angle = 0.25 * (1.0 - inertia * 0.5)
        phase_torque = torch.sin(v_norm * (math.pi * 0.65) - cur_w * 0.5) * 0.5
        self.autonomous_wm_field_5x32x120 = (
            math.cos(rot_angle) * cur_w + math.sin(rot_angle) * phase_torque
        ).contiguous()

    @torch.no_grad()
    def _get_or_build_lowdin_operator(
        self,
        pool_ids: list[str],
        bank_float: torch.Tensor,
        masks_K: torch.Tensor,
        reg_idx: int,
    ) -> torch.Tensor:
        sig = round(float(bank_float[:, 0, :8].sum().item()), 4)
        cache_key = (tuple(pool_ids), int(reg_idx), tuple(bank_float.shape), sig, bank_float.device)
        if self._lowdin_cache_key != cache_key or self._last_A_Kx19200 is None:
            self._last_A_Kx19200 = build_lowdin_region_operator_Kx19200(bank_float, masks_K, reg_idx)
            self._lowdin_cache_key = cache_key
        return self._last_A_Kx19200

    @torch.no_grad()
    def sample_working_memory_5x5x32x120(
        self,
        device: torch.device,
        sub_step_frac: float = 0.0,
        A_Kx19200: torch.Tensor | None = None,
        has_static_hold: bool = False,
    ) -> tuple[torch.Tensor, float, str]:
        reg_idx, reg_name, _, inertia = self._get_region_specs()
        reg_key_up = reg_name.upper()
        eff_t = float(self.attempt_num) + float(sub_step_frac)
        use_A = A_Kx19200 if A_Kx19200 is not None else self._last_A_Kx19200

        # 1) Автономный NPC -> эмулирует 19,200-D волну рабочей памяти
        if self.is_npc_binding():
            K_safe = max(1, int(self.pool_size_hint))
            if self.npc_logits_K is None or self.npc_logits_K.numel() != K_safe or self.npc_logits_K.device != device:
                self.npc_logits_K = torch.zeros(K_safe, device=device, dtype=torch.float32)

            k_grid = torch.arange(K_safe, device=device, dtype=torch.float32)
            explore = 0.55 * torch.sin(eff_t * 0.55 + k_grid * (2.0 * math.pi / float(K_safe)) + reg_idx * 0.9)
            probs_npc = torch.softmax((self.npc_logits_K + explore) / 0.28, dim=0)
            u_npc = probs_npc / probs_npc.max().clamp(min=1e-4)

            if use_A is not None and use_A.shape[0] == K_safe:
                npc_wave = torch.mv(use_A.T, u_npc).view(5, 32, 120)
            else:
                b_mat = get_canonical_concept_wm_basis_Kx5x32x120(K_safe, reg_idx, device).reshape(K_safe, 19200)
                npc_wave = (torch.mv(b_mat.T, u_npc) * (math.sqrt(19200.0) * 0.50)).view(5, 32, 120)

            if self.autonomous_wm_field_5x32x120 is not None and self.autonomous_wm_field_5x32x120.device == device:
                if use_A is not None and use_A.shape[0] == K_safe:
                    af = self.autonomous_wm_field_5x32x120.reshape(-1)
                    npc_wave = npc_wave + (af - torch.mv(use_A.T, torch.mv(use_A, af))).view(5, 32, 120) * 0.35
                else:
                    npc_wave = npc_wave * 0.75 + self.autonomous_wm_field_5x32x120 * 0.25
            else:
                self.autonomous_wm_field_5x32x120 = npc_wave.clone()

            out_wm = torch.zeros((5, 5, 32, 120), device=device, dtype=torch.float32)
            out_wm[reg_idx] = npc_wave
            top_k = int(torch.argmax(probs_npc).item())
            src_tag = f"NPC_WM:{reg_name}(#{top_k+1}:{probs_npc[top_k].item()*100:.0f}%)"
            self.latest_full_wm_5x5x32x120 = out_wm
            self.latest_region_wm_5x32x120 = out_wm[reg_idx].clone()
            self.latest_region_wm_19200 = out_wm[reg_idx].reshape(-1).clone()
            self.latest_source_tag = src_tag
            return out_wm, inertia, src_tag

        # 2) Живой ЭЭГ (VRAM Bus) или плавный синтезатор WM
        base_wm = None
        src_tag = f"SYNTH_WM:{reg_name}"
        if "eeg" in self.source_mode.lower() or self.source_mode.lower() == "auto":
            self.vram_bus.try_attach_to_existing_vram()
            if self.vram_bus.attached_pid > 0:
                wm_live = self.vram_bus.wm_field_5x5x32x120.to(device=device, dtype=torch.float32)
                if float(wm_live[reg_idx].abs().max().item()) > 1e-4:
                    base_wm = wm_live.clone()
                    src_tag = f"EEG_VRAM:{reg_name}"

        if base_wm is None:
            s_grid = torch.linspace(0.0, 2.0 * math.pi, 32, device=device).view(1, 1, 32, 1)
            p_grid = torch.linspace(-math.pi, math.pi, 120, device=device).view(1, 1, 1, 120)
            r_grid = torch.arange(5, device=device, dtype=torch.float32).view(5, 1, 1, 1)
            b_grid = torch.arange(5, device=device, dtype=torch.float32).view(1, 5, 1, 1)

            if self.phase_clock_5x32x120 is None or self.phase_clock_5x32x120.device != device:
                gen_p = torch.Generator(device=device).manual_seed(1009 + reg_idx * 313)
                self.phase_clock_5x32x120 = torch.randn((1, 5, 32, 120), generator=gen_p, device=device) * 0.45
            elif sub_step_frac <= 0.001 and self.eeg_wm_gain > 0.01:
                for b_i in range(5):
                    self.phase_clock_5x32x120[:, b_i] = torch.roll(
                        self.phase_clock_5x32x120[:, b_i], shifts=(b_i + 1), dims=-1
                    )

            phase_t = eff_t * (0.65 + 0.45 * max(0.15, self.wm_radius)) * float(self.eeg_wm_gain)
            wm_synth = torch.sin(
                s_grid * (1.0 + 0.25 * b_grid)
                + p_grid * (1.1 + 0.20 * r_grid)
                + self.phase_clock_5x32x120
                + phase_t * (0.42 + 0.15 * r_grid)
            ) + 0.55 * torch.cos(
                s_grid * (0.7 - 0.18 * r_grid)
                - p_grid * (0.9 + 0.25 * b_grid)
                + phase_t * (0.55 + 0.18 * b_grid)
            )
            w5 = torch.full((5, 1, 1, 1), 0.30, device=device, dtype=torch.float32)
            w5[reg_idx] = 1.0
            base_wm = (wm_synth * w5).contiguous()

        eeg_gain = 0.0 if self.source_mode.strip().lower() == "gamepad" else float(max(0.0, min(1.0, self.eeg_wm_gain)))
        out_wm = torch.zeros((5, 5, 32, 120), device=device, dtype=torch.float32)
        if eeg_gain > 0.001:
            for r_i in range(5):
                r_sl = base_wm[r_i]
                r_std = r_sl.std(unbiased=False)
                if float(r_std.item()) > 1e-5:
                    out_wm[r_i] = ((r_sl - r_sl.mean()) / r_std) * (0.50 * eeg_gain)

            if use_A is not None and use_A.shape[0] >= 1:
                wf = out_wm[reg_idx].reshape(-1)
                z_raw = torch.mv(use_A, wf)
                w_perp = wf - torch.mv(use_A.T, z_raw)
                z_eff = (z_raw - z_raw.mean()) if (int(use_A.shape[0]) >= 2 and not has_static_hold) else z_raw
                z_rms = torch.sqrt(torch.mean(z_eff ** 2) + 1e-8)
                if float(z_rms.item()) > 1e-5:
                    out_wm[reg_idx] = (torch.mv(use_A.T, (z_eff / z_rms) * (0.65 * eeg_gain)) + w_perp).view(5, 32, 120)

        # 3) Геймпад -> линейная суперпозиция в том же 19,200-D поле WM
        gp_mix = float(max(0.0, min(1.0, self.gamepad_wm_mix)))
        if gp_mix > 0.001 and self.gamepad_channels:
            gp_wave, max_act, act_parts = synthesize_region_gamepad_wm_5x32x120(
                reg_key=reg_key_up if reg_key_up in DEFAULT_REGION_BINDINGS else "FCZ",
                reg_idx=reg_idx,
                K_reg=self.pool_size_hint,
                gamepad_channels=self.gamepad_channels,
                concept_bindings_by_region=self.concept_bindings_by_region,
                phase_step=eff_t,
                device=device,
                A_Kx19200=use_A,
            )
            if gp_wave is not None and max_act > 0.04:
                eeg_keep = max(0.0, 1.0 - gp_mix * min(1.0, max_act))
                out_wm[reg_idx] = (out_wm[reg_idx] * eeg_keep) + (gp_wave * gp_mix)
                src_tag = f"GP_WM:{'+'.join(act_parts[:2])}"

        self.latest_full_wm_5x5x32x120 = out_wm
        self.latest_region_wm_5x32x120 = out_wm[reg_idx].clone()
        self.latest_region_wm_19200 = out_wm[reg_idx].reshape(-1).clone()
        self.latest_source_tag = src_tag
        return out_wm, inertia, src_tag

    @torch.no_grad()
    def select_concept_full_rank_524288d(
        self,
        pool_ids: list[str],
        candidate_embeds_Kx128x4096: torch.Tensor,
        device: torch.device,
        current_state_id: str | None = None,
        catalyst_field_128x4096: torch.Tensor | None = None,
        candidate_masks_Kx128: torch.Tensor | None = None,
        passive_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        has_static_hold: bool = False,
        empty_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[str, str, torch.Tensor, torch.Tensor, dict[str, float], list[int]]:
        """Единая точка декодирования для K=0 (пустой промпт "") и K>=1 (любой пул)."""
        K = len(pool_ids)
        self.pool_size_hint = max(1, K)
        reg_idx, reg_name, _, _ = self._get_region_specs()

        fallback_m = (
            candidate_masks_Kx128.to(device=device, dtype=torch.bool)
            if candidate_masks_Kx128 is not None
            else torch.ones((max(1, K), candidate_embeds_Kx128x4096.shape[1]), device=device, dtype=torch.bool)
        )
        eff_empty = empty_pair if empty_pair is not None else (candidate_embeds_Kx128x4096[:1], fallback_m[:1])

        bank_float = candidate_embeds_Kx128x4096.to(device=device, dtype=torch.float32) if K > 0 else None
        A_Kx19200 = (
            self._get_or_build_lowdin_operator(pool_ids, bank_float, fallback_m, reg_idx)
            if (K > 0 and bank_float is not None)
            else None
        )

        self.sample_working_memory_5x5x32x120(
            device=device, sub_step_frac=0.0, A_Kx19200=A_Kx19200, has_static_hold=has_static_hold
        )
        reg_wm = (
            self.latest_region_wm_5x32x120
            if self.latest_region_wm_5x32x120 is not None
            else torch.zeros((5, 32, 120), device=device, dtype=torch.float32)
        )

        out_emb, out_msk, wm_perp, probs_dict, active_indices, m_eff = decode_wm_field_to_t5(
            wm_5x32x120=reg_wm,
            pool_ids=pool_ids,
            bank_float=bank_float,
            masks_K=fallback_m if K > 0 else None,
            A_Kx19200=A_Kx19200,
            empty_pair=eff_empty,
            t5_manifold=self.t5_manifold,
            wm_radius=self.wm_radius,
            stochastic=self.stochastic,
            region_key=reg_name,
            passive_pair=passive_pair,
            has_static_hold=has_static_hold,
            static_hold_thresh=self.static_hold_thresh,
            t5_steer_scale=self.t5_steer_scale,
            allow_dynamic_subagents=self.allow_dynamic_subagents,
        )
        self.latest_region_wm_perp_5x32x120 = wm_perp
        self.latest_effective_subagents = m_eff

        if K == 0:
            self.last_chosen_idx = -1
            tag = f"FREE(x{m_eff})" if m_eff > 0 else "IDLE"
            return "", tag, out_emb, out_msk, {}, []

        if not active_indices:
            self.last_chosen_idx = -1
            return "", "", out_emb, out_msk, probs_dict, []

        self.last_chosen_idx = int(active_indices[0])
        sep = "||" if m_eff > 1 else "+"
        target_id = sep.join([pool_ids[i] for i in active_indices[:3]])
        start_id = current_state_id if (current_state_id and current_state_id in pool_ids) else pool_ids[active_indices[0]]
        return start_id, target_id, out_emb, out_msk, probs_dict, active_indices

    def select_party(self, global_stage: int, my_cfg: StageEntitySlot) -> list[str]:
        if global_stage != self.last_stage_id:
            self.last_stage_id = global_stage
            self.attempt_num = 1
        pool = my_cfg.allowed_pool if my_cfg.allowed_pool else list(self.archetypes.keys())
        return list(pool) if pool else []

```

# neuro_t5_manifold.py
```neuro_t5_manifold.py
#!/usr/bin/env python3
"""
neuro_t5_manifold.py — Чистые тензорные операторы Рабочей Памяти <-> Многообразия T5-XXL
========================================================================================
- Ноль захардкоженных слов, сценариев и геометрии движений.
- Ноль OOD-искажений T5: для 1 концепта — родной T5-тензор; для 2+ концептов —
  мультиплексирование непересекающихся нативных токен-слотов с сохранением рабочей нормы
  (без F.interpolate по позициям разных предложений и без принудительного contrast_boost).
- Единый декодер decode_wm_field_to_t5 для Человека (EEG), Геймпада, NPC и Гейммастера.
========================================================================================
"""

from __future__ import annotations
import math
from pathlib import Path
import torch
import torch.nn.functional as F

T5_MANIFOLD_KEYS = (
    "mu",
    "V",
    "sigma",
    "mean_norm",
    "mu_content",
    "V_content",
    "sigma_content",
    "content_norm",
)

# Динамический градиент размерности вращения коры (без хардкода смыслов)
CORTICAL_DYNAMICS_PROFILE: dict[str, dict[str, float | int]] = {
    "FPZ": {"rank_cap": 64},
    "AFZ": {"rank_cap": 48},
    "F3":  {"rank_cap": 32},
    "F4":  {"rank_cap": 36},
    "FCZ": {"rank_cap": 32},
    "CZ":  {"rank_cap": 24},
    "PZ":  {"rank_cap": 16},
    "OZ":  {"rank_cap": 12},
    "GM":  {"rank_cap": 48},
}

DEFAULT_REGION_BINDINGS = {
    "FCZ": ["LS_UP", "LS_DOWN", "LS_LEFT", "LS_RIGHT", "BTN_A", "BTN_B"],
    "AFZ": ["RS_UP", "RS_DOWN", "RS_LEFT", "RS_RIGHT", "BTN_X", "BTN_Y"],
    "F3":  ["DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT", "LB", "RB"],
    "F4":  ["BTN_A", "BTN_B", "BTN_X", "BTN_Y", "LT", "RT"],
    "FPZ": ["LT", "RT", "START", "BACK"],
}

_CANONICAL_WM_BASIS_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}
_BAND_ORTHO_BASIS_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}


@torch.no_grad()
def extract_t5_content_and_eos_manifold(
    tokenizer,
    text_encoder,
    cache_dir: Path,
    device: torch.device,
    max_rank: int = 128,
) -> dict[str, torch.Tensor]:
    """
    Извлекает и кэширует собственный базис реальных контент-токенов и EOS-токена
    напрямую из словаря T5TokenizerFast (ноль захардкоженных слов).
    """
    r_req = int(max_rank)
    cache_file = cache_dir / f"t5_content_eos_manifold_{r_req}x4096.pt"
    if cache_file.exists():
        raw = torch.load(str(cache_file), map_location="cpu")
        if isinstance(raw, dict) and "V" in raw and "V_content" in raw:
            return {
                k: (v if isinstance(v, torch.Tensor) else torch.tensor(v)).to(
                    device=device, dtype=torch.float32
                )
                for k, v in raw.items()
            }

    vocab = tokenizer.get_vocab()
    clean_ids = sorted(
        int(tid)
        for tok, tid in vocab.items()
        if isinstance(tok, str)
        and tok.startswith("\u2581")
        and 3 <= (len(tok) - 1) <= 12
        and tok[1:].isascii()
        and tok[1:].isalpha()
        and tok[1:].islower()
    )
    if len(clean_ids) < 256:
        clean_ids = list(range(100, min(4096, int(getattr(tokenizer, "vocab_size", 32100)))))

    stride = max(1, len(clean_ids) // 4096)
    sample_ids = clean_ids[::stride][:4096]
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 1
    ids_t = torch.tensor(sample_ids, dtype=torch.long)
    all_pairs = torch.stack([ids_t, torch.full_like(ids_t, eos_id)], dim=1)

    cnt_chunks: list[torch.Tensor] = []
    eos_chunks: list[torch.Tensor] = []
    for start in range(0, all_pairs.shape[0], 256):
        b_ids = all_pairs[start : start + 256].to(device)
        b_msk = torch.ones_like(b_ids, dtype=torch.bool, device=device)
        h_out = text_encoder(b_ids, attention_mask=b_msk)[0].float()
        cnt_chunks.append(h_out[:, 0, :].detach().cpu())
        eos_chunks.append(h_out[:, 1, :].detach().cpu())

    def _pca_cpu(E_mat: torch.Tensor):
        n_c, dim = E_mat.shape
        m_norm = float(torch.norm(E_mat, p=2, dim=-1).mean().item())
        mu_cpu = E_mat.mean(dim=0)
        mu_gpu = mu_cpu.to(device=device, dtype=torch.float32)
        cov = torch.zeros((dim, dim), device=device, dtype=torch.float32)
        for s_i in range(0, n_c, 1024):
            xb = E_mat[s_i : s_i + 1024].to(device=device, dtype=torch.float32) - mu_gpu.unsqueeze(0)
            cov.addmm_(xb.T, xb)
        cov.div_(float(max(1, n_c - 1)))
        evals, evecs = torch.linalg.eigh(cov)
        evals = evals.flip(0).clamp(min=1e-8)
        V_all = evecs.flip(1).T
        R = min(r_req, dim, max(1, n_c - 1))
        V_R = V_all[:R].contiguous()
        max_idx = torch.argmax(V_R.abs(), dim=-1)
        signs = torch.where(V_R[torch.arange(R, device=device), max_idx] >= 0.0, 1.0, -1.0)
        V_R = (V_R * signs.unsqueeze(-1)).contiguous()
        sig_R = torch.sqrt(evals[:R]).contiguous()
        del cov, evals, evecs, V_all
        return (
            mu_cpu.to(torch.float32),
            V_R.detach().to(device="cpu", dtype=torch.float16),
            sig_R.detach().to(device="cpu", dtype=torch.float32),
            torch.tensor([m_norm], dtype=torch.float32),
        )

    mu_e, V_e, sig_e, norm_e = _pca_cpu(torch.cat(eos_chunks, dim=0))
    mu_c, V_c, sig_c, norm_c = _pca_cpu(torch.cat(cnt_chunks, dim=0))

    cpu_payload = {
        "mu": mu_e,
        "V": V_e,
        "sigma": sig_e,
        "mean_norm": norm_e,
        "mu_content": mu_c,
        "V_content": V_c,
        "sigma_content": sig_c,
        "content_norm": norm_c,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(cpu_payload, str(cache_file))
    print(
        f"🧭 [T5-XXL CONTENT+EOS MANIFOLD] R={r_req}, content_norm={norm_c.item():.2f}, "
        f"eos_norm={norm_e.item():.2f} -> {cache_file.name}",
        flush=True,
    )
    return {k: v.to(device=device, dtype=torch.float32) for k, v in cpu_payload.items()}


@torch.no_grad()
def multiplex_t5_concept_slots(
    embeds_list: list[torch.Tensor],
    masks_list: list[torch.Tensor] | None = None,
    weights: list[float] | None = None,
    max_len: int = 128,
    min_norm_gain: float = 0.80,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Тета-гамма мультиплексирование M активных концептов/агентов в непересекающиеся
    слоты [1, 128, 4096]. При M == 1 возвращает родной T5-тензор без малейшего изменения.
    Сохраняет рабочую норму токенов в [min_norm_gain, 1.0], чтобы caption_projection
    никогда не уходил в OOD-размытие.
    """
    if not embeds_list:
        raise ValueError("multiplex_t5_concept_slots requires at least one embedding")

    ref_emb = embeds_list[0]
    dev = ref_emb.device
    orig_dtype = ref_emb.dtype
    seq_len = int(ref_emb.shape[1]) if ref_emb.ndim == 3 else int(max_len)
    dim = int(ref_emb.shape[-1])

    if masks_list is None or len(masks_list) != len(embeds_list):
        inferred = []
        for e in embeds_list:
            e2 = e[0].float()
            m = torch.norm(e2 - e2[-1:], p=2, dim=-1) > 1e-3
            if not bool(m.any().item()):
                m[0] = True
            inferred.append(m.unsqueeze(0))
        masks_list = inferred

    if len(embeds_list) == 1:
        return embeds_list[0], masks_list[0].to(device=dev, dtype=torch.bool)

    w_vals = (
        [float(w) for w in weights]
        if (weights is not None and len(weights) == len(embeds_list))
        else [1.0] * len(embeds_list)
    )
    w_max = max(max(w_vals), 1e-6)
    g_min = float(max(0.50, min(1.0, min_norm_gain)))

    content_slices: list[tuple[torch.Tensor, float]] = []
    eos_vec: torch.Tensor | None = None
    pad_vec: torch.Tensor = ref_emb[0, -1:].float().clone()

    for emb_i, msk_i, w_i in zip(embeds_list, masks_list, w_vals):
        e_2d = emb_i[0].to(device=dev, dtype=torch.float32)
        m_1d = msk_i[0].to(device=dev, dtype=torch.bool)
        active_idx = torch.nonzero(m_1d, as_tuple=False).squeeze(-1)
        n_act = int(active_idx.numel())
        if n_act == 0:
            continue
        if eos_vec is None:
            eos_vec = e_2d[active_idx[-1] : active_idx[-1] + 1].clone()
        n_content = max(0, n_act - 1)
        if n_content > 0:
            content_slices.append((e_2d[active_idx[:n_content]], w_i))

    if not content_slices:
        return embeds_list[0], masks_list[0].to(device=dev, dtype=torch.bool)

    m_cnt = len(content_slices)
    usable_len = max(1, seq_len - 1)
    total_raw = sum(s[0].shape[0] for s in content_slices)

    out_emb = pad_vec.expand(seq_len, dim).clone()
    out_msk = torch.zeros((seq_len,), device=dev, dtype=torch.bool)

    cursor = 0
    for tok_mat, w_i in content_slices:
        if cursor >= usable_len:
            break
        remaining = usable_len - cursor
        take = (
            min(tok_mat.shape[0], remaining)
            if total_raw <= usable_len
            else min(tok_mat.shape[0], max(2, usable_len // m_cnt), remaining)
        )
        if take <= 0:
            continue
        rel_w = float(max(0.0, min(1.0, w_i / w_max)))
        gain = g_min + (1.0 - g_min) * rel_w
        out_emb[cursor : cursor + take] = tok_mat[:take] * gain
        out_msk[cursor : cursor + take] = True
        cursor += take

    if eos_vec is not None and cursor < seq_len:
        out_emb[cursor : cursor + 1] = eos_vec
        out_msk[cursor] = True

    return out_emb.unsqueeze(0).to(orig_dtype), out_msk.unsqueeze(0)


@torch.no_grad()
def decompose_wm_dynamic_subagents_svd(
    reg_wm_5x32x120: torch.Tensor,
    max_subagents: int = 3,
    min_rel_sigma: float = 0.65,
    min_pr_rank: float = 2.2,
) -> list[tuple[torch.Tensor, float]]:
    """
    Строгое пространственно-временное SVD [32 слота × 600 мод] с центрированием по слотам.
    Не даёт ложных срабатываний на гладких/синусоидальных волнах (включается параметром).
    """
    X = reg_wm_5x32x120.float().permute(1, 0, 2).reshape(32, 600)
    if float(X.abs().max().item()) < 1e-5:
        return [(reg_wm_5x32x120, 1.0)]

    X_c = X - X.mean(dim=0, keepdim=True)
    if float(X_c.abs().max().item()) < 1e-5:
        return [(reg_wm_5x32x120, 1.0)]

    U, S, Vh = torch.linalg.svd(X_c, full_matrices=False)
    s_top = float(S[0].item())
    if s_top < 1e-5 or S.numel() < 2:
        return [(reg_wm_5x32x120, 1.0)]

    s2 = S ** 2
    pr_rank = float((s2.sum() ** 2 / (s2.pow(2).sum() + 1e-8)).item())
    n_strong = int((S >= (min_rel_sigma * s_top)).sum().item())

    if n_strong <= 1 or pr_rank < float(min_pr_rank):
        return [(reg_wm_5x32x120, 1.0)]

    m_eff = max(2, min(int(max_subagents), n_strong))
    w_sub = S[:m_eff] / S[:m_eff].sum().clamp(min=1e-6)
    out: list[tuple[torch.Tensor, float]] = []
    for m in range(m_eff):
        x_m = S[m] * torch.outer(U[:, m], Vh[m])
        out.append((x_m.view(32, 5, 120).permute(1, 0, 2).contiguous(), float(w_sub[m].item())))
    return out


@torch.no_grad()
def synthesize_empty_t5_from_kent_manifold(
    empty_pair: tuple[torch.Tensor, torch.Tensor],
    t5_manifold: dict[str, torch.Tensor] | None,
    wm_reg_5x32x120: torch.Tensor,
    wm_radius: float,
    stochastic: float,
    n_content_slots: int = 4,
    rank_cap: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Навигация при пустом промпте "" (K=0):
    Переводит 19,200-D тензор WM в n_content_slots непрерывных контент-токенов + EOS
    в реальном базисе словаря T5-XXL (работает одинаково для людей, геймпада и GM).
    """
    empty_emb, empty_msk = empty_pair
    dev = empty_emb.device
    stoch = float(max(0.0, min(1.0, stochastic)))
    rad = float(max(0.0, min(1.0, wm_radius)))
    if (
        t5_manifold is None
        or stoch >= 0.999
        or rad <= 0.001
        or float(wm_reg_5x32x120.abs().max().item()) < 1e-4
    ):
        return empty_emb, empty_msk

    wm_f = wm_reg_5x32x120.to(dev, dtype=torch.float32)
    if wm_f.ndim == 4 and wm_f.shape[0] == 5:
        peaks = wm_f.abs().amax(dim=(1, 2, 3))
        act = (peaks > 1e-4).float()
        wm_vec = torch.sum(wm_f * act.view(5, 1, 1, 1), dim=0).reshape(-1) / math.sqrt(max(1.0, float(act.sum().item())))
    else:
        wm_vec = wm_f.reshape(-1)

    wm_w = (wm_vec - wm_vec.mean()) / wm_vec.std(unbiased=False).clamp(min=1e-5)
    out_emb = empty_emb.float().clone()
    out_msk = torch.zeros_like(empty_msk, dtype=torch.bool, device=dev)
    seq_len = int(out_emb.shape[1])

    has_content = (
        "V_content" in t5_manifold
        and "mu_content" in t5_manifold
        and "sigma_content" in t5_manifold
        and n_content_slots > 0
    )

    if has_content:
        V_c = t5_manifold["V_content"].to(dev, dtype=torch.float32)
        sig_c = t5_manifold["sigma_content"].to(dev, dtype=torch.float32)
        mu_c = t5_manifold["mu_content"].to(dev, dtype=torch.float32)
        R_c = min(int(V_c.shape[0]), max(4, int(rank_cap)))
        V_c, sig_c = V_c[:R_c], sig_c[:R_c]

        n_s = max(1, min(int(n_content_slots), seq_len - 2))
        coords = F.adaptive_avg_pool1d(wm_w.view(1, 1, -1), n_s * R_c).view(n_s, R_c)
        coords = (coords - coords.mean(dim=-1, keepdim=True)) / coords.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)

        mu_norm = torch.norm(mu_c, p=2).clamp(min=1e-4)
        base_c = mu_c.unsqueeze(0).expand(n_s, -1)
        deltas = torch.matmul(coords * sig_c.unsqueeze(0), V_c)
        dot_p = torch.sum(deltas * base_c, dim=-1, keepdim=True) / (mu_norm ** 2 + 1e-6)
        tang = deltas - dot_p * base_c
        t_norm = torch.norm(tang, p=2, dim=-1, keepdim=True)
        tang_u = torch.where(t_norm > 1e-5, (tang / (t_norm + 1e-6)) * mu_norm, torch.zeros_like(base_c))

        theta_c = rad * (1.0 - stoch) * (0.18 * math.pi)
        out_emb[0, :n_s] = F.normalize(math.cos(theta_c) * base_c + math.sin(theta_c) * tang_u, p=2, dim=-1) * mu_norm
        out_msk[0, :n_s] = True
        eos_pos = n_s
    else:
        eos_pos = 0

    V = t5_manifold["V"].to(dev, dtype=torch.float32)
    sigma = t5_manifold["sigma"].to(dev, dtype=torch.float32)
    R = min(int(V.shape[0]), max(4, int(rank_cap)))
    V, sigma = V[:R], sigma[:R]

    coords_e = F.adaptive_avg_pool1d(wm_w.view(1, 1, -1), R).view(R)
    coords_e = (coords_e - coords_e.mean()) / coords_e.std(unbiased=False).clamp(min=1e-5)

    eos_base = empty_emb[0, 0].float()
    eos_norm = torch.norm(eos_base, p=2).clamp(min=1e-4)
    delta_e = torch.mv(V.T, coords_e * sigma)
    dot_e = torch.dot(delta_e, eos_base) / (eos_norm ** 2 + 1e-6)
    tang_e = delta_e - dot_e * eos_base
    t_norm_e = torch.norm(tang_e, p=2)
    if float(t_norm_e.item()) >= 1e-5:
        theta_e = rad * (1.0 - stoch) * (0.06 * math.pi)
        eos_steered = F.normalize(
            math.cos(theta_e) * eos_base + math.sin(theta_e) * (tang_e / t_norm_e) * eos_norm,
            p=2,
            dim=0,
        ) * eos_norm
    else:
        eos_steered = eos_base

    out_emb[0, eos_pos] = eos_steered
    out_msk[0, eos_pos] = True
    return out_emb.to(empty_emb.dtype), out_msk


@torch.no_grad()
def steer_pool_t5_within_manifold(
    anchor_emb_1x128x4096: torch.Tensor,
    anchor_msk_1x128: torch.Tensor,
    bank_Kx128x4096: torch.Tensor,
    masks_Kx128: torch.Tensor,
    wm_perp_5x32x120: torch.Tensor,
    t5_manifold: dict[str, torch.Tensor] | None,
    wm_radius: float,
    stochastic: float,
    rank_cap: int = 48,
    max_steer_angle_pi: float = 0.045,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Внутриконцептный поворот T5 строго по ортогональному дополнению W_perp.
    При W_perp == 0 или max_steer_angle_pi <= 0 возвращает якорный T5 без искажений.
    """
    dev = anchor_emb_1x128x4096.device
    anchor_msk = anchor_msk_1x128.to(dev, dtype=torch.bool)
    if (
        stochastic >= 0.999
        or wm_radius <= 0.001
        or max_steer_angle_pi <= 1e-4
        or float(wm_perp_5x32x120.abs().max().item()) < 1e-4
    ):
        return anchor_emb_1x128x4096, anchor_msk

    act_idx = torch.nonzero(anchor_msk[0], as_tuple=False).squeeze(-1)
    if act_idx.numel() < 3:
        return anchor_emb_1x128x4096, anchor_msk
    content_idx = act_idx[1:-1]

    active_vecs = []
    for k_i in range(bank_Kx128x4096.shape[0]):
        idx_i = torch.nonzero(masks_Kx128[k_i].to(dev, dtype=torch.bool), as_tuple=False).squeeze(-1)
        if idx_i.numel() > 2:
            active_vecs.append(bank_Kx128x4096[k_i, idx_i[1:-1]].float())
    if not active_vecs:
        return anchor_emb_1x128x4096, anchor_msk

    sem_mat = torch.cat(active_vecs, dim=0)
    sem_c = sem_mat - sem_mat.mean(dim=0, keepdim=True)
    _, S, Vh = torch.linalg.svd(sem_c, full_matrices=False)
    valid_r = max(1, int((S > S[0] * 1e-3).sum().item())) if S.numel() > 0 else 1
    r_lim = max(4, int(rank_cap))
    V_pool = Vh[: min(valid_r, r_lim)]
    sigma_pool = S[: V_pool.shape[0]] / math.sqrt(max(1, sem_c.shape[0] - 1))

    if t5_manifold is not None and V_pool.shape[0] < min(32, r_lim):
        v_key = "V_content" if "V_content" in t5_manifold else "V"
        s_key = "sigma_content" if "sigma_content" in t5_manifold else "sigma"
        extra_r = min(32, r_lim) - V_pool.shape[0]
        V_basis = torch.cat([V_pool, t5_manifold[v_key].to(dev, dtype=torch.float32)[:extra_r]], dim=0)
        sig_basis = torch.cat([sigma_pool, t5_manifold[s_key].to(dev, dtype=torch.float32)[:extra_r] * 0.35], dim=0)
    else:
        V_basis, sig_basis = V_pool, sigma_pool

    wm_flat = wm_perp_5x32x120.to(dev, dtype=torch.float32).reshape(-1)
    wm_std = wm_flat.std(unbiased=False)
    if float(wm_std.item()) < 1e-5:
        return anchor_emb_1x128x4096, anchor_msk
    wm_w = (wm_flat - wm_flat.mean()) / wm_std
    L_c, R_b = content_idx.numel(), V_basis.shape[0]
    coords = F.adaptive_avg_pool1d(wm_w.view(1, 1, -1), L_c * R_b).view(L_c, R_b)
    coords = (coords - coords.mean(dim=0, keepdim=True)) / coords.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-5)

    wm_sem = torch.matmul(coords * sig_basis.unsqueeze(0), V_basis)
    tok_c = anchor_emb_1x128x4096[0, content_idx].float()
    ref_norms = torch.norm(tok_c, p=2, dim=-1, keepdim=True).clamp(min=1e-4)
    dot_p = torch.sum(wm_sem * tok_c, dim=-1, keepdim=True) / (ref_norms ** 2 + 1e-6)
    tangent = wm_sem - dot_p * tok_c
    t_norms = torch.norm(tangent, p=2, dim=-1, keepdim=True)
    tangent_unit = torch.where(t_norms > 1e-5, (tangent / (t_norms + 1e-6)) * ref_norms, torch.zeros_like(tok_c))

    theta = float(wm_radius) * (1.0 - float(stochastic)) * (math.pi * float(max_steer_angle_pi))
    steered_c = F.normalize(math.cos(theta) * tok_c + math.sin(theta) * tangent_unit, p=2, dim=-1) * ref_norms

    out = anchor_emb_1x128x4096[0].float().clone()
    out[content_idx] = steered_c
    return out.unsqueeze(0).to(anchor_emb_1x128x4096.dtype), anchor_msk


@torch.no_grad()
def _get_band_orthonormal_basis_5xKx3840(K: int, reg_idx: int, device: torch.device) -> torch.Tensor:
    K_safe = max(1, min(int(K), 3839))
    key = (K_safe, int(reg_idx), device)
    if key not in _BAND_ORTHO_BASIS_CACHE:
        g = torch.Generator(device=device).manual_seed(7001 + int(reg_idx) * 353 + K_safe * 17)
        q_bands = []
        for _ in range(5):
            raw = torch.randn((3840, K_safe), generator=g, device=device, dtype=torch.float32)
            raw = raw - raw.mean(dim=0, keepdim=True)
            q_mat, _ = torch.linalg.qr(raw, mode="reduced")
            q_bands.append(q_mat.T.contiguous())
        _BAND_ORTHO_BASIS_CACHE[key] = torch.stack(q_bands, dim=0).contiguous()
    return _BAND_ORTHO_BASIS_CACHE[key]


@torch.no_grad()
def build_lowdin_region_operator_Kx19200(
    bank_float: torch.Tensor,
    masks_K: torch.Tensor,
    reg_idx: int,
) -> torch.Tensor:
    """Канонический Лёвдин-ортонормированный 5-полосный оператор A = U @ Phi (A @ A^T = I_K)."""
    K = int(bank_float.shape[0])
    device = bank_float.device
    concept_vecs = []
    for k_i in range(K):
        act_idx = torch.nonzero(masks_K[k_i], as_tuple=False).squeeze(-1)
        c_vec = bank_float[k_i, act_idx[:-1]].mean(dim=0) if act_idx.numel() > 1 else bank_float[k_i, 0]
        concept_vecs.append(c_vec)
    C_Kx4096 = F.normalize(torch.stack(concept_vecs, dim=0), p=2, dim=-1)

    U_KxK, _, _ = torch.linalg.svd(C_Kx4096, full_matrices=True)
    max_row = torch.argmax(U_KxK.abs(), dim=0)
    col_signs = torch.where(U_KxK[max_row, torch.arange(K, device=device)] >= 0.0, 1.0, -1.0)
    U_KxK = U_KxK * col_signs.unsqueeze(0)

    E_5xKx3840 = _get_band_orthonormal_basis_5xKx3840(K, reg_idx, device)
    if K == 1:
        alpha_Kx5 = torch.full((1, 5), 1.0 / math.sqrt(5.0), device=device, dtype=torch.float32)
    else:
        frac = torch.linspace(0.0, 1.0, K, device=device, dtype=torch.float32)
        macro_prof = torch.tensor([0.55, 0.50, 0.38, 0.40, 0.38], device=device, dtype=torch.float32)
        micro_prof = torch.tensor([0.22, 0.28, 0.46, 0.58, 0.58], device=device, dtype=torch.float32)
        alpha_Kx5 = F.normalize(
            (1.0 - frac.unsqueeze(1)) * macro_prof.unsqueeze(0) + frac.unsqueeze(1) * micro_prof.unsqueeze(0),
            p=2,
            dim=-1,
        )

    Phi_Kx19200 = (E_5xKx3840.permute(1, 0, 2) * alpha_Kx5.unsqueeze(-1)).reshape(K, 19200)
    return torch.mm(U_KxK, Phi_Kx19200).contiguous()


@torch.no_grad()
def get_canonical_concept_wm_basis_Kx5x32x120(K: int, reg_idx: int, device: torch.device) -> torch.Tensor:
    K_safe = max(1, int(K))
    key = (K_safe, int(reg_idx), device)
    if key not in _CANONICAL_WM_BASIS_CACHE:
        g = torch.Generator(device=device).manual_seed(3001 + int(reg_idx) * 197 + K_safe * 31)
        raw_19200xK = torch.randn((19200, K_safe), generator=g, device=device, dtype=torch.float32)
        raw_19200xK = raw_19200xK - raw_19200xK.mean(dim=0, keepdim=True)
        q_19200xK, _ = torch.linalg.qr(raw_19200xK, mode="reduced")
        _CANONICAL_WM_BASIS_CACHE[key] = q_19200xK.T.view(K_safe, 5, 32, 120).contiguous()
    return _CANONICAL_WM_BASIS_CACHE[key]


@torch.no_grad()
def synthesize_region_gamepad_wm_5x32x120(
    reg_key: str,
    reg_idx: int,
    K_reg: int,
    gamepad_channels: dict[str, float] | None,
    concept_bindings_by_region: dict[str, list[str]] | None,
    phase_step: float,
    device: torch.device,
    A_Kx19200: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, float, list[str]]:
    if not gamepad_channels:
        return None, 0.0, []

    r_up = reg_key.upper()
    bindings = (concept_bindings_by_region or {}).get(r_up, DEFAULT_REGION_BINDINGS.get(r_up, []))
    K_safe = int(A_Kx19200.shape[0]) if A_Kx19200 is not None else max(int(K_reg), len(bindings), 1)

    u_K = torch.zeros((K_safe,), device=device, dtype=torch.float32)
    active_parts: list[str] = []
    max_act = 0.0

    for k_i in range(K_safe):
        bind_str = (
            bindings[k_i].strip().upper()
            if k_i < len(bindings)
            else (
                DEFAULT_REGION_BINDINGS.get(r_up, [])[k_i]
                if k_i < len(DEFAULT_REGION_BINDINGS.get(r_up, []))
                else "NONE"
            )
        )
        if not bind_str or bind_str == "NONE":
            continue
        sub_keys = [s.strip() for s in bind_str.split("+") if s.strip()]
        if not sub_keys:
            continue
        vals = [float(gamepad_channels.get(sk, 0.0)) for sk in sub_keys]
        act_val = float(max(0.0, min(1.0, min(vals) if len(vals) > 1 else vals[0])))
        if act_val > 0.04:
            u_K[k_i] = act_val
            max_act = max(max_act, act_val)
            active_parts.append(f"#{k_i+1}:{bind_str}({act_val:.2f})")

    if not active_parts:
        return None, 0.0, []

    if A_Kx19200 is not None and A_Kx19200.shape[0] == K_safe:
        return torch.mv(A_Kx19200.T, u_K).view(5, 32, 120).contiguous(), max_act, active_parts

    basis_Kx19200 = get_canonical_concept_wm_basis_Kx5x32x120(K_safe, reg_idx, device).reshape(K_safe, 19200)
    reg_wave = (torch.mv(basis_Kx19200.T, u_K) * (math.sqrt(19200.0) * 0.50)).view(5, 32, 120)
    return reg_wave.contiguous(), max_act, active_parts


@torch.no_grad()
def decode_wm_field_to_t5(
    wm_5x32x120: torch.Tensor,
    pool_ids: list[str],
    bank_float: torch.Tensor | None,
    masks_K: torch.Tensor | None,
    A_Kx19200: torch.Tensor | None,
    empty_pair: tuple[torch.Tensor, torch.Tensor],
    t5_manifold: dict[str, torch.Tensor] | None,
    wm_radius: float,
    stochastic: float,
    region_key: str = "FCZ",
    passive_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
    has_static_hold: bool = False,
    static_hold_thresh: float = 0.35,
    t5_steer_scale: float = 0.045,
    allow_dynamic_subagents: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float], list[int], int]:
    """
    ЕДИНЫЙ УНИВЕРСАЛЬНЫЙ ДЕКОДЕР ДЛЯ ВСЕХ СУЩНОСТЕЙ:
      Человек (EEG) == Геймпад == Автономный NPC == Агент Гейммастера.
    На вход поступает ТОЛЬКО [5, 32, 120] тензор Рабочей Памяти.
    """
    dev = empty_pair[0].device
    profile = CORTICAL_DYNAMICS_PROFILE.get(region_key.upper(), CORTICAL_DYNAMICS_PROFILE["FCZ"])
    rank_cap = int(profile["rank_cap"])
    wm = wm_5x32x120.to(device=dev, dtype=torch.float32)
    K = len(pool_ids)

    if float(wm.abs().max().item()) < 1e-5:
        return empty_pair[0], empty_pair[1], torch.zeros_like(wm), {p: 0.0 for p in pool_ids}, [], 0

    sub_modes = (
        decompose_wm_dynamic_subagents_svd(wm, max_subagents=3)
        if allow_dynamic_subagents
        else [(wm, 1.0)]
    )
    m_eff = len(sub_modes)

    # ── РЕЖИМ ПУСТОГО ПРОМПТА "" (K == 0) ───────────────────────────────────────────
    if K == 0 or bank_float is None or masks_K is None or A_Kx19200 is None:
        sub_e, sub_m, sub_w = [], [], []
        for wm_i, w_i in sub_modes:
            e_i, m_i = synthesize_empty_t5_from_kent_manifold(
                empty_pair=empty_pair,
                t5_manifold=t5_manifold,
                wm_reg_5x32x120=wm_i,
                wm_radius=wm_radius,
                stochastic=stochastic,
                n_content_slots=4,
                rank_cap=rank_cap,
            )
            sub_e.append(e_i)
            sub_m.append(m_i)
            sub_w.append(w_i)
        if len(sub_e) == 1:
            return sub_e[0], sub_m[0], wm, {}, [], 1
        mux_e, mux_m = multiplex_t5_concept_slots(sub_e, sub_m, sub_w, max_len=int(empty_pair[0].shape[1]))
        return mux_e, mux_m, wm, {}, [], m_eff

    # ── РЕЖИМ "ИЗ КОРОБКИ" (stochastic == 1.0) ──────────────────────────────────────
    if stochastic >= 0.999:
        probs_d = {pool_ids[i]: round(100.0 / float(K), 1) for i in range(K)}
        if K == 1:
            return bank_float[0:1], masks_K[0:1], torch.zeros_like(wm), probs_d, [0], 1
        ce, cm = multiplex_t5_concept_slots(
            [bank_float[i : i + 1] for i in range(min(K, 4))],
            [masks_K[i : i + 1] for i in range(min(K, 4))],
            [1.0] * min(K, 4),
            max_len=int(bank_float.shape[1]),
        )
        return ce, cm, torch.zeros_like(wm), probs_d, list(range(min(K, 4))), 1

    # ── РЕЖИМ С ПУЛОМ КОНЦЕПТОВ (K >= 1): СТРОГО НАТИВНЫЕ ТОКЕНЫ T5 ────────────────
    def _decode_one(wm_mode: torch.Tensor):
        wf = wm_mode.reshape(-1)
        z_K = torch.mv(A_Kx19200, wf)
        perp = (wf - torch.mv(A_Kx19200.T, z_K)).view(5, 32, 120)
        w_K = torch.clamp(torch.relu(z_K), 0.0, 1.0)
        order = torch.argsort(w_K, descending=True).tolist()
        act_idx = [idx for idx in order if float(w_K[idx].item()) >= 0.04][:4]

        if not act_idx:
            if K == 1 and not has_static_hold:
                se, sm = steer_pool_t5_within_manifold(
                    bank_float[0:1],
                    masks_K[0:1],
                    bank_float,
                    masks_K,
                    perp,
                    t5_manifold,
                    wm_radius,
                    stochastic,
                    rank_cap=rank_cap,
                    max_steer_angle_pi=t5_steer_scale,
                )
                return se, sm, w_K, perp, [0]
            return None, None, w_K, perp, []

        e_act = [bank_float[i : i + 1] for i in act_idx]
        m_act = [masks_K[i : i + 1] for i in act_idx]
        w_act = [float(w_K[i].item()) for i in act_idx]

        total_w = sum(w_act)
        if has_static_hold and passive_pair is not None and total_w < float(static_hold_thresh):
            rest_w = max(0.0, 1.0 - total_w)
            if rest_w >= 0.05:
                e_act.append(passive_pair[0].to(device=dev, dtype=torch.float32))
                m_act.append(passive_pair[1].to(device=dev, dtype=torch.bool))
                w_act.append(rest_w)

        if len(e_act) == 1:
            comp_e, comp_m = e_act[0], m_act[0]
        else:
            comp_e, comp_m = multiplex_t5_concept_slots(
                e_act, m_act, w_act, max_len=int(bank_float.shape[1])
            )

        se, sm = steer_pool_t5_within_manifold(
            comp_e,
            comp_m,
            bank_float,
            masks_K,
            perp,
            t5_manifold,
            wm_radius,
            stochastic,
            rank_cap=rank_cap,
            max_steer_angle_pi=t5_steer_scale,
        )
        return se, sm, w_K, perp, act_idx

    if m_eff == 1:
        se, sm, w_K, perp, act_idx = _decode_one(wm)
        probs_d = {pool_ids[i]: round(float(w_K[i].item()) * 100.0, 1) for i in range(K)}
        if se is None or not act_idx:
            return empty_pair[0], empty_pair[1], perp, probs_d, [], 0
        return se, sm, perp, probs_d, act_idx, 1

    sub_e, sub_m, sub_w = [], [], []
    w_acc = torch.zeros((K,), device=dev, dtype=torch.float32)
    perp_acc = torch.zeros_like(wm)
    all_act: list[int] = []
    for wm_i, w_i in sub_modes:
        se, sm, w_Ki, perp_i, act_i = _decode_one(wm_i)
        w_acc = torch.maximum(w_acc, w_Ki)
        perp_acc.add_(perp_i * w_i)
        if se is not None and act_i:
            sub_e.append(se)
            sub_m.append(sm)
            sub_w.append(w_i)
            for idx_a in act_i:
                if idx_a not in all_act:
                    all_act.append(idx_a)

    probs_d = {pool_ids[i]: round(float(w_acc[i].item()) * 100.0, 1) for i in range(K)}
    if not sub_e:
        return empty_pair[0], empty_pair[1], perp_acc, probs_d, [], 0
    mux_e, mux_m = multiplex_t5_concept_slots(sub_e, sub_m, sub_w, max_len=int(bank_float.shape[1]))
    return mux_e, mux_m, perp_acc, probs_d, all_act, len(sub_e)

```

# docker-compose.video.yml
```docker-compose.video.yml
version: "3.9"

services:
  neuro-video:
    build:
      context: .
      dockerfile: Dockerfile.video
    image: neuroidss/neuro_heterarchy_video:latest
    container_name: neuro_video_local
    working_dir: /app
    network_mode: host
    ipc: host
    shm_size: "4gb"
    environment:
      - HF_HOME=/workspace/hf_cache
      - PYTHONUNBUFFERED=1
      - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    volumes:
      - ~/.cache/huggingface:/workspace/hf_cache
      - .:/app
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    command: >
      bash -c "
      mkdir -p /workspace/hf_cache /workspace/logs &&
      python3 -u /app/video_world_server.py --port 6006 --model distilled --quant nf4 --vae-tile-min 256 --allow-t5-offload &
      python3 -u /app/web_cloud_gateway.py --port 8080 --cert /app/cert.pem --key /app/key.pem --video-lore /app/configs/mode_05_wm_control_test_arena.json &
      sleep 5 &&
      python3 -u /app/neuro_heterarchy_video.py --headless --mode ball --video-port 6006 --context-latents 1 --step-latents 2 --steps 8 --cfg 1.0 --stochastic 0.0 --wm-radius 0.35 --eeg-wm-gain 0.0 --gamepad-wm-mix 1.0 &
      wait
      "

```

# direct_ble_to_lsl.py
```direct_ble_to_lsl.py
#!/usr/bin/env python3
"""
🧠 NeuroCanvas: Zero-Loss Real-Time Multi-Device BLE-to-LSL Bridge
===================================================================================
- ZERO-ALLOCATION INGESTION: Прерывание BLE длится <1 мкс (только сброс в ring-buffer).
- ОТДЕЛЬНЫЙ ПОТОК РАСПАКОВКИ: 24-битные знаковые целые распаковываются побитовыми
  сдвигами без создания объектов в куче и без пауз сборщика мусора (GC).
- ДЕТЕРМИНИРОВАННЫЕ ИМЕНА LSL: FreeEEG_Dev0, FreeEEG_Dev1 строго для слотов ядра.
- STAGGERED RADIO ARBITRATION: Последовательный захват L2CAP радиоканала.
===================================================================================
"""

import os
import sys
import gc
import tempfile
import time
import argparse
import multiprocessing as mp
from collections import deque
import threading

cfg_file = os.path.join(tempfile.gettempdir(), "lsl_api.cfg")
with open(cfg_file, "w") as f:
    f.write("[logging]\nlevel = -2\n")
os.environ["LSLAPICFG"] = cfg_file
os.environ["LIBLSL_LOG_LEVEL"] = "-2"

import asyncio
import logging
from bleak import BleakScanner, BleakClient
from pylsl import StreamInfo, StreamOutlet, local_clock

SERVICE_UUID   = "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
DATA_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
CMD_CHAR_UUID  = "c0de0001-36e1-4688-b7f5-ea07361b26a8"

CHANNELS_PER_NODE = 16
PACKET_SIZE = 51

UV_SCALE = (1.2 / 4.0 / 8388607.0) * 1e6
SAT_THRESHOLD_UV = 299000.0

GAIN_LEVELS = [1, 2, 4, 8, 16, 32, 64, 128]
GAIN_TO_CODE = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5, 64: 6, 128: 7}
CODE_TO_GAIN = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16, 5: 32, 6: 64, 7: 128}

SPS_TO_OSR_MAP = {
    32000: 0, 16000: 1, 8000: 2, 4000: 3,
    2000: 4, 1000: 5, 500: 6, 250: 7
}

# =============================================================================
# ВЫСОКОПРОИЗВОДИТЕЛЬНЫЙ ПОТОК РАСПАКОВКИ И ОТПРАВКИ В LSL (ZERO-ALLOCATION)
# =============================================================================
def lsl_pusher_worker(packet_queue, outlet, target_sps, dev_index, auto_gain, gain_change_queue, stop_event, logger):
    sample_dt = 1.0 / target_sps
    last_lsl_time = 0.0
    last_counter = -1
    total_lost = 0
    packets_received = 0

    # Предвыделенные буферы: ВНУТРИ ЦИКЛА НЕТ НИ ОДНОГО MALLOC!
    channels_buf = [0] * CHANNELS_PER_NODE
    sec_min_uv = [float('inf')] * CHANNELS_PER_NODE
    sec_max_uv = [float('-inf')] * CHANNELS_PER_NODE
    last_gain_reduction_time = [0.0] * CHANNELS_PER_NODE

    last_diag_time = time.time()

    # Отключаем сборщик мусора в критической секции потока
    gc.disable()

    while not stop_event.is_set():
        if not packet_queue:
            time.sleep(0.0002) # Сверхбыстрый поллинг (0.2 мс)
            continue

        while packet_queue:
            recv_time, data = packet_queue.popleft()
            if len(data) != PACKET_SIZE or data[0] != 0xA0 or data[50] != 0xC0:
                continue

            counter = data[1]

            # -------------------------------------------------------------
            # ПОБИТОВАЯ РАСПАКОВКА 16 КАНАЛОВ (В 10 РАЗ БЫСТРЕЕ INT.FROM_BYTES)
            # -------------------------------------------------------------
            for i in range(CHANNELS_PER_NODE):
                k = 2 + i * 3
                msb = data[k]
                val = (msb << 16) | (data[k+1] << 8) | data[k+2]
                if msb & 0x80:
                    val -= 16777216  # Знаковое расширение 24-bit -> int32

                channels_buf[i] = val

                v_uv = val * UV_SCALE
                if v_uv < sec_min_uv[i]: sec_min_uv[i] = v_uv
                if v_uv > sec_max_uv[i]: sec_max_uv[i] = v_uv

            # Стабильный таймштамп без фазового дрожания
            if last_lsl_time == 0.0 or abs(recv_time - last_lsl_time) > 0.050:
                sample_time = recv_time
            else:
                sample_time = last_lsl_time + sample_dt
            last_lsl_time = sample_time

            outlet.push_sample(channels_buf, timestamp=sample_time)

            if last_counter != -1:
                expected = (last_counter + 1) % 256
                if counter != expected:
                    lost = (counter - expected) % 256
                    total_lost += lost
                    logger.warning(f"⚠️ [ПАКЕТЫ ПОТЕРЯНЫ]: {lost} шт. (Счетчик: {last_counter} -> {counter}) | Всего потерь: {total_lost}")

            last_counter = counter
            packets_received += 1

        # Диагностика раз в 1 секунду
        now_t = time.time()
        if now_t - last_diag_time >= 1.0:
            sat_channels = []
            max_spread = 0

            for i in range(CHANNELS_PER_NODE):
                min_v = sec_min_uv[i]
                max_v = sec_max_uv[i]
                sec_min_uv[i] = float('inf')
                sec_max_uv[i] = float('-inf')

                if min_v == float('inf') or max_v == float('-inf'):
                    continue

                spread = int(round(max_v - min_v))
                if spread > max_spread: max_spread = spread

                if max(abs(min_v), abs(max_v)) > SAT_THRESHOLD_UV:
                    sat_channels.append((i, spread))
                    if auto_gain and (now_t - last_gain_reduction_time[i] > 2.0):
                        last_gain_reduction_time[i] = now_t
                        gain_change_queue.put_nowait(i)

            if sat_channels:
                diag_strs = [f"Ch{ch}:{sp}uV" for ch, sp in sat_channels]
                logger.warning(f"⚠️ [НАСЫЩЕНИЕ]: {', '.join(diag_strs)}")
            else:
                logger.info(f"Частота: {packets_received:4d} Hz | Потерь: {total_lost} | 16 каналов OK (Spread: {max_spread} uV)")

            packets_received = 0
            last_diag_time = now_t

# =============================================================================
# ИЗОЛИРОВАННЫЙ ПРОЦЕСС УСТРОЙСТВА
# =============================================================================
def device_worker_process(dev_index: int, mac_address: str, target_gain: int, target_sps: int, target_dc: int, auto_gain: bool, ready_event):
    clean_mac = mac_address.replace(":", "").replace("-", "").upper()
    logging.basicConfig(level=logging.INFO, format=f'[%(asctime)s] [Dev{dev_index}:{clean_mac[-4:]}] %(message)s', datefmt='%H:%M:%S')
    logger = logging.getLogger(f"Dev{dev_index}")

    stream_name = f'FreeEEG_Dev{dev_index}'
    info = StreamInfo(
        name=stream_name, 
        type='EEG', 
        channel_count=CHANNELS_PER_NODE, 
        nominal_srate=float(target_sps), 
        channel_format='int32', 
        source_id=f'uid_freeeeg_{clean_mac}'
    )
    outlet = StreamOutlet(info)

    # Неблокирующая кольцевая очередь пакетов
    packet_queue = deque(maxlen=4000)
    stop_event = threading.Event()
    gain_change_queue = asyncio.Queue()
    cmd_event = asyncio.Event()
    last_cmd_response = (0, 0)

    channel_gains = [target_gain] * CHANNELS_PER_NODE

    # Запуск выделенного потока обработки LSL
    pusher_thread = threading.Thread(
        target=lsl_pusher_worker, 
        args=(packet_queue, outlet, target_sps, dev_index, auto_gain, gain_change_queue, stop_event, logger),
        daemon=True
    )
    pusher_thread.start()

    # МГНОВЕННЫЙ CALLBACK: Только сброс в память (< 1 мкс)
    def fast_data_handler(sender: int, data: bytearray):
        packet_queue.append((local_clock(), data))

    def cmd_handler(sender: int, data: bytearray):
        nonlocal last_cmd_response
        if len(data) >= 3:
            last_cmd_response = (data[0], (data[1] << 8) | data[2])
            cmd_event.set()

    async def single_channel_gain_worker(client):
        while True:
            ch_idx = await gain_change_queue.get()
            cur_gain = channel_gains[ch_idx]
            cur_code = GAIN_TO_CODE.get(cur_gain, 4)

            if cur_code > 0:
                new_code = cur_code - 1
                new_gain = CODE_TO_GAIN[new_code]
                channel_gains[ch_idx] = new_gain

                sub_ch = ch_idx % 8
                reg_addr = 0x04 if sub_ch < 4 else 0x05
                ch_in_reg = sub_ch % 4
                shift = ch_in_reg * 4

                val_to_write  = (new_code << shift)
                mask_to_write = (0x0007   << shift)

                logger.info(f"🔧 Снижение усиления Ch {ch_idx}: {cur_gain}x -> {new_gain}x")
                await write_and_verify_register(client, f"Ch{ch_idx}_PGA", reg_addr, val_to_write, mask=mask_to_write)
            gain_change_queue.task_done()

    async def write_and_verify_register(client, reg_name: str, reg_addr: int, val: int, mask: int = 0xFFFF, max_attempts: int = 5) -> bool:
        for attempt in range(1, max_attempts + 1):
            cmd_event.clear()
            if mask != 0xFFFF:
                payload = bytearray([reg_addr, (val >> 8) & 0xFF, val & 0xFF, (mask >> 8) & 0xFF, mask & 0xFF])
            else:
                payload = bytearray([reg_addr, (val >> 8) & 0xFF, val & 0xFF])
                
            await client.write_gatt_char(CMD_CHAR_UUID, payload, response=False)
            await asyncio.sleep(0.06)

            cmd_event.clear()
            await client.write_gatt_char(CMD_CHAR_UUID, bytearray([reg_addr]), response=False)
            
            try:
                await asyncio.wait_for(cmd_event.wait(), timeout=0.6)
                r_addr, r_val = last_cmd_response
                if r_addr == reg_addr and (r_val & mask) == (val & mask):
                    return True
            except asyncio.TimeoutError:
                pass
            await asyncio.sleep(0.08)

        logger.error(f"❌ Ошибка верификации {reg_name} (0x{reg_addr:02X})")
        return False

    async def run_client():
        initial_code = GAIN_TO_CODE.get(target_gain, 4)
        initial_gain_reg = (initial_code << 12) | (initial_code << 8) | (initial_code << 4) | initial_code
        osr_val = SPS_TO_OSR_MAP[target_sps]
        osr_reg_shifted = osr_val << 2
        dc_reg_val = target_dc & 0x0F

        while True:
            try:
                client = BleakClient(mac_address, timeout=25.0)
                await client.connect()
                logger.info("Подключено! Конфигурация чипов ADS131M08...")
                
                await client.start_notify(CMD_CHAR_UUID, cmd_handler)
                await asyncio.sleep(0.20)
                
                await write_and_verify_register(client, "GAIN1", 0x04, initial_gain_reg, mask=0x7777)
                await write_and_verify_register(client, "GAIN2", 0x05, initial_gain_reg, mask=0x7777)
                await write_and_verify_register(client, "CLOCK/OSR", 0x03, osr_reg_shifted, mask=0x001C)
                await write_and_verify_register(client, "DC_BLOCK", 0x08, dc_reg_val, mask=0x000F)
                await client.write_gatt_char(CMD_CHAR_UUID, bytearray([0x06, 0x00, 0x00, 0x01, 0x00]), response=False)
                await asyncio.sleep(0.10)

                if auto_gain:
                    asyncio.create_task(single_channel_gain_worker(client))

                # Включаем сверхбыстрый обработчик уведомлений
                await client.start_notify(DATA_CHAR_UUID, fast_data_handler)
                logger.info(f"🚀 ПОТОК АКТИВЕН ({target_sps} Hz). Пакеты направлены в Zero-Allocation конвейер.")
                
                ready_event.set()

                while client.is_connected:
                    await asyncio.sleep(1.0)
                    
            except Exception as e:
                logger.warning(f"Связь потеряна: {e}. Переподключение...")
                await asyncio.sleep(2.0)

    # Изолированный Event Loop для каждого процесса
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(run_client())
    finally:
        stop_event.set()

# =============================================================================
# MASTER ORCHESTRATOR
# =============================================================================
async def scan_and_launch(target_gain: int, target_sps: int, target_dc: int, auto_gain: bool, explicit_macs=None):
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [Master] %(message)s', datefmt='%H:%M:%S')
    logger = logging.getLogger("Master")

    if explicit_macs:
        target_devices = explicit_macs
    else:
        logger.info(f"Сканирование эфира BLE (Service {SERVICE_UUID})...")
        found = await BleakScanner.discover(timeout=3.5, service_uuids=[SERVICE_UUID])
        target_devices = sorted([d.address for d in found])

    if not target_devices:
        logger.error("Платы FreeEEG16 не найдены! Проверьте питание.")
        sys.exit(1)

    logger.info(f"Обнаружено устройств: {len(target_devices)} -> {target_devices}")

    processes = []
    # Пошаговая инициализация радиоканалов для исключения интерференции HCI
    for dev_idx, mac in enumerate(target_devices):
        ready_event = mp.Event()
        p = mp.Process(
            target=device_worker_process, 
            args=(dev_idx, mac, target_gain, target_sps, target_dc, auto_gain, ready_event), 
            daemon=True
        )
        p.start()
        processes.append(p)
        
        logger.info(f"Синхронизация радиоканала для Dev{dev_idx} ({mac})...")
        waited = 0.0
        while not ready_event.is_set() and waited < 10.0:
            await asyncio.sleep(0.4)
            waited += 0.4
        await asyncio.sleep(1.0) # Защитный интервал выделения слота Bluetooth

    logger.info("✅ Все платы успешно подключены и передают потоки без потерь.")

    try:
        while True:
            await asyncio.sleep(1.0)
    except KeyboardInterrupt:
        for p in processes: p.terminate()

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    
    parser = argparse.ArgumentParser(description="Multi-Device Real-Time BLE to LSL Bridge for FreeEEG16")
    parser.add_argument('--gain', type=int, default=16, choices=GAIN_LEVELS)
    parser.add_argument('--sps', type=int, default=250, choices=list(SPS_TO_OSR_MAP.keys()))
    parser.add_argument('--dc', type=int, default=15, choices=range(16))
    parser.add_argument('--auto-gain', action='store_true', default=False)
    parser.add_argument('--macs', nargs='+', default=None)
    args = parser.parse_args()

    try:
        asyncio.run(scan_and_launch(args.gain, args.sps, args.dc, args.auto_gain, args.macs))
    except KeyboardInterrupt:
        pass

```

# musicgen_server.py
```musicgen_server.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: MODULAR MUSICGEN IPC SERVER (musicgen_server.py)
===================================================================================
"""

from __future__ import annotations
import os
import time
import argparse
from multiprocessing.connection import Listener
import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

try:
    os.setpriority(os.PRIO_PROCESS, 0, -20)
except Exception:
    pass

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    except Exception:
        pass

from music_render_logic import NeuroMusicRenderer, FRAME_RATE


def main():
    parser = argparse.ArgumentParser(description="Modular NeuroCanvas MusicGen Server")
    parser.add_argument('--port', type=int, default=6005)
    parser.add_argument('--model', type=str, default="facebook/musicgen-small")
    parser.add_argument('--benchmark', dest='benchmark', action='store_true', default=True)
    parser.add_argument('--no-benchmark', dest='benchmark', action='store_false')
    parser.add_argument('--quiet-step', action='store_true', default=False)
    parser.add_argument('--stochastic', type=float, default=0.5,
                        help="Уровень стохастики от 0.0 (чистая рабочая память) до 1.0 (чистый AudioCraft)")
    args = parser.parse_args()

    stochastic_level = float(np.clip(args.stochastic, 0.0, 1.0))

    renderer = NeuroMusicRenderer(
        model_name=args.model,
        stochastic=stochastic_level,
        run_benchmark=args.benchmark
    )

    listener = Listener(('localhost', args.port), authkey=b'music')
    print(f"🚀 [MUSICGEN-SERVER] Слушаю порт {args.port} (Stochastic={stochastic_level:.2f})...")

    chunk_idx = 0
    while True:
        try:
            conn = listener.accept()
            renderer.reset_stream()

            while True:
                if not conn.poll(0.05):
                    continue
                try:
                    msg = conn.recv()
                except (EOFError, ConnectionResetError):
                    break

                cmd = msg.get('cmd')

                if cmd == 'init_lore':
                    resp = renderer.encode_lore_prompts(msg.get('prompts', []))
                    conn.send(resp)

                elif cmd == 'generate_step':
                    resp, sleep_sec = renderer.generate_step(msg)
                    conn.send(resp)

                    chunk_idx += 1
                    if not args.quiet_step:
                        prof = renderer.last_profile
                        actual_ctx_s = prof.get('ctx_tokens', 0) / float(FRAME_RATE)
                        print(
                            f"⏱️ [Чанк #{chunk_idx:03d}] RTF:{resp['rtf']:4.2f}x | Speed:{resp['play_speed']:4.2f}x | "
                            f"Block:{resp['actual_block']:.2f}s->Next:{renderer.current_block:.2f}s "
                            f"(Ctx:{actual_ctx_s:.1f}s) | Steps:{prof['steps_count']} ({prof['per_step_ms']:.1f}ms/st)",
                            flush=True
                        )

                    if sleep_sec > 0.002:
                        time.sleep(sleep_sec)

                elif cmd == 'switch_model':
                    new_m = renderer.switch_model(msg.get('model', 'facebook/musicgen-small'))
                    conn.send({'status': 'ok', 'model': new_m})

                elif cmd == 'set_stochastic':
                    stoch = float(np.clip(float(msg.get('stochastic', 0.5)), 0.0, 1.0))
                    renderer.stochastic = stoch
                    conn.send({'status': 'ok', 'stochastic': renderer.stochastic})

                elif cmd == 'flush':
                    renderer.reset_stream()
                    conn.send({'status': 'ok'})

        except Exception:
            time.sleep(0.1)


if __name__ == '__main__':
    main()

```

# docker-compose.diffusion.yml
```docker-compose.diffusion.yml
version: "3.9"

services:
  neuro-all:
    image: neuroidss/neuro_heterarchy_diffusion:latest
    container_name: neuro_diffusion_local
    working_dir: /app
    network_mode: host
    ipc: host
    shm_size: "4gb"
    environment:
      - HF_HOME=/workspace/hf_cache
      - PYTHONUNBUFFERED=1
    volumes:
      - ~/.cache/huggingface:/workspace/hf_cache
      - .:/app
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    command: >
      bash -c "
      mkdir -p /workspace/hf_cache /workspace/logs &&
      python3 -u /app/brain_server.py --mode lcm &
      python3 -u /app/web_cloud_gateway.py --port 8080 --cert /app/cert.pem --key /app/key.pem --lore /app/lore/world_lore_psy.txt &
      sleep 3 &&
      python3 -u /app/neuro_heterarchy_diffusion.py --headless --mode lcm --lore /app/lore/world_lore_psy.txt --monty-mode off --unassigned-stochastic 0 --stochastic 0 --wm-radius 0.8 &
      wait
      "

```

# key.pem
```key.pem
-----BEGIN PRIVATE KEY-----
MIIJQwIBADANBgkqhkiG9w0BAQEFAASCCS0wggkpAgEAAoICAQC/dYNme43WAHyi
BX6QHXEgSwCrFOSGRCg9It5hrL1DdNeuoL5d8z2A6EBH9m3wtSAxUw8E+0Ccwk+I
OQLZ0+k2rmCVDc9Hh2+NyBGSHgVQP60v2xGnpQF4tVwfdpOW1ey2GD5meMTH9Ec/
6m46ciSwA0Ca45RrrG7nOPUtz80na5Zs+Nr0cCKaCIt8mzQDES74MYU2jS6eDZCx
GZRPUMjRJy0LX63NROB72ctZzC/P2JjukPRhNO6vpJ6FSeCSnuOcOGp6zbUztIOa
vRtqSzKIaVqiXD/c5byQNV2IFfo+j4uj0AsnCJ7R7hOTnG2iJ6OcB3r/uQsFIoFh
mp3piij+VoMInhdJD2u4xyXLCQlekCsbLB0WEObtEPQORVEh2LuMwqNUR45zHUsG
+k5C+7FSll/NWjqON/unSjglwhvZpJhDtc8LUxIMkXSqUG5onIIvascz1uzJrcnt
+9bfr1AbiKarAhMvdGGXPtbNKSY51F76Lja89qaFQj3/YzJ6Nd6rYSeJ5hRhhY/U
ASbMaLbxWKhkLd+MKDyM8U6Qv3HMPCOcbUM3JWgpk3vh79IZkGh3g3ZjjTnD+OrH
CCQklGQOa3lgypj+XJ5jeu7/MMlYSgkijIxf2e3rQsutpGFDAoKWddvT3JQihEgp
OpTE1DoHyy4E8rqivCrqSTRXAjOhgwIDAQABAoICAFLhmbT7Jo7uHgX7j+ruO+Mp
ZMwq2rS++5ZfqlopL7NseNPpVQ+RtV3A7NbaOISbvChuFtHmvHU/7rL/TxsiD9Ky
kS/lTwZdfG6pneWdplozfpL5aD6lASqShCNAryp8SCEaBKVSgYk318I1B2u4ruYd
OlHy0/T6q/Xfo8+lpd97RR6+afaoNmps6YlTHKR5Q1aBBXR0kKouICVyd9AQHibg
qTDDxhbWysECqvOgH1CAKNAZoxkTk4IoptD3hsaiDtE5YOrxcxBDhDcvxxbwH5uK
1Af2HFVRhJv+5hL7xJ1hgacz8CgBJNOnFwVvEczBESQB3v6lyb36znyEtPh87TpR
QRtzqfuGHG/YQurIS+2EvFKNtWLwpff2cdgt8OzjSX/nhPCsgpLRuthdpFELQcgZ
h4HIK4KiCPhUH+h8EyFD/4gPYbuRpeh1PFAyXonj/cNQrCHd+gMHO4qDytuPE6Cj
0k2E1SHlAyx6JuDXCe3f3QgA2rGJZjQRPrDcTBJTFfUBvIfjgZ/hB0RKMQufwzGa
/LirR9A9X2Z85KDuFmk4Sh2KwqiTk0iJpTWzm6uOYlShsW8WQ+AT5FUfzuJa1Y6j
MglPcroNiE4h8LN02Of0l5LXCBAmdX13Ms1IsIx6oQm6eP6ZuFJlaG16qn9xFWsh
PhR65yeR+Uj1XhHME77ZAoIBAQDmLEWwH4X+X6WezrbM7FxxE/gTgAXHATWGE3Qv
hmJu/N6bkmuq3uePhR5mbe210kJXNHrexNhqDfWg1egy2HISXhAFRdumHIwWY8b8
YGMBml7JhanUIoZ3UbXiEEqWNb4i6atoIVoAbdJnxfsyhAa/No8Jjb2XF51MCVqk
1SIlkv8BN0zFCauHNKA+LsE2Pqd0Tq7JZDsNB1PlZhgvq3I0wbFKHquDU2DOcjeI
fUM88RgV6t2j7K74DrWQ1Mt2W5ixd/T1/fmP5OVgaKkwvEoX1srX7VB8AZe9pNog
NNNYAwFb03oTeWOw7hICJfbHy89aoh1dKSP2sBua/1NUj6M7AoIBAQDU8S650T04
hnAVeEDeD1bkDkvHMy5YcagAGAOKKXyNRW4r7lxPr7M32tCjdnIWs+oiJPG+pC2h
iWLOB8eBgYl67jzG6VKVfTtVKj1xp3MtOoDPGaQ7adMFnIlMvckvwltqz1qFPlUm
z2CdFjddgfIrddBdaCo9BfY/EC7sp9O4Pf4xdnh53A+ILwncjnGiF3j/UGdqkXSo
Mrqm/RrMAyhxcPGvVqGxgOglFxkzJl+68Z4vk2ldI9wbqP2lDw30V0jXdOBVHgab
SCW/ivBXa/9e3M0DmZqMi8xqKiNUMDcrJUk1tcbCimVn01JmYo8fa/L66QnJrp5f
+eTy8pGTSYZZAoIBAQCyIzd3/J22Zg4HH1LovFE7DspjRSSzhOMItkuocGgEH96l
Jqf/YW5zbAJAIfnkSyse1LX3bP9U7SLZ7FM97rgyMOxTOGKrZ9KfjW82ad6WIgQU
EUeDr4jEFdAfep5PLJ7P5GrNN2qxhE1gFSC5Uubp2+7N5Q4DPrp1W5P0mCNKUz7a
kRLwN/Cxvm/6UDMmqUzuPesWYGU3SyGKG/7B/f1wiSuOAriY9dGpVUpXbyK3qpwK
cnBA6u/reW7Z/WbOXkuJph5Gt94KmItRlw7Ccich1hG9FaTBpHXsxwYuANREfGbz
y3LiWYNnLolvcjRRIxKCwY7aR/nWdSuYRN0YR+Z7AoIBAQCuDKBzkxnmHMR6V/s1
RfZwm1rG7AeClQuLYBVslXJPiiN91usu2t6y1bBZG5QvCElkNSw+9bSyZzgSTPt9
2CJGD3ov3z/4Hg8kEk18mzCiFEJ6hGvfgCTSXls/FZTe646LJAbKB+PTwAco/qKs
VG1bpoV0A5Mao8fdTd3840RDQLCHP11DxWIQntoBo5Avu93TWaXdzhw66pPzr8d6
X05sQrPY7AdnrYSR5Gpdi40NoTX5jxS843WiSiNgCYkPYVSRft9p0wv1Wig4gljm
K8jkgbc0rRVMsWuYju6nfm1pX6WSOAzIsBQoo+qi8wYm2bYV7eppJcgfjILdLPVe
HOepAoIBACTHF3Phg38JWlRdSpaitB1UhXEjLeaOnhcmdhwErWM1Ko3/JLrnsbEl
kBR7tom9jBWn0V6fN+Xe79Vsv2I7KHT4WVby9af24WsDyXQjwtCE4mbrxHnOitsD
RRu7JmxQ8m4DeUWH80MnyZZ9n6TJMdIk5jMonFdP76/FM9Zj+vCS6JJFsz4graaT
wg0pVcePjpbBbfYl/Gi/WkPyOmJYlElTX4ZS64qj1cRhWqJgq/rvEI6WYger4yjc
ww9zcYFTSeMK7cfxvOxDCCMxE0GMlhrp2UsnJ1TjStNm1c3Jn7KTM8sT/GsrMMI4
R8c/CvlLxiF/QibIgfmsmBIMM0SsKFE=
-----END PRIVATE KEY-----

```

# neuro_game_master.py
```neuro_game_master.py
#!/usr/bin/env python3
"""
neuro_game_master.py — Эмулятор Негарантированной Агентности Мира (D&D WM Game Master)
======================================================================================
- Гейммастер НИКОГДА не хранит тексты/промпты и сырые T5-эмбеддинги.
- Каждый пробуждённый агент gm_k — это чистый [5, 32, 120] тензор Рабочей Памяти
  (на 100% заменяемый на живого человека с платой FreeEEG16).
- Агентность не гарантирована: в покое активны 0 агентов GM.
  1) WM_SEAL (отложенное пробуждение): устойчивый паттерн WM игрока кристаллизуется
     в латентную печать и пробуждается как независимый gm_k ТОЛЬКО когда внимание
     игрока переключилось на другую мысль (cos < release_cos), не дублируя игрока!
  2) WM_SURPRISE (сопротивление мира): пробуждается только на реальном всплеске
     невязки видео (surprise_ratio >= surprise_flux_ratio) с кулдауном, угасая
     через Beta-очистку.
======================================================================================
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

GM_REGION_SLOTS = (
    (0, "AFz"),
    (2, "F3"),
    (3, "F4"),
    (4, "Fpz"),
)


@dataclass
class EmulatedWMAgent:
    agent_id: str
    origin: str                        # "WM_SEAL" | "WM_SURPRISE"
    bus_reg_idx: int                   # слот в 5-региональной шине S^3
    region_key: str                    # динамический профиль ("AFz", "F3", "F4", "Fpz")
    wm_5x32x120: torch.Tensor          # [5, 32, 120] — чистая рабочая память
    agency_gate: float = 0.55          # Beta/Gamma gate (Miller 2018)
    age_steps: int = 0
    low_res_streak: int = 0


class WMGameMasterEmulator:

    def __init__(
        self,
        max_gm_agents: int = 2,
        seal_hold_steps: int = 4,
        seal_wm_cos: float = 0.85,
        seal_release_cos: float = 0.60,
        novelty_wm_cos: float = 0.78,
        surprise_flux_ratio: float = 1.55,
        cooldown_steps: int = 4,
        decay_rate: float = 0.86,
        min_alive_gate: float = 0.18,
    ):
        self.max_gm_agents = max(0, int(max_gm_agents))
        self.seal_hold_steps = max(2, int(seal_hold_steps))
        self.seal_wm_cos = float(seal_wm_cos)
        self.seal_release_cos = float(seal_release_cos)
        self.novelty_wm_cos = float(novelty_wm_cos)
        self.surprise_flux_ratio = float(surprise_flux_ratio)
        self.cooldown_steps = max(1, int(cooldown_steps))
        self.decay_rate = float(decay_rate)
        self.min_alive_gate = float(min_alive_gate)

        self.agents: list[EmulatedWMAgent] = []
        self._next_id: int = 0
        self._prev_player_wm: torch.Tensor | None = None
        self._pending_sealed_wm: torch.Tensor | None = None
        self._player_stable_streak: int = 0
        self._ema_world_flux: float = 0.0
        self._prev_latent_tail: torch.Tensor | None = None
        self._steps_since_spawn: int = 999

    def reset(self):
        self.agents.clear()
        self._prev_player_wm = None
        self._pending_sealed_wm = None
        self._player_stable_streak = 0
        self._ema_world_flux = 0.0
        self._prev_latent_tail = None
        self._steps_since_spawn = 999

    @staticmethod
    def _wm_cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())

    def _is_novel_wm(self, cand_wm: torch.Tensor) -> bool:
        for ag in self.agents:
            if abs(self._wm_cos(cand_wm, ag.wm_5x32x120)) > self.novelty_wm_cos:
                return False
        return True

    def _spawn_wm_agent(self, origin: str, init_wm: torch.Tensor, init_gate: float):
        if self.max_gm_agents <= 0:
            return
        if float(init_wm.abs().max().item()) < 1e-4 or not self._is_novel_wm(init_wm):
            return
        while len(self.agents) >= self.max_gm_agents:
            weak_i = min(range(len(self.agents)), key=lambda i: self.agents[i].agency_gate)
            self.agents.pop(weak_i)

        slot_num = self._next_id
        self._next_id += 1
        bus_idx, reg_key = GM_REGION_SLOTS[slot_num % len(GM_REGION_SLOTS)]

        w_f = init_wm.detach().float().clone()
        w_std = w_f.std(unbiased=False)
        if float(w_std.item()) > 1e-5:
            w_f = ((w_f - w_f.mean()) / w_std) * 0.50

        aid = f"gm_{slot_num}"
        self.agents.append(
            EmulatedWMAgent(
                agent_id=aid,
                origin=origin,
                bus_reg_idx=bus_idx,
                region_key=reg_key,
                wm_5x32x120=w_f.contiguous(),
                agency_gate=float(init_gate),
            )
        )
        self._steps_since_spawn = 0
        print(
            f"🎲 [GM WM-SPAWN] {aid} ({origin} -> {reg_key}, g={init_gate:.2f}) | active_gm={len(self.agents)}",
            flush=True,
        )

    def get_active_wm_agents(self) -> list[EmulatedWMAgent]:
        if self.max_gm_agents <= 0:
            return []
        return [ag for ag in self.agents if ag.agency_gate >= self.min_alive_gate]

    @torch.no_grad()
    def observe_world_step(
        self,
        unpacked_z0: torch.Tensor,
        last_velocity_5d: torch.Tensor | None,
        player_wm_5x5x32x120: torch.Tensor,
        active_player_reg_indices: list[int],
    ):
        if self.max_gm_agents <= 0:
            self.agents.clear()
            return

        dev = unpacked_z0.device
        self._steps_since_spawn += 1

        # 1. Инновация (сюрприз) сгенерированного латентного перехода
        tail_now = unpacked_z0[:, :, -1:].float()
        if self._prev_latent_tail is not None and self._prev_latent_tail.shape == tail_now.shape:
            cur_flux = float((tail_now - self._prev_latent_tail).pow(2).mean().sqrt().item())
        elif unpacked_z0.shape[2] >= 2:
            cur_flux = float((unpacked_z0[:, :, -1] - unpacked_z0[:, :, 0]).pow(2).mean().sqrt().item())
        else:
            cur_flux = 0.0
        self._prev_latent_tail = tail_now.detach().clone()

        if self._ema_world_flux < 1e-5:
            self._ema_world_flux = max(cur_flux, 1e-4)
            surprise_ratio = 1.0
        else:
            surprise_ratio = cur_flux / max(self._ema_world_flux, 1e-4)
            self._ema_world_flux = 0.84 * self._ema_world_flux + 0.16 * cur_flux

        # 2. Суммарная WM живых игроков
        if active_player_reg_indices:
            p_stack = torch.stack([player_wm_5x5x32x120[r].float() for r in set(active_player_reg_indices)], dim=0)
            dom_player_wm = p_stack.mean(dim=0)
        else:
            peaks = player_wm_5x5x32x120.abs().amax(dim=(1, 2, 3))
            dom_player_wm = player_wm_5x5x32x120[int(torch.argmax(peaks).item())].float()
        has_player_wm = float(dom_player_wm.abs().max().item()) > 1e-4

        # 3. Проекция поля скоростей 3D-DiT в 19,200-D рабочую память
        v_19200 = None
        if last_velocity_5d is not None:
            v_flat = last_velocity_5d.to(device=dev, dtype=torch.float32).reshape(1, 1, -1)
            v_19200 = F.adaptive_avg_pool1d(v_flat, 19200).view(5, 32, 120)
            v_19200 = (v_19200 - v_19200.mean()) / v_19200.std(unbiased=False).clamp(min=1e-5)

        # 4. Обновление живых gm_k + Beta-очистка
        alive_next: list[EmulatedWMAgent] = []
        for ag in self.agents:
            ag.age_steps += 1
            if v_19200 is not None:
                res_cos = self._wm_cos(ag.wm_5x32x120, v_19200)
                torque = torch.sin(v_19200 * (math.pi * 0.50) - ag.wm_5x32x120 * 0.5) * 0.5
                ag.wm_5x32x120 = (
                    math.cos(0.20) * ag.wm_5x32x120 + math.sin(0.20) * torque
                ).contiguous()

                if abs(res_cos) > 0.08:
                    ag.agency_gate = min(0.88, ag.agency_gate * 0.96 + 0.04)
                    ag.low_res_streak = 0
                else:
                    ag.agency_gate *= self.decay_rate
                    ag.low_res_streak += 1
            else:
                ag.agency_gate *= self.decay_rate

            if ag.agency_gate >= self.min_alive_gate and ag.low_res_streak < 5:
                alive_next.append(ag)
            else:
                print(f"💤 [GM WM-DISSOLVE] {ag.agent_id} ({ag.origin}) -> фон", flush=True)
        self.agents = alive_next

        # 5. Триггер 1 — WM_SEAL (отложенное пробуждение, когда игрок переключился на другую мысль!)
        if has_player_wm:
            if self._pending_sealed_wm is not None:
                # Игрок отпустил/переключил мысль -> латентная печать пробуждается жить своей жизнью!
                if self._wm_cos(dom_player_wm, self._pending_sealed_wm) < self.seal_release_cos:
                    if self._steps_since_spawn >= self.cooldown_steps:
                        self._spawn_wm_agent(origin="WM_SEAL", init_wm=self._pending_sealed_wm, init_gate=0.58)
                    self._pending_sealed_wm = None

            if self._prev_player_wm is not None:
                if self._wm_cos(dom_player_wm, self._prev_player_wm) >= self.seal_wm_cos:
                    self._player_stable_streak += 1
                else:
                    self._player_stable_streak = 0
            self._prev_player_wm = dom_player_wm.detach().clone()

            if self._player_stable_streak >= self.seal_hold_steps:
                self._player_stable_streak = 0
                self._pending_sealed_wm = dom_player_wm.detach().clone()

        # 6. Триггер 2 — WM_SURPRISE (редкий всплеск сопротивления мира с кулдауном)
        if (
            self._steps_since_spawn >= self.cooldown_steps
            and surprise_ratio >= self.surprise_flux_ratio
            and v_19200 is not None
        ):
            v_cand = v_19200
            if has_player_wm:
                pf = dom_player_wm.reshape(-1)
                vf = v_19200.reshape(-1)
                proj = torch.dot(vf, pf) / (torch.dot(pf, pf) + 1e-6)
                v_cand = (vf - proj * pf).view(5, 32, 120)
            self._spawn_wm_agent(origin="WM_SURPRISE", init_wm=v_cand, init_gate=0.60)

```

# web_cloud_gateway.py
```web_cloud_gateway.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS UNIFIED CLOUD WEB & LSL GATEWAY v11.3 (AGENT MANAGER & 24-CH GAMEPAD)
===================================================================================
"""

from __future__ import annotations
import os
import ssl
import wave
import json
import time
import queue
import socket
import struct
import shutil
import argparse
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing.connection import Listener
from pylsl import StreamInfo, StreamOutlet
import numpy as np

from neuro_recorder import recorder_instance

HTTP_PORT = 8080
IPC_PORT = 6002
IPC_AUTHKEY = b'canvas'
IPC_AUDIO_PORT = 6003
IPC_AUDIO_AUTHKEY = b'audio'
IPC_DIFF_CONTROL_PORT = 6004
IPC_DIFF_AUTHKEY = b'diff_ctrl'
IPC_VIDEO_CONTROL_PORT = 6007
IPC_VIDEO_AUTHKEY = b'video_ctrl'

NUM_CHANNELS = 16
DEFAULT_SPS = 250.0
SAMPLE_RATE = 32000

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

latest_jpeg_frame = None
latest_jpeg_id = 0
latest_jpeg_ts = 0.0
last_served_jpeg_id = 0
jpeg_lock = threading.Lock()
jpeg_cond = threading.Condition(jpeg_lock)

video_playback_deque: deque = deque(maxlen=48)
video_frame_interval_sec: float = 0.045

audio_listeners: list[queue.Queue] = []
audio_listeners_lock = threading.Lock()

session_wav_writer = None
session_wav_lock = threading.Lock()

active_music_conn = None
music_conn_lock = threading.Lock()

active_diff_ctrl_conn = None
diff_ctrl_lock = threading.Lock()

active_video_ctrl_conn = None
video_ctrl_lock = threading.Lock()

music_state = {
    "concepts": [],
    "preset": "balanced",
    "stochastic": 0.0,
    "unassigned_stochastic": 1.0,
    "target_block": 0.0,
    "actual_block": 0.24,
    "play_speed": 1.0,
    "target_context": 3.6,
    "target_buffer_count": 2,
    "temp": 1.0,
    "top_k": 250,
    "cfg_coef": 1.0,
    "strength_low": 0.25,
    "strength_high": 0.80,
    "ema_smooth": 0.20,
    "dyn_strength": 0.25,
    "buffer_sec": 0.0,
    "buffer_chunks": 0,
    "rtf": 1.5,
    "wm_radius": 0.15
}
music_state_lock = threading.Lock()

world_state = {
    "concepts": [],
    "preset": "balanced",
    "stochastic": 0.0,
    "unassigned_stochastic": 1.0,
    "steps": 0,
    "actual_steps": 2,
    "resolution": "512x384",
    "use_taesd": True,
    "use_color": True,
    "world_context": 0.18,
    "guidance_scale": 1.0,
    "strength_low": 0.50,
    "strength_high": 0.85,
    "ema_smooth": 0.12,
    "fps": 0.0,
    "gen_ms": 0.0,
    "buffer_frames": 0,
    "buffer_sec": 0.0,
    "is_recording": False,
    "active_session_path": "",
    "current_puck": [0.0, 0.0],
    "active_thought": "",
    "ladder_stage": 4,
    "monty_loss": 0.0,
    "persistence": 0.0,
    "surprise": 0.0,
    "regions": {},
    "wm_radius": 0.15
}
world_state_lock = threading.Lock()

sse_clients = []
sse_lock = threading.Lock()


def normalize_lore_relpath(p: str | None) -> str:
    if not p or not str(p).strip():
        return ""
    s = str(p).strip()
    base_prefix = BASE_DIR.rstrip("/") + "/"
    if s.startswith(base_prefix):
        s = s[len(base_prefix):]
    elif s.startswith("/app/"):
        s = s[len("/app/"):]
    return s


def parse_regional_lore_file(lore_path: str) -> dict[str, list[str]]:
    sections = {"FPZ": [], "AFZ": [], "F3": [], "F4": [], "FCZ": [], "NEGATIVE": []}
    rel_p = normalize_lore_relpath(lore_path)
    if not rel_p:
        return sections
    full_p = os.path.join(BASE_DIR, rel_p)
    if not os.path.isfile(full_p) and os.path.isfile(rel_p):
        full_p = rel_p
    if not os.path.isfile(full_p):
        return sections

    if full_p.endswith(".json"):
        try:
            with open(full_p, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if raw.get("negative_desc"):
                sections["NEGATIVE"].append(str(raw["negative_desc"]))
            archetypes = raw.get("archetypes", {})
            stages = raw.get("stages", [])
            if stages:
                for slot in stages[0].get("entities", []):
                    b_up = str(slot.get("control_binding", "FCZ")).upper()
                    reg_k = "FCZ"
                    for cand in ("FCZ", "AFZ", "F3", "F4", "FPZ"):
                        if cand in b_up:
                            reg_k = cand
                            break
                    for aid in slot.get("allowed_pool", []):
                        arch = archetypes.get(aid, {})
                        desc = f"{arch.get('essence_desc', '')} {arch.get('action_desc', '')}".strip()
                        if desc and desc not in sections[reg_k]:
                            sections[reg_k].append(desc)
            if raw.get("arena_context_desc") and not sections["FPZ"]:
                sections["FPZ"].append(str(raw["arena_context_desc"]))
            return sections
        except Exception:
            return sections

    cur = None
    unassigned = []
    with open(full_p, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("[") and s.endswith("]"):
                cur = s[1:-1].strip().upper()
                if cur not in sections:
                    sections[cur] = []
            else:
                if cur is None:
                    unassigned.append(s)
                else:
                    sections[cur].append(s)
    if unassigned:
        for r_k in ("FPZ", "AFZ", "F3", "F4", "FCZ"):
            if not sections[r_k]:
                sections[r_k] = list(unassigned)
    return sections


def discover_available_lore_files() -> list[str]:
    found = [""]
    for folder in ("configs", ".", "lore"):
        d_path = os.path.join(BASE_DIR, folder) if folder != "." else BASE_DIR
        if os.path.isdir(d_path):
            for fname in sorted(os.listdir(d_path)):
                if folder == "." and not (fname.startswith("mode_") and fname.endswith(".json")):
                    continue
                if fname.endswith(".json") or fname.endswith(".txt"):
                    rel = f"{folder}/{fname}" if folder != "." else fname
                    if rel not in found:
                        found.append(rel)
    return found


video_state = {
    "connected": False,
    "preset": "balanced",
    "lore_file": "configs/mode_03_semantic_maze_gm.json",
    "available_lores": discover_available_lore_files(),
    "sections": {
        "FPZ": [], "AFZ": [], "F3": [], "F4": [], "FCZ": [], "NEGATIVE": []
    },
    "agents": [],
    "is_shared_flat_lore": False,
    "concept_bindings": {
        "FCZ": ["LS_UP", "LS_DOWN", "LS_LEFT", "LS_RIGHT", "BTN_A", "BTN_B"],
        "AFZ": ["RS_UP", "RS_DOWN", "RS_LEFT", "RS_RIGHT", "BTN_X", "BTN_Y"],
        "F3":  ["DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT", "LB", "RB"],
        "F4":  ["BTN_A", "BTN_B", "BTN_X", "BTN_Y", "LT", "RT"],
        "FPZ": ["LT", "RT", "START", "BACK"],
    },
    "eeg_wm_gain": 1.0,
    "gamepad_wm_mix": 1.0,
    "monty_mode": "off",
    "stochastic": 0.0,
    "unassigned_stochastic": 0.0,
    "wm_radius": 0.35,
    "geodesic_lock": 0.35,
    "hud_mode": "minimal",
    "context_latents": 1,
    "step_latents": 2,
    "num_frames": 17,
    "context_ring_len": 9,
    "steps": 8,
    "genesis_steps": 12,
    "cfg_scale": 1.0,
    "region_gains": {
        "Fpz": 0.06,
        "AFz": 0.08,
        "F3":  0.08,
        "F4":  0.10,
        "FCz": 0.92
    },
    "auto_active_boost": True,
    "active_user_gain": 0.92,
    "inactive_base_gain": 0.06,
    "cross_region_bleed": 0.25,
    "cascade_rate": 1.0,
    "psi_threshold": 0.55,
    "fps": 0.0,
    "gen_ms": 0.0,
    "rtf": 1.0,
    "play_speed": 1.0,
    "feigenbaum_r": 3.72,
    "reaction_formula": "",
    "branch_scores": {},
    "debug_tokens": "",
    "fpz_meta_charge": 0.0,
    "afz_stage_progress": 0.0,
    "active_region_mask": {"Fpz": True, "AFz": True, "F3": True, "F4": True, "FCz": True},
    "active_concept_idx": {"Fpz": 0, "AFz": 0, "F3": 0, "F4": 0, "FCz": 0},
    "active_concept_indices": {"Fpz": [0], "AFz": [0], "F3": [0], "F4": [0], "FCz": [0]},
    "region_choice_probs": {"Fpz": [], "AFz": [], "F3": [], "F4": [], "FCz": []}
}
video_state_lock = threading.Lock()


def broadcast_sse(event_name: str, payload: dict):
    msg = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode('utf-8')
    with sse_lock:
        dead = []
        for q in sse_clients:
            try:
                q.put_nowait(msg)
            except Exception:
                dead.append(q)
        for d in dead:
            if d in sse_clients:
                sse_clients.remove(d)


class DynamicLSLRouter:
    def __init__(self):
        self.device_outlets: dict[str, dict] = {}
        self.lock = threading.Lock()

    def push(self, dev_id: str, samples: list, sps: float = DEFAULT_SPS):
        clean_dev = "".join(c for c in dev_id if c.isalnum())[-6:].upper() or "DEV0"
        stream_name = f"FreeEEG_{clean_dev}"

        with self.lock:
            dev_entry = self.device_outlets.get(dev_id)
            if dev_entry is None:
                info = StreamInfo(
                    name=stream_name,
                    type='EEG',
                    channel_count=NUM_CHANNELS,
                    nominal_srate=float(sps),
                    channel_format='float32',
                    source_id=f"uid_freeeeg_{clean_dev}"
                )
                new_outlet = StreamOutlet(info)
                dev_entry = {
                    "stream_name": stream_name,
                    "outlet": new_outlet
                }
                self.device_outlets[dev_id] = dev_entry
                print(f"🔌 [LSL OUTLET] Открыт постоянный аппаратный поток: '{stream_name}'", flush=True)

            outlet = dev_entry["outlet"]

        for s in samples:
            if len(s) == NUM_CHANNELS:
                outlet.push_sample(s)


lsl_router = DynamicLSLRouter()


def make_wav_header(sample_rate=SAMPLE_RATE, num_channels=1, bits_per_sample=16):
    data_size = 0x7FFFFFFF - 44
    return struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF', 36 + data_size, b'WAVE', b'fmt ',
        16, 1, num_channels, sample_rate,
        sample_rate * num_channels * (bits_per_sample // 8),
        num_channels * (bits_per_sample // 8),
        bits_per_sample, b'data', data_size
    )


class UnifiedCloudHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _serve_file(self, file_path, content_type):
        if not os.path.isfile(file_path):
            self.send_error(404, f"Файл не найден: {file_path}")
            return
        try:
            file_size = os.path.getsize(file_path)
            self.send_response(200)
            self.send_header('Content-Type', f'{content_type}; charset=utf-8')
            self.send_header('Content-Length', str(file_size))
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.end_headers()
            with open(file_path, 'rb') as f:
                shutil.copyfileobj(f, self.wfile, length=64 * 1024)
            self.wfile.flush()
        except Exception:
            pass

    def _send_json(self, code, obj):
        payload = json.dumps(obj).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.end_headers()

    def do_GET(self):
        global last_served_jpeg_id
        clean_path = self.path.split('?')[0].rstrip('/')

        if clean_path in ['', '/index.html']:
            candidate_paths = [
                os.path.join(BASE_DIR, 'static', 'index.html'),
                os.path.join(BASE_DIR, 'index.html')
            ]
            found = next((p for p in candidate_paths if os.path.isfile(p)), None)
            if found:
                self._serve_file(found, 'text/html')
            else:
                self.send_error(404, "index.html не найден")

        elif clean_path in ['/app.js', '/static/app.js']:
            candidate_js = [
                os.path.join(BASE_DIR, 'static', 'app.js'),
                os.path.join(BASE_DIR, 'app.js')
            ]
            found_js = next((p for p in candidate_js if os.path.isfile(p)), None)
            if found_js:
                self._serve_file(found_js, 'application/javascript')
            else:
                self.send_error(404, "app.js не найден")

        elif clean_path == '/frame.jpg':
            with jpeg_lock:
                frame = latest_jpeg_frame
                fid = latest_jpeg_id
                fts = latest_jpeg_ts
                unconsumed = max(0, fid - last_served_jpeg_id - 1)
                last_served_jpeg_id = fid
                age_sec = max(0.0, time.time() - fts) if fts > 0 else 0.0

            with world_state_lock:
                world_state["buffer_frames"] = unconsumed
                world_state["buffer_sec"] = round(age_sec, 2)

            if frame is None:
                self.send_response(204)
                self.end_headers()
                return

            try:
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(frame)))
                self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
                self.end_headers()
                self.wfile.write(frame)
                self.wfile.flush()
            except Exception:
                pass

        elif clean_path in ['/stream.mjpg', '/live']:
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
            except Exception:
                pass

            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('X-Accel-Buffering', 'no')
            self.end_headers()

            sent_id = -1
            while True:
                with jpeg_cond:
                    if latest_jpeg_id == sent_id:
                        jpeg_cond.wait(timeout=0.5)
                    if latest_jpeg_frame is None or latest_jpeg_id == sent_id:
                        continue
                    frame = latest_jpeg_frame
                    sent_id = latest_jpeg_id

                try:
                    header = (
                        f"--frame\r\n"
                        f"Content-Type: image/jpeg\r\n"
                        f"Content-Length: {len(frame)}\r\n\r\n"
                    ).encode('ascii')
                    self.wfile.write(header + frame + b"\r\n")
                    self.wfile.flush()
                except Exception:
                    break

        elif clean_path in ['/audio.wav', '/stream.wav']:
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass

            self.send_response(200)
            self.send_header('Content-Type', 'audio/x-wav')
            self.send_header('Cache-Control', 'no-cache, no-store')
            self.send_header('X-Accel-Buffering', 'no')
            self.end_headers()
            try:
                self.wfile.write(make_wav_header())
                self.wfile.flush()
            except Exception:
                return

            client_audio_q = queue.Queue(maxsize=12)
            with audio_listeners_lock:
                audio_listeners.append(client_audio_q)

            try:
                while True:
                    pcm16_bytes = client_audio_q.get(timeout=20.0)
                    self.wfile.write(pcm16_bytes)
                    self.wfile.flush()
            except Exception:
                pass
            finally:
                with audio_listeners_lock:
                    if client_audio_q in audio_listeners:
                        audio_listeners.remove(client_audio_q)

        elif clean_path == '/api/state_stream':
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()

            client_q = queue.Queue(maxsize=30)
            with sse_lock:
                sse_clients.append(client_q)

            with world_state_lock, music_state_lock, video_state_lock:
                combo = {"world": world_state, "music": music_state, "video": video_state}
                init_msg = f"event: state\ndata: {json.dumps(combo)}\n\n".encode('utf-8')
            self.wfile.write(init_msg)
            self.wfile.flush()

            try:
                while True:
                    msg = client_q.get(timeout=20.0)
                    self.wfile.write(msg)
                    self.wfile.flush()
            except Exception:
                with sse_lock:
                    if client_q in sse_clients:
                        sse_clients.remove(client_q)

        elif clean_path == '/api/world/concepts':
            with world_state_lock:
                self._send_json(200, {"concepts": world_state["concepts"]})

        elif clean_path == '/api/music/concepts':
            with music_state_lock:
                self._send_json(200, {"concepts": music_state["concepts"]})

        elif clean_path == '/api/video/state':
            with video_state_lock:
                video_state["available_lores"] = discover_available_lore_files()
                self._send_json(200, video_state)

        elif clean_path == '/api/world/telemetry':
            with world_state_lock:
                self._send_json(200, {
                    "active_thought": world_state["active_thought"],
                    "puck": world_state["current_puck"],
                    "ladder_stage": world_state["ladder_stage"],
                    "monty_loss": world_state["monty_loss"],
                    "persistence": world_state["persistence"],
                    "surprise": world_state["surprise"],
                    "regions": world_state["regions"],
                    "concepts": world_state["concepts"]
                })
        else:
            self.send_error(404)

    def do_POST(self):
        global session_wav_writer
        clean_path = self.path.split('?')[0].rstrip('/')
        length = int(self.headers.get('Content-Length', 0))
        data = json.loads(self.rfile.read(length).decode('utf-8')) if length else {}

        if clean_path == '/api/eeg_push':
            dev_id = str(data.get('device_id') or "dev_0").strip()
            lsl_router.push(
                dev_id=dev_id,
                samples=data.get('samples', []),
                sps=float(data.get('sps', DEFAULT_SPS))
            )
            self._send_json(200, {"status": "ok"})

        elif clean_path in ['/api/device/register', '/api/device/configure']:
            dev_id = str(data.get('device_id', 'dev_0')).strip()
            clean_dev = "".join(c for c in dev_id if c.isalnum())[-6:].upper() or "DEV0"
            role = str(data.get('role', 'FCz')).strip()
            user = str(data.get('user', 'User1')).strip()

            mapping_msg = {
                "cmd": "set_device_mapping",
                "device_id": dev_id,
                "stream_name": f"FreeEEG_{clean_dev}",
                "role": role,
                "user": user
            }
            send_diff_ipc(mapping_msg)
            send_video_ipc(mapping_msg)
            send_music_ipc(mapping_msg)
            self._send_json(200, {"status": "ok", "mapped": mapping_msg})

        elif clean_path == '/api/device/command':
            cmd_type = data.get('cmd')
            val = data.get('val')
            dev_id = str(data.get('device_id', 'dev_0')).strip()
            clean_dev = "".join(c for c in dev_id if c.isalnum())[-6:].upper() or "DEV0"
            user = str(data.get('user', 'User1')).strip()

            if cmd_type in ('set_role', 'set_user') and val:
                role = str(val).strip() if cmd_type == 'set_role' else str(data.get('role', 'FCz')).strip()
                usr = str(val).strip() if cmd_type == 'set_user' else user
                mapping_msg = {
                    "cmd": "set_device_mapping",
                    "device_id": dev_id,
                    "stream_name": f"FreeEEG_{clean_dev}",
                    "role": role,
                    "user": usr
                }
                send_diff_ipc(mapping_msg)
                send_video_ipc(mapping_msg)
                send_music_ipc(mapping_msg)

            broadcast_sse("ble_cmd", data)
            self._send_json(200, {"status": "ok"})

        elif clean_path == '/api/preset/ladder':
            stg = int(data.get('stage', 4))
            with world_state_lock:
                world_state["ladder_stage"] = stg
            send_diff_ipc({"cmd": "set_ladder_stage", "stage": stg})
            send_video_ipc({"cmd": "set_ladder_stage", "stage": stg})
            broadcast_full_state()
            self._send_json(200, {"status": "ok", "ladder_stage": stg})

        elif clean_path == '/api/video/config':
            with video_state_lock:
                if "region_gains" in data and isinstance(data["region_gains"], dict):
                    for k, v in data["region_gains"].items():
                        video_state["region_gains"][k] = float(np.clip(float(v), 0.0, 1.0))
                if "concept_bindings" in data and isinstance(data["concept_bindings"], dict):
                    for rk, blist in data["concept_bindings"].items():
                        if isinstance(blist, list):
                            video_state["concept_bindings"][rk.upper()] = [str(x).upper() for x in blist]
                for k in (
                    "preset", "monty_mode", "stochastic", "unassigned_stochastic", "wm_radius",
                    "eeg_wm_gain", "gamepad_wm_mix",
                    "hud_mode", "context_latents", "step_latents",
                    "auto_active_boost", "active_user_gain", "inactive_base_gain",
                    "cross_region_bleed", "cascade_rate", "psi_threshold",
                    "geodesic_lock", "num_frames", "context_ring_len",
                    "steps", "genesis_steps", "cfg_scale"
                ):
                    if k in data:
                        video_state[k] = data[k]
                cfg_copy = {
                    "preset": str(video_state.get("preset", "custom")),
                    "monty_mode": str(video_state["monty_mode"]),
                    "stochastic": float(video_state["stochastic"]),
                    "unassigned_stochastic": float(video_state["unassigned_stochastic"]),
                    "wm_radius": float(video_state["wm_radius"]),
                    "geodesic_lock": float(video_state["wm_radius"]),
                    "eeg_wm_gain": float(video_state.get("eeg_wm_gain", 1.0)),
                    "gamepad_wm_mix": float(video_state.get("gamepad_wm_mix", 1.0)),
                    "concept_bindings": dict(video_state.get("concept_bindings", {})),
                    "hud_mode": str(video_state.get("hud_mode", "minimal")),
                    "context_latents": int(video_state.get("context_latents", 1)),
                    "step_latents": int(video_state.get("step_latents", 2)),
                    "region_gains": dict(video_state["region_gains"]),
                    "auto_active_boost": bool(video_state["auto_active_boost"]),
                    "active_user_gain": float(video_state["active_user_gain"]),
                    "inactive_base_gain": float(video_state["inactive_base_gain"]),
                    "cross_region_bleed": float(video_state["cross_region_bleed"]),
                    "cascade_rate": float(video_state["cascade_rate"]),
                    "psi_threshold": float(video_state["psi_threshold"]),
                    "num_frames": int(video_state["num_frames"]),
                    "context_ring_len": int(video_state["context_ring_len"]),
                    "steps": int(video_state["steps"]),
                    "genesis_steps": int(video_state["genesis_steps"]),
                    "cfg_scale": float(video_state["cfg_scale"]),
                }
            send_video_ipc({"cmd": "update_video_config", "config": cfg_copy})
            broadcast_full_state()
            self._send_json(200, {"status": "ok", "video": cfg_copy})

        elif clean_path == '/api/video/agent_manage':
            send_video_ipc({
                "cmd": "manage_agent",
                "action": str(data.get("action", "")).strip(),
                "slot_id": str(data.get("slot_id", "")).strip(),
                "binding": str(data.get("binding", "eeg:FCz")).strip(),
            })
            self._send_json(200, {"status": "ok"})

        elif clean_path == '/api/video/agent_concepts':
            send_video_ipc({
                "cmd": "update_agent_concepts",
                "slot_id": str(data.get("slot_id", "e0")).strip(),
                "action": str(data.get("action", "add")).strip(),
                "concept": str(data.get("concept", "")).strip(),
                "apply_all": bool(data.get("apply_all", False)),
            })
            self._send_json(200, {"status": "ok"})

        elif clean_path == '/api/video/gamepad':
            with video_state_lock:
                if "eeg_wm_gain" in data:
                    video_state["eeg_wm_gain"] = float(np.clip(float(data["eeg_wm_gain"]), 0.0, 1.0))
                if "gamepad_wm_mix" in data:
                    video_state["gamepad_wm_mix"] = float(np.clip(float(data["gamepad_wm_mix"]), 0.0, 1.0))
                if "concept_bindings" in data and isinstance(data["concept_bindings"], dict):
                    for rk, blist in data["concept_bindings"].items():
                        if isinstance(blist, list):
                            video_state["concept_bindings"][rk.upper()] = [str(x).upper() for x in blist]
                eeg_g = float(video_state["eeg_wm_gain"])
                gp_m = float(video_state["gamepad_wm_mix"])
                binds_copy = dict(video_state["concept_bindings"])

            gp_msg = {
                "cmd": "set_gamepad_input",
                "channels": data.get("channels", {}),
                "eeg_wm_gain": eeg_g,
                "gamepad_wm_mix": gp_m,
                "concept_bindings": binds_copy,
            }
            send_video_ipc(gp_msg)
            self._send_json(200, {"status": "ok"})

        elif clean_path == '/api/video/switch_lore':
            lore_file = str(data.get("lore_file", "")).strip()
            new_sections = parse_regional_lore_file(lore_file)
            with video_state_lock:
                video_state["lore_file"] = lore_file
                video_state["sections"] = new_sections
                video_state["available_lores"] = discover_available_lore_files()
            send_video_ipc({
                "cmd": "switch_lore",
                "lore_file": lore_file,
                "sections": new_sections,
                "reset_genesis": True
            })
            broadcast_full_state()
            self._send_json(200, {"status": "ok", "lore_file": lore_file, "sections": new_sections})

        elif clean_path == '/api/video/reset_genesis':
            send_video_ipc({"cmd": "reset_genesis"})
            self._send_json(200, {"status": "ok"})

        elif clean_path == '/api/video/init_image':
            import base64
            b64_str = data.get("image_base64", "")
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            raw_img_bytes = base64.b64decode(b64_str) if b64_str else b""
            if raw_img_bytes:
                send_video_ipc({"cmd": "set_init_image", "image_bytes": raw_img_bytes})
            self._send_json(200, {"status": "ok", "bytes": len(raw_img_bytes)})

        elif clean_path == '/api/video/region_concepts':
            region_key = str(data.get("region", "FCZ")).strip().upper()
            action = str(data.get("action", "add")).strip().lower()
            concept = str(data.get("concept", "")).strip()

            with video_state_lock:
                if region_key not in video_state["sections"]:
                    video_state["sections"][region_key] = []
                cur_list = video_state["sections"][region_key]

                if action == "add" and concept and concept not in cur_list:
                    cur_list.append(concept)
                elif action == "remove" and concept in cur_list:
                    cur_list.remove(concept)
                elif action == "clear":
                    video_state["sections"][region_key] = []
                elif action == "set" and isinstance(data.get("concepts"), list):
                    video_state["sections"][region_key] = [
                        str(x).strip() for x in data["concepts"] if str(x).strip()
                    ]
                sec_copy = {k: list(v) for k, v in video_state["sections"].items()}

            send_video_ipc({"cmd": "update_lore_sections", "sections": sec_copy})
            broadcast_full_state()
            self._send_json(200, {"status": "ok", "sections": sec_copy})

        elif clean_path == '/api/music_config':
            with music_state_lock:
                music_state.update(data)
            send_music_ipc({'cmd': 'update_config', 'config': music_state})
            broadcast_full_state()
            self._send_json(200, {"status": "ok"})

        elif clean_path == '/api/world/concepts/add':
            concept = data.get('concept', '').strip()
            if concept:
                with world_state_lock:
                    if concept not in world_state["concepts"]:
                        world_state["concepts"].append(concept)
                send_diff_ipc({"cmd": "update_concepts", "concepts": world_state["concepts"]})
                broadcast_full_state()
            self._send_json(200, {"status": "ok", "concepts": world_state["concepts"]})

        elif clean_path == '/api/world/concepts/set':
            new_list = [str(c).strip() for c in data.get('concepts', []) if str(c).strip()]
            with world_state_lock:
                world_state["concepts"] = new_list
            send_diff_ipc({"cmd": "update_concepts", "concepts": world_state["concepts"]})
            broadcast_full_state()
            self._send_json(200, {"status": "ok", "concepts": world_state["concepts"]})

        elif clean_path == '/api/world/concepts/remove':
            concept = data.get('concept', '').strip()
            with world_state_lock:
                if concept in world_state["concepts"]:
                    world_state["concepts"].remove(concept)
            send_diff_ipc({"cmd": "update_concepts", "concepts": world_state["concepts"]})
            broadcast_full_state()
            self._send_json(200, {"status": "ok", "concepts": world_state["concepts"]})

        elif clean_path == '/api/music/concepts/add':
            concept = data.get('concept', '').strip()
            if concept:
                with music_state_lock:
                    if concept not in music_state["concepts"]:
                        music_state["concepts"].append(concept)
                send_music_ipc({'cmd': 'update_concepts', 'concepts': music_state["concepts"]})
                broadcast_full_state()
            self._send_json(200, {"status": "ok", "concepts": music_state["concepts"]})

        elif clean_path == '/api/music/concepts/set':
            new_list = [str(c).strip() for c in data.get('concepts', []) if str(c).strip()]
            with music_state_lock:
                music_state["concepts"] = new_list
            send_music_ipc({'cmd': 'update_concepts', 'concepts': music_state["concepts"]})
            broadcast_full_state()
            self._send_json(200, {"status": "ok", "concepts": music_state["concepts"]})

        elif clean_path == '/api/music/concepts/remove':
            concept = data.get('concept', '').strip()
            with music_state_lock:
                if concept in music_state["concepts"]:
                    music_state["concepts"].remove(concept)
            send_music_ipc({'cmd': 'update_concepts', 'concepts': music_state["concepts"]})
            broadcast_full_state()
            self._send_json(200, {"status": "ok", "concepts": music_state["concepts"]})

        elif clean_path == '/api/diffusion/config':
            with world_state_lock:
                world_state.update(data)
            send_diff_ipc({"cmd": "update_params", "params": data})
            broadcast_full_state()
            self._send_json(200, {"status": "ok"})

        elif clean_path == '/api/recording/start':
            req_name = data.get("name")
            actual_session_dir = recorder_instance.start_session(session_name=req_name)
            with session_wav_lock:
                if session_wav_writer is not None:
                    try:
                        session_wav_writer.close()
                    except Exception:
                        pass
                wav_path = os.path.join(actual_session_dir, "music_timeline.wav")
                session_wav_writer = wave.open(wav_path, 'wb')
                session_wav_writer.setnchannels(1)
                session_wav_writer.setsampwidth(2)
                session_wav_writer.setframerate(SAMPLE_RATE)

            with world_state_lock:
                world_state["is_recording"] = True
                world_state["active_session_path"] = actual_session_dir
            send_diff_ipc({"cmd": "start_recording", "session_name": req_name})
            send_video_ipc({"cmd": "start_recording", "session_name": req_name})
            broadcast_full_state()
            self._send_json(200, {"status": "recording_started", "session_path": actual_session_dir})

        elif clean_path == '/api/recording/stop':
            with session_wav_lock:
                if session_wav_writer is not None:
                    try:
                        session_wav_writer.close()
                    except Exception:
                        pass
                    session_wav_writer = None

            saved_dir = recorder_instance.stop_session()
            with world_state_lock:
                world_state["is_recording"] = False
                saved_p = saved_dir or world_state.get("active_session_path", "sessions/latest")
            send_diff_ipc({"cmd": "stop_recording"})
            send_video_ipc({"cmd": "stop_recording"})
            broadcast_full_state()
            self._send_json(200, {"status": "recording_stopped", "saved_path": saved_p})
        else:
            self.send_error(404)

    def log_message(self, fmt, *args):
        pass


def broadcast_full_state():
    with world_state_lock, music_state_lock, video_state_lock:
        st = {
            "world": world_state.copy(),
            "music": music_state.copy(),
            "video": video_state.copy()
        }
    broadcast_sse("state", st)


def send_diff_ipc(payload):
    global active_diff_ctrl_conn
    with diff_ctrl_lock:
        if active_diff_ctrl_conn is not None:
            try:
                active_diff_ctrl_conn.send(payload)
            except Exception:
                active_diff_ctrl_conn = None


def send_video_ipc(payload):
    global active_video_ctrl_conn
    with video_ctrl_lock:
        if active_video_ctrl_conn is not None:
            try:
                active_video_ctrl_conn.send(payload)
            except Exception:
                active_video_ctrl_conn = None


def send_music_ipc(payload):
    global active_music_conn
    with music_conn_lock:
        if active_music_conn is not None:
            try:
                active_music_conn.send(payload)
            except Exception:
                active_music_conn = None


class ThreadedHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    allow_reuse_address = True


def smooth_video_pacer_thread():
    global latest_jpeg_frame, latest_jpeg_id, latest_jpeg_ts
    while True:
        if not video_playback_deque:
            time.sleep(0.005)
            continue

        jpg_bytes = video_playback_deque.popleft()
        now = time.time()
        with jpeg_cond:
            latest_jpeg_frame = jpg_bytes
            latest_jpeg_id += 1
            latest_jpeg_ts = now
            jpeg_cond.notify_all()

        q_len = len(video_playback_deque)
        sleep_dt = video_frame_interval_sec * (0.65 if q_len > 8 else 0.90)
        time.sleep(max(0.015, min(0.12, sleep_dt)))


def ipc_frame_receiver():
    global latest_jpeg_frame, latest_jpeg_id, latest_jpeg_ts, video_frame_interval_sec
    try:
        listener = Listener(('localhost', IPC_PORT), authkey=IPC_AUTHKEY)
    except Exception:
        return
    while True:
        try:
            conn = listener.accept()
            while True:
                data = conn.recv()
                dropped_ipc = 0
                if isinstance(data, dict) and 'jpg_frames' in data:
                    batch_jpgs = data['jpg_frames']
                    gen_ms = float(data.get('gen_ms', 320.0))
                    n_f = max(1, len(batch_jpgs))
                    video_frame_interval_sec = float(np.clip((gen_ms / 1000.0) / n_f, 0.025, 0.110))
                    for jf in batch_jpgs:
                        video_playback_deque.append(jf)
                    with world_state_lock:
                        world_state["fps"] = round(float(data.get('fps', 0.0)), 1)
                        world_state["gen_ms"] = round(gen_ms, 1)
                        world_state["actual_steps"] = int(data.get('actual_steps', 4))
                        world_state["resolution"] = f"{data.get('w', 384)}x{data.get('h', 256)}"
                        world_state["use_taesd"] = bool(data.get('use_taesd', False))
                        world_state["use_color"] = bool(data.get('use_color', True))
                        world_state["buffer_frames"] = len(video_playback_deque)
                        world_state["buffer_sec"] = round(len(video_playback_deque) * video_frame_interval_sec, 2)
                    continue

                while conn.poll(0.0):
                    data = conn.recv()
                    dropped_ipc += 1

                now = time.time()
                if isinstance(data, bytes):
                    with jpeg_cond:
                        latest_jpeg_frame = data
                        latest_jpeg_id += 1
                        latest_jpeg_ts = now
                        jpeg_cond.notify_all()
                    with world_state_lock:
                        world_state["buffer_frames"] = dropped_ipc
                        world_state["buffer_sec"] = 0.0
                elif isinstance(data, dict) and 'jpg' in data:
                    with jpeg_cond:
                        latest_jpeg_frame = data['jpg']
                        latest_jpeg_id = int(data.get('frame_id', latest_jpeg_id + 1))
                        latest_jpeg_ts = float(data.get('ts', now))
                        age_sec = max(0.0, now - latest_jpeg_ts)
                        jpeg_cond.notify_all()
                    with world_state_lock:
                        world_state["fps"] = round(float(data.get('fps', 0.0)), 1)
                        world_state["gen_ms"] = round(float(data.get('gen_ms', 0.0)), 1)
                        world_state["actual_steps"] = int(data.get('actual_steps', 2))
                        world_state["resolution"] = f"{data.get('w', 512)}x{data.get('h', 384)}"
                        world_state["use_taesd"] = bool(data.get('use_taesd', True))
                        world_state["use_color"] = bool(data.get('use_color', True))
                        world_state["buffer_frames"] = dropped_ipc
                        world_state["buffer_sec"] = round(age_sec, 2)
        except Exception:
            time.sleep(0.5)


def ipc_control_listener():
    global active_diff_ctrl_conn
    last_sse_push = 0.0
    try:
        listener = Listener(('localhost', IPC_DIFF_CONTROL_PORT), authkey=IPC_DIFF_AUTHKEY)
    except Exception:
        return
    while True:
        try:
            conn = listener.accept()
            with diff_ctrl_lock:
                active_diff_ctrl_conn = conn
                with world_state_lock:
                    if world_state["concepts"]:
                        active_diff_ctrl_conn.send({
                            "cmd": "update_concepts",
                            "concepts": list(world_state["concepts"]),
                            "is_initial_sync": True
                        })
            while True:
                msg = conn.recv()
                if isinstance(msg, dict):
                    cmd = msg.get("cmd")
                    if cmd == "sync_from_runner":
                        runner_c = msg.get("concepts", [])
                        with world_state_lock:
                            if runner_c and not world_state["concepts"]:
                                world_state["concepts"] = list(runner_c)
                        broadcast_full_state()
                    elif cmd == "telemetry":
                        with world_state_lock:
                            world_state["current_puck"] = msg.get("puck", [0.0, 0.0])
                            world_state["active_thought"] = msg.get("active_thought", "")
                            world_state["ladder_stage"] = msg.get("ladder_stage", 4)
                            world_state["monty_loss"] = msg.get("monty_loss", 0.0)
                            world_state["persistence"] = msg.get("persistence", 0.0)
                            world_state["surprise"] = msg.get("surprise", 0.0)
                            world_state["regions"] = msg.get("regions", {})
                            if "stochastic" in msg: world_state["stochastic"] = msg["stochastic"]
                            if "unassigned_stochastic" in msg: world_state["unassigned_stochastic"] = msg["unassigned_stochastic"]
                            if "fps" in msg: world_state["fps"] = msg["fps"]
                            if "gen_ms" in msg: world_state["gen_ms"] = msg["gen_ms"]
                            if "actual_steps" in msg: world_state["actual_steps"] = msg["actual_steps"]
                            if "resolution" in msg: world_state["resolution"] = msg["resolution"]
                            if "use_taesd" in msg: world_state["use_taesd"] = msg["use_taesd"]
                            if "use_color" in msg: world_state["use_color"] = msg["use_color"]
                            if "wm_radius" in msg: world_state["wm_radius"] = msg["wm_radius"]
                        now = time.time()
                        if now - last_sse_push > 0.20:
                            last_sse_push = now
                            broadcast_full_state()
        except Exception:
            time.sleep(0.5)
        finally:
            with diff_ctrl_lock:
                active_diff_ctrl_conn = None


def ipc_video_control_listener():
    global active_video_ctrl_conn
    last_sse_push = 0.0
    try:
        listener = Listener(('localhost', IPC_VIDEO_CONTROL_PORT), authkey=IPC_VIDEO_AUTHKEY)
    except Exception:
        return
    while True:
        try:
            conn = listener.accept()
            with video_ctrl_lock:
                active_video_ctrl_conn = conn
            with video_state_lock:
                video_state["connected"] = True
            broadcast_full_state()

            while True:
                msg = conn.recv()
                if isinstance(msg, dict):
                    cmd = msg.get("cmd")
                    if cmd == "sync_from_video_runner":
                        with video_state_lock:
                            video_state["connected"] = True
                            if "lore_file" in msg:
                                video_state["lore_file"] = str(msg["lore_file"] or "")
                            if isinstance(msg.get("sections"), dict):
                                video_state["sections"] = msg["sections"]
                            if isinstance(msg.get("agents"), list):
                                video_state["agents"] = msg["agents"]
                            if "is_shared_flat_lore" in msg:
                                video_state["is_shared_flat_lore"] = bool(msg["is_shared_flat_lore"])
                            for k in (
                                "monty_mode", "stochastic", "unassigned_stochastic", "wm_radius",
                                "hud_mode", "context_latents", "step_latents", "steps",
                                "cfg_scale", "eeg_wm_gain", "gamepad_wm_mix", "concept_bindings"
                            ):
                                if k in msg:
                                    video_state[k] = msg[k]
                            video_state["available_lores"] = discover_available_lore_files()
                        broadcast_full_state()
                    elif cmd == "video_telemetry":
                        with video_state_lock:
                            video_state["connected"] = True
                            video_state["fps"] = msg.get("fps", 0.0)
                            video_state["gen_ms"] = msg.get("gen_ms", 0.0)
                            video_state["rtf"] = msg.get("rtf", 1.0)
                            video_state["play_speed"] = msg.get("play_speed", 1.0)
                            video_state["feigenbaum_r"] = msg.get("feigenbaum_r", 3.72)
                            video_state["reaction_formula"] = msg.get("reaction_formula", "")
                            video_state["branch_scores"] = msg.get("branch_scores", {})
                            video_state["debug_tokens"] = msg.get("debug_tokens", "")
                            video_state["fpz_meta_charge"] = msg.get("fpz_meta_charge", 0.0)
                            video_state["afz_stage_progress"] = msg.get("afz_stage_progress", 0.0)
                            if isinstance(msg.get("sections"), dict):
                                video_state["sections"] = msg["sections"]
                            if isinstance(msg.get("agents"), list):
                                video_state["agents"] = msg["agents"]
                            if "is_shared_flat_lore" in msg:
                                video_state["is_shared_flat_lore"] = bool(msg["is_shared_flat_lore"])
                            for k in (
                                "monty_mode", "stochastic", "unassigned_stochastic", "wm_radius",
                                "eeg_wm_gain", "gamepad_wm_mix",
                                "hud_mode", "context_latents", "step_latents", "steps", "cfg_scale",
                                "active_region_mask", "region_gains", "active_concept_idx",
                                "active_concept_indices", "region_choice_probs", "concept_bindings"
                            ):
                                if k in msg:
                                    video_state[k] = msg[k]
                            video_state["geodesic_lock"] = video_state["wm_radius"]
                        with world_state_lock:
                            world_state["active_thought"] = msg.get("debug_tokens", "")
                            world_state["monty_loss"] = msg.get("monty_loss", 0.0)
                            world_state["persistence"] = msg.get("persistence", 0.0)
                            world_state["surprise"] = msg.get("surprise", 0.0)

                        now = time.time()
                        if now - last_sse_push > 0.20:
                            last_sse_push = now
                            broadcast_full_state()
        except Exception:
            time.sleep(0.5)
        finally:
            with video_ctrl_lock:
                active_video_ctrl_conn = None
            with video_state_lock:
                video_state["connected"] = False


def ipc_audio_receiver():
    global active_music_conn, session_wav_writer
    try:
        listener = Listener(('localhost', IPC_AUDIO_PORT), authkey=IPC_AUDIO_AUTHKEY)
    except Exception:
        return
    while True:
        try:
            conn = listener.accept()
            with music_conn_lock:
                active_music_conn = conn
                with music_state_lock:
                    if music_state["concepts"]:
                        active_music_conn.send({
                            'cmd': 'update_concepts',
                            'concepts': list(music_state["concepts"]),
                            'is_initial_sync': True
                        })
            while True:
                data = conn.recv()
                raw_bytes = None
                if isinstance(data, bytes):
                    raw_bytes = data
                elif isinstance(data, dict):
                    cmd = data.get('cmd')
                    if cmd == 'audio_chunk':
                        raw_bytes = data.get('pcm')
                        with music_state_lock:
                            music_state["rtf"] = round(float(data.get('rtf', 1.0)), 2)
                            music_state["play_speed"] = round(float(data.get('play_speed', 1.0)), 2)
                            music_state["actual_block"] = round(float(data.get('actual_block', 0.24)), 3)
                            if 'dyn_strength' in data:
                                music_state["dyn_strength"] = round(float(data['dyn_strength']), 2)
                    elif cmd == 'sync_from_runner':
                        runner_concepts = data.get('concepts', [])
                        with music_state_lock:
                            if runner_concepts and not music_state["concepts"]:
                                music_state["concepts"] = list(runner_concepts)
                            music_state["rtf"] = round(float(data.get('rtf', 1.0)), 2)
                        broadcast_full_state()

                if raw_bytes is not None:
                    flt = np.frombuffer(raw_bytes, dtype=np.float32)
                    pcm16_bytes = (np.clip(flt, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                    chunk_sec = len(flt) / float(SAMPLE_RATE)

                    with session_wav_lock:
                        if session_wav_writer is not None:
                            try:
                                session_wav_writer.writeframes(pcm16_bytes)
                            except Exception:
                                pass

                    max_q_chunks = 0
                    with audio_listeners_lock:
                        for q in list(audio_listeners):
                            try:
                                q.put_nowait(pcm16_bytes)
                            except queue.Full:
                                try:
                                    q.get_nowait()
                                    q.put_nowait(pcm16_bytes)
                                except Exception:
                                    pass
                            if q.qsize() > max_q_chunks:
                                max_q_chunks = q.qsize()

                    est_buf_sec = round(max_q_chunks * chunk_sec, 2)
                    with music_state_lock:
                        music_state["buffer_chunks"] = max_q_chunks
                        music_state["buffer_sec"] = est_buf_sec

                    send_music_ipc({
                        'cmd': 'gateway_buffer_stat',
                        'buffer_sec': est_buf_sec,
                        'buffer_chunks': max_q_chunks
                    })
                    broadcast_full_state()
        except Exception:
            time.sleep(0.5)
        finally:
            with music_conn_lock:
                active_music_conn = None


def load_initial_lore(lore_path):
    if lore_path and os.path.exists(lore_path):
        with open(lore_path, 'r', encoding='utf-8') as f:
            return [
                line.strip() for line in f
                if line.strip() and not line.startswith('#') and not (line.strip().startswith('[') and line.strip().endswith(']'))
            ]
    return []


def main():
    parser = argparse.ArgumentParser(description="NeuroCanvas Production Web & LSL Gateway")
    parser.add_argument('pos_port', nargs='?', type=int, default=None)
    parser.add_argument('--port', type=int, default=None)
    parser.add_argument('--cert', type=str, default=None)
    parser.add_argument('--key', type=str, default=None)
    parser.add_argument('--lore', type=str, default=None)
    parser.add_argument('--video-lore', type=str, default="configs/mode_03_semantic_maze_gm.json")
    parser.add_argument('--music-lore', type=str, default=None)
    args = parser.parse_args()

    port = args.port or args.pos_port or int(os.environ.get("HTTP_PORT", HTTP_PORT))

    raw_diff_lore  = args.lore if args.lore is not None else os.environ.get("LORE_PATH", "")
    raw_video_lore = args.video_lore if args.video_lore is not None else os.environ.get("VIDEO_LORE_PATH", "configs/mode_03_semantic_maze_gm.json")
    raw_music_lore = args.music_lore if args.music_lore is not None else os.environ.get("MUSIC_LORE_PATH", "")

    diff_lore_rel  = normalize_lore_relpath(raw_diff_lore)
    video_lore_rel = normalize_lore_relpath(raw_video_lore)

    initial_world_words = load_initial_lore(os.path.join(BASE_DIR, diff_lore_rel)) if diff_lore_rel else []
    initial_music_words = load_initial_lore(raw_music_lore)

    with world_state_lock:
        world_state["concepts"] = initial_world_words
    with music_state_lock:
        music_state["concepts"] = initial_music_words
    with video_state_lock:
        video_state["lore_file"] = video_lore_rel
        video_state["sections"] = parse_regional_lore_file(video_lore_rel)
        video_state["available_lores"] = discover_available_lore_files()

    threading.Thread(target=smooth_video_pacer_thread, daemon=True).start()
    threading.Thread(target=ipc_frame_receiver, daemon=True).start()
    threading.Thread(target=ipc_audio_receiver, daemon=True).start()
    threading.Thread(target=ipc_control_listener, daemon=True).start()
    threading.Thread(target=ipc_video_control_listener, daemon=True).start()

    server = ThreadedHTTPServer(('0.0.0.0', port), UnifiedCloudHandler)

    scheme = "http"
    if args.cert and args.key and os.path.exists(args.cert) and os.path.exists(args.key):
        try:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=args.cert, keyfile=args.key)
            server.socket = ctx.wrap_socket(server.socket, server_side=True)
            scheme = "https"
        except Exception:
            pass

    print(f"🚀 [GATEWAY] Веб-терминал: {scheme}://0.0.0.0:{port}/ (Video IPC:6007 | Diff IPC:6004 | Music IPC:6003)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

```

# docker-compose.all.yml
```docker-compose.all.yml
version: "3.9"

services:
  neuro-all:
    image: neuroidss/neuro_heterarchy_all:latest
    container_name: neuro_all_local
    working_dir: /app
    network_mode: host
    ipc: host
    shm_size: "4gb"
    environment:
      - HF_HOME=/workspace/hf_cache
      - PYTHONUNBUFFERED=1
    volumes:
      - ~/.cache/huggingface:/workspace/hf_cache
      - .:/app
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    command: >
      bash -c "
      mkdir -p /workspace/hf_cache /workspace/logs &&
      /opt/venv_musicgen/bin/python3 -u /app/musicgen_server.py --port 6005 --model facebook/musicgen-small --quiet-step &
      python3 -u /app/brain_server.py --mode lcm &
      python3 -u /app/web_cloud_gateway.py --port 8080 --cert /app/cert.pem --key /app/key.pem --music-lore /app/lore/music_lore_psy.txt --lore /app/lore/world_lore_psy.txt &
      sleep 3 &&
      python3 -u /app/neuro_heterarchy_diffusion.py --headless --mode lcm --lore /app/lore/world_lore_psy.txt &
      sleep 2 &&
      /opt/venv_musicgen/bin/python3 -u /app/neuro_heterarchy_musicgen.py --headless --lore /app/lore/music_lore_psy.txt --gateway-port 6003 &
      wait
      "

```

# neuro_heterarchy_core.py
```neuro_heterarchy_core.py
#!/usr/bin/env python3
"""
===================================================================================
NEURO-HETERARCHY CORE v137.0 (GPU ACCELERATED SATURATION & ZERO-POWER PHASES)
===================================================================================
- 16-КАНАЛЬНАЯ ДЕТЕКЦИЯ САТУРАЦИИ НА GPU: Вычисление за 1 мкс в тензорном ядре.
- NodeState защищен значениями по умолчанию: исключены любые TypeError при вызове.
- 100% сохранение диффузии: Ли-алгебра SO(3), матрица поз pose_matrix (3x3), disp_xyz.
- 89.5 Гц Рипплы Дики (iplv_human_ripple) для SVD-глубины и каузального порядка.
- 4 кинематические оси gamepad_axes (хорда намерения L, сагитта rx, темпоральный сдвиг ry).
- Горячее подключение и отключение LSL-потоков без перезапуска ядра.
===================================================================================
"""

import os
import time
import math
import ctypes
import re
import numpy as np
import multiprocessing as mp
from dataclasses import dataclass, field
import torch
from pylsl import StreamInlet, resolve_streams

try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

BUF_SIZE = 256
FFT_SLOW = 1024
NUM_CHANNELS = 16
NUM_MAX_DEVICES = 16
NUM_SLOTS = 32
NUM_FREQS = 32
NUM_PAIRS = 120
NUM_PAIRS_136 = 136
TWO_PI = 2.0 * math.pi
SCALE_28_120 = 28.0 / 120.0

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CANONICAL_ROLES = ["AFz", "Fpz", "F3", "F4", "FCz", "Pz", "Cz", "Oz"]

# Физические координаты сенсора FreeEEG16-alpha2 (26 мм)
COORDS_X = np.array([
    10.14,  7.43,  2.75,  2.72, -2.72, -2.75, -7.42, -10.14,
   -10.14, -7.43, -2.75, -2.72,  2.72,  2.75,  7.43,  10.14
], dtype=np.float32)

COORDS_Y = np.array([
    -2.72, -7.43, -4.77, -10.15,-10.14, -4.77, -7.42,  -2.73,
     2.72,  7.43,  4.76,  10.14, 10.15,  4.77,  7.42,   2.71
], dtype=np.float32)

REF_16_X = 5.50
REF_16_Y = 0.0
GND_16_X = -5.49
GND_16_Y = 0.0

I_IDX, J_IDX = np.triu_indices(NUM_CHANNELS, k=1)
DX_120 = (COORDS_X[J_IDX] - COORDS_X[I_IDX]).astype(np.float32)
DY_120 = (COORDS_Y[J_IDX] - COORDS_Y[I_IDX]).astype(np.float32)
TQ_MULT_120 = ((COORDS_X[I_IDX] * DY_120 - COORDS_Y[I_IDX] * DX_120) / 100.0).astype(np.float32)

DX_REF = (REF_16_X - COORDS_X).astype(np.float32)
DY_REF = (REF_16_Y - COORDS_Y).astype(np.float32)
DX_PAIR_136 = np.concatenate([DX_120, DX_REF]).astype(np.float32)
DY_PAIR_136 = np.concatenate([DY_120, DY_REF]).astype(np.float32)

DX_GPU_136 = torch.from_numpy(DX_PAIR_136 * 1.35).to(DEVICE)
DY_GPU_136 = torch.from_numpy(DY_PAIR_136 * 1.00).to(DEVICE)
I_GPU = torch.from_numpy(I_IDX).to(DEVICE, dtype=torch.long)
J_GPU = torch.from_numpy(J_IDX).to(DEVICE, dtype=torch.long)
DX_GPU_120 = torch.from_numpy(DX_120).to(DEVICE).view(1, NUM_PAIRS)
DY_GPU_120 = torch.from_numpy(DY_120).to(DEVICE).view(1, NUM_PAIRS)
TQ_GPU_120 = torch.from_numpy(TQ_MULT_120).to(DEVICE).view(1, NUM_PAIRS)

norm_dx = DX_120 / (np.linalg.norm(DX_120) + 1e-6)
norm_dy = DY_120 / (np.linalg.norm(DY_120) + 1e-6)
PROJ_BATCH_GPU = torch.from_numpy(np.stack([np.stack([norm_dx, norm_dy], axis=1) for _ in range(NUM_MAX_DEVICES)], axis=0)).to(DEVICE)

@dataclass
class Kinematics4D:
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0

UniversalGamepadAxes = Kinematics4D

@dataclass
class NodeState:
    device_id: int = 0
    name: str = ""
    source_id: str = ""
    sps: float = 250.0
    is_connected: bool = False
    phase_theta: float = 0.0
    phase_delta: float = 0.0
    beta_stability: float = 0.0
    beta_power: float = 0.0
    gamma_power: float = 0.0
    gating_ratio: float = 0.0
    torus_u: float = 0.0
    torus_v: float = 0.0
    disp_xyz: np.ndarray = None
    pose_matrix: np.ndarray = None
    kinematics: Kinematics4D = None
    traj_32: np.ndarray = None
    iplv_32: np.ndarray = None
    iplv_gamma: np.ndarray = None
    iplv_human_ripple: np.ndarray = None
    iplv_fast_ripple: np.ndarray = None
    vx: float = 0.0
    vy: float = 0.0
    tq: float = 0.0
    thrust: float = 0.0
    now_s0: np.ndarray = None
    future_sN: np.ndarray = None
    saturation_mask: list = None
    assigned_role: str = "AFz"
    assigned_user: str = "User1"

    def __post_init__(self):
        if self.kinematics is None: self.kinematics = Kinematics4D()
        if self.disp_xyz is None: self.disp_xyz = np.zeros(3, dtype=np.float64)
        if self.pose_matrix is None: self.pose_matrix = np.eye(3, dtype=np.float64)
        if self.traj_32 is None: self.traj_32 = np.zeros((NUM_SLOTS, 2), dtype=np.float64)
        if self.iplv_32 is None: self.iplv_32 = np.zeros((NUM_SLOTS, 120), dtype=np.float64)
        if self.iplv_gamma is None: self.iplv_gamma = np.zeros((NUM_SLOTS, 120), dtype=np.float64)
        if self.iplv_human_ripple is None: self.iplv_human_ripple = np.zeros((NUM_SLOTS, 120), dtype=np.float64)
        if self.iplv_fast_ripple is None: self.iplv_fast_ripple = np.zeros((NUM_SLOTS, 120), dtype=np.float64)
        if self.now_s0 is None: self.now_s0 = np.zeros(2, dtype=np.float64)
        if self.future_sN is None: self.future_sN = np.zeros(2, dtype=np.float64)
        if self.saturation_mask is None: self.saturation_mask = [False] * NUM_CHANNELS

    @property
    def gamepad_axes(self) -> Kinematics4D:
        return self.kinematics

@dataclass
class UniversalFrame:
    nodes: list[NodeState]
    theta_freq: float
    delta_freq: float
    theta_phase: float
    delta_phase: float
    is_real: bool
    num_live: int

MultimodalFrame = UniversalFrame

def make_lie_so3_generator(omega: float, axis=np.array([0.0, 0.0, 1.0], dtype=np.float32)):
    norm = np.linalg.norm(axis) + 1e-7
    kx, ky, kz = axis / norm
    M_skew = np.array([
        [ 0.0, -kz,   ky],
        [ kz,   0.0, -kx],
        [-ky,   kx,   0.0]
    ], dtype=np.float32) * float(omega)
    return torch.from_numpy(M_skew).to(DEVICE)

def parse_stream_identity(name: str):
    user_match = re.search(r'(User\d+|[A-Za-z]+)', name, re.IGNORECASE)
    role_match = re.search(r'(AFz|Fpz|FCz|F3|F4|Pz|Cz|Oz)', name, re.IGNORECASE)

    user = user_match.group(1).capitalize() if user_match and "FreeEEG" not in user_match.group(1) else None
    role = role_match.group(1).capitalize() if role_match else None
    role_map = {"Afz": "AFz", "Fpz": "Fpz", "Fcz": "FCz", "F3": "F3", "F4": "F4"}
    role = role_map.get(role, role)
    return user, role

class GPU_Daemon_Process(mp.Process):
    def __init__(self, shared_mem, gamma_max=100.0):
        super().__init__()
        self.daemon = True
        self.shm = shared_mem
        self.gamma_max = gamma_max

    def run(self):
        inlets = [None] * NUM_MAX_DEVICES
        stream_uids = [""] * NUM_MAX_DEVICES
        stream_names = [""] * NUM_MAX_DEVICES
        connected_uids = set()
        device_fs = [250.0] * NUM_MAX_DEVICES

        raw_buffers = np.zeros((NUM_MAX_DEVICES, NUM_CHANNELS, BUF_SIZE), dtype=np.float32)
        raw_buf_gpu = torch.zeros((NUM_MAX_DEVICES, NUM_CHANNELS, BUF_SIZE), device=DEVICE, dtype=torch.float32)

        base_fftfreq_256 = torch.fft.fftfreq(BUF_SIZE, d=1.0).to(DEVICE).view(1, 1, BUF_SIZE)
        base_rfftfreq_1024 = torch.fft.rfftfreq(FFT_SLOW, d=1.0).to(DEVICE).view(1, 1, 513)
        slot_angles = (-math.pi + (TWO_PI / NUM_SLOTS) * (torch.arange(NUM_SLOTS, device=DEVICE) + 0.5)).view(1, NUM_SLOTS, 1, 1)

        prev_beta_vecs = torch.zeros((NUM_MAX_DEVICES, 2), device=DEVICE)
        last_resolve_time = 0.0

        # Ссылки на Shared Memory
        sh_dev_th_phase   = np.frombuffer(self.shm['dev_th_phase'].get_obj(), dtype=np.float64)
        sh_dev_dl_phase   = np.frombuffer(self.shm['dev_dl_phase'].get_obj(), dtype=np.float64)
        sh_dev_sps        = np.frombuffer(self.shm['dev_sps'].get_obj(), dtype=np.float64)
        sh_beta_power     = np.frombuffer(self.shm['beta_power'].get_obj(), dtype=np.float64)
        sh_gamma_power    = np.frombuffer(self.shm['gamma_power'].get_obj(), dtype=np.float64)
        sh_gating_ratio   = np.frombuffer(self.shm['gating_ratio'].get_obj(), dtype=np.float64)
        sh_torus_coords   = np.frombuffer(self.shm['torus_coords'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, 2)
        sh_kinematics     = np.frombuffer(self.shm['kinematics'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, 4)
        sh_disp           = np.frombuffer(self.shm['disp'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, 3)
        sh_pose           = np.frombuffer(self.shm['pose'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, 9)
        sh_beta_stab      = np.frombuffer(self.shm['beta_stab'].get_obj(), dtype=np.float64)
        sh_iplv_32        = np.frombuffer(self.shm['iplv_32'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS, 120)
        sh_iplv_gamma     = np.frombuffer(self.shm['iplv_gamma'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS, 120)
        sh_iplv_h_ripple  = np.frombuffer(self.shm['iplv_h_ripple'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS, 120)
        sh_iplv_f_ripple  = np.frombuffer(self.shm['iplv_f_ripple'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS, 120)
        sh_vx             = np.frombuffer(self.shm['vx'].get_obj(), dtype=np.float64)
        sh_vy             = np.frombuffer(self.shm['vy'].get_obj(), dtype=np.float64)
        sh_tq             = np.frombuffer(self.shm['tq'].get_obj(), dtype=np.float64)
        sh_gx             = np.frombuffer(self.shm['gx'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS)
        sh_gy             = np.frombuffer(self.shm['gy'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS)
        sh_sat_16ch       = np.frombuffer(self.shm['sat_16ch'].get_obj(), dtype=ctypes.c_bool).reshape(NUM_MAX_DEVICES, NUM_CHANNELS)

        while self.shm['is_running'].value:
            now = time.time()

            if now - last_resolve_time > 1.0:
                last_resolve_time = now
                try:
                    streams = resolve_streams(wait_time=0.05)
                    live_uids = {s.source_id() for s in streams}

                    for slot_i in range(NUM_MAX_DEVICES):
                        if inlets[slot_i] is not None and stream_uids[slot_i] not in live_uids:
                            print(f"🔌 [HOT-PLUG] Стрим '{stream_names[slot_i]}' отключен. Слот {slot_i} освобожден.")
                            connected_uids.discard(stream_uids[slot_i])
                            inlets[slot_i] = None
                            stream_uids[slot_i] = ""
                            stream_names[slot_i] = ""

                    for s in streams:
                        s_uid = s.source_id()
                        s_name = s.name()
                        if s_uid in connected_uids or s.channel_count() != NUM_CHANNELS:
                            continue

                        target_slot = next((i for i, inl in enumerate(inlets) if inl is None), None)
                        if target_slot is not None:
                            try:
                                inlets[target_slot] = StreamInlet(s, max_buflen=1, max_chunklen=32, recover=True)
                                connected_uids.add(s_uid)
                                stream_uids[target_slot] = s_uid
                                stream_names[target_slot] = s_name
                                nom_sps = inlets[target_slot].info().nominal_srate()
                                device_fs[target_slot] = 500.0 if nom_sps > 350.0 else 250.0
                                sh_dev_sps[target_slot] = device_fs[target_slot]

                                u, r = parse_stream_identity(s_name)
                                self.shm[f'slot_name_{target_slot}'].value = s_name.encode('utf-8')[:32]
                                self.shm[f'slot_parsed_role_{target_slot}'].value = (r or "").encode('utf-8')[:16]
                                self.shm[f'slot_parsed_user_{target_slot}'].value = (u or "").encode('utf-8')[:16]

                                print(f"📡 [HOT-PLUG] Подключен '{s_name}' -> Слот {target_slot} (Role: {r or 'Auto'}, User: {u or 'Auto'})")
                            except Exception: pass
                except Exception: pass

            num_live = sum(1 for inl in inlets if inl is not None)
            is_real = (num_live > 0)
            self.shm['is_real'].value = is_real
            self.shm['num_live'].value = num_live

            if not is_real:
                time.sleep(0.01)
                continue

            max_n_pulled = 0
            pulled_counts = [0] * NUM_MAX_DEVICES

            for i in range(NUM_MAX_DEVICES):
                if inlets[i] is not None:
                    try:
                        chunk, _ = inlets[i].pull_chunk(timeout=0.0, max_samples=BUF_SIZE)
                        if chunk:
                            arr = np.array(chunk, dtype=np.float32).T
                            n = arr.shape[1]
                            pulled_counts[i] = n
                            if n > max_n_pulled: max_n_pulled = n
                            if n >= BUF_SIZE:
                                raw_buffers[i] = arr[:NUM_CHANNELS, -BUF_SIZE:]
                            else:
                                raw_buffers[i] = np.roll(raw_buffers[i], -n, axis=1)
                                raw_buffers[i][:, -n:] = arr[:NUM_CHANNELS, :]
                    except Exception:
                        connected_uids.discard(stream_uids[i])
                        inlets[i] = None

            if max_n_pulled == 0:
                time.sleep(0.001)
                continue

            raw_buf_gpu.copy_(torch.from_numpy(raw_buffers))
            first_active = next(i for i, inl in enumerate(inlets) if inl is not None)
            fs_tensor = torch.tensor(device_fs, device=DEVICE, dtype=torch.float32).view(NUM_MAX_DEVICES, 1, 1)

            with torch.inference_mode():
                # -------------------------------------------------------------
                # АППАРАТНАЯ ДЕТЕКЦИЯ САТУРАЦИИ 16 КАНАЛОВ НА GPU (МГНОВЕННО)
                # -------------------------------------------------------------
                sat_gpu = torch.any(torch.abs(raw_buf_gpu[:, :, -32:]) > 295000.0, dim=-1) # [NUM_MAX_DEVICES, 16]
                np.copyto(sh_sat_16ch, sat_gpu.cpu().numpy())

                freqs_dev = base_fftfreq_256 * fs_tensor
                centered = raw_buf_gpu - torch.mean(raw_buf_gpu, dim=2, keepdim=True)

                notch = torch.ones_like(freqs_dev)
                notch[(torch.abs(freqs_dev) >= 48.5) & (torch.abs(freqs_dev) <= 51.5)] = 0.0
                notch[(torch.abs(freqs_dev) >= 98.5) & (torch.abs(freqs_dev) <= 101.5)] = 0.0
                fft_clean = torch.fft.fft(centered, dim=-1) * notch

                fft_1024 = torch.fft.rfft(centered[first_active], n=FFT_SLOW, dim=-1)
                active_fs = device_fs[first_active]
                freqs_slow = (base_rfftfreq_1024[0, 0] * active_fs)

                dl_mask = (freqs_slow >= 0.5) & (freqs_slow <= 3.2)
                dl_pwr = torch.sum(torch.abs(fft_1024[:, dl_mask])**2, dim=0)
                total_dl = torch.sum(dl_pwr)
                raw_dl_hz = (torch.sum(dl_pwr * freqs_slow[dl_mask]) / total_dl).item() if total_dl > 1e-6 else 1.5
                inst_delta_freq = float(np.clip(raw_dl_hz, 0.5, 3.2))

                th_mask = (freqs_slow >= 3.8) & (freqs_slow <= 8.5)
                th_pwr = torch.sum(torch.abs(fft_1024[:, th_mask])**2, dim=0)
                total_th = torch.sum(th_pwr)
                raw_th_hz = (torch.sum(th_pwr * freqs_slow[th_mask]) / total_th).item() if total_th > 1e-6 else 6.0
                inst_theta_freq = float(np.clip(raw_th_hz, 3.5, 9.0))

                f_theta = (torch.exp(-0.5 * ((freqs_dev - 6.0) / 1.5)**2) * 2.0)
                f_theta[:, :, base_fftfreq_256[0, 0] < 0] = 0.0
                Z_theta = torch.fft.ifft(fft_clean * f_theta, dim=-1)
                P_theta = Z_theta / (torch.abs(Z_theta) + 1e-12)
                phi_theta_all = torch.angle(torch.mean(P_theta, dim=1))
                phi_theta_4d = phi_theta_all.unsqueeze(1).unsqueeze(1)

                f_delta = (torch.exp(-0.5 * ((freqs_dev - 1.5) / 0.6)**2) * 2.0)
                f_delta[:, :, base_fftfreq_256[0, 0] < 0] = 0.0
                Z_delta = torch.fft.ifft(fft_clean * f_delta, dim=-1)
                P_delta = Z_delta / (torch.abs(Z_delta) + 1e-12)
                phi_delta_all = torch.angle(torch.mean(P_delta, dim=1))

                self.shm['theta_phase'].value = float(phi_theta_all[first_active, -1].item())
                self.shm['delta_phase'].value = float(phi_delta_all[first_active, -1].item())
                self.shm['theta_freq'].value = inst_theta_freq
                self.shm['delta_freq'].value = inst_delta_freq

                # Бета-поток
                f_beta = (torch.exp(-0.5 * ((freqs_dev - 22.0) / 5.0)**2) * 2.0)
                f_beta[:, :, base_fftfreq_256[0, 0] < 0] = 0.0
                Z_beta = torch.fft.ifft(fft_clean * f_beta, dim=-1)
                P_beta = Z_beta / (torch.abs(Z_beta) + 1e-12)
                b_power = (torch.mean(torch.abs(torch.mean(P_beta, dim=1)), dim=-1)).cpu().numpy()

                cg_beta_120 = P_beta[:, I_GPU, :] * torch.conj(P_beta[:, J_GPU, :])
                iplv_beta_120 = torch.mean(torch.imag(cg_beta_120), dim=-1)
                P_ref = torch.mean(P_beta[:, [0, 1, 14, 15], :], dim=1, keepdim=True)
                iplv_beta_ref = torch.mean(torch.imag(P_beta * torch.conj(P_ref)), dim=-1)
                iplv_beta_136 = torch.cat([iplv_beta_120, iplv_beta_ref], dim=-1)

                vx_beta = torch.sum(iplv_beta_136 * DX_GPU_136, dim=-1) / float(NUM_PAIRS_136)
                vy_beta = torch.sum(iplv_beta_136 * DY_GPU_136, dim=-1) / float(NUM_PAIRS_136)
                cur_beta_vecs = torch.stack([vx_beta, vy_beta], dim=-1)
                beta_stabs = torch.clamp(torch.sum(cur_beta_vecs * prev_beta_vecs, dim=-1) / (torch.norm(cur_beta_vecs, dim=-1) * torch.norm(prev_beta_vecs, dim=-1) + 1e-6), -1.0, 1.0)
                prev_beta_vecs.copy_(cur_beta_vecs)

                vx_classic = torch.sum(iplv_beta_120 * DX_GPU_120, dim=-1) * (SCALE_28_120 * 15.0)
                vy_classic = torch.sum(iplv_beta_120 * DY_GPU_120, dim=-1) * (SCALE_28_120 * 15.0)
                tq_classic = torch.sum(iplv_beta_120 * TQ_GPU_120, dim=-1) * (SCALE_28_120 * 18.0)

                # Гамма и PAC-траектория
                fft_exp = fft_clean.unsqueeze(1)
                freqs_4d = freqs_dev.unsqueeze(1)
                p_diff = phi_theta_4d - slot_angles
                w = torch.exp(3.2 * torch.cos(p_diff))
                w = w / (torch.sum(w, dim=-1, keepdim=True) + 1e-6)

                gamma_centers = torch.linspace(30.0, self.gamma_max, NUM_SLOTS, device=DEVICE).view(1, NUM_SLOTS, 1, 1)
                gamma_filters = torch.exp(-0.5 * ((freqs_4d - gamma_centers) / 4.5)**2) * 2.0
                gamma_filters[:, :, :, base_fftfreq_256[0, 0] < 0] = 0.0
                Z_gamma = torch.fft.ifft(fft_exp * gamma_filters, dim=-1)
                P_gamma = Z_gamma / (torch.abs(Z_gamma) + 1e-12)
                cg_gamma_120 = P_gamma[:, :, I_GPU, :] * torch.conj(P_gamma[:, :, J_GPU, :])
                psi_field_120 = torch.sum(cg_gamma_120 * w, dim=-1)
                gamma_anchor_120 = torch.imag(psi_field_120 * torch.conj(psi_field_120[:, 0:1, :]))
                gamma_ci_120 = torch.imag(psi_field_120) / torch.sqrt(torch.clamp(1.0 - torch.real(psi_field_120)**2, min=1e-5))

                g_power = torch.mean(torch.abs(torch.mean(P_gamma, dim=2)), dim=(1, 2)).cpu().numpy()
                gating_ratios = g_power / (g_power + b_power + 1e-6)

                # 89.5 Гц Рипплы Дики
                h_rip_centers = torch.linspace(70.0, 100.0, NUM_SLOTS, device=DEVICE).view(1, NUM_SLOTS, 1, 1)
                h_rip_filt = torch.exp(-0.5 * ((freqs_4d - h_rip_centers) / 4.0)**2) * 2.0
                h_rip_filt[:, :, :, base_fftfreq_256[0, 0] < 0] = 0.0
                Z_rip = torch.fft.ifft(fft_exp * h_rip_filt, dim=-1)
                P_rip = Z_rip / (torch.abs(Z_rip) + 1e-12)
                cg_rip = P_rip[:, :, I_GPU, :] * torch.conj(P_rip[:, :, J_GPU, :])
                psi_rip = torch.sum(cg_rip * w, dim=-1)
                h_rip_120 = torch.imag(psi_rip) / torch.sqrt(torch.clamp(1.0 - torch.real(psi_rip)**2, min=1e-5))

                # 100-200 Гц Быстрые рипплы
                f_rip_centers = torch.linspace(100.0, 200.0, NUM_SLOTS, device=DEVICE).view(1, NUM_SLOTS, 1, 1)
                f_rip_filt = torch.exp(-0.5 * ((freqs_4d - f_rip_centers) / 7.0)**2) * 2.0
                f_rip_filt[:, :, :, base_fftfreq_256[0, 0] < 0] = 0.0
                Z_frip = torch.fft.ifft(fft_exp * f_rip_filt, dim=-1)
                P_frip = Z_frip / (torch.abs(Z_frip) + 1e-12)
                cg_frip = P_frip[:, :, I_GPU, :] * torch.conj(P_frip[:, :, J_GPU, :])
                psi_frip = torch.sum(cg_frip * w, dim=-1)
                f_rip_120 = torch.imag(psi_frip) / torch.sqrt(torch.clamp(1.0 - torch.real(psi_frip)**2, min=1e-5))

                M_skew = make_lie_so3_generator(omega=TWO_PI * inst_theta_freq)
                v_gx = torch.sum(gamma_anchor_120[:, 31] * DX_GPU_120, dim=-1) / 120.0
                v_gy = torch.sum(gamma_anchor_120[:, 31] * DY_GPU_120, dim=-1) / 120.0
                g_vecs = torch.stack([v_gx, v_gy, v_gx * 0.3], dim=-1)

                dt_per_dev = torch.tensor(pulled_counts, device=DEVICE, dtype=torch.float32).view(NUM_MAX_DEVICES, 1) / fs_tensor.view(NUM_MAX_DEVICES, 1)
                disp_all = torch.matmul(g_vecs, M_skew.T) * dt_per_dev * 0.05

                u1 = disp_all / (torch.norm(disp_all, dim=-1, keepdim=True) + 1e-6)
                up_ref = torch.tensor([0.0, 0.0, 1.0], device=DEVICE).view(1, 3).expand(NUM_MAX_DEVICES, 3)
                u2 = torch.cross(u1, up_ref, dim=-1)
                u2 = u2 / (torch.norm(u2, dim=-1, keepdim=True) + 1e-6)
                u3 = torch.cross(u1, u2, dim=-1)
                pose_matrices = torch.stack([u1, u2, u3], dim=1)

                traj_2d = torch.bmm(gamma_anchor_120, PROJ_BATCH_GPU) * 8.0
                base_x, base_y = traj_2d[:, 0, 0], traj_2d[:, 0, 1]
                end_x, end_y = traj_2d[:, -1, 0] - base_x, traj_2d[:, -1, 1] - base_y
                d_len = torch.hypot(end_x, end_y) + 1e-6
                lx_gpu = torch.where(d_len > 1.0, end_x / d_len, end_x)
                ly_gpu = torch.where(d_len > 1.0, end_y / d_len, end_y)

                sagitta_sum = torch.zeros(NUM_MAX_DEVICES, device=DEVICE)
                for k in range(1, NUM_SLOTS - 1):
                    px_k = traj_2d[:, k, 0] - base_x
                    py_k = traj_2d[:, k, 1] - base_y
                    sagitta_sum += (end_x * py_k - end_y * px_k)
                rx_gpu = torch.clamp(sagitta_sum / (d_len * 16.0), -1.0, 1.0)

                mid_idx = NUM_SLOTS // 2
                mid_x = traj_2d[:, mid_idx, 0] - base_x
                mid_y = traj_2d[:, mid_idx, 1] - base_y
                len_past = torch.hypot(mid_x, mid_y)
                len_future = torch.hypot(end_x - mid_x, end_y - mid_y)
                ry_gpu = (len_future - len_past) / (len_future + len_past + 1e-6)

                kinematics_gpu = torch.stack([lx_gpu, -ly_gpu, rx_gpu, ry_gpu], dim=-1)

                traj_cpu = traj_2d.cpu().numpy()
                np.copyto(sh_vx, vx_classic.cpu().numpy())
                np.copyto(sh_vy, vy_classic.cpu().numpy())
                np.copyto(sh_tq, tq_classic.cpu().numpy())
                np.copyto(sh_gx, traj_cpu[:, :, 0])
                np.copyto(sh_gy, traj_cpu[:, :, 1])
                np.copyto(sh_disp, disp_all.cpu().numpy())
                np.copyto(sh_pose, pose_matrices.contiguous().view(NUM_MAX_DEVICES, 9).cpu().numpy())
                np.copyto(sh_iplv_32, gamma_anchor_120.cpu().numpy())
                np.copyto(sh_iplv_gamma, gamma_ci_120.cpu().numpy())
                np.copyto(sh_iplv_h_ripple, h_rip_120.cpu().numpy())
                np.copyto(sh_iplv_f_ripple, f_rip_120.cpu().numpy())
                np.copyto(sh_beta_power, b_power)
                np.copyto(sh_gamma_power, g_power)
                np.copyto(sh_gating_ratio, gating_ratios)
                np.copyto(sh_kinematics, kinematics_gpu.cpu().numpy())
                np.copyto(sh_torus_coords, np.stack([(phi_theta_all[:, -1] + math.pi).cpu().numpy(), (phi_delta_all[:, -1] + math.pi).cpu().numpy()], axis=-1))
                np.copyto(sh_beta_stab, beta_stabs.cpu().numpy())
                np.copyto(sh_dev_th_phase, phi_theta_all[:, -1].cpu().numpy())
                np.copyto(sh_dev_dl_phase, phi_delta_all[:, -1].cpu().numpy())

class HeterarchicalBrainEngine:
    def __init__(self, gamma_max: float = 65.0):
        self.gamma_max = gamma_max
        self.shm = {
            'is_running': mp.Value(ctypes.c_bool, True),
            'is_real': mp.Value(ctypes.c_bool, False),
            'num_live': mp.Value('i', 0),
            'theta_sync': mp.Value('d', 0.8),
            'theta_freq': mp.Value('d', 6.0),
            'delta_freq': mp.Value('d', 1.5),
            'theta_phase': mp.Value('d', 0.0),
            'delta_phase': mp.Value('d', 0.0),
            'dev_th_phase': mp.Array('d', NUM_MAX_DEVICES),
            'dev_dl_phase': mp.Array('d', NUM_MAX_DEVICES),
            'dev_sps': mp.Array('d', [250.0] * NUM_MAX_DEVICES),
            'beta_power': mp.Array('d', NUM_MAX_DEVICES),
            'gamma_power': mp.Array('d', NUM_MAX_DEVICES),
            'gating_ratio': mp.Array('d', NUM_MAX_DEVICES),
            'torus_coords': mp.Array('d', NUM_MAX_DEVICES * 2),
            'kinematics': mp.Array('d', NUM_MAX_DEVICES * 4),
            'disp': mp.Array('d', NUM_MAX_DEVICES * 3),
            'pose': mp.Array('d', NUM_MAX_DEVICES * 9),
            'beta_stab': mp.Array('d', NUM_MAX_DEVICES),
            'iplv_32': mp.Array('d', NUM_MAX_DEVICES * NUM_SLOTS * 120),
            'iplv_gamma': mp.Array('d', NUM_MAX_DEVICES * NUM_SLOTS * 120),
            'iplv_h_ripple': mp.Array('d', NUM_MAX_DEVICES * NUM_SLOTS * 120),
            'iplv_f_ripple': mp.Array('d', NUM_MAX_DEVICES * NUM_SLOTS * 120),
            'vx': mp.Array('d', NUM_MAX_DEVICES),
            'vy': mp.Array('d', NUM_MAX_DEVICES),
            'tq': mp.Array('d', NUM_MAX_DEVICES),
            'gx': mp.Array('d', NUM_MAX_DEVICES * NUM_SLOTS),
            'gy': mp.Array('d', NUM_MAX_DEVICES * NUM_SLOTS),
            'sat_16ch': mp.Array(ctypes.c_bool, NUM_MAX_DEVICES * NUM_CHANNELS)
        }
        for i in range(NUM_MAX_DEVICES):
            self.shm[f'slot_name_{i}'] = mp.Array('c', 32)
            self.shm[f'slot_parsed_role_{i}'] = mp.Array('c', 16)
            self.shm[f'slot_parsed_user_{i}'] = mp.Array('c', 16)

        self._dev_th_phase   = np.frombuffer(self.shm['dev_th_phase'].get_obj(), dtype=np.float64)
        self._dev_dl_phase   = np.frombuffer(self.shm['dev_dl_phase'].get_obj(), dtype=np.float64)
        self._dev_sps        = np.frombuffer(self.shm['dev_sps'].get_obj(), dtype=np.float64)
        self._beta_power     = np.frombuffer(self.shm['beta_power'].get_obj(), dtype=np.float64)
        self._gamma_power    = np.frombuffer(self.shm['gamma_power'].get_obj(), dtype=np.float64)
        self._gating_ratio   = np.frombuffer(self.shm['gating_ratio'].get_obj(), dtype=np.float64)
        self._torus_coords   = np.frombuffer(self.shm['torus_coords'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, 2)
        self._kinematics     = np.frombuffer(self.shm['kinematics'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, 4)
        self._disp           = np.frombuffer(self.shm['disp'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, 3)
        self._pose           = np.frombuffer(self.shm['pose'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, 3, 3)
        self._beta_stab      = np.frombuffer(self.shm['beta_stab'].get_obj(), dtype=np.float64)
        self._iplv_32        = np.frombuffer(self.shm['iplv_32'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS, 120)
        self._iplv_gamma     = np.frombuffer(self.shm['iplv_gamma'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS, 120)
        self._iplv_h_ripple  = np.frombuffer(self.shm['iplv_h_ripple'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS, 120)
        self._iplv_f_ripple  = np.frombuffer(self.shm['iplv_f_ripple'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS, 120)
        self._vx             = np.frombuffer(self.shm['vx'].get_obj(), dtype=np.float64)
        self._vy             = np.frombuffer(self.shm['vy'].get_obj(), dtype=np.float64)
        self._tq             = np.frombuffer(self.shm['tq'].get_obj(), dtype=np.float64)
        self._gx             = np.frombuffer(self.shm['gx'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS)
        self._gy             = np.frombuffer(self.shm['gy'].get_obj(), dtype=np.float64).reshape(NUM_MAX_DEVICES, NUM_SLOTS)
        self._sat_16ch       = np.frombuffer(self.shm['sat_16ch'].get_obj(), dtype=ctypes.c_bool).reshape(NUM_MAX_DEVICES, NUM_CHANNELS)

        self.process = GPU_Daemon_Process(self.shm, gamma_max=self.gamma_max)

    def start(self): self.process.start()
    def stop(self):
        self.shm['is_running'].value = False
        self.process.join(timeout=1.0)

    def get_frame(self, user_role_overrides: dict = None) -> UniversalFrame:
        num_live = self.shm['num_live'].value
        nodes = []
        for i in range(num_live):
            raw_name = self.shm[f'slot_name_{i}'].value.decode('utf-8', errors='ignore').strip()
            parsed_role = self.shm[f'slot_parsed_role_{i}'].value.decode('utf-8', errors='ignore').strip()
            parsed_user = self.shm[f'slot_parsed_user_{i}'].value.decode('utf-8', errors='ignore').strip()

            override = (user_role_overrides or {}).get(i, {})
            final_user = override.get('user') or (parsed_user if parsed_user else "User1")
            final_role = override.get('role') or (parsed_role if parsed_role else CANONICAL_ROLES[i % len(CANONICAL_ROLES)])

            traj = np.stack([self._gx[i], self._gy[i]], axis=-1)
            vx_val, vy_val = float(self._vx[i]), float(self._vy[i])
            tc = self._torus_coords[i]
            k = self._kinematics[i]
            kin = Kinematics4D(lx=float(k[0]), ly=float(k[1]), rx=float(k[2]), ry=float(k[3]))

            nodes.append(NodeState(
                device_id=i,
                name=raw_name or f"Dev_{i}",
                source_id=f"Slot_{i}",
                sps=float(self._dev_sps[i]),
                is_connected=True,
                phase_theta=float(self._dev_th_phase[i]),
                phase_delta=float(self._dev_dl_phase[i]),
                beta_stability=float(self._beta_stab[i]),
                beta_power=float(self._beta_power[i]),
                gamma_power=float(self._gamma_power[i]),
                gating_ratio=float(self._gating_ratio[i]),
                torus_u=float(tc[0]),
                torus_v=float(tc[1]),
                disp_xyz=self._disp[i].copy(),
                pose_matrix=self._pose[i].copy(),
                kinematics=kin,
                traj_32=traj,
                iplv_32=self._iplv_32[i].copy(),
                iplv_gamma=self._iplv_gamma[i].copy(),
                iplv_human_ripple=self._iplv_h_ripple[i].copy(),
                iplv_fast_ripple=self._iplv_f_ripple[i].copy(),
                vx=vx_val,
                vy=vy_val,
                tq=float(self._tq[i]),
                thrust=math.hypot(vx_val, vy_val),
                now_s0=traj[0].copy(),
                future_sN=traj[-1].copy(),
                saturation_mask=list(self._sat_16ch[i]),
                assigned_role=final_role,
                assigned_user=final_user
            ))

        return UniversalFrame(
            nodes=nodes,
            theta_freq=self.shm['theta_freq'].value,
            delta_freq=self.shm['delta_freq'].value,
            theta_phase=self.shm['theta_phase'].value,
            delta_phase=self.shm['delta_phase'].value,
            is_real=self.shm['is_real'].value,
            num_live=num_live
        )


```

# direct_ble_to_lsl.sh
```direct_ble_to_lsl.sh
source venv/bin/activate

#export all_proxy=""

#python direct_ble_to_lsl.py --gain 16
python direct_ble_to_lsl.py --gain 32
#python direct_ble_to_lsl.py --gain 32 --sps 500 --dc 0
#python direct_ble_to_lsl.py --gain 16 --sps 500


```

# requirements_diffusion.txt
```requirements_diffusion.txt
--extra-index-url https://download.pytorch.org/whl/cu121
torch>=2.1.0
numpy>=1.24.0
pylsl>=1.16.0
diffusers>=0.25.0
transformers>=4.36.0
accelerate>=0.25.0
opencv-python-headless>=4.8.0
pygame>=2.5.0
pillow>=10.0.0
requests

```

# video_world_server.py
```video_world_server.py
#!/usr/bin/env python3
"""
video_world_server.py — Бессмертный сервер весов LTX-Video (порт 6006, 0.9.8-Distilled + Base 0.9.0)
С авто-свопом T5 <-> VAE, предкэшированием Content+EOS многообразия T5-XXL, LoRA и поддержкой video_coords.
"""

from __future__ import annotations
import argparse
import gc
import multiprocessing as mp
from multiprocessing.connection import Listener
import os
import time
import traceback
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
mp.current_process().authkey = b"video_world"

from neuro_ltx_backend import LTXModelBackend, T5_MANIFOLD_KEYS


class VideoWorldWeightsServer:
    def __init__(self, quant_mode="nf4", vae_tile_min_px=512, allow_t5_offload=True, model_variant="distilled", lora_path="", lora_scale=1.0):
        print("=" * 80)
        print(f"🚀 [VIDEO-WORLD-SERVER] Загрузка LTX-Video (model={model_variant}, quant={quant_mode}, lora={lora_path or 'none'})...")
        t0 = time.perf_counter()
        self.allow_t5_offload = bool(allow_t5_offload)
        self.backend = LTXModelBackend(
            quant_mode=quant_mode, vae_tile_min_px=vae_tile_min_px,
            allow_t5_offload=self.allow_t5_offload, model_variant=model_variant,
            lora_path=lora_path, lora_scale=lora_scale,
        )
        self.device, self.dtype = self.backend.device, self.backend.dtype
        self.prompt_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.backend.get_t5_output_manifold(max_rank=128)
        print(f"✅ [VIDEO-WORLD-SERVER] Готов за {time.perf_counter() - t0:.1f}с!")
        print("=" * 80)

    def _to_device_tensor(self, x, dtype=None) -> torch.Tensor:
        t = x.to(device=self.device) if isinstance(x, torch.Tensor) else torch.from_numpy(x).to(device=self.device)
        return t.to(dtype=dtype) if dtype is not None else t

    @staticmethod
    def _to_cpu_np(t: torch.Tensor):
        return t.detach().to(torch.float16).cpu().numpy() if t.dtype == torch.bfloat16 else t.detach().cpu().numpy()

    @torch.no_grad()
    def handle_ping(self) -> dict:
        sched_cfg = dict(self.backend.scheduler.config)
        return {
            "status": "ok",
            "mode": "video_world_weights_rpc",
            "quant": self.backend.quant_mode,
            "lora_path": self.backend.lora_path,
            "is_distilled": bool(self.backend.is_distilled),
            "spatial_ratio": int(self.backend.spatial_ratio),
            "temporal_ratio": int(self.backend.temporal_ratio),
            "in_channels": int(self.backend.transformer.config.in_channels),
            "patch_size": int(getattr(self.backend.transformer.config, "patch_size", 1)),
            "patch_size_t": int(getattr(self.backend.transformer.config, "patch_size_t", 1)),
            "base_image_seq_len": int(sched_cfg.get("base_image_seq_len", 256)),
            "max_image_seq_len": int(sched_cfg.get("max_image_seq_len", 4096)),
            "base_shift": float(sched_cfg.get("base_shift", 0.5)),
            "max_shift": float(sched_cfg.get("max_shift", 1.15)),
        }

    @torch.no_grad()
    def handle_get_t5_manifold(self, msg: dict) -> dict:
        max_rank = int(msg.get("max_rank", 128))
        try:
            m = self.backend.get_t5_output_manifold(max_rank=max_rank)
        except torch.cuda.OutOfMemoryError:
            self.backend._move_vae_to_cpu()
            gc.collect()
            torch.cuda.empty_cache()
            m = self.backend.get_t5_output_manifold(max_rank=max_rank)
        resp = {"status": "ok"}
        for k in T5_MANIFOLD_KEYS:
            if k in m:
                resp[k] = (
                    m[k].detach().to(torch.float16).cpu().numpy()
                    if k in ("V", "V_content")
                    else m[k].detach().float().cpu().numpy()
                )
        return resp

    @torch.no_grad()
    def handle_encode_semantics(self, msg: dict) -> dict:
        text, max_len = str(msg.get("text", "")), int(msg.get("max_len", 128))
        key = (text, max_len)
        if key not in self.prompt_cache:
            if len(self.prompt_cache) > 1024:
                self.prompt_cache.clear()
            try:
                emb, msk = self.backend.encode_semantics(text, max_len=max_len)
            except torch.cuda.OutOfMemoryError:
                self.backend._move_vae_to_cpu()
                gc.collect()
                torch.cuda.empty_cache()
                emb, msk = self.backend.encode_semantics(text, max_len=max_len)
            self.prompt_cache[key] = (emb.detach().float().cpu(), msk.detach().cpu())
        emb_cpu, msk_cpu = self.prompt_cache[key]
        return {"status": "ok", "embeds": emb_cpu.numpy(), "mask": msk_cpu.numpy()}

    @torch.no_grad()
    def handle_transformer_forward(self, msg: dict) -> dict:
        self.backend.prepare_for_video_generation()
        vc_raw = msg.get("video_coords", None)
        vc_t = self._to_device_tensor(vc_raw, dtype=torch.float32) if vc_raw is not None else None
        kw = dict(
            hidden_states=self._to_device_tensor(msg["hidden_states"], dtype=self.dtype),
            encoder_hidden_states=self._to_device_tensor(msg["encoder_hidden_states"], dtype=self.dtype),
            timestep=self._to_device_tensor(msg["timestep"], dtype=torch.float32),
            encoder_attention_mask=self._to_device_tensor(msg["encoder_attention_mask"], dtype=torch.bool),
            num_frames=int(msg["num_frames"]),
            height=int(msg["height"]),
            width=int(msg["width"]),
            rope_interpolation_scale=tuple(float(x) for x in msg["rope_interpolation_scale"]),
            video_coords=vc_t,
            return_dict=False,
        )
        try:
            out = self.backend.transformer(**kw)[0]
        except torch.cuda.OutOfMemoryError:
            if self.allow_t5_offload:
                self.backend.offload_t5_to_cpu(force=True)
            gc.collect()
            torch.cuda.empty_cache()
            out = self.backend.transformer(**kw)[0]
        return {"status": "ok", "sample": self._to_cpu_np(out)}

    @torch.no_grad()
    def handle_encode_frame(self, msg: dict) -> dict:
        self.backend.prepare_for_video_generation()
        lat_5d = self.backend.encode_frame_to_latent(msg["frame_rgb"])
        return {"status": "ok", "latent_5d": lat_5d.detach().to(torch.float16).cpu().numpy()}

    @torch.no_grad()
    def handle_encode_frames(self, msg: dict) -> dict:
        self.backend.prepare_for_video_generation()
        lat_5d = self.backend.encode_frames_to_latent(msg["frames_rgb"])
        return {"status": "ok", "latent_5d": lat_5d.detach().to(torch.float16).cpu().numpy()}

    @torch.no_grad()
    def handle_decode_latents(self, msg: dict) -> dict:
        self.backend.prepare_for_video_generation()
        latents_5d = self._to_device_tensor(msg["latents_5d"], dtype=torch.float32)
        gen = torch.Generator(device=self.device).manual_seed(int(msg.get("seed", 42)))
        kw = dict(
            decode_t=float(msg.get("decode_t", 0.0)),
            decode_noise_scale=float(msg.get("decode_noise_scale", 0.0)),
            last_frame_fix=bool(msg.get("last_frame_fix", False)),
        )
        try:
            frames = self.backend.decode_latents_chunk(latents_5d, generator=gen, **kw)
        except torch.cuda.OutOfMemoryError:
            if self.allow_t5_offload:
                self.backend.offload_t5_to_cpu(force=True)
            if hasattr(self.backend.vae, "enable_tiling"):
                self.backend.vae.enable_tiling(
                    tile_sample_min_height=256,
                    tile_sample_min_width=256,
                    tile_sample_stride_height=192,
                    tile_sample_stride_width=192,
                )
            gc.collect()
            torch.cuda.empty_cache()
            frames = self.backend.decode_latents_chunk(latents_5d, generator=gen, **kw)
        return {"status": "ok", "frames": frames}


def main():
    parser = argparse.ArgumentParser(description="Immortal LTX-Video World Weights Server")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--model", type=str, default="distilled", choices=["distilled", "base"])
    parser.add_argument("--quant", type=str, default="nf4", choices=["fp8", "int8", "nf4", "bf16", "auto"])
    parser.add_argument("--lora-path", type=str, default="")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--vae-tile-min", type=int, default=512)
    parser.add_argument("--allow-t5-offload", action="store_true", default=True)
    parser.add_argument("--keep-t5-resident", action="store_true", default=False)
    args = parser.parse_args()

    allow_offload = False if args.keep_t5_resident else bool(args.allow_t5_offload)
    server = VideoWorldWeightsServer(
        quant_mode=args.quant, vae_tile_min_px=args.vae_tile_min, allow_t5_offload=allow_offload,
        model_variant=args.model, lora_path=args.lora_path, lora_scale=args.lora_scale,
    )
    listener = Listener(("localhost", args.port), authkey=b"video_world")
    print(f"🟢 [VIDEO-WORLD-SERVER] Слушаю localhost:{args.port}...")

    decode_count = 0
    while True:
        try:
            conn = listener.accept()
            while True:
                try:
                    msg = conn.recv()
                except (EOFError, ConnectionResetError, BrokenPipeError):
                    break
                if not isinstance(msg, dict):
                    continue
                cmd = msg.get("cmd")
                try:
                    if cmd == "ping": conn.send(server.handle_ping())
                    elif cmd == "get_t5_manifold": conn.send(server.handle_get_t5_manifold(msg))
                    elif cmd == "encode_semantics": conn.send(server.handle_encode_semantics(msg))
                    elif cmd == "evict_t5_to_cpu": conn.send({"status": "ok", "vram_gb": server.backend.offload_t5_to_cpu(force=False)})
                    elif cmd == "transformer_forward": conn.send(server.handle_transformer_forward(msg))
                    elif cmd == "encode_frame": conn.send(server.handle_encode_frame(msg))
                    elif cmd == "encode_frames": conn.send(server.handle_encode_frames(msg))
                    elif cmd == "decode_latents":
                        conn.send(server.handle_decode_latents(msg))
                        decode_count += 1
                        if decode_count % 8 == 0:
                            torch.cuda.empty_cache()
                    elif cmd == "clear_cache":
                        server.prompt_cache.clear()
                        gc.collect()
                        torch.cuda.empty_cache()
                        conn.send({"status": "ok"})
                    else:
                        conn.send({"status": "error", "error": f"Unknown cmd: {cmd}"})
                except (EOFError, ConnectionResetError, BrokenPipeError):
                    break
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"⚠️ [VIDEO-WORLD-SERVER ERROR]: {e}")
            traceback.print_exc()
            time.sleep(0.2)


if __name__ == "__main__":
    main()

```

# neuro_ltx_backend.py
```neuro_ltx_backend.py
#!/usr/bin/env python3
"""
neuro_ltx_backend.py — Аппаратный бэкенд LTX-Video (0.9.8-2B-Distilled + Base 0.9.0)
С слиянием LoRA до NF4, авто-свопом T5 <-> VAE, Content+EOS многообразием T5-XXL и video_coords RPC.
"""

from __future__ import annotations
import gc
import os
from pathlib import Path
import sys
import threading
import numpy as np
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    except Exception:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
for p in [CURRENT_DIR, CURRENT_DIR / "src", CURRENT_DIR.parent / "src"]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from neuro_heterarchy_core import DEVICE
except ImportError:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from neuro_t5_manifold import extract_t5_content_and_eos_manifold, T5_MANIFOLD_KEYS

MODEL_REPO = "Lightricks/LTX-Video"
DISTILLED_CKPT_FILENAME = "ltxv-2b-0.9.8-distilled.safetensors"
DISTILLED_SIGMAS_8 = [1.0000, 0.9937, 0.9875, 0.9812, 0.9750, 0.9094, 0.7250, 0.4219]

BASE_CACHE_DIR = (
    Path("/workspace/hf_cache")
    if Path("/workspace/hf_cache").exists()
    else Path(os.path.expanduser("~/.cache/huggingface"))
)
QUANT_T5_DIR = BASE_CACHE_DIR / "neuro_quant_cache" / "t5_xxl_4bit"


def is_saved_t5_valid(d: Path) -> bool:
    if not d.exists() or not (d / "config.json").exists():
        return False
    return any(
        (d / f).exists()
        for f in ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
    )


def calculate_shift(image_seq_len: int, base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.15) -> float:
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    return float(image_seq_len * m + (base_shift - m * base_seq_len))


def build_distilled_sigmas(steps: int) -> list[float]:
    s = max(2, min(len(DISTILLED_SIGMAS_8), int(steps)))
    if s == len(DISTILLED_SIGMAS_8):
        return list(DISTILLED_SIGMAS_8)
    return [float(v) for v in np.interp(np.linspace(0.0, 1.0, s), np.linspace(0.0, 1.0, len(DISTILLED_SIGMAS_8)), DISTILLED_SIGMAS_8)]


def rescale_noise_cfg(noise_cfg: torch.Tensor, noise_pred_text: torch.Tensor, guidance_rescale: float = 0.7) -> torch.Tensor:
    if guidance_rescale <= 0.0:
        return noise_cfg
    std_text = noise_pred_text.std(dim=list(range(1, noise_pred_text.ndim)), keepdim=True)
    std_cfg = noise_cfg.std(dim=list(range(1, noise_cfg.ndim)), keepdim=True).clamp(min=1e-6)
    return guidance_rescale * (noise_cfg * (std_text / std_cfg)) + (1.0 - guidance_rescale) * noise_cfg


@torch.no_grad()
def apply_optional_lora_before_quant(transformer: torch.nn.Module, lora_path: str = "", lora_scale: float = 1.0) -> torch.nn.Module:
    clean_p = str(lora_path or "").strip()
    if not clean_p:
        return transformer
    p = Path(clean_p)
    if not p.exists():
        print(f"⚠️ [LTX LORA] Путь не найден: {clean_p}", flush=True)
        return transformer
    scale_f = float(lora_scale)
    if p.is_dir() and (p / "adapter_config.json").exists():
        from peft import PeftModel
        print(f"🧩 [LTX LORA] Слияние PEFT LoRA: {p} (scale={scale_f:.2f})...", flush=True)
        transformer = PeftModel.from_pretrained(transformer, str(p))
        if abs(scale_f - 1.0) > 1e-4:
            for mod in transformer.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k_s in list(mod.scaling.keys()):
                        mod.scaling[k_s] = mod.scaling[k_s] * scale_f
        transformer = transformer.merge_and_unload()
        gc.collect()
        print("✅ [LTX LORA] PEFT LoRA сфьюжен в 3D-DiT!", flush=True)
        return transformer
    if p.is_file() and hasattr(transformer, "load_lora_adapter"):
        transformer.load_lora_adapter(str(p.parent), weight_name=p.name, adapter_name="world_lora")
        if hasattr(transformer, "fuse_lora"):
            transformer.fuse_lora(lora_scale=scale_f)
        if hasattr(transformer, "unload_lora"):
            transformer.unload_lora()
        gc.collect()
    return transformer


@torch.no_grad()
def quantize_model_inplace_bnb(model: torch.nn.Module, quant_mode: str, compute_dtype: torch.dtype, device: torch.device) -> int:
    import bitsandbytes as bnb
    q_count = 0

    def _replace(parent: torch.nn.Module):
        nonlocal q_count
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear) and child.in_features >= 512 and child.out_features >= 512:
                has_bias = child.bias is not None
                if quant_mode == "int8":
                    q_lin = bnb.nn.Linear8bitLt(child.in_features, child.out_features, bias=has_bias, has_fp16_weights=False, threshold=6.0)
                    q_lin.weight = bnb.nn.Int8Params(child.weight.data.to("cpu", dtype=torch.float16), requires_grad=False, has_fp16_weights=False)
                else:
                    q_lin = bnb.nn.Linear4bit(child.in_features, child.out_features, bias=has_bias, compute_dtype=compute_dtype, compress_statistics=True, quant_type="nf4")
                    q_lin.weight = bnb.nn.Params4bit(child.weight.data.to("cpu"), requires_grad=False, compress_statistics=True, quant_type="nf4")
                if has_bias:
                    q_lin.bias = torch.nn.Parameter(child.bias.data.to(device=device, dtype=compute_dtype), requires_grad=False)
                q_lin.to(device)
                setattr(parent, name, q_lin)
                del child
                q_count += 1
            else:
                _replace(child)

    _replace(model)
    for mod in model.modules():
        if isinstance(mod, (bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)):
            continue
        for _, p in mod.named_parameters(recurse=False):
            if p is not None and p.device != device:
                p.data = p.data.to(device=device)
        for b_name, b in list(mod.named_buffers(recurse=False)):
            if b is not None and b.device != device:
                mod.register_buffer(b_name, b.to(device=device))
    gc.collect()
    torch.cuda.empty_cache()
    return q_count


class LTXModelBackend:
    def __init__(self, device=None, quant_mode="fp8", vae_tile_min_px=512, allow_t5_offload=False, model_variant="distilled", lora_path="", lora_scale=1.0):
        from diffusers import AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler, LTXPipeline, LTXVideoTransformer3DModel
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer, BitsAndBytesConfig, T5EncoderModel

        self.device = device or DEVICE
        self.quant_mode = str(quant_mode).lower().strip()
        self.allow_t5_offload = bool(allow_t5_offload)
        self.model_variant = str(model_variant).lower().strip()
        self.lora_path = str(lora_path or "").strip()
        self.lora_scale = float(lora_scale)
        self.is_distilled = self.model_variant in ("distilled", "0.9.8", "0.9.8-distilled")
        self.dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

        vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
        high_vram = (vram_gb > 22.0) and (self.quant_mode == "auto")
        if self.quant_mode == "auto":
            self.quant_mode = "bf16" if high_vram else "fp8"

        if high_vram:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, subfolder="tokenizer")
            self.text_encoder = T5EncoderModel.from_pretrained(MODEL_REPO, subfolder="text_encoder", torch_dtype=self.dtype, device_map="cuda", low_cpu_mem_usage=True)
        elif is_saved_t5_valid(QUANT_T5_DIR):
            self.tokenizer = AutoTokenizer.from_pretrained(str(QUANT_T5_DIR))
            self.text_encoder = T5EncoderModel.from_pretrained(str(QUANT_T5_DIR), torch_dtype=self.dtype, device_map="cuda", low_cpu_mem_usage=True, attn_implementation="eager")
        else:
            bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=self.dtype, bnb_4bit_use_double_quant=True)
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, subfolder="tokenizer")
            self.text_encoder = T5EncoderModel.from_pretrained(MODEL_REPO, subfolder="text_encoder", quantization_config=bnb_cfg, torch_dtype=self.dtype, device_map="cuda", low_cpu_mem_usage=True, attn_implementation="eager")
            QUANT_T5_DIR.mkdir(parents=True, exist_ok=True)
            self.text_encoder.save_pretrained(str(QUANT_T5_DIR))
            self.tokenizer.save_pretrained(str(QUANT_T5_DIR))

        self.text_encoder.eval()
        self.t5_offloaded, self.vae_on_gpu = False, False

        if self.is_distilled:
            ckpt_path = hf_hub_download(repo_id=MODEL_REPO, filename=DISTILLED_CKPT_FILENAME)
            transformer = LTXVideoTransformer3DModel.from_single_file(ckpt_path, torch_dtype=self.dtype)
        else:
            transformer = LTXVideoTransformer3DModel.from_pretrained(MODEL_REPO, subfolder="transformer", torch_dtype=self.dtype, low_cpu_mem_usage=True)

        if self.lora_path:
            transformer = apply_optional_lora_before_quant(transformer, self.lora_path, self.lora_scale)

        if self.quant_mode in ("int8", "nf4", "4bit"):
            n_q = quantize_model_inplace_bnb(transformer, self.quant_mode, self.dtype, self.device)
            print(f"⚡ [LTX {self.quant_mode.upper()}] Квантовано {n_q} слоёв на CUDA!", flush=True)
        else:
            if self.quant_mode in ("fp8", "8bit") and hasattr(transformer, "enable_layerwise_casting"):
                transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=self.dtype)
            transformer.to(self.device)

        if self.is_distilled:
            vae = AutoencoderKLLTXVideo.from_single_file(ckpt_path, torch_dtype=self.dtype)
            sched = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=False, shift=1.0, shift_terminal=None)
            self.pipe = LTXPipeline(scheduler=sched, vae=vae, text_encoder=None, tokenizer=None, transformer=transformer)
        else:
            self.pipe = LTXPipeline.from_pretrained(MODEL_REPO, text_encoder=None, tokenizer=None, transformer=transformer, torch_dtype=self.dtype)
            self.pipe.scheduler.config.shift_terminal = None

        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.transformer.eval()
        self.pipe.vae.eval()
        if self.allow_t5_offload:
            self.pipe.vae.to("cpu")
            self.vae_on_gpu = False
        else:
            self.pipe.vae.to(self.device)
            self.vae_on_gpu = True

        tile_min = max(512, int(vae_tile_min_px)) if vram_gb > 10.0 else max(256, int(vae_tile_min_px))
        if hasattr(self.pipe.vae, "enable_tiling"):
            self.pipe.vae.enable_tiling(
                tile_sample_min_height=tile_min,
                tile_sample_min_width=tile_min,
                tile_sample_stride_height=max(192, tile_min - 64),
                tile_sample_stride_width=max(192, tile_min - 64),
            )
        if hasattr(self.pipe.vae, "enable_slicing"):
            self.pipe.vae.enable_slicing()

        self._local_prompt_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._t5_manifold_cache: dict[int, dict[str, torch.Tensor]] = {}
        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def _move_vae_to_cpu(self):
        if self.vae_on_gpu:
            self.pipe.vae.to("cpu")
            self.vae_on_gpu = False
            gc.collect()
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _move_vae_to_gpu(self):
        if not self.vae_on_gpu:
            self.pipe.vae.to(self.device)
            self.vae_on_gpu = True

    @torch.no_grad()
    def offload_t5_to_cpu(self, force: bool = False) -> float:
        if not self.allow_t5_offload and not force:
            return torch.cuda.memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
        if self.text_encoder is not None and not self.t5_offloaded:
            del self.text_encoder
            self.text_encoder = None
            self.t5_offloaded = True
            gc.collect()
            torch.cuda.empty_cache()
        self._move_vae_to_gpu()
        return torch.cuda.memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0

    @torch.no_grad()
    def prepare_for_video_generation(self):
        if self.allow_t5_offload and self.text_encoder is not None:
            self.offload_t5_to_cpu(force=False)
        elif not self.vae_on_gpu:
            self._move_vae_to_gpu()

    @torch.no_grad()
    def _ensure_t5_loaded(self):
        if self.text_encoder is None:
            from transformers import T5EncoderModel
            if self.allow_t5_offload:
                self._move_vae_to_cpu()
            self.text_encoder = T5EncoderModel.from_pretrained(
                str(QUANT_T5_DIR), torch_dtype=self.dtype, device_map="cuda",
                low_cpu_mem_usage=True, attn_implementation="eager",
            ).eval()
            self.t5_offloaded = False
            gc.collect()
            torch.cuda.empty_cache()

    @property
    def transformer(self): return self.pipe.transformer
    @property
    def vae(self): return self.pipe.vae
    @property
    def scheduler(self): return self.pipe.scheduler
    @property
    def spatial_ratio(self) -> int: return int(self.pipe.vae_spatial_compression_ratio)
    @property
    def temporal_ratio(self) -> int: return int(self.pipe.vae_temporal_compression_ratio)

    @torch.no_grad()
    def get_t5_output_manifold(self, max_rank: int = 128, num_attractors: int = 0) -> dict[str, torch.Tensor]:
        r_req = int(max_rank)
        if r_req in self._t5_manifold_cache:
            return self._t5_manifold_cache[r_req]
        cache_file = QUANT_T5_DIR / f"t5_content_eos_manifold_{r_req}x4096.pt"
        if not cache_file.exists():
            self._ensure_t5_loaded()
        out = extract_t5_content_and_eos_manifold(self.tokenizer, self.text_encoder, QUANT_T5_DIR, self.device, max_rank=r_req)
        self._t5_manifold_cache[r_req] = out
        return out

    @torch.no_grad()
    def encode_semantics(self, text: str, max_len: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
        key = (str(text), int(max_len))
        if key not in self._local_prompt_cache:
            if len(self._local_prompt_cache) > 1024:
                self._local_prompt_cache.clear()
            self._ensure_t5_loaded()
            inputs = self.tokenizer([text], padding="max_length", max_length=max_len, truncation=True, add_special_tokens=True, return_tensors="pt")
            ids, mask = inputs.input_ids.to(self.device), inputs.attention_mask.bool().to(self.device)
            self._local_prompt_cache[key] = (self.text_encoder(ids, attention_mask=mask)[0].to(self.dtype), mask)
        return self._local_prompt_cache[key]

    @torch.no_grad()
    def set_scheduler_timesteps(self, steps: int, video_seq_len: int):
        if self.is_distilled:
            self.scheduler.set_timesteps(sigmas=build_distilled_sigmas(steps), device=self.device)
            return self.scheduler.timesteps
        sigmas = np.linspace(1.0, min(0.10, 1.0 / max(2, steps)), steps).tolist()
        mu = calculate_shift(
            video_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        self.scheduler.set_timesteps(sigmas=sigmas, device=self.device, mu=mu)
        return self.scheduler.timesteps

    @torch.no_grad()
    def encode_frames_to_latent(self, frames_rgb) -> torch.Tensor:
        self.prepare_for_video_generation()
        arr = np.stack(frames_rgb, axis=0) if isinstance(frames_rgb, list) else (frames_rgb[None, ...] if frames_rgb.ndim == 3 else frames_rgb)
        tsf = int(self.temporal_ratio)
        arr = arr[-(((arr.shape[0] - 1) // tsf) * tsf + 1) :]
        vid_t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.uint8)).to(device=self.device, dtype=torch.float32).permute(3, 0, 1, 2).unsqueeze(0)
        enc_out = self.vae.encode((vid_t / 127.5 - 1.0).to(dtype=self.vae.dtype))
        raw_lat = enc_out.latent_dist.mode() if hasattr(enc_out, "latent_dist") else enc_out.latents
        return self.pipe._normalize_latents(raw_lat.float(), self.vae.latents_mean, self.vae.latents_std, self.vae.config.scaling_factor).to(dtype=torch.float32)

    @torch.no_grad()
    def encode_frame_to_latent(self, frame_rgb: np.ndarray) -> torch.Tensor:
        return self.encode_frames_to_latent([frame_rgb])

    @torch.no_grad()
    def decode_latents_chunk(self, latents_5d: torch.Tensor, generator=None, decode_t=0.0, decode_noise_scale=0.0, last_frame_fix=False) -> list[np.ndarray]:
        self.prepare_for_video_generation()
        denorm = self.pipe._denormalize_latents(
            latents_5d.to(dtype=torch.float32), self.vae.latents_mean, self.vae.latents_std, self.vae.config.scaling_factor
        ).to(dtype=self.vae.dtype)
        tsf = int(self.temporal_ratio)
        if last_frame_fix:
            denorm = torch.cat([denorm, denorm[:, :, -1:].contiguous()], dim=2)
        if getattr(self.vae.config, "timestep_conditioning", False):
            t_tensor = torch.tensor([float(decode_t)], device=self.device, dtype=denorm.dtype)
            if decode_noise_scale > 0.0:
                denorm = (1.0 - float(decode_noise_scale)) * denorm + float(decode_noise_scale) * torch.randn(
                    denorm.shape, generator=generator, device=self.device, dtype=denorm.dtype
                )
        else:
            t_tensor = None
        decoded = self.vae.decode(denorm, t_tensor, return_dict=False)[0]
        if last_frame_fix and decoded.shape[2] > tsf:
            decoded = decoded[:, :, :-tsf, :, :]
        post = self.pipe.video_processor.postprocess_video(decoded, output_type="pt")
        frames_uint8 = (post[0].permute(0, 2, 3, 1).float().clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
        return [frames_uint8[i] for i in range(frames_uint8.shape[0])]


class _TransformerConfigProxy:
    def __init__(self, in_channels: int = 128):
        self.in_channels = in_channels


class _RemoteTransformerProxy:
    def __init__(self, conn, device, dtype, in_channels=128, rpc_lock=None):
        self.conn, self.device, self.dtype = conn, device, dtype
        self.config = _TransformerConfigProxy(in_channels=in_channels)
        self._rpc_lock = rpc_lock or threading.RLock()

    @torch.no_grad()
    def __call__(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep,
        encoder_attention_mask,
        num_frames,
        height,
        width,
        rope_interpolation_scale,
        video_coords=None,
        return_dict=False,
    ):
        payload = {
            "cmd": "transformer_forward",
            "hidden_states": hidden_states.detach().to(torch.float16).cpu().numpy(),
            "encoder_hidden_states": encoder_hidden_states.detach().to(torch.float16).cpu().numpy(),
            "timestep": timestep.detach().float().cpu().numpy(),
            "encoder_attention_mask": encoder_attention_mask.detach().cpu().numpy(),
            "num_frames": int(num_frames), "height": int(height), "width": int(width),
            "rope_interpolation_scale": tuple(float(x) for x in rope_interpolation_scale),
            "video_coords": video_coords.detach().float().cpu().numpy() if video_coords is not None else None,
        }
        with self._rpc_lock:
            self.conn.send(payload)
            resp = self.conn.recv()
        if not isinstance(resp, dict) or resp.get("status") != "ok":
            raise RuntimeError(f"Remote transformer error: {resp}")
        return (torch.from_numpy(resp["sample"]).to(device=self.device, dtype=self.dtype),)


class _LocalLatentPackerPipe:
    @staticmethod
    def _pack_latents(latents: torch.Tensor, patch_size=1, patch_size_t=1) -> torch.Tensor:
        b, _, f, h, w = latents.shape
        return latents.reshape(b, -1, f // patch_size_t, patch_size_t, h // patch_size, patch_size, w // patch_size, patch_size).permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4, 7).flatten(1, 3)

    @staticmethod
    def _unpack_latents(latents: torch.Tensor, num_frames, height, width, patch_size=1, patch_size_t=1) -> torch.Tensor:
        return latents.reshape(latents.size(0), num_frames, height, width, -1, patch_size_t, patch_size, patch_size).permute(0, 4, 1, 5, 2, 6, 3, 7).flatten(6, 7).flatten(4, 5).flatten(2, 3)


class RemoteLTXModelBackend:
    def __init__(self, conn, ping_info: dict, device=None):
        from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
        self.conn = conn
        self._rpc_lock = threading.RLock()
        self.device = device or DEVICE
        self.dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        self._spatial_ratio = int(ping_info.get("spatial_ratio", 32))
        self._temporal_ratio = int(ping_info.get("temporal_ratio", 8))
        self.is_distilled = bool(ping_info.get("is_distilled", False))
        self.lora_path = str(ping_info.get("lora_path", "") or "")
        self.pipe = _LocalLatentPackerPipe()
        self.transformer = _RemoteTransformerProxy(conn, self.device, self.dtype, int(ping_info.get("in_channels", 128)), self._rpc_lock)
        self.scheduler = (
            FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=False, shift=1.0, shift_terminal=None)
            if self.is_distilled
            else FlowMatchEulerDiscreteScheduler(
                use_dynamic_shifting=True,
                base_image_seq_len=int(ping_info.get("base_image_seq_len", 256)),
                max_image_seq_len=int(ping_info.get("max_image_seq_len", 4096)),
                base_shift=float(ping_info.get("base_shift", 0.5)),
                max_shift=float(ping_info.get("max_shift", 1.15)),
                shift_terminal=None,
            )
        )
        self._local_prompt_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._t5_manifold_cache: dict[int, dict[str, torch.Tensor]] = {}
        self._decode_call_idx = 0

    def _rpc(self, payload: dict) -> dict:
        with self._rpc_lock:
            self.conn.send(payload)
            return self.conn.recv()

    @property
    def spatial_ratio(self) -> int: return self._spatial_ratio
    @property
    def temporal_ratio(self) -> int: return self._temporal_ratio

    def offload_t5_to_cpu(self) -> float:
        try:
            return float(self._rpc({"cmd": "evict_t5_to_cpu"}).get("vram_gb", 0.0))
        except Exception:
            return 0.0

    @torch.no_grad()
    def get_t5_output_manifold(self, max_rank: int = 128, num_attractors: int = 0) -> dict[str, torch.Tensor]:
        r_req = int(max_rank)
        if r_req in self._t5_manifold_cache:
            return self._t5_manifold_cache[r_req]
        cache_file = QUANT_T5_DIR / f"t5_content_eos_manifold_{r_req}x4096.pt"
        if cache_file.exists():
            raw = torch.load(str(cache_file), map_location="cpu")
            if isinstance(raw, dict) and "V" in raw and "V_content" in raw:
                out = {k: (v if isinstance(v, torch.Tensor) else torch.tensor(v)).to(device=self.device, dtype=torch.float32) for k, v in raw.items()}
                self._t5_manifold_cache[r_req] = out
                return out
        resp = self._rpc({"cmd": "get_t5_manifold", "max_rank": r_req})
        if resp.get("status") != "ok":
            raise RuntimeError(f"Remote get_t5_manifold error: {resp.get('error')}")
        out = {k: torch.from_numpy(resp[k]).to(device=self.device, dtype=torch.float32) for k in T5_MANIFOLD_KEYS if k in resp}
        self._t5_manifold_cache[r_req] = out
        return out

    @torch.no_grad()
    def encode_semantics(self, text: str, max_len: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
        key = (str(text), int(max_len))
        if key not in self._local_prompt_cache:
            if len(self._local_prompt_cache) > 1024:
                self._local_prompt_cache.clear()
            resp = self._rpc({"cmd": "encode_semantics", "text": str(text), "max_len": int(max_len)})
            if resp.get("status") != "ok":
                raise RuntimeError(f"Remote encode_semantics error: {resp.get('error')}")
            self._local_prompt_cache[key] = (
                torch.from_numpy(resp["embeds"]).to(device=self.device, dtype=self.dtype),
                torch.from_numpy(resp["mask"]).to(device=self.device, dtype=torch.bool),
            )
        return self._local_prompt_cache[key]

    @torch.no_grad()
    def set_scheduler_timesteps(self, steps: int, video_seq_len: int):
        if self.is_distilled:
            self.scheduler.set_timesteps(sigmas=build_distilled_sigmas(steps), device=self.device)
            return self.scheduler.timesteps
        sigmas = np.linspace(1.0, min(0.10, 1.0 / max(2, steps)), steps).tolist()
        mu = calculate_shift(
            video_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        self.scheduler.set_timesteps(sigmas=sigmas, device=self.device, mu=mu)
        return self.scheduler.timesteps

    @torch.no_grad()
    def encode_frames_to_latent(self, frames_rgb) -> torch.Tensor:
        arr = np.stack(frames_rgb, axis=0) if isinstance(frames_rgb, list) else (frames_rgb[None, ...] if frames_rgb.ndim == 3 else frames_rgb)
        if arr.shape[0] == 1:
            return self.encode_frame_to_latent(arr[0])
        resp = self._rpc({"cmd": "encode_frames", "frames_rgb": np.ascontiguousarray(arr, dtype=np.uint8)})
        return torch.from_numpy(resp["latent_5d"]).to(device=self.device, dtype=torch.float32) if resp.get("status") == "ok" else self.encode_frame_to_latent(arr[-1])

    @torch.no_grad()
    def encode_frame_to_latent(self, frame_rgb: np.ndarray) -> torch.Tensor:
        resp = self._rpc({"cmd": "encode_frame", "frame_rgb": np.ascontiguousarray(frame_rgb, dtype=np.uint8)})
        if resp.get("status") != "ok":
            raise RuntimeError(f"Remote encode_frame error: {resp.get('error')}")
        return torch.from_numpy(resp["latent_5d"]).to(device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def decode_latents_chunk(self, latents_5d, generator=None, decode_t=0.0, decode_noise_scale=0.0, last_frame_fix=False):
        self._decode_call_idx += 1
        resp = self._rpc({
            "cmd": "decode_latents",
            "latents_5d": latents_5d.detach().to(torch.float16).cpu().numpy(),
            "seed": 42 + self._decode_call_idx,
            "decode_t": float(decode_t),
            "decode_noise_scale": float(decode_noise_scale),
            "last_frame_fix": bool(last_frame_fix),
        })
        if resp.get("status") != "ok":
            raise RuntimeError(f"Remote decode_latents error: {resp.get('error')}")
        return resp["frames"]

```

# docker-compose.musicgen.yml
```docker-compose.musicgen.yml
version: "3.9"

services:
  neuro-all:
    image: neuroidss/neuro_heterarchy_musicgen:latest
    container_name: neuro_musicgen_local
    working_dir: /app
    network_mode: host
    ipc: host
    shm_size: "4gb"
    environment:
      - HF_HOME=/workspace/hf_cache
      - PYTHONUNBUFFERED=1
    volumes:
      - ~/.cache/huggingface:/workspace/hf_cache
      - .:/app
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    command: >
      bash -c "
      mkdir -p /workspace/hf_cache /workspace/logs &&
      python3 -u /app/musicgen_server.py --port 6005 --model facebook/musicgen-small --quiet-step &
      python3 -u /app/web_cloud_gateway.py --port 8080 --cert /app/cert.pem --key /app/key.pem --music-lore /app/lore/music_lore_psy.txt &
      sleep 3 &&
      python3 -u /app/neuro_heterarchy_musicgen.py --headless --mode semantic --gateway-port 6003 --lore /app/lore/music_lore_psy.txt --monty-mode off --unassigned-stochastic 0 --stochastic 0 --wm-radius 0.8 &
      wait
      "

```

# README.md
```README.md
# 🧠 NeuroCanvas × TBP.Monty

### 100% VRAM-Resident Neocortical Heterarchy BCI, Zero-Reduction 96,000-D Working Memory CUDA-IPC Bus, Continuous Causal Phase-Coherence Demodulator ($ci\text{PLV} \in [-1, +1]$), 89.5 Hz Ripple Causal DAGs, and Bounded Geodesic Multi-Modal World Generation

[![DOI:10.1038/s41562-024-02047-8](https://img.shields.io/badge/DOI-10.1038%2Fs41562--024--02047--8-blue.svg)](https://doi.org/10.1038/s41562-024-02047-8)
[![DOI:10.1016/j.neuron.2024.07.024](https://img.shields.io/badge/DOI-10.1016%2Fj.neuron.2024.07.024-red.svg)](https://doi.org/10.1016/j.neuron.2024.07.024)
[![DOI:10.1073/pnas.2107797119](https://img.shields.io/badge/DOI-10.1073%2Fpnas.2107797119-green.svg)](https://doi.org/10.1073/pnas.2107797119)
[![DOI:10.1016/j.neuron.2018.09.023](https://img.shields.io/badge/DOI-10.1016%2Fj.neuron.2018.09.023-purple.svg)](https://doi.org/10.1016/j.neuron.2018.09.023)
[![DOI:10.1016/j.neuron.2014.03.013](https://img.shields.io/badge/DOI-10.1016%2Fj.neuron.2014.03.013-orange.svg)](https://doi.org/10.1016/j.neuron.2014.03.013)
[![DOI:10.1038/nature08573](https://img.shields.io/badge/DOI-10.1038%2Fnature08573-blue.svg)](https://doi.org/10.1038/nature08573)
[![arXiv:2507.05888](https://img.shields.io/badge/arXiv-2507.05888-b31b1b.svg)](https://arxiv.org/abs/2507.05888)
[![arXiv:2511.15065](https://img.shields.io/badge/arXiv-2511.15065-yellow.svg)](https://arxiv.org/abs/2511.15065)
[![arXiv:2501.00103](https://img.shields.io/badge/arXiv-2501.00103-ff69b4.svg)](https://arxiv.org/abs/2501.00103)
[![DOI:10.1088/1741-2552/aacfe4](https://img.shields.io/badge/DOI-10.1088%2F1741--2552%2Faacfe4-yellow.svg)](https://doi.org/10.1088/1741-2552/aacfe4)
[![DOI:10.1038/nn.4186](https://img.shields.io/badge/DOI-10.1038%2Fnn.4186-teal.svg)](https://doi.org/10.1038/nn.4186)
[![DOI:10.3389/fnins.2022.1009878](https://img.shields.io/badge/DOI-10.3389%2Ffnins.2022.1009878-brightgreen.svg)](https://doi.org/10.3389/fnins.2022.1009878)

---

## 🚀 1-Click Cloud Deployment (RunPod Hub Templates)

Deploy your private, isolated GPU studio directly inside RunPod with **zero external proxies, zero API key sharing, and native HTTPS (`:8080`)**:

| Template Name | Docker Image | Modalities Included | 1-Click Launch Link |
| :--- | :--- | :--- | :--- |
| **`neuro_heterarchy_all`** | `neuroidss/neuro_heterarchy_all:latest` | **Unified Vision + MusicGen** (Shared VRAM Working Memory Bus) | [**🚀 Launch All-in-One**](https://console.runpod.io/hub/template/lwrm1qmm9z?ref=2n2ruooc) |
| **`neuro_heterarchy_video`** | `neuroidss/neuro_heterarchy_video:latest` | **Video World Transformer** (LTX-Video / Wan 3D-DiT Reasoning) | [**🎬 Launch Video World**](https://console.runpod.io/hub/template/tcmwh5826v?ref=2n2ruooc) |
| **`neuro_heterarchy_diffusion`** | `neuroidss/neuro_heterarchy_diffusion:latest` | **Vision Only** (LCM / SD-Turbo / SDXL-Turbo) | [**🎨 Launch Diffusion**](https://console.runpod.io/hub/template/tcmwh5826v?ref=2n2ruooc) |
| **`neuro_heterarchy_musicgen`** | `neuroidss/neuro_heterarchy_musicgen:latest` | **MusicGen Only** (32 kHz Continuous Stream) | [**🎵 Launch MusicGen**](https://console.runpod.io/hub/template/6nara33osx?ref=2n2ruooc) |

---

## 📑 Table of Contents
1. [System Paradigm: Zero Dimensionality Reduction & Pure 96,000-D Embedding-Space Control](#1-system-paradigm-zero-dimensionality-reduction--pure-96000-d-embedding-space-control)
2. [Modular Amodal Architecture](#2-modular-amodal-architecture)
3. [Hardware LSL Data Plane vs. Dynamic Cortical Control Plane (Multi-Board uHD EEG)](#3-hardware-lsl-data-plane-vs-dynamic-cortical-control-plane-multi-board-uhd-eeg)
4. [Mathematical Foundations: Continuous Causal Demodulation & Bounded Geodesic Cones](#4-mathematical-foundations-continuous-causal-demodulation--bounded-geodesic-cones)
5. [Dual Stochasticity (`--stochastic` vs. `--unassigned-stochastic`), Concept Radius (`--wm-radius`) & Monty Modes](#5-dual-stochasticity---stochastic-vs---unassigned-stochastic-concept-radius---wm-radius--monty-modes)
6. [Multi-Modal Generative Engines (3D-DiT Video World, 2D Diffusion, Zero-Seam MusicGen)](#6-multi-modal-generative-engines-3d-dit-video-world-2d-diffusion-zero-seam-musicgen)
7. [Strict Aconceptual & Lore-Agnostic Engine Policy](#7-strict-aconceptual--lore-agnostic-engine-policy)
8. [CLI & Deployment Guide](#8-cli--deployment-guide)
9. [Comprehensive Scientific Bibliography & DOIs](#9-comprehensive-scientific-bibliography--dois)

---

## 1. System Paradigm: Zero Dimensionality Reduction & Pure 96,000-D Embedding-Space Control

Conventional Brain-Computer Interfaces (BCIs) collapse high-dimensional cortical activity into low-dimensional 1D/2D cursor axes, discrete classification labels, or flat token lists. Conversely, conventional generative AI relies on static text prompts or unguided random noise.

**NeuroCanvas × TBP.Monty** enforces a strict **Zero Dimensionality Reduction Policy** and **Pure Embedding-Space Steering** across the entire signal chain — with **zero hardcoded words/prompts in the engine and zero compression into discrete token indices**:

```
 ═════════════════════════════════════════════════════════════════════════════
        NEUROCANVAS: ZERO-REDUCTION 96,000-D GENERATIVE NEURO-DRIVE
 ═════════════════════════════════════════════════════════════════════════════

  [HUMAN CORTEX: N × 26mm FreeEEG16-alpha2 uHD GRIDS (120 DIPOLES/BOARD @ 250/500 Hz)]
                         │
                         ▼ (Persistent Hardware LSL Data Plane: FreeEEG_<ID>)
  ┌────────────────────────────────────────────────────────────────────────┐
  │ 1. DIRECT GPU SPECTRAL FRONTEND (neuro_spectral_frontend.py)           │
  │ • Apodized Tukey-Hann Window + Continuous Analytic Demodulation        │
  │ • Volume-Conduction-Free Corrected Imaginary PLV: ciPLV ∈ [-1.0, +1.0] │
  │ • 32 Stationary Causal Time-Frequency Micro-Windows (Zero Carrier Wave)│
  │ • 5 Equal Regions: Fpz (BA10), AFz (dmPFC), F3 (L-PFC), F4 (R-PFC), FCz│
  │   + Native Sensorimotor/Visual Extensions: Pz, Cz, Oz, UNASSIGNED      │
  │ • 5 Rhythms: Delta, Theta, Beta, Gamma, 89.5 Hz Dickey Ripples         │
  │ • Full-Rank Working Memory Field: [5 × 5 × 32 × 120] = 96,000 Modes    │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │
  ┌───────────────────────────────────▼────────────────────────────────────┐
  │ 2. HARDWARE VRAM BUS & BOUNDED GEODESIC OPERATOR (neuro_vram_bus.py)   │
  │ • Zero-Copy Native CUDA IPC (_share_cuda_ / 318,576 floats in VRAM)    │
  │ • QR-Orthonormalized Tangent Subspace Projection over [K × L × D]      │
  │ • Invariant [BOS] Coordinate Anchor + Bounded Concept Cone (wm_radius) │
  │ • Monty Mode Toggle: off (Pure WM) | missing_only (Operator) | full    │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │
       ┌──────────────────────────────┼──────────────────────────────┐
       ▼                              ▼                              ▼
  ┌────────────────────────┐  ┌────────────────────────┐  ┌────────────────────────┐
  │ 3. 3D-DiT VIDEO WORLD  │  │ 4. 2D DIFFUSION ENGINE │  │ 5. MUSICGEN 32 kHz     │
  │ (video_world_server.py)│  │ (brain_server.py)      │  │ (musicgen_server.py)   │
  │ • 5 Equal Slices in    │  │ • [1 × 77 × 768] CLIP  │  │ • [1 × 64 × 768] T5 +  │
  │   [1 × 128 × 4096] T5  │  │   + 3-Angle Euler-Hopf │  │   96,000-D -> [4 × 32  │
  │ • VRAM Denoising VAE   │  │   S^3 Latent Rotation  │  │   × 50] Codebook Drive │
  │   + AdaIN Stabilization│  │                        │  │                        │
  └────────────────────────┘  └────────────────────────┘  └────────────────────────┘
 ═════════════════════════════════════════════════════════════════════════════
```

* **Zero `.mean()` Collapse Across the 96,000-D Working Memory Tensor:** Each cortical region holds $5\text{ bands} \times 32\text{ causal time-frequency slots} \times 120\text{ dipoles} = 19,200$ independent modes ($96,000$ modes across all 5 regions). The system subtracts the running baseline ($\Delta\mathbf{W} = \mathbf{W} - \bar{\mathbf{W}}_{\text{baseline}}$), applies channel-wise $z$-score whitening on the GPU, and projects all $19,200$ modes per region directly into the semantic manifolds of T5-XXL ($[1, 128, 4096]$), CLIP ($[1, 77, 768]$), U-Net latents ($[1, 4, H/8, W/8]$), and MusicGen EnCodec codebooks ($[4, 32, 50]$).
* **100% GPU VRAM Residency:** All conditioning embeddings, working memory fields, and intermediate video frames (`last_clean_frame_gpu` in `[-1, 1]`) remain strictly inside CUDA VRAM (`HardwareVRAMBus`), eliminating CPU/PIL round-trips and serialization bottlenecks.

---

## 2. Modular Amodal Architecture

| Module File | Responsibility |
| :--- | :--- |
| **`neuro_vram_bus.py`** | Defines `HardwareVRAMBus` (Zero-Copy CUDA IPC shared memory with automatic reconnect) and the QR-orthonormalized bounded geodesic operator `universal_full_rank_manifold_step`. |
| **`neuro_spectral_frontend.py`** | Implements `GEOM_GPU` (physical dipole geometry) and `DirectGPUSpectralFrontend` (persistent hardware LSL ingestion `FreeEEG_<ID>`, Tukey–Hann apodization, 32 stationary causal time-frequency micro-windows, and 5-band $ci\text{PLV} \in [-1, +1]$ extraction with synaptic calcium trace continuity on GPU). |
| **`neuro_monty_columns.py`** | Implements `AmodalMontyColumnGPU`, `GPUSealEngine`, and `AmodalActionIntegratorGPU` (TBT 2.0 predictive coding microcircuits for missing-region estimation). |
| **`neuro_amodal_engine.py`** | Orchestrator (`SharedAmodalCognitiveEngine` & `SelfSufficientHeterarchyRouter`) linking the spectral frontend, Monty columns, and the VRAM bus. |
| **`diffusion_semantic_space.py`, `render_logic.py` & `brain_server.py`** | 2D Diffusion engine (`LCM` / `SD-Turbo` / `SDXL-Turbo`) with 3-angle Euler–Hopf $S^3$ Gaussian basis rotation, full-frame regional mixing, TAESD color surgery, and intra-step VRAM thought updates. |
| **`music_genesis_engine.py`, `musicgen_fast_kernels.py`, `music_render_logic.py` & `musicgen_server.py`** | 32 kHz MusicGen engine with 100% FP16 Tensor-Core FlashAttention, 96,000-D codebook modulation, two-sided `ExactStreamingEncodecDecoder(pad_tokens=32, lookahead_tokens=8)`, and automatic block-size scaling down to **0.02s (1 token = 20 ms)**. |
| **`video_render_logic.py`, `video_heterarchy_composer.py` & `video_world_server.py`** | 3D-DiT Video World engine (`LTX-Video` / `Wan2.1` / `Wan2.2`) with resident 4-bit NF4 / `bfloat16` T5-XXL, 5 equal regional slices (`25+25+25+25+28 = 128` tokens), 100% GPU VRAM Denoising VAE feedback loop, AdaIN stabilization, and selectable `semantic_transformer` (default) vs. `latent_s3_morph` (optional) modes. |

---

## 3. Hardware LSL Data Plane vs. Dynamic Cortical Control Plane (Multi-Board uHD EEG)

Grounded in ultra-high-density EEG (uHD EEG) neuroengineering (*Lee et al., Frontiers in Neuroscience 2022* [[23]](#ref-23)):

1. **Immortal Hardware LSL Streams (Data Plane):**
   Each physical `FreeEEG16-alpha2` board (26 mm diameter, 16 channels, 120 bipolar dipoles) is bound to a **permanent hardware LSL stream** named `FreeEEG_<ID>` (e.g., `FreeEEG_4A2B`). LSL outlets are **never** destroyed, renamed, or restarted when a board is moved across the head or reassigned to another user.
2. **Out-of-Band Cortical Routing & Auto-Return (Control Plane):**
   User identity (`User1..N`), cortical zone (`Fpz`, `AFz`, `F3`, `F4`, `FCz`, `Pz`, `Cz`, `Oz`, or `UNASSIGNED`), and PGA gain (`4x..32x`) are managed out-of-band via the Web/IPC Control Plane (`router.device_mappings`) and persisted in browser `localStorage`.
3. **Multi-Board uHD Spatial Fusion on a Single 10–20 Zone:**
   Multiple 26 mm `FreeEEG16-alpha2` pucks (or upcoming 24-channel high-density pucks) can be placed side-by-side within a single 10–20 zone. `DirectGPUSpectralFrontend` automatically fuses all boards assigned to the same zone via spatial phase-coherence weighting on the GPU.

---

## 4. Mathematical Foundations: Continuous Causal Demodulation & Bounded Geodesic Cones

### 4.1 Volume-Conduction-Free $ci\text{PLV} \in [-1.0, +1.0]$ & Carrier Cancellation (*Bruña et al., 2018; Miller et al., 2018*)
Following *Bruña, Maestú, & Pereda (2018)* ([DOI: 10.1088/1741-2552/aacfe4](https://doi.org/10.1088/1741-2552/aacfe4) [[10]](#ref-10), Eq. 14), for all $\binom{16}{2} = 120$ unique dipole pairs per board and $32$ stationary causal micro-windows $w_s(\tau)$ across $5$ oscillatory bands (Delta $0.8\text{--}3.5\text{ Hz}$, Theta $4.0\text{--}8.5\text{ Hz}$, Beta $13\text{--}30\text{ Hz}$, Gamma $30\text{--}100\text{ Hz}$, and Dickey Ripples $70\text{--}100\text{ Hz}$), the analytic cross-spectrum demodulates the carrier frequency $\omega_s t$:

$$\psi_{i, j, s}(t) = \sum_{\tau} w_s(\tau) \, P_{i,s}(t-\tau) \, P_{j,s}^*(t-\tau) = \sum_{\tau} w_s(\tau) \, e^{i\left(\Delta \phi_{i,j,s}(t-\tau)\right)}$$

$$ci\text{PLV}_{i, j, s}(t) = \frac{\Im \left( \psi_{i, j, s}(t) \right)}{\sqrt{1 - \left( \Re \left( \psi_{i, j, s}(t) \right) \right)^2}} \in [-1.0, +1.0]$$

### 4.2 QR-Orthonormalized Geodesic Concept Cone (`universal_full_rank_manifold_step`)
To guarantee that 100% deterministic neurofeedback (`--stochastic 0.0`) navigates smoothly across all $K$ concepts of a region's lore while remaining inside the semantic neighborhood:
1. **Zero-Mean Innovation Wave:** Subtracting 100% of the running baseline ($\Delta\mathbf{W} = \mathbf{W} - \bar{\mathbf{W}}_{\text{baseline}}$) and applying channel-wise $z$-score whitening ensures the innovation vector rotates freely across all $360^\circ$ of the concept polytope without DC pinning.
2. **QR-Orthonormal Tangent Basis:** The semantic subspace spanned by the concept tokens $\mathbf{A}_{\text{sem}} \in \mathbb{R}^{L \times D}$ and inter-concept differences $\Delta\mathbf{B}$ is orthonormalized via reduced QR decomposition ($\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$).
3. **Bounded Geodesic Rotation (`wm_radius` $\in [0.0, 1.0]$):** The working memory wave $\Delta\mathbf{W}$ is projected onto $\mathbf{Q}$, orthogonalized per token against $\mathbf{A}_{\text{sem}}$, and rotated along a great-circle geodesic arc bounded by $R_{\text{WM}} =$ `wm_radius`:

$$\theta_{\text{rad}} = R_{\text{WM}} \cdot \frac{\pi}{2.4} \cdot \tanh\!\left(25\,\|\Delta\mathbf{W}\|_2\right) (1 - s)$$

$$\mathbf{E}_{\text{out}} = \cos(\theta_{\text{rad}})\,\mathbf{A}_{\text{sem}} + \sin(\theta_{\text{rad}})\,\widehat{\mathbf{T}}_{\text{WM}}$$

---

## 5. Dual Stochasticity (`--stochastic` vs. `--unassigned-stochastic`), Concept Radius (`--wm-radius`) & Monty Modes

* **`--stochastic` $s_{\text{act}} \in [0.0, 1.0]$ (Default `0.0`):** Controls the stochasticity of cortical regions where a user's EEG device is active. At $0.0$, 100% of the trajectory and semantic selection is driven deterministically by the 96,000-D cortical field.
* **`--unassigned-stochastic` $s_{\text{unass}} \in [0.0, 1.0]$ (Default `1.0`):** Controls the stochasticity of unassigned cortical regions when `--monty-mode off` is selected. Setting both `stochastic = 0.0` and `unassigned_stochastic = 0.0` enables **Strict Bitwise Determinism Mode** for repeatable scientific trials.
* **`--wm-radius` $\in [0.02, 0.80]$:** Controls the geodesic exploration cone around the active concept(s) in embedding and $S^3$ space.

---

## 6. Multi-Modal Generative Engines (3D-DiT Video World, 2D Diffusion, Zero-Seam MusicGen)

* **3D-DiT Video World (`video_render_logic.py` & `video_heterarchy_composer.py`):**
  * **Permutation-Invariant 5-Region T5 Allocation (`25 + 25 + 25 + 25 + 28 = 128` tokens):** In `LTXVideoTransformerBlock`, Cross-Attention (`attn2`) operates with `image_rotary_emb=None`, treating all 128 text tokens as an equal-priority semantic pool. The 128 tokens are divided equally across the 5 cortical regions (`Fpz: 0..25`, `AFz: 25..50`, `F3: 50..75`, `F4: 75..100`, `FCz: 100..128`), where each region independently navigates its own $K_r$ concept bank via `universal_full_rank_manifold_step`.
  * **100% GPU VRAM Denoising VAE Feedback Loop + AdaIN Stabilization:** Following the shared diffusion objective of LTX-Video (*HaCohen et al., 2024* [[27]](#ref-27)), the final denoising step is executed by the VAE Decoder at `decode_timestep = 0.05` directly in GPU VRAM. The resulting clean last frame `last_clean_frame_gpu` (`[1, 3, 1, H, W]` on CUDA, 0% CPU/PIL) is re-encoded in ~1.5 ms on GPU, stabilized via `adain_stabilize_latents_gpu` against the genesis reference frame, and conditioned with soft mask `0.92` to preserve physical momentum, consequences, and object interactions across infinite rollouts.
  * **Dual Control Modes:**
    * `control_mode = "semantic_transformer"` (**Default**): Coherent global $S^3$ basis rotation + full-rank T5 semantic plot/action steering in `attn2`. Guarantees 100% visual sharpness and world performativity at any `wm_radius`.
    * `control_mode = "latent_s3_morph"` (**Optional**): Direct per-voxel $32\times 32$ patch $S^3$ phase-morphing for primary visual cortex (`Oz`) and high-density electrode array experiments.
* **Zero-Seam Continuous MusicGen (`music_render_logic.py` & `musicgen_fast_kernels.py`):**
  * **100% FP16 Tensor-Core FlashAttention** + **Two-Sided `ExactStreamingEncodecDecoder` (`pad_tokens=32, lookahead_tokens=8`)** + automatic hardware block scaling down to **0.02s (1 token = 20 ms)**.
* **2D Diffusion (`render_logic.py`):** Maps all $19,200$ dynamic innovation modes per region into 3 independent phase lattices ($\phi_a, \phi_b, \phi_c$) on the $S^3$ sphere while preserving exact $\mathcal{N}(0, I)$ spatial statistics and TAESD color balance.

---

## 7. Strict Aconceptual & Lore-Agnostic Engine Policy

* **Zero Hardcoded Words or Prompts in Engine Code:** All Python engines (`video_heterarchy_composer.py`, `video_render_logic.py`, `music_render_logic.py`, `render_logic.py`) are 100% aconceptual, lore-agnostic mathematical operators. No fallback words, directions, or prompts exist anywhere in the codebase. When a lore section is empty, it encodes `""` (the empty tensor).
* **Pure Tensor Execution in the Loop:** Text strings from external `.txt` lore files (`lore/`) are tokenized once upon loading; during real-time execution, the engines operate exclusively on GPU tensors, using text labels solely for UI telemetry logging.

---

## 8. CLI & Deployment Guide

```bash
# 1. Launch 2D Diffusion (Default: stochastic=0.0 on active device, unassigned_stochastic=1.0, wm_radius=0.25)
python3 brain_server.py --mode lcm --stochastic 0.0 &
python3 neuro_heterarchy_diffusion.py --lore lore/world_lore_psy.txt --stochastic 0.0 --unassigned-stochastic 1.0 --wm-radius 0.25 --no-monty

# 2. Launch MusicGen (32 kHz continuous stream with 96,000-D working memory drive)
python3 musicgen_server.py --port 6005 --stochastic 0.0 &
python3 neuro_heterarchy_musicgen.py --lore lore/music_lore_psy.txt --stochastic 0.0 --unassigned-stochastic 1.0 --wm-radius 0.20 --no-monty

# 3. Launch 3D-DiT Video World & Unified Web Studio (:8080)
python3 video_world_server.py --port 6006 --model ltx-video &
python3 web_cloud_gateway.py --port 8080 --lore lore/world_lore_psy.txt --video-lore lore/video_lore_ball.txt --music-lore lore/music_lore_psy.txt &
python3 neuro_heterarchy_video.py --headless --video-lore lore/video_lore_ball.txt --no-monty --stochastic 0.0 --unassigned-stochastic 0.0 --wm-radius 0.5
```

---

## 9. Comprehensive Scientific Bibliography & DOIs

1. <a id="ref-1"></a>**Hawkins, J., Leadholm, N., & Clay, V. (2025/2026).** *The Thousand Brains Theory 2.0: An Extension for the Long-Range Connections of the Neocortical Heterarchy.* arXiv:2507.05888 [q-bio.NC]. [https://doi.org/10.48550/arXiv.2507.05888](https://doi.org/10.48550/arXiv.2507.05888)
2. <a id="ref-2"></a>**Hawkins, J., Ahmad, S., & Cui, Y. (2017).** *A Theory of How Columns in the Neocortex Enable Learning the Structure of the World.* Frontiers in Neural Circuits, 11:81. [https://doi.org/10.3389/fncir.2017.00081](https://doi.org/10.3389/fncir.2017.00081)
3. <a id="ref-3"></a>**Mountcastle, V. B. (1997).** *The columnar organization of the neocortex.* Brain, 120(4), 701–722. [https://doi.org/10.1093/brain/120.4.701](https://doi.org/10.1093/brain/120.4.701)
4. <a id="ref-4"></a>**Miller, E. K., Lundqvist, M., & Bastos, A. M. (2018).** *Working Memory 2.0.* Neuron, 100(2), 463–475. [https://doi.org/10.1016/j.neuron.2018.09.023](https://doi.org/10.1016/j.neuron.2018.09.023)
5. <a id="ref-5"></a>**Bastos, A. M., Loonis, R., Kornblith, S., Lundqvist, M., & Miller, E. K. (2018).** *Laminar recordings in frontal cortex suggest distinct layers for maintenance and control of working memory.* Proceedings of the National Academy of Sciences (PNAS), 115(5), 1117–1122. [https://doi.org/10.1073/pnas.1717766115](https://doi.org/10.1073/pnas.1717766115)
6. <a id="ref-6"></a>**Fan, Y., Wang, M., Ding, N., & Luo, H. (2024).** *Two-dimensional neural geometry underpins hierarchical organization of sequence in human working memory.* Nature Human Behaviour, 8, 2150–2163. [https://doi.org/10.1038/s41562-024-02047-8](https://doi.org/10.1038/s41562-024-02047-8)
7. <a id="ref-7"></a>**Chen, J., Zhang, C., Hu, P., Min, B., & Wang, L. (2024).** *Flexible control of sequence working memory in the macaque frontal cortex.* Neuron, 112(20), 3502–3514. [https://doi.org/10.1016/j.neuron.2024.07.024](https://doi.org/10.1016/j.neuron.2024.07.024)
8. <a id="ref-8"></a>**Ding, N., Melloni, L., Zhang, H., Tian, X., & Poeppel, D. (2016).** *Cortical tracking of hierarchical linguistic structures in connected speech.* Nature Neuroscience, 19(1), 158–164. [https://doi.org/10.1038/nn.4186](https://doi.org/10.1038/nn.4186)
9. <a id="ref-9"></a>**Dickey, C. W., Verzhbinsky, I. A., Jiang, X., Rosen, B. Q., Kajfez, S., Stedelin, B., Shih, J. J., Ben-Haim, S., Raslan, A. M., Eskandar, E. N., Gonzalez-Martinez, J., Cash, S. S., & Halgren, E. (2022).** *Widespread ripples synchronize human cortical activity during sleep, waking, and memory recall.* Proceedings of the National Academy of Sciences (PNAS), 119(28), e2107797119. [https://doi.org/10.1073/pnas.2107797119](https://doi.org/10.1073/pnas.2107797119)
10. <a id="ref-10"></a>**Bruña, R., Maestú, F., & Pereda, E. (2018).** *Phase Locking Value revisited: teaching new tricks to an old dog.* Journal of Neural Engineering, 15(5), 056011. [https://doi.org/10.1088/1741-2552/aacfe4](https://doi.org/10.1088/1741-2552/aacfe4)
11. <a id="ref-11"></a>**Nolte, G., Bai, O., Wheaton, L., Mari, Z., Vorbach, S., & Hallett, M. (2004).** *Identifying true brain interaction from EEG data using the imaginary part of coherency.* Clinical Neurophysiology, 115(10), 2292–2307. [https://doi.org/10.1016/j.clinph.2004.04.029](https://doi.org/10.1016/j.clinph.2004.04.029)
12. <a id="ref-12"></a>**Colgin, L. L., Denninger, T., Fyhn, M., Hafting, T., Bonnevie, T., Jensen, O., Moser, M.-B., & Moser, E. I. (2009).** *Frequency of gamma oscillations routes flow of information in the hippocampus.* Nature, 462(7271), 353–357. [https://doi.org/10.1038/nature08573](https://doi.org/10.1038/nature08573)
13. <a id="ref-13"></a>**Bieri, K. W., Bobbitt, K. N., & Colgin, L. L. (2014).** *Slow and fast gamma rhythms coordinate different spatial coding modes in hippocampal place cells.* Neuron, 82(3), 670–681. [https://doi.org/10.1016/j.neuron.2014.03.013](https://doi.org/10.1016/j.neuron.2014.03.013)
14. <a id="ref-14"></a>**Lisman, J. E., & Jensen, O. (2013).** *The theta-gamma neural code.* Neuron, 77(6), 1002–1016. [https://doi.org/10.1016/j.neuron.2013.03.007](https://doi.org/10.1016/j.neuron.2013.03.007)
15. <a id="ref-15"></a>**Fries, P. (2015).** *Rhythms for cognition: communication through coherence.* Neuron, 88(1), 220–235. [https://doi.org/10.1016/j.neuron.2015.09.034](https://doi.org/10.1016/j.neuron.2015.09.034)
16. <a id="ref-16"></a>**Churchland, M. M., & Shenoy, K. V. (2024).** *Preparatory activity and the expansive null-space.* Nature Reviews Neuroscience, 25, 213–236. [https://doi.org/10.1038/s41583-024-00796-z](https://doi.org/10.1038/s41583-024-00796-z)
17. <a id="ref-17"></a>**Zimnik, A. J., & Churchland, M. M. (2021).** *Independent generation of sequence elements by motor cortex.* Nature Neuroscience, 24, 412–424. [https://doi.org/10.1038/s41593-021-00798-5](https://doi.org/10.1038/s41593-021-00798-5)
18. <a id="ref-18"></a>**Weber, J., Iwama, G., Solbakk, A.-K., Blenkmann, A. O., Larsson, P. G., Ivanovic, J., Knight, R. T., Endestad, T., & Helfrich, R. (2023).** *Subspace partitioning in the human prefrontal cortex resolves cognitive interference.* Proceedings of the National Academy of Sciences (PNAS), 120(28), e2220523120. [https://doi.org/10.1073/pnas.2220523120](https://doi.org/10.1073/pnas.2220523120)
19. <a id="ref-19"></a>**Flesch, T., Juechems, K., Dumbalska, T., Saxe, A., & Summerfield, C. (2022).** *Orthogonal representations for robust context-dependent task performance in brains and neural networks.* Neuron, 110(7), 1258–1270. [https://doi.org/10.1016/j.neuron.2022.01.005](https://doi.org/10.1016/j.neuron.2022.01.005)
20. <a id="ref-20"></a>**Panichello, M. F., & Buschman, T. J. (2021).** *Shared mechanisms underlie the control of working memory and attention.* Nature, 592, 601–605. [https://doi.org/10.1038/s41586-021-03390-w](https://doi.org/10.1038/s41586-021-03390-w)
21. <a id="ref-21"></a>**Koechlin, E., & Hyafil, A. (2007).** *Anterior prefrontal function and the limits of human decision-making.* Science, 318(5850), 594–598. [https://doi.org/10.1126/science.1142995](https://doi.org/10.1126/science.1142995)
22. <a id="ref-22"></a>**Boorman, E. D., Behrens, T. E. J., Woolrich, M. W., & Rushworth, M. F. S. (2009).** *How green is the grass on the other side? Frontopolar cortex and evidence for the reliability of alternative courses of action.* Neuron, 62(5), 733–743. [https://doi.org/10.1016/j.neuron.2009.05.014](https://doi.org/10.1016/j.neuron.2009.05.014)
23. <a id="ref-23"></a>**Lee, H. S., Schreiner, L., Jo, S.-H., Sieghartsleitner, S., Jordan, M., Pretl, H., Guger, C., & Park, H.-S. (2022).** *Individual finger movement decoding using a novel ultra-high-density electroencephalography-based brain-computer interface system.* Frontiers in Neuroscience, 16:1009878. [https://doi.org/10.3389/fnins.2022.1009878](https://doi.org/10.3389/fnins.2022.1009878)
24. <a id="ref-24"></a>**Copet, J., Kreuk, F., Gat, I., Remez, T., Kant, D., Synnaeve, G., Adi, Y., & Défossez, A. (2023).** *Simple and Controllable Music Generation (MusicGen).* Advances in Neural Information Processing Systems (NeurIPS), 36. [https://doi.org/10.48550/arXiv.2306.05284](https://doi.org/10.48550/arXiv.2306.05284)
25. <a id="ref-25"></a>**Luo, S., Tan, Y., Huang, L., Li, J., & Zhao, H. (2023).** *Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference.* arXiv:2310.04378 [cs.CV]. [https://doi.org/10.48550/arXiv.2310.04378](https://doi.org/10.48550/arXiv.2310.04378)
26. <a id="ref-26"></a>**Yang, C., Wan, H., Peng, Y., Cheng, X., Yu, Z., Zhang, J., Yu, J., Yu, X., Zheng, X., Zhou, D., & Wu, C. (2025).** *Reasoning via Video: The First Evaluation of Video Models’ Reasoning Abilities through Maze-Solving Tasks (VR-Bench).* arXiv:2511.15065 [cs.CV]. [https://doi.org/10.48550/arXiv.2511.15065](https://doi.org/10.48550/arXiv.2511.15065)
27. <a id="ref-27"></a>**HaCohen, Y., Chiprut, N., Brazowski, B., Shalem, D., Moshe, D., Richardson, E., Levin, E., Shiran, G., Zabari, N., Gordon, O., Panet, P., Weissbuch, S., Kulikov, V., Bitterman, Y., Melumian, Z., & Bibi, O. (2024).** *LTX-Video: Realtime Video Latent Diffusion.* arXiv:2501.00103 [cs.CV]. [https://doi.org/10.48550/arXiv.2501.00103](https://doi.org/10.48550/arXiv.2501.00103)
28. <a id="ref-28"></a>**VanRullen, R. (2016).** *Perceptual Cycles.* Trends in Cognitive Sciences, 20(10), 723–735. [https://doi.org/10.1016/j.tics.2016.07.006](https://doi.org/10.1016/j.tics.2016.07.006)
29. <a id="ref-29"></a>**Mongillo, G., Barak, O., & Tsodyks, M. (2008).** *Synaptic Theory of Working Memory.* Science, 319(5869), 1543–1546. [https://doi.org/10.1126/science.1150769](https://doi.org/10.1126/science.1150769)


```

# run_local_all_docker_compose.sh
```run_local_all_docker_compose.sh
#!/bin/bash
source venv/bin/activate
export all_proxy=""

docker compose -f docker-compose.all.yml up

```

# musicgen_server.sh
```musicgen_server.sh
source venv_musicgen/bin/activate

export all_proxy=""

python musicgen_server.py 



```

# neuro_vram_bus.py
```neuro_vram_bus.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: HARDWARE VRAM CUDA-IPC BUS & BOUNDED GEODESIC MANIFOLD OPERATOR
===================================================================================
"""

from __future__ import annotations
from typing import Optional, Union, Tuple
import os
import json
import time
import math
import torch
import torch.nn.functional as F

from neuro_heterarchy_core import DEVICE

MAX_SLOTS = 16
MAX_CLOCK_SECTORS = 16
NUM_REGIONS = 5
NUM_BANDS = 5       # 0: Delta, 1: Theta, 2: Beta, 3: Gamma, 4: Ripples (89.5 Hz)
NUM_SLOTS = 32
NUM_PAIRS = 120
NUM_COLUMNS = 4096
K_ACTIVE = 80

BAND_DELTA   = 0
BAND_THETA   = 1
BAND_BETA    = 2
BAND_GAMMA   = 3
BAND_RIPPLES = 4

REGION_ROLES = ["AFz", "FCz", "F3", "F4", "Fpz"]

EXTENDED_ROLE_TO_FUNCTIONAL = {
    "Fpz": "Fpz",
    "AFz": "AFz",
    "F3":  "F3",
    "F4":  "F4",
    "FCz": "FCz",
    "Cz":  "FCz",
    "Pz":  "FCz",
    "Oz":  "F4",
}

REGION_TAU_SEC = {
    "FCz": 0.020,
    "F3":  0.18,
    "F4":  0.18,
    "AFz": 0.65,
    "Fpz": 2.50,
}

MONTY_MODE_MAP = {"off": 0.0, "missing_only": 1.0, "full": 2.0}
MONTY_CODE_TO_STR = {0: "off", 1: "missing_only", 2: "full"}

IPC_HANDLE_FILE = "/dev/shm/neuro_amodal_vram_v4_ipc.json"
TOTAL_AMODAL_FLOATS = 318576


@torch.no_grad()
def universal_full_rank_manifold_step(
    anchor_bank_KxLxD: torch.Tensor,
    wm_tensor_LxD: torch.Tensor,
    gain_gamma: Union[float, torch.Tensor] = 0.25,
    stochastic: Union[float, torch.Tensor] = 0.0,
    temp: float = 0.35,
    preserve_bos_token: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """
    ПОЛНОРАНГОВЫЙ ГЕОДЕЗИЧЕСКИЙ ОПЕРАТОР В ПРОСТРАНСТВЕ [L × D] С УПРАВЛЯЕМЫМ РАДИУСОМ:
    - Не трогает токен 0 ([BOS] в CLIP), чтобы никогда не ломать глобальную систему координат U-Net.
    - Нормализует энергию входящей волны ЭЭГ так, чтобы угол отклонения theta_rad
      напрямую и линейно управлялся ползунком gain_gamma (wm_radius ∈ [0.0, 1.0]):
      * при wm_radius = 0.05 -> узкое удержание в самом центре концепта;
      * при wm_radius = 0.35 -> широкая прогулка по окрестности концепта;
      * при wm_radius = 0.80 -> глубокий выход на периферию концептуального подпространства.
    """
    K, L, D = anchor_bank_KxLxD.shape
    dev = anchor_bank_KxLxD.device

    stoch_t = torch.clamp(torch.as_tensor(stochastic, device=dev, dtype=torch.float32), 0.0, 1.0)
    wm_influence = 1.0 - stoch_t

    start_tok = 1 if (preserve_bos_token and L == 77) else 0
    sem_bank = anchor_bank_KxLxD[:, start_tok:, :]          # [K, L_sem, D]
    sem_wm   = wm_tensor_LxD[start_tok:, :]                 # [L_sem, D]
    L_sem    = sem_bank.shape[1]

    wm_flat = sem_wm.reshape(1, L_sem * D)
    wm_centered = wm_flat - wm_flat.mean(dim=-1, keepdim=True)
    wm_norm_val = torch.norm(wm_centered, p=2, dim=-1, keepdim=True)
    wm_unit = wm_centered / (wm_norm_val + 1e-6)

    if K > 1:
        bank_flat = sem_bank.reshape(K, L_sem * D)
        delta_bank = bank_flat - bank_flat.mean(dim=0, keepdim=True)
        delta_bank_unit = delta_bank / (torch.norm(delta_bank, p=2, dim=-1, keepdim=True) + 1e-6)
        sims_K = torch.mm(wm_unit, delta_bank_unit.T).squeeze(0)
        sims_std = torch.std(sims_K, unbiased=False)
        sims_scaled = (sims_K - sims_K.mean()) / (sims_std + 1e-5)
        weights_K = torch.softmax(sims_scaled / max(0.05, temp), dim=0)
        anchor_point_LxD = torch.sum(anchor_bank_KxLxD * weights_K.view(K, 1, 1), dim=0)
    else:
        weights_K = torch.ones(1, device=dev, dtype=torch.float32)
        anchor_point_LxD = anchor_bank_KxLxD[0]

    anchor_sem = anchor_point_LxD[start_tok:, :]              # [L_sem, D]
    ref_norms = torch.norm(anchor_sem, p=2, dim=-1, keepdim=True).clamp(min=1e-4)

    # Ортонормированный базис собственного пространства концепта + волна рабочей памяти:
    anchor_tok_centered = anchor_sem - anchor_sem.mean(dim=0, keepdim=True)
    if K > 1:
        inter_modes = (sem_bank - anchor_sem.unsqueeze(0)).reshape(K * L_sem, D)
        raw_span = torch.cat([anchor_tok_centered, inter_modes[:64]], dim=0)
    else:
        raw_span = anchor_tok_centered

    q_mat, _ = torch.linalg.qr(raw_span.T, mode="reduced")    # [D, M]
    q_basis = q_mat.T                                         # [M, D]

    # Комбинируем проекцию на собственные оси концепта (70%) и прямое полноранговое направление WM (30%),
    # чтобы даже для 1 короткого слова из 1 токена все 768 измерений рабочей памяти двигали образ:
    wm_zero_mean = sem_wm - sem_wm.mean(dim=0, keepdim=True)
    wm_in_span = torch.matmul(torch.matmul(wm_zero_mean, q_basis.T), q_basis)
    wm_combined = wm_in_span * 0.70 + wm_zero_mean * 0.30

    # Ортогонализация к опорному вектору каждого токена (чистое касательное поле на сфере):
    dot_proj = torch.sum(wm_combined * anchor_sem, dim=-1, keepdim=True) / (ref_norms ** 2 + 1e-6)
    wm_geodesic = wm_combined - dot_proj * anchor_sem
    geo_norms = torch.norm(wm_geodesic, p=2, dim=-1, keepdim=True)
    wm_unit_tangent = (wm_geodesic / (geo_norms + 1e-6)) * ref_norms

    # Если сигнал ЭЭГ ненулевой (wm_norm_val > 1e-4), gate_activation равен ~1.0,
    # и угол поворота напрямую задается ползунком gain_gamma (wm_radius)!
    has_signal_gate = torch.tanh(wm_norm_val * 25.0) * wm_influence
    radius_t = torch.clamp(torch.as_tensor(gain_gamma, device=dev, dtype=torch.float32), 0.0, 1.0)
    # При radius=0.25 угол ~ 20 градусов, при radius=0.80 угол ~ 65 градусов
    theta_rad = radius_t * (math.pi * 0.42) * has_signal_gate

    out_sem = torch.cos(theta_rad) * anchor_sem + torch.sin(theta_rad) * wm_unit_tangent
    out_sem = F.normalize(out_sem, p=2, dim=-1) * ref_norms

    if start_tok > 0:
        out_LxD = torch.cat([anchor_point_LxD[:start_tok, :], out_sem], dim=0)
    else:
        out_LxD = out_sem

    best_idx = int(torch.argmax(weights_K).item())
    conf_pct = int(round(float(weights_K[best_idx].item()) * 100.0))
    return out_LxD, weights_K, best_idx, conf_pct


class HardwareVRAMBus:
    def __init__(self):
        self.gpu_flat = torch.zeros(TOTAL_AMODAL_FLOATS, dtype=torch.float32, device=DEVICE)
        self._bind_views()
        self.is_owner = False
        self.attached_pid = -1
        self._last_attach_attempt = 0.0

    def _bind_views(self):
        self.meta_64                = self.gpu_flat[0:64]
        self.meta_32                = self.gpu_flat[0:32]
        self.amodal_manifold_77x768 = self.gpu_flat[64:59200].view(77, 768)
        self.z_slots_16x768         = self.gpu_flat[59200:71488].view(MAX_SLOTS, 768)
        self.causal_flow_16x16      = self.gpu_flat[71488:71744].view(MAX_SLOTS, MAX_SLOTS)
        self.slot_order_16          = self.gpu_flat[71744:71760]
        self.slot_stabs_16          = self.gpu_flat[71760:71776]
        self.slot_seals_16          = self.gpu_flat[71776:71792]
        self.slot_norm_coord_16     = self.gpu_flat[71792:71808]
        self.wm_field_5x5x32x120    = self.gpu_flat[71808:167808].view(NUM_REGIONS, NUM_BANDS, NUM_SLOTS, NUM_PAIRS)
        self.monty_l23_5x4096       = self.gpu_flat[167808:188288].view(NUM_REGIONS, NUM_COLUMNS)
        self.monty_anom_5x4096      = self.gpu_flat[188288:208768].view(NUM_REGIONS, NUM_COLUMNS)
        self.ripple_dag_5x16x16     = self.gpu_flat[208768:210048].view(NUM_REGIONS, MAX_CLOCK_SECTORS, MAX_CLOCK_SECTORS)
        self.seals_and_stabs_5x3x16 = self.gpu_flat[210048:210288].view(NUM_REGIONS, 3, MAX_CLOCK_SECTORS)
        self.live_clip_77x768       = self.gpu_flat[210288:269424].view(77, 768)
        self.live_music_64x768      = self.gpu_flat[269424:318576].view(64, 768)

    def get_cuda_ipc_Payload(self) -> dict:
        storage = self.gpu_flat.untyped_storage()
        tup = storage._share_cuda_()
        return {
            "pid": os.getpid(),
            "ts": time.time(),
            "total_floats": TOTAL_AMODAL_FLOATS,
            "device_idx": int(tup[0]),
            "handle": tup[1].hex(),
            "size_bytes": int(tup[2]),
            "offset_bytes": int(tup[3]),
            "ref_counter_handle": tup[4].hex(),
            "ref_counter_offset": int(tup[5]),
            "event_handle": tup[6].hex(),
            "event_sync_required": bool(tup[7]),
        }

    def allocate_and_publish_vram_handle(self):
        if self.is_owner:
            return
        try:
            payload = self.get_cuda_ipc_Payload()
            tmp_path = f"{IPC_HANDLE_FILE}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp_path, IPC_HANDLE_FILE)
            self.is_owner = True
            print(f"⚡ [VRAM CUDA-IPC] Опубликована полноранговая шина рабочей памяти в VRAM (PID={os.getpid()})")
        except Exception as e:
            print(f"⚠️ [VRAM CUDA-IPC Note]: {e}")
            self.is_owner = True

    def attach_from_ipc_dict(self, d: dict) -> bool:
        try:
            owner_pid = int(d["pid"])
            if self.attached_pid == owner_pid and os.path.exists(f"/proc/{owner_pid}"):
                return True
            if int(d.get("total_floats", 0)) != TOTAL_AMODAL_FLOATS:
                return False
            storage_cls = getattr(torch, "UntypedStorage", getattr(torch, "_UntypedStorage", None))
            shared_storage = storage_cls._new_shared_cuda(
                int(d["device_idx"]),
                bytes.fromhex(d["handle"]),
                int(d["size_bytes"]),
                int(d["offset_bytes"]),
                bytes.fromhex(d["ref_counter_handle"]),
                int(d["ref_counter_offset"]),
                bytes.fromhex(d["event_handle"]),
                bool(d["event_sync_required"]),
            )
            self.gpu_flat = torch.empty(0, dtype=torch.float32, device=DEVICE).set_(
                shared_storage, 0, (TOTAL_AMODAL_FLOATS,)
            )
            self._bind_views()
            self.attached_pid = owner_pid
            print(f"🔗 [VRAM CUDA-IPC] Прямой Zero-Copy доступ к рабочей памяти в VRAM PID={owner_pid}")
            return True
        except Exception:
            self.attached_pid = -1
            return False

    def try_attach_to_existing_vram(self) -> bool:
        if self.is_owner:
            return False
        if self.attached_pid > 0:
            if os.path.exists(f"/proc/{self.attached_pid}"):
                return True
            self.attached_pid = -1

        now = time.time()
        if now - self._last_attach_attempt < 0.5:
            return False
        self._last_attach_attempt = now

        if not os.path.exists(IPC_HANDLE_FILE):
            return False
        try:
            with open(IPC_HANDLE_FILE, "r", encoding="utf-8") as f:
                d = json.load(f)
            owner_pid = int(d["pid"])
            if owner_pid == os.getpid() or not os.path.exists(f"/proc/{owner_pid}"):
                return False
            return self.attach_from_ipc_dict(d)
        except Exception:
            return False

```

# video_world_server.sh
```video_world_server.sh
source venv/bin/activate

export all_proxy=""

python3 video_world_server.py --port 6006 --model distilled --quant nf4 --vae-tile-min 256 --allow-t5-offload


```

# brain_server.py
```brain_server.py
#!/usr/bin/env python3
import os
import sys
import time
import argparse
from multiprocessing.connection import Listener
from PIL import Image
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_logic import NeuroRender


def main():
    parser = argparse.ArgumentParser(description="NeuroCanvas Fast Brain Server")
    parser.add_argument('--mode', type=str, default="lcm", choices=["lcm", "turbo", "sdxl-turbo"])
    parser.add_argument('--stochastic', type=float, default=0.0,
                        help="Уровень стохастики от 0.0 (100% чистая рабочая память ЭЭГ) до 1.0 (50% ЭЭГ + 50% рандом)")
    args = parser.parse_args()

    stochastic_level = float(np.clip(args.stochastic, 0.0, 1.0))

    print(f"🧠 STARTING FAST NEURAL BRAIN SERVER (CUDA BACKEND | Stochastic={stochastic_level:.2f}) 🧠")
    current_mode = args.mode
    render = NeuroRender(mode=current_mode, use_taesd=True, stochastic=stochastic_level)

    listener = Listener(('localhost', 6000), authkey=b'brain')
    print(f"🧠 Server is ACTIVE in [{current_mode.upper()}] mode on localhost:6000...")

    while True:
        try:
            conn = listener.accept()
            while True:
                try:
                    msg = conn.recv()
                    cmd = msg.get('cmd')

                    if cmd == 'init_mode':
                        req_mode = msg.get('mode', current_mode)
                        req_taesd = msg.get('use_taesd', render.use_taesd)
                        if 'stochastic' in msg and msg['stochastic'] is not None:
                            render.stochastic_level = float(np.clip(float(msg['stochastic']), 0.0, 1.0))

                        if req_mode != current_mode:
                            cur_stoch = render.stochastic_level
                            del render
                            torch.cuda.empty_cache()
                            render = NeuroRender(mode=req_mode, use_taesd=req_taesd, stochastic=cur_stoch)
                            current_mode = req_mode
                        else:
                            render.set_taesd(req_taesd)
                        conn.send({
                            'status': 'ok',
                            'mode': current_mode,
                            'is_sdxl': render.is_sdxl,
                            'stochastic': render.stochastic_level
                        })
                        continue

                    elif cmd == 'set_stochastic':
                        val = float(msg.get('stochastic', 0.0))
                        render.stochastic_level = float(np.clip(val, 0.0, 1.0))
                        print(f"🎲 [BRAIN SERVER] Уровень стохастики: {render.stochastic_level:.2f}")
                        conn.send({'status': 'ok', 'stochastic': render.stochastic_level})
                        continue

                    elif cmd == 'encode_base_prompts':
                        prompts = msg.get('prompts', [])
                        conn.send(render.encode_prompts_universal(prompts))
                        continue

                    elif cmd == 'generate':
                        image_np = msg.pop('image_np', None)
                        embeds_np = msg.pop('prompt_embeds', None)
                        pooled_np = msg.pop('pooled_prompt_embeds', None)
                        wm_np = msg.pop('wm_5x5x32x120', None)

                        kwargs = msg.copy()
                        del kwargs['cmd']

                        if embeds_np is not None:
                            t_emb = torch.tensor(embeds_np, dtype=render.dtype, device=render.device)
                            if t_emb.ndim == 2:
                                t_emb = t_emb.unsqueeze(0)
                            kwargs['prompt_embeds'] = t_emb

                        if wm_np is not None:
                            kwargs['wm_5x5x32x120'] = torch.tensor(wm_np, dtype=torch.float32, device=render.device)

                        if render.is_sdxl:
                            if pooled_np is not None:
                                t_pool = torch.tensor(pooled_np, dtype=render.dtype, device=render.device)
                                if t_pool.ndim == 1:
                                    t_pool = t_pool.unsqueeze(0)
                                kwargs['pooled_prompt_embeds'] = t_pool
                            else:
                                kwargs['pooled_prompt_embeds'] = torch.zeros((1, 1280), dtype=render.dtype, device=render.device)

                        if image_np is not None:
                            kwargs['image'] = Image.fromarray(image_np).convert("RGB")

                        out_img = render.generate(**kwargs)
                        conn.send(np.array(out_img, dtype=np.uint8))

                except EOFError:
                    break
                except Exception as e:
                    print(f"[SERVER ERROR]: {e}")
                    try:
                        conn.send({'error': str(e)})
                    except Exception:
                        break
        except Exception:
            time.sleep(0.5)


if __name__ == "__main__":
    main()

```

# requirements_video.txt
```requirements_video.txt
--extra-index-url https://download.pytorch.org/whl/cu121
torch>=2.1.0
numpy<2.0
pylsl>=1.16.0
diffusers>=0.32.0
transformers>=4.44.0
accelerate>=0.30.0
sentencepiece>=0.2.0
protobuf>=4.25.0
tiktoken>=0.7.0
ftfy>=6.2.0
opencv-python-headless>=4.8.0
pygame>=2.5.0
pillow>=10.0.0
requests

```

# neuro_heterarchy_video.sh
```neuro_heterarchy_video.sh
source venv/bin/activate

export all_proxy=""

python3 neuro_heterarchy_video.py \
    --mode ball \
    --video-port 6006 \
    --context-latents 1 \
    --step-latents 2 \
    --steps 8 \
    --cfg 1.0 \
    --stochastic 0.0 \
    --wm-radius 0.35 \
    --eeg-wm-gain 0.0 \
    --gamepad-wm-mix 1.0

```

# diffusion_semantic_space.py
```diffusion_semantic_space.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: DEDICATED CLIP SEMANTIC SPACE FOR DIFFUSION (FREE DRIFT WHEN EMPTY)
===================================================================================
- Исправлено удаление всех концептов: когда список концептов очищается в браузере,
  last_active_embed сбрасывается на нейтральный empty_embed (""), позволяя рабочей
  памяти ЭЭГ свободно гулять по всему пространству CLIP без залипания на старом слове!
===================================================================================
"""

from __future__ import annotations
import os
import json
import threading
import torch
import torch.nn.functional as F
from transformers import CLIPTokenizer, CLIPTextModel

from neuro_heterarchy_core import DEVICE

CORE_REGIONS = ("FPZ", "AFZ", "F3", "F4", "FCZ")


class UniversalSemanticSpace:
    def __init__(self, lore_file=None, concepts_cli=None, target_k=None, model_id="openai/clip-vit-large-patch14"):
        self.lock = threading.RLock()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.text_model = CLIPTextModel.from_pretrained(model_id, torch_dtype=torch.float32).to(DEVICE).eval()
        self.gpu_embed_cache = {}
        self.affordance_cache = {}

        self.empty_embed = self._compute_77_embedding("")
        self.last_active_embed = self.empty_embed.clone()
        self.sections: dict[str, list[str]] = {r: [] for r in CORE_REGIONS}
        self.region_banks: dict[str, torch.Tensor] = {}

        custom_words = []
        if lore_file and os.path.exists(lore_file):
            if lore_file.endswith('.json'):
                with open(lore_file, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                    custom_words = [str(x).strip() for x in (d if isinstance(d, list) else d.keys()) if str(x).strip()]
                for r in CORE_REGIONS:
                    self.sections[r] = list(custom_words)
            else:
                cur_sec = None
                unassigned = []
                with open(lore_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        s = line.strip()
                        if not s or s.startswith('#'):
                            continue
                        if s.startswith('[') and s.endswith(']'):
                            sec_name = s[1:-1].strip().upper()
                            cur_sec = sec_name if sec_name in CORE_REGIONS else "IGNORE"
                        else:
                            if cur_sec is None:
                                unassigned.append(s)
                                custom_words.append(s)
                            elif cur_sec in CORE_REGIONS:
                                self.sections[cur_sec].append(s)
                                if s not in custom_words:
                                    custom_words.append(s)
                if unassigned:
                    for r in CORE_REGIONS:
                        if not self.sections[r]:
                            self.sections[r] = list(unassigned)
                non_empty = next((self.sections[r] for r in CORE_REGIONS if self.sections[r]), [])
                if non_empty:
                    for r in CORE_REGIONS:
                        if not self.sections[r]:
                            self.sections[r] = list(non_empty)
        elif concepts_cli and concepts_cli.strip().lower() not in ["none", ""]:
            custom_words = [w.strip() for w in concepts_cli.split(",") if w.strip()]
            for r in CORE_REGIONS:
                self.sections[r] = list(custom_words)

        self.words = custom_words
        self._rebuild_vocab_matrix_locked()

    def _compute_77_embedding(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer([text], padding="max_length", max_length=77, return_tensors="pt").input_ids.to(DEVICE)
        with torch.no_grad():
            return self.text_model(tokens).last_hidden_state[0]

    def _rebuild_vocab_matrix_locked(self):
        with self.lock:
            n_words = len(self.words)
            if n_words == 0:
                self.last_active_embed = self.empty_embed.clone()
                raw = self.empty_embed.mean(dim=0, keepdim=True)
                self.norm_vocab = F.normalize(raw, p=2, dim=-1)
                for r in CORE_REGIONS:
                    self.region_banks[r] = self.empty_embed.unsqueeze(0)
                self.affordance_cache.clear()
                return

            lore_embeds = [self.get_77_embedding_gpu(w).mean(dim=0) for w in self.words]
            raw = torch.stack(lore_embeds, dim=0)

            if n_words == 1:
                self.norm_vocab = F.normalize(raw, p=2, dim=-1)
            else:
                mu = torch.mean(raw, dim=0, keepdim=True)
                std = torch.std(raw - mu, dim=0, keepdim=True, unbiased=False) + 1e-6
                self.norm_vocab = F.normalize((raw - mu) / std, p=2, dim=-1)

            for r in CORE_REGIONS:
                r_words = self.sections.get(r) or self.words
                if r_words:
                    self.region_banks[r] = torch.stack([self.get_77_embedding_gpu(w) for w in r_words], dim=0)
                else:
                    self.region_banks[r] = self.empty_embed.unsqueeze(0)

            self.affordance_cache.clear()

    def update_concepts_on_the_fly(self, new_words: list[str]):
        cleaned = [w.strip() for w in new_words if w.strip()]
        with self.lock:
            # Если все концепты удалены — сбрасываем якорь на чистый empty_embed (""),
            # чтобы старый концепт (например, фракталы) немедленно исчез!
            if not cleaned:
                self.last_active_embed = self.empty_embed.clone()
            self.words = list(cleaned)
            for r in CORE_REGIONS:
                self.sections[r] = list(cleaned)
            self._rebuild_vocab_matrix_locked()
        print(f"🎨 [2D DIFFUSION LORE ОБНОВЛЕН] Активных концептов: {len(self.words)} -> {self.words if self.words else '[СВОБОДНЫЙ ЛАТЕНТНЫЙ ДРЕЙФ]'}", flush=True)

    def get_77_embedding_gpu(self, word: str) -> torch.Tensor:
        with self.lock:
            if not word or not word.strip():
                return self.empty_embed
            w_clean = word.strip().lower()
            if w_clean in self.gpu_embed_cache:
                return self.gpu_embed_cache[w_clean]
            emb = self._compute_77_embedding(w_clean)
            self.gpu_embed_cache[w_clean] = emb
            return emb

```

# neuro_monty_columns.py
```neuro_monty_columns.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: CANONICAL MONTY CORTICAL COLUMNS (TBT 2.0 — HAWKINS ET AL., 2025/2026)
===================================================================================
- Все кортикальные регионы имеют 100% ОДИНАКОВУЮ каноническую структуру и одинаково
  обрабатывают все 5 ритмов рабочей памяти (Delta, Theta, Beta, Gamma, 89.5 Hz Ripples).
- Единственное различие между регионами — пространственно-временной масштаб
  рецептивного поля (tau_sec и пространственная апертура).
===================================================================================
"""

from __future__ import annotations
from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_heterarchy_core import DEVICE
from neuro_vram_bus import (
    MAX_SLOTS,
    NUM_BANDS,
    BAND_DELTA,
    BAND_THETA,
    BAND_BETA,
    BAND_GAMMA,
    BAND_RIPPLES,
    REGION_TAU_SEC,
)


class GPUSealEngine(nn.Module):
    def __init__(self, max_slots: int = MAX_SLOTS, seal_cycles: float = 4.0,
                 decay_cycles: float = 2.0, seal_thresh: float = 0.68):
        super().__init__()
        self.max_slots = max_slots
        self.seal_cycles = float(seal_cycles)
        self.decay_step = float(seal_cycles) / max(1.0, float(decay_cycles))
        self.seal_thresh = float(seal_thresh)

        self.register_buffer("charge", torch.zeros(max_slots, dtype=torch.float32, device=DEVICE))
        self.register_buffer("mask", torch.zeros(max_slots, dtype=torch.float32, device=DEVICE))
        self.register_buffer("stabs", torch.zeros(max_slots, dtype=torch.float32, device=DEVICE))

    @torch.no_grad()
    def reset_gpu(self):
        self.charge.zero_()
        self.mask.zero_()

    @torch.no_grad()
    def step_gpu(self, n_sec: int, c_flow_mat: torch.Tensor):
        sub_flow = torch.abs(c_flow_mat[:n_sec, :n_sec])
        rip = torch.sum(sub_flow, dim=1) + torch.sum(sub_flow, dim=0)
        charge_gain = 1.0 + torch.clamp(rip * 2.0, 0.0, 1.5)

        cur_stabs = self.stabs[:n_sec]
        cur_charge = self.charge[:n_sec]

        updated_charge = torch.where(
            cur_stabs >= self.seal_thresh,
            torch.clamp(cur_charge + charge_gain, max=self.seal_cycles),
            torch.clamp(cur_charge - self.decay_step, min=0.0)
        )
        self.charge[:n_sec].copy_(updated_charge)

        cur_mask = (self.mask[:n_sec] > 0.5) & (updated_charge >= (self.seal_cycles * 0.20))
        ready = (~cur_mask) & (updated_charge >= self.seal_cycles)
        activate_ready = torch.sum(ready.int()) >= 2
        final_mask = torch.where(activate_ready, cur_mask | ready, cur_mask)
        self.mask[:n_sec].copy_(final_mask.float())


class AmodalActionIntegratorGPU(nn.Module):
    def __init__(self, sensitivity: float = 0.11, intent_gain: float = 2.4):
        super().__init__()
        self.sensitivity = sensitivity
        self.intent_gain = intent_gain
        self.register_buffer("persistence", torch.zeros(1, dtype=torch.float32, device=DEVICE))
        self.register_buffer("last_chord_768", torch.zeros(768, dtype=torch.float32, device=DEVICE))
        self.register_buffer("state_16x768", torch.zeros((16, 768), dtype=torch.float32, device=DEVICE))

    @torch.no_grad()
    def step_gpu(self, raw_wave_16x768: torch.Tensor, temp_ry: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        centered = raw_wave_16x768 - raw_wave_16x768.mean(dim=0, keepdim=True)
        normed = F.normalize(centered + 1e-6, p=2, dim=-1)
        gram = torch.matmul(normed, normed.T)
        projected = F.normalize(torch.matmul(gram, raw_wave_16x768) + 1e-6, p=2, dim=-1) * torch.norm(raw_wave_16x768, dim=-1, keepdim=True)

        chord = projected[-1] - projected[0]
        mag = torch.norm(chord)
        last_mag = torch.norm(self.last_chord_768)
        cos_th = torch.sum(chord * self.last_chord_768) / (mag * last_mag + 1e-6)

        grow = (mag > 0.015) & (last_mag > 1e-4) & (cos_th > 0.60)
        new_pers = torch.where(
            grow,
            torch.clamp(self.persistence + 0.09, max=1.0),
            self.persistence * 0.92
        )
        self.persistence.copy_(new_pers)
        self.last_chord_768.copy_(chord)

        smooth = 0.88 - (self.sensitivity * 0.1)
        gain = self.sensitivity * self.intent_gain
        ry_clamped = torch.clamp(temp_ry * 0.5, -0.4, 0.9)
        active_boost = (1.0 + self.persistence * 5.0) * (1.0 + ry_clamped)

        step_delta = projected * (gain * active_boost * (1.0 - smooth))
        self.state_16x768.mul_(smooth).add_(step_delta)

        s_norm = torch.norm(self.state_16x768, dim=-1, keepdim=True)
        self.state_16x768.copy_(
            torch.where(s_norm > 8.0, (self.state_16x768 / (s_norm + 1e-6)) * 8.0, self.state_16x768)
        )
        return self.state_16x768, self.persistence


class AmodalMontyColumnGPU(nn.Module):
    def __init__(self, role: str, geom: dict, num_columns: int = 4096, k_active: int = 80, num_slots: int = 32):
        super().__init__()
        self.role = role
        self.geom = geom
        self.n_pairs = geom["n_pairs"]
        self.num_columns = num_columns
        self.k_active = k_active
        self.num_slots = num_slots
        self.tau_sec = REGION_TAU_SEC.get(role, 0.5)

        if role == "FCz":
            aperture = geom["micro_mask"] * 1.15 + geom["meso_mask"] * 0.85 + geom["macro_mask"] * 0.65
        elif role == "F3":
            aperture = geom["left_mask"] * 1.15 + geom["right_mask"] * 0.75 + geom["meso_mask"] * 0.90
        elif role == "F4":
            aperture = geom["right_mask"] * 1.15 + geom["left_mask"] * 0.75 + geom["meso_mask"] * 0.90
        elif role == "AFz":
            aperture = geom["meso_mask"] * 1.15 + geom["macro_mask"] * 0.95 + geom["micro_mask"] * 0.75
        else:  # Fpz
            aperture = geom["macro_mask"] * 1.20 + geom["meso_mask"] * 0.95 + geom["micro_mask"] * 0.70
        aperture = aperture / (aperture.mean() + 1e-6)
        self.register_buffer("receptive_aperture", aperture)

        role_seed = sum(ord(c) for c in role) * 137 + 777
        gen = torch.Generator(device=DEVICE).manual_seed(role_seed)
        rf_pos = F.normalize(torch.randn((768, num_columns), generator=gen, device=DEVICE), p=2, dim=0)
        rf_neg = torch.roll(rf_pos, shifts=num_columns // 2, dims=1)
        self.register_buffer("rf_pos", rf_pos)
        self.register_buffer("rf_neg", rf_neg)

        self.register_buffer("W_out", torch.zeros((num_slots * self.n_pairs, num_columns), device=DEVICE))
        self.register_buffer("W_topdown_sdr", torch.eye(num_columns, device=DEVICE) * 0.4)
        self.register_buffer("l23_pooled_sdr", torch.zeros(num_columns, device=DEVICE))
        self.register_buffer("upward_sdr_anomaly", torch.zeros(num_columns, device=DEVICE))
        self.register_buffer("predicted_32xP", torch.zeros((num_slots, self.n_pairs), device=DEVICE))
        self.register_buffer("anomaly_32xP", torch.zeros((num_slots, self.n_pairs), device=DEVICE))
        self.register_buffer("baseline_loss", torch.tensor(0.020, dtype=torch.float32, device=DEVICE))

        sdr_proj = torch.randn((num_columns, 768), generator=gen, device=DEVICE) / math.sqrt(k_active)
        self.register_buffer("sdr_to_768", sdr_proj)
        self.action_integrator = AmodalActionIntegratorGPU()
        self.seals = GPUSealEngine(MAX_SLOTS)
        self.register_buffer("delta_cycle_buf", torch.zeros((2, MAX_SLOTS, 768), device=DEVICE))
        self.register_buffer("virtual_iplv", torch.zeros((32, self.n_pairs), device=DEVICE))
        self.register_buffer("virtual_rip", torch.zeros((32, self.n_pairs), device=DEVICE))
        self.register_buffer("virtual_5x32x120", torch.zeros((NUM_BANDS, 32, self.n_pairs), device=DEVICE))
        self.buf_ptr = 0

    @torch.no_grad()
    def synthesize_virtual_gpu(self, master_iplv: torch.Tensor, master_rip: torch.Tensor,
                               master_5x32x120: torch.Tensor, bleed_scale: float = 0.65,
                               parent_topdown_32xP: Optional[torch.Tensor] = None,
                               child_anomaly_32xP: Optional[torch.Tensor] = None,
                               use_monty_operator: bool = True,
                               dt: float = 0.016):
        """
        КАНОНИЧЕСКАЯ ПРОЕКЦИЯ МАСШТАБА (ОДИНАКОВАЯ СТРУКТУРА ДЛЯ ВСЕХ РЕГИОНОВ):
        Все 5 полос [Delta, Theta, Beta, Gamma, Ripples] передаются без частотного обрезания.
        Регион применяет только свою пространственную апертуру receptive_aperture и свою
        постоянную времени интегрирования alpha = dt / tau_sec.
        """
        alpha = float(min(0.85, max(0.03, dt / max(0.016, self.tau_sec))))
        aperture = self.receptive_aperture

        if self.tau_sec >= 1.5:
            k_smooth = 5
        elif self.tau_sec >= 0.4:
            k_smooth = 3
        else:
            k_smooth = 1

        if k_smooth > 1:
            pad = k_smooth // 2
            flat_b = master_5x32x120.permute(0, 2, 1).reshape(NUM_BANDS * self.n_pairs, 1, self.num_slots)
            smoothed_b = F.avg_pool1d(F.pad(flat_b, (pad, pad), mode="replicate"), kernel_size=k_smooth, stride=1)
            scaled_5x32x120 = smoothed_b.view(NUM_BANDS, self.n_pairs, self.num_slots).permute(0, 2, 1) * aperture.unsqueeze(0) * bleed_scale
        else:
            scaled_5x32x120 = master_5x32x120 * aperture.unsqueeze(0) * bleed_scale

        tgt_iplv = scaled_5x32x120[BAND_GAMMA]
        tgt_rip  = scaled_5x32x120[BAND_RIPPLES]

        if parent_topdown_32xP is not None:
            w_p = 0.35 if use_monty_operator else 0.20
            tgt_iplv = tgt_iplv * (1.0 - w_p) + (parent_topdown_32xP * aperture) * w_p
        if child_anomaly_32xP is not None:
            w_c = 0.40 if use_monty_operator else 0.25
            tgt_iplv = tgt_iplv + (child_anomaly_32xP * aperture) * w_c

        scaled_5x32x120[BAND_GAMMA] = tgt_iplv

        self.virtual_iplv.lerp_(tgt_iplv, alpha)
        self.virtual_rip.lerp_(tgt_rip, alpha)
        self.virtual_5x32x120.lerp_(scaled_5x32x120, alpha)
        return self.virtual_iplv, self.virtual_rip, self.virtual_5x32x120

    @torch.no_grad()
    def forward_gpu(self, raw_iplv_32xP: torch.Tensor, raw_rip_32xP: torch.Tensor,
                    bands_5x32x120: torch.Tensor,
                    n_sec: int, cur_sec: int, is_tick: bool, dt: float,
                    top_down_parent_sdr: Optional[torch.Tensor] = None,
                    bottom_up_child_anomaly: Optional[torch.Tensor] = None,
                    enable_monty_sdr: bool = True) -> dict:
        """
        100% ИДЕНТИЧНАЯ КАНОНИЧЕСКАЯ ФОРМУЛА РАБОЧЕЙ ПАМЯТИ ДЛЯ ВСЕХ 5 РЕГИОНОВ:
        В каждом регионе все 5 ритмов (Delta, Theta, Beta, Gamma, Ripples) складываются
        по единому каноническому закону.
        """
        proj_T = self.geom["proj_Px768"]
        raw_delta_32xP = bands_5x32x120[BAND_DELTA]
        raw_theta_32xP = bands_5x32x120[BAND_THETA]
        raw_beta_32xP  = bands_5x32x120[BAND_BETA]

        nested_drive_32xP = (
            raw_delta_32xP * 0.20 +
            raw_theta_32xP * 0.20 +
            raw_beta_32xP  * 0.15 +
            raw_iplv_32xP  * 0.25 +
            raw_rip_32xP   * 0.20
        )

        x_pos_768 = torch.matmul(torch.relu(nested_drive_32xP), proj_T)
        x_neg_768 = torch.matmul(torch.relu(-nested_drive_32xP), proj_T)
        z_32x768 = x_pos_768 - x_neg_768

        alpha_tau = min(0.85, max(0.02, dt / max(0.016, self.tau_sec)))

        if enable_monty_sdr:
            overlap = (torch.matmul(x_pos_768, self.rf_pos) + torch.matmul(x_neg_768, self.rf_neg)) / 12.0

            pred_from_parent = None
            if top_down_parent_sdr is not None:
                pred_from_parent = torch.mv(self.W_topdown_sdr, top_down_parent_sdr)
                overlap = overlap + pred_from_parent.unsqueeze(0) * 0.25

            if bottom_up_child_anomaly is not None:
                overlap = overlap + bottom_up_child_anomaly.unsqueeze(0) * 0.45

            _, active_idx = torch.topk(overlap, self.k_active, dim=-1)
            sdr_seq = torch.zeros((self.num_slots, self.num_columns), device=DEVICE)
            sdr_seq.scatter_(1, active_idx, 1.0)
            sdr_inst = torch.mean(sdr_seq, dim=0)

            self.l23_pooled_sdr.mul_(1.0 - alpha_tau).add_(sdr_inst, alpha=alpha_tau)

            if pred_from_parent is not None and top_down_parent_sdr is not None:
                sdr_err = sdr_inst - pred_from_parent
                self.upward_sdr_anomaly.copy_(torch.relu(sdr_err))
                p_energy = torch.sum(top_down_parent_sdr ** 2) + 1.0
                self.W_topdown_sdr.mul_(0.9998).add_(
                    torch.outer(sdr_err, top_down_parent_sdr) * (0.03 / p_energy)
                )
            else:
                self.upward_sdr_anomaly.copy_(sdr_inst * 0.15)

            sdr_anom_norm = torch.norm(self.upward_sdr_anomaly) / math.sqrt(self.k_active)

            real_flat = nested_drive_32xP.reshape(-1)
            pred_flat = torch.mv(self.W_out, self.l23_pooled_sdr)
            error_flat = real_flat - pred_flat
            self.predicted_32xP.copy_(pred_flat.view(self.num_slots, self.n_pairs))
            self.anomaly_32xP.copy_(error_flat.view(self.num_slots, self.n_pairs))
            loss_t = torch.mean(error_flat ** 2)

            surprise_t = torch.clamp(
                torch.relu((loss_t - self.baseline_loss) / (self.baseline_loss + 1e-5)) + sdr_anom_norm * 0.3,
                0.0, 2.5
            )
            self.baseline_loss.mul_(0.985).add_(loss_t * 0.015)

            state_energy = torch.sum(self.l23_pooled_sdr ** 2) + 1e-4
            eta_t = torch.clamp(0.08 * (1.0 + surprise_t * 0.5), max=0.25) / state_energy
            self.W_out.mul_(0.9995).add_(torch.outer(error_flat, self.l23_pooled_sdr) * eta_t)

            sdr_7x4096 = F.adaptive_avg_pool1d(sdr_seq.T.unsqueeze(0), 7).squeeze(0).T
            sdr_tokens_7x768 = torch.matmul(sdr_7x4096, self.sdr_to_768)
        else:
            self.l23_pooled_sdr.zero_()
            self.upward_sdr_anomaly.zero_()
            self.predicted_32xP.lerp_(nested_drive_32xP, alpha_tau)
            diff_wm = nested_drive_32xP - self.predicted_32xP
            self.anomaly_32xP.copy_(diff_wm)
            loss_t = torch.mean(diff_wm ** 2)
            surprise_t = torch.clamp((loss_t - self.baseline_loss) / (self.baseline_loss + 1e-5), 0.0, 2.5)
            self.baseline_loss.mul_(0.985).add_(loss_t * 0.015)
            sdr_tokens_7x768 = F.adaptive_avg_pool1d(z_32x768.T.unsqueeze(0), 7).squeeze(0).T

        z_on_16x768  = F.adaptive_avg_pool1d(x_pos_768.T.unsqueeze(0), 16).squeeze(0).T
        z_off_16x768 = F.adaptive_avg_pool1d(x_neg_768.T.unsqueeze(0), 16).squeeze(0).T

        chord_768 = z_32x768[-1] - z_32x768[0]
        chord_unit = F.normalize(chord_768.unsqueeze(0) + 1e-6, p=2, dim=-1)
        rel_z = z_32x768 - z_32x768[0:1]
        sagitta_32x768 = rel_z - torch.sum(rel_z * chord_unit, dim=-1, keepdim=True) * chord_unit
        sagitta_16x768 = F.adaptive_avg_pool1d(sagitta_32x768.T.unsqueeze(0), 16).squeeze(0).T
        temp_asym_16x768 = z_32x768[16:32] - z_32x768[0:16]

        dynamic_wm    = F.adaptive_avg_pool1d(nested_drive_32xP.T.unsqueeze(0), n_sec).squeeze(0).T
        dynamic_theta = F.adaptive_avg_pool1d(raw_theta_32xP.T.unsqueeze(0), n_sec).squeeze(0).T
        dynamic_delta = F.adaptive_avg_pool1d(raw_delta_32xP.T.unsqueeze(0), n_sec).squeeze(0).T
        z_slots = torch.matmul(dynamic_wm, proj_T)

        kuramoto_r = torch.clamp(torch.norm(dynamic_wm.mean(dim=0)) / 10.0, 0.0, 1.0)

        cur_s = cur_sec % n_sec
        x_local  = torch.clamp(torch.sum((dynamic_theta[cur_s] * 0.65 + dynamic_wm[cur_s] * 0.35) * self.geom["dx"]) / 30.0, -1.0, 1.0)
        y_global = torch.clamp(torch.sum((dynamic_delta[cur_s] * 0.65 + dynamic_wm[cur_s] * 0.35) * self.geom["dy"]) / 30.0, -1.0, 1.0)

        slot_x = torch.matmul(dynamic_theta * 0.5 + dynamic_wm * 0.5, self.geom["dx"])
        slot_y = torch.matmul(dynamic_delta * 0.5 + dynamic_wm * 0.5, self.geom["dy"])
        slot_norm_coord = (torch.atan2(slot_y, slot_x) + math.pi) / (2.0 * math.pi)

        npast = torch.norm(raw_iplv_32xP[0])
        nfut = torch.norm(raw_iplv_32xP[-1])
        temp_asym_scalar = (nfut - npast) / (nfut + npast + 1e-6)

        dyn_rip_768 = torch.matmul(
            F.adaptive_avg_pool1d(raw_rip_32xP.T.unsqueeze(0), n_sec).squeeze(0).T,
            proj_T
        )
        dyn_delta_768 = torch.matmul(dynamic_delta, proj_T)

        diff_rip   = dyn_rip_768.unsqueeze(1) - dyn_rip_768.unsqueeze(0)
        diff_delta = dyn_delta_768.unsqueeze(1) - dyn_delta_768.unsqueeze(0)
        diff_joint = diff_rip * 0.55 + diff_delta * 0.45

        c_flow_mat = torch.norm(diff_joint, dim=-1)
        net_leads = torch.sum(diff_joint.sum(dim=1) - diff_joint.sum(dim=0), dim=-1)
        order_gpu = torch.argsort(net_leads, descending=True)

        ordered_slots = z_slots[order_gpu]
        root_vec = ordered_slots[0:1]
        root_leads = c_flow_mat[order_gpu[0], order_gpu]

        dot = torch.sum(ordered_slots * root_vec, dim=-1, keepdim=True) / (torch.sum(root_vec ** 2) + 1e-7)
        ortho = ordered_slots - dot * root_vec
        ortho_norm = F.normalize(ortho + 1e-6, p=2, dim=-1) * torch.norm(ordered_slots, dim=-1, keepdim=True)

        is_supset = (root_leads >= 0.03).unsqueeze(-1).float()
        composed_slots = root_vec + is_supset * ortho_norm * 0.35 + (1.0 - is_supset) * ordered_slots * 0.25
        tree_16x768 = F.adaptive_avg_pool1d(composed_slots.T.unsqueeze(0), 16).squeeze(0).T

        beta_energy  = torch.mean(torch.abs(raw_beta_32xP))
        gamma_energy = torch.mean(torch.abs(raw_iplv_32xP)) + torch.mean(torch.abs(raw_rip_32xP)) * 0.5
        gamma_gate   = gamma_energy / (gamma_energy + beta_energy + 1e-5)

        oldest = (self.buf_ptr + 1) % 2
        drift_cos = torch.sum(
            F.normalize(z_slots + 1e-6, p=2, dim=-1) * F.normalize(self.delta_cycle_buf[oldest, :n_sec] + 1e-6, p=2, dim=-1),
            dim=-1
        )
        raw_stab = torch.clamp((drift_cos * 0.5 + 0.5) * (0.2 + 0.8 * kuramoto_r), 0.0, 1.0)
        stab_alpha = 0.35 if is_tick else min(0.15, dt * 4.0)
        self.seals.stabs[:n_sec].mul_(1.0 - stab_alpha).add_(raw_stab * stab_alpha)
        self.seals.step_gpu(n_sec, c_flow_mat)

        if is_tick:
            self.delta_cycle_buf[self.buf_ptr, :n_sec].copy_(z_slots)
            self.buf_ptr = oldest

        return {
            "z_slots": z_slots,
            "slot_norm_coord": slot_norm_coord,
            "order_gpu": order_gpu,
            "c_flow_mat": c_flow_mat,
            "tree_16x768": tree_16x768,
            "z_on_16x768": z_on_16x768,
            "z_off_16x768": z_off_16x768,
            "sagitta_16x768": sagitta_16x768,
            "temp_asym_16x768": temp_asym_16x768,
            "sdr_tokens_7x768": sdr_tokens_7x768,
            "kuramoto_r": kuramoto_r,
            "x_local": x_local,
            "y_global": y_global,
            "temp_asym_scalar": temp_asym_scalar,
            "gamma_gate": gamma_gate,
            "loss": loss_t,
            "surprise": surprise_t,
        }

```

# musicgen_fast_kernels.py
```musicgen_fast_kernels.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: ZERO-SEAM LOOKAHEAD ENCODEC DECODER & PURE B=1 FLASH-ATTN KERNELS
===================================================================================
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn.functional as F

from audiocraft.models.lm import LMModel
from audiocraft.modules.transformer import (
    StreamingMultiheadAttention,
    StreamingTransformer,
    create_sin_embedding
)
from audiocraft.modules.conditioners import T5Conditioner

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_T5_TOKENS = 64
KV_BUFFER_CAPACITY = 2048

ACTIVE_T5_EMBEDS: Optional[torch.Tensor] = None
_STATIC_SIN_EMB_CACHE = {}

_orig_complete_kv = StreamingMultiheadAttention._complete_kv
_orig_t5_forward = T5Conditioner.forward


def set_active_t5_embeds(embeds: Optional[torch.Tensor]):
    global ACTIVE_T5_EMBEDS
    ACTIVE_T5_EMBEDS = embeds


@torch.no_grad()
def invalidate_cross_attention_cache(lm: LMModel):
    for layer in lm.transformer.layers:
        if layer.cross_attention is not None and hasattr(layer.cross_attention, '_streaming_state'):
            layer.cross_attention._streaming_state.pop('cross_k', None)
            layer.cross_attention._streaming_state.pop('cross_v', None)


def fast_complete_kv(self, k, v):
    if self.cross_attention or not self._is_streaming:
        return _orig_complete_kv(self, k, v)

    if (not hasattr(self, '_persistent_k') or
            self._persistent_k.shape[0] != k.shape[0] or
            self._persistent_k.ndim != k.ndim or
            self._persistent_k.shape[1] != k.shape[1] or
            self._persistent_k.dtype != k.dtype):
        shape_k = list(k.shape)
        shape_k[2] = KV_BUFFER_CAPACITY
        self._persistent_k = torch.zeros(shape_k, device=k.device, dtype=k.dtype)
        self._persistent_v = torch.zeros(shape_k, device=v.device, dtype=v.dtype)

    curr_len = self._streaming_state.get('curr_len', 0)
    slen = k.shape[2]
    static_k = self._persistent_k
    static_v = self._persistent_v

    if curr_len + slen > KV_BUFFER_CAPACITY:
        keep = KV_BUFFER_CAPACITY // 2
        static_k[:, :, :keep, :].copy_(static_k[:, :, curr_len - keep:curr_len, :])
        if v is not k:
            static_v[:, :, :keep, :].copy_(static_v[:, :, curr_len - keep:curr_len, :])
        curr_len = keep

    new_len = curr_len + slen
    static_k[:, :, curr_len:new_len, :] = k
    nk = static_k[:, :, :new_len, :]
    if v is not k:
        static_v[:, :, curr_len:new_len, :] = v
        nv = static_v[:, :, :new_len, :]
    else:
        nv = nk

    self._streaming_state['curr_len'] = new_len
    return nk, nv


def fast_apply_rope(self, query: torch.Tensor, key: torch.Tensor):
    past_keys_offset = self._streaming_state.get('curr_len', 0)
    return self.rope.rotate_qk(query, key, start=past_keys_offset, time_dim=2)


def fast_mha_forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                     key_padding_mask=None, need_weights=False, attn_mask=None,
                     average_attn_weights=True, is_causal=False):
    dtype = query.dtype
    B, T_q, C = query.shape
    H = self.num_heads
    D = C // H

    if self.cross_attention:
        q = F.linear(query, self._q_weight, self._q_bias)
        if self.qk_layer_norm:
            q = self.q_layer_norm(q)
        q = q.view(B, T_q, H, D).transpose(1, 2).contiguous()

        state = self._streaming_state
        if self._is_streaming and 'cross_k' in state:
            k = state['cross_k']
            v = state['cross_v']
        else:
            k = F.linear(key, self._k_weight, self._k_bias)
            v = F.linear(value, self._v_weight, self._v_bias)
            if self.qk_layer_norm:
                k = self.k_layer_norm(k)
            T_k = k.shape[1]
            k = k.view(B, T_k, H, D).transpose(1, 2).contiguous()
            v = v.view(B, T_k, H, D).transpose(1, 2).contiguous()
            if self._is_streaming:
                state['cross_k'] = k
                state['cross_v'] = v
        use_causal = False
    else:
        projected = F.linear(query, self.in_proj_weight, self.in_proj_bias)
        packed = projected.view(B, T_q, 3, H, D).permute(2, 0, 3, 1, 4)
        q = packed[0].contiguous()
        k = packed[1]
        v = packed[2]

        if self.rope is not None:
            past_keys_offset = self._streaming_state.get('curr_len', 0)
            q, k = self.rope.rotate_qk(q, k, start=past_keys_offset, time_dim=2)
        k, v = self._complete_kv(k, v)
        use_causal = (T_q > 1) and (T_q == k.shape[2])

    if self.attention_as_float32:
        q, k, v = q.float(), k.float(), v.float()

    x = F.scaled_dot_product_attention(q, k, v, is_causal=use_causal, dropout_p=0.0)
    x = x.to(dtype).transpose(1, 2).reshape(B, T_q, C)
    return self.out_proj(x), None


def fast_transformer_forward(self, x: torch.Tensor, *args, **kwargs):
    B, T, C = x.shape
    offset_int = int(self._streaming_state.get('offsets', 0))

    if self.positional_embedding in ['sin', 'sin_rope']:
        cache_key = (C, x.device, x.dtype)
        if cache_key not in _STATIC_SIN_EMB_CACHE:
            pos = torch.arange(65536, device=x.device).view(1, -1, 1)
            sin_emb = (create_sin_embedding(pos, C, max_period=self.max_period, dtype=torch.float32) * self.positional_scale).to(x.dtype)
            _STATIC_SIN_EMB_CACHE[cache_key] = sin_emb
        safe_off = offset_int % (65536 - T - 1)
        x = x + _STATIC_SIN_EMB_CACHE[cache_key][:, safe_off:safe_off + T, :]

    for layer in self.layers:
        x = layer(x, *args, **kwargs)

    if self._is_streaming:
        self._streaming_state['offsets'] = offset_int + T
    return x


def intercepted_t5_forward(self, inputs):
    if ACTIVE_T5_EMBEDS is not None:
        target_device = self.output_proj.weight.device
        target_dtype = self.output_proj.weight.dtype
        embeds = ACTIVE_T5_EMBEDS
        if embeds.device != target_device or embeds.dtype != target_dtype:
            embeds = embeds.to(device=target_device, dtype=target_dtype)
        if embeds.ndim == 2:
            embeds = embeds.unsqueeze(0)
        b_size = (
            inputs['input_ids'].shape[0] if ('input_ids' in inputs)
            else (inputs['attention_mask'].shape[0] if 'attention_mask' in inputs else 1)
        )
        if embeds.shape[0] != b_size:
            embeds = embeds.expand(b_size, -1, -1)
        mask = torch.ones((embeds.shape[0], embeds.shape[1]), device=target_device, dtype=torch.long)
        return self.output_proj(embeds), mask
    return _orig_t5_forward(self, inputs)


def apply_audiocraft_fast_patches():
    StreamingMultiheadAttention._complete_kv = fast_complete_kv
    StreamingMultiheadAttention._apply_rope = fast_apply_rope
    StreamingMultiheadAttention.forward = fast_mha_forward
    StreamingTransformer.forward = fast_transformer_forward
    T5Conditioner.forward = intercepted_t5_forward


def prepare_lm_fast_weights(lm: LMModel):
    for layer in lm.transformer.layers:
        if layer.cross_attention is not None:
            ca = layer.cross_attention
            if not ca.custom:
                ca.custom = True
                ca.in_proj_weight = ca.mha.in_proj_weight
                ca.in_proj_bias = ca.mha.in_proj_bias
                ca.out_proj = ca.mha.out_proj
            dim = ca.in_proj_weight.shape[0] // 3
            ca._q_weight = ca.in_proj_weight[:dim].contiguous()
            ca._k_weight = ca.in_proj_weight[dim:2 * dim].contiguous()
            ca._v_weight = ca.in_proj_weight[2 * dim:].contiguous()
            ca._q_bias = ca.in_proj_bias[:dim].contiguous() if ca.in_proj_bias is not None else None
            ca._k_bias = ca.in_proj_bias[dim:2 * dim].contiguous() if ca.in_proj_bias is not None else None
            ca._v_bias = ca.in_proj_bias[2 * dim:].contiguous() if ca.in_proj_bias is not None else None

    lm._fused_head_w_T = torch.stack([l.weight.T for l in lm.linears], dim=0).contiguous()
    lm._fused_head_b = torch.stack([l.bias for l in lm.linears], dim=0).contiguous() if lm.linears[0].bias is not None else None

    vocab_sz = lm.emb[0].weight.shape[0]
    lm._fused_emb_weight = torch.cat([lm.emb[k].weight for k in range(4)], dim=0).contiguous()
    lm._emb_offsets = (torch.arange(4, device=lm._fused_emb_weight.device) * vocab_sz).view(1, 4, 1)


def encode_clean_64_t5(t5_cond, prompt_text: str) -> torch.Tensor:
    text_clean = prompt_text.strip()
    if not text_clean:
        inp = t5_cond.t5_tokenizer([""], return_tensors='pt', padding=True).to(DEVICE)
        act_emb = t5_cond.t5(**inp).last_hidden_state[0].float()
    else:
        inp = t5_cond.t5_tokenizer([text_clean], return_tensors='pt', padding=True, truncation=True, max_length=MAX_T5_TOKENS).to(DEVICE)
        act_emb = t5_cond.t5(**inp).last_hidden_state[0].float()

    L_act = act_emb.shape[0]
    if L_act == MAX_T5_TOKENS:
        return act_emb
    repeats = (MAX_T5_TOKENS // max(1, L_act)) + 1
    return act_emb.repeat(repeats, 1)[:MAX_T5_TOKENS].contiguous()


class ExactStreamingEncodecDecoder:
    def __init__(self, compression_model, pad_tokens: int = 32, lookahead_tokens: int = 8):
        self.compression_model = compression_model
        self.pad_tokens = max(16, int(pad_tokens))
        self.lookahead_tokens = max(4, int(lookahead_tokens))
        self.committed_history: Optional[torch.Tensor] = None
        self.pending_lookahead: Optional[torch.Tensor] = None

    def reset(self):
        self.committed_history = None
        self.pending_lookahead = None

    @torch.no_grad()
    def decode_exact_tokens(self, new_tokens: torch.Tensor) -> torch.Tensor:
        B, K, T_new = new_tokens.shape
        if T_new == 0:
            return torch.zeros((B, 1, 0), device=new_tokens.device, dtype=torch.float32)

        if self.pending_lookahead is None:
            work_tokens = new_tokens
        else:
            work_tokens = torch.cat([self.pending_lookahead, new_tokens], dim=-1)

        total_work = work_tokens.shape[-1]
        if total_work <= self.lookahead_tokens:
            self.pending_lookahead = work_tokens
            decoded_full = self.compression_model.decode(work_tokens, None)
            return decoded_full

        emit_count = total_work - self.lookahead_tokens
        tokens_to_emit = work_tokens[:, :, :emit_count]
        self.pending_lookahead = work_tokens[:, :, emit_count:]

        if self.committed_history is None:
            total_ctx = work_tokens
            actual_left_pad = 0
        else:
            ctx_left = self.committed_history[:, :, -self.pad_tokens:]
            actual_left_pad = ctx_left.shape[-1]
            total_ctx = torch.cat([ctx_left, work_tokens], dim=-1)

        if self.committed_history is None:
            self.committed_history = tokens_to_emit
        else:
            self.committed_history = torch.cat([self.committed_history, tokens_to_emit], dim=-1)[:, :, -512:]

        decoded_full = self.compression_model.decode(total_ctx, None)
        start_sample = actual_left_pad * 640
        end_sample = start_sample + emit_count * 640
        return decoded_full[..., start_sample:end_sample]

```

# neuro_spectral_frontend.py
```neuro_spectral_frontend.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: FULL-RANK 96,000-D CAUSAL SPECTRAL FRONTEND (ZERO DIMENSION REDUCTION)
===================================================================================
- Никакого схлопывания 32 слотов в один: 32 слота представляют 32 каузальных
  микро-горизонта времени и частоты (шаг 16 мс), давая 5 × 5 × 32 × 120 = 96,000
  линейно независимых мод рабочей памяти.
- Никакой модуляции cos(phi_theta - slot_angles), создававшей 1-секундные волны.
===================================================================================
"""

from __future__ import annotations
from typing import Optional
import time
import math
import threading
import torch
import torch.nn as nn
import torch.nn.functional as F
from pylsl import StreamInlet, resolve_streams

from neuro_heterarchy_core import DEVICE, COORDS_X, COORDS_Y, parse_stream_identity, CANONICAL_ROLES
from neuro_vram_bus import (
    REGION_ROLES,
    EXTENDED_ROLE_TO_FUNCTIONAL,
    NUM_SLOTS,
)

BUF_SIZE = 256
FFT_SLOW = 1024
NUM_CHANNELS = 16
NUM_MAX_DEVICES = 16
TWO_PI = 2.0 * math.pi


@torch.no_grad()
def build_scalable_dipole_geometry_gpu(coords_x_np, coords_y_np, chunk_limit: int = 65536) -> dict:
    cx = torch.tensor(coords_x_np, dtype=torch.float32, device=DEVICE)
    cy = torch.tensor(coords_y_np, dtype=torch.float32, device=DEVICE)
    n_ch = cx.shape[0]

    idxs = torch.triu_indices(n_ch, n_ch, offset=1, device=DEVICE)
    i_idx, j_idx = idxs[0], idxs[1]
    n_pairs = i_idx.shape[0]

    dip_x = 0.5 * (cx[i_idx] + cx[j_idx]).unsqueeze(0)
    dip_y = 0.5 * (cy[i_idx] + cy[j_idx]).unsqueeze(0)
    dx = cx[j_idx] - cx[i_idx]
    dy = cy[j_idx] - cy[i_idx]
    dist_mm = torch.hypot(dx, dy).unsqueeze(0)

    col_x = torch.linspace(-12.0, 12.0, 32, device=DEVICE)
    col_y = torch.linspace(-12.0, 12.0, 24, device=DEVICE)
    grid_y, grid_x = torch.meshgrid(col_y, col_x, indexing="ij")
    cols_x = grid_x.reshape(768, 1)
    cols_y = grid_y.reshape(768, 1)
    angle_col = torch.atan2(cols_y, cols_x)

    proj_768xP = torch.empty((768, n_pairs), dtype=torch.float32, device=DEVICE)
    for start in range(0, n_pairs, chunk_limit):
        end = min(start + chunk_limit, n_pairs)
        d_sq = (cols_x - dip_x[:, start:end]) ** 2 + (cols_y - dip_y[:, start:end]) ** 2
        ang_dip = torch.atan2(dy[start:end], dx[start:end]).unsqueeze(0)
        ang_mod = 0.5 * (1.0 + torch.cos(2.0 * (angle_col - ang_dip)))
        proj_768xP[:, start:end] = torch.exp(-d_sq / 28.0) * (0.4 + 0.6 * ang_mod)

    proj_768xP = F.normalize(proj_768xP, p=2, dim=1)

    norm_dx = dx / (torch.norm(dx) + 1e-6)
    norm_dy = dy / (torch.norm(dy) + 1e-6)
    proj_2d = torch.stack([norm_dx, norm_dy], dim=1)

    return {
        "n_channels": n_ch,
        "n_pairs": n_pairs,
        "i_idx": i_idx,
        "j_idx": j_idx,
        "dip_x": dip_x,
        "dip_y": dip_y,
        "dx": dx,
        "dy": dy,
        "proj_2d": proj_2d,
        "proj_768xP": proj_768xP,
        "proj_Px768": proj_768xP.T.contiguous(),
        "micro_mask": (dist_mm < 9.5).float(),
        "meso_mask":  ((dist_mm >= 9.5) & (dist_mm < 16.5)).float(),
        "macro_mask": (dist_mm >= 16.5).float(),
        "left_mask":  (dip_x <= 0.0).float(),
        "right_mask": (dip_x > 0.0).float(),
    }


GEOM_GPU = build_scalable_dipole_geometry_gpu(COORDS_X, COORDS_Y)
build_cortical_dipole_geometry_gpu = build_scalable_dipole_geometry_gpu


class DirectGPUSpectralFrontend(nn.Module):
    def __init__(self, geom: dict, gamma_max: float = 100.0):
        super().__init__()
        self.geom = geom
        self.gamma_max = gamma_max
        self.inlets = [None] * NUM_MAX_DEVICES
        self.stream_uids = [""] * NUM_MAX_DEVICES
        self.stream_names = [""] * NUM_MAX_DEVICES
        self.stream_roles = ["FCz"] * NUM_MAX_DEVICES
        self.stream_users = ["User1"] * NUM_MAX_DEVICES
        self.last_pull_time = [0.0] * NUM_MAX_DEVICES
        self.device_fs = [250.0] * NUM_MAX_DEVICES
        self.connected_uids = set()
        self._lsl_lock = threading.Lock()

        self.register_buffer("raw_buf_gpu", torch.zeros((NUM_MAX_DEVICES, NUM_CHANNELS, BUF_SIZE), device=DEVICE))
        self.register_buffer("base_fftfreq_256", torch.fft.fftfreq(BUF_SIZE, d=1.0, device=DEVICE).view(1, 1, BUF_SIZE))
        self.register_buffer("base_rfftfreq_1024", torch.fft.rfftfreq(FFT_SLOW, d=1.0, device=DEVICE))

        t_norm = torch.linspace(0.0, 1.0, BUF_SIZE, device=DEVICE)
        left_taper = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp(t_norm / 0.20, 0.0, 1.0)))
        right_taper = 0.5 * (1.0 + torch.cos(math.pi * torch.clamp((t_norm - 0.94) / 0.06, 0.0, 1.0)))
        apod_win = (left_taper * right_taper).view(1, 1, BUF_SIZE)
        self.register_buffer("apod_window", apod_win)

        # 32 НЕЗАВИСИМЫХ КАУЗАЛЬНЫХ МИКРО-ОКНА ВРЕМЕНИ [1, 32, 1, 256]:
        # Каждый слот s ∈ [0..31] смотрит в свой собственный микро-интервал внутри
        # последних 600 мс (от -600 мс до 0 мс), но стационарно относительно "сейчас",
        # без привязки к синусоиде дельты/теты! Это сохраняет все 32 слота ортогональными
        # и полностью исключает 1-секундную волну!
        slot_centers_t = torch.linspace(0.32, 0.92, NUM_SLOTS, device=DEVICE).view(1, NUM_SLOTS, 1, 1)
        t_grid = t_norm.view(1, 1, 1, BUF_SIZE)

        w_bank_fast = torch.exp(-0.5 * ((t_grid - slot_centers_t) / 0.035) ** 2)
        w_bank_fast = w_bank_fast / (torch.sum(w_bank_fast, dim=-1, keepdim=True) + 1e-6)

        w_bank_med = torch.exp(-0.5 * ((t_grid - slot_centers_t) / 0.065) ** 2)
        w_bank_med = w_bank_med / (torch.sum(w_bank_med, dim=-1, keepdim=True) + 1e-6)

        w_bank_slow = torch.exp(-0.5 * ((t_grid - slot_centers_t) / 0.110) ** 2)
        w_bank_slow = w_bank_slow / (torch.sum(w_bank_slow, dim=-1, keepdim=True) + 1e-6)

        self.register_buffer("w_bank_fast", w_bank_fast)
        self.register_buffer("w_bank_med", w_bank_med)
        self.register_buffer("w_bank_slow", w_bank_slow)

        self.register_buffer("delta_centers", torch.linspace(0.8, 3.5, NUM_SLOTS, device=DEVICE).view(1, NUM_SLOTS, 1, 1))
        self.register_buffer("theta_centers", torch.linspace(4.0, 8.5, NUM_SLOTS, device=DEVICE).view(1, NUM_SLOTS, 1, 1))
        self.register_buffer("beta_centers",  torch.linspace(13.0, 30.0, NUM_SLOTS, device=DEVICE).view(1, NUM_SLOTS, 1, 1))
        self.register_buffer("gamma_centers", torch.linspace(30.0, gamma_max, NUM_SLOTS, device=DEVICE).view(1, NUM_SLOTS, 1, 1))
        self.register_buffer("rip_centers",   torch.linspace(70.0, 100.0, NUM_SLOTS, device=DEVICE).view(1, NUM_SLOTS, 1, 1))

        self.register_buffer("smooth_bands_Dx5x32x120", torch.zeros((NUM_MAX_DEVICES, 5, NUM_SLOTS, geom["n_pairs"]), device=DEVICE))
        self._trace_initialized = False

        self._hotplug_thread = threading.Thread(target=self._background_lsl_loop, daemon=True)
        self._hotplug_thread.start()

    def _background_lsl_loop(self):
        while True:
            try:
                self._poll_lsl_hotplug()
            except Exception:
                pass
            time.sleep(0.8)

    def _poll_lsl_hotplug(self):
        now = time.time()
        streams = resolve_streams(wait_time=0.04)
        live_uids = {s.source_id() for s in streams}
        with self._lsl_lock:
            for i in range(NUM_MAX_DEVICES):
                if self.inlets[i] is not None:
                    if self.stream_uids[i] not in live_uids:
                        self.connected_uids.discard(self.stream_uids[i])
                        self.inlets[i] = None
                        self.stream_uids[i] = ""
                        self.stream_names[i] = ""

            for s in streams:
                uid = s.source_id()
                if uid in self.connected_uids or s.channel_count() != NUM_CHANNELS:
                    continue
                slot = next((i for i, inl in enumerate(self.inlets) if inl is None), None)
                if slot is not None:
                    inl = StreamInlet(s, max_buflen=1, max_chunklen=32, recover=True)
                    self.inlets[slot] = inl
                    self.connected_uids.add(uid)
                    self.stream_uids[slot] = uid
                    self.stream_names[slot] = s.name()
                    self.last_pull_time[slot] = now
                    nom_sps = inl.info().nominal_srate()
                    self.device_fs[slot] = 500.0 if nom_sps > 350.0 else 250.0
                    u, r = parse_stream_identity(s.name())
                    self.stream_users[slot] = u if u else f"User{slot + 1}"
                    self.stream_roles[slot] = r if r else ("FCz" if slot == 0 else CANONICAL_ROLES[slot % len(CANONICAL_ROLES)])
                    print(f"📡 [DIRECT GPU LSL] Подключен аппаратный стрим '{s.name()}' -> Слот {slot}")

    @torch.no_grad()
    def _extract_ciplv_band(self, fft_exp: torch.Tensor, freqs_4d: torch.Tensor, pos_mask: torch.Tensor,
                            centers: torch.Tensor, bw: float, w_kernel_32: torch.Tensor) -> torch.Tensor:
        i_idx, j_idx = self.geom["i_idx"], self.geom["j_idx"]
        filt = torch.exp(-0.5 * ((freqs_4d - centers) / bw) ** 2) * 2.0 * pos_mask.unsqueeze(1)
        Z = torch.fft.ifft(fft_exp * filt, dim=-1)
        P = Z / (torch.abs(Z) + 1e-12)
        cg = P[:, :, i_idx, :] * torch.conj(P[:, :, j_idx, :])
        psi = torch.sum(cg * w_kernel_32, dim=-1)
        re_psi = torch.clamp(torch.real(psi), -0.995, 0.995)
        im_psi = torch.imag(psi)
        ciplv = im_psi / torch.sqrt(1.0 - re_psi * re_psi + 1e-5)
        return torch.clamp(ciplv, -1.0, 1.0)

    @torch.no_grad()
    def compute_from_buffer_gpu(self, sub_buf: torch.Tensor, fs_vec: torch.Tensor,
                                slot_roles: list[str], slot_users: Optional[list[str]] = None) -> dict:
        D = sub_buf.shape[0]
        if slot_users is None:
            slot_users = ["User1"] * D
        freqs_dev = self.base_fftfreq_256 * fs_vec

        centered = (sub_buf - torch.mean(sub_buf, dim=2, keepdim=True)) * self.apod_window
        notch = ((torch.abs(freqs_dev) < 48.5) | (torch.abs(freqs_dev) > 51.5)) & \
                ((torch.abs(freqs_dev) < 98.5) | (torch.abs(freqs_dev) > 101.5))
        fft_clean = torch.fft.fft(centered, dim=-1) * notch.float()

        fft_1024 = torch.fft.rfft(centered[0], n=FFT_SLOW, dim=-1)
        freqs_slow = self.base_rfftfreq_1024 * fs_vec[0, 0, 0]

        dl_mask = (freqs_slow >= 0.5) & (freqs_slow <= 3.2)
        dl_pwr = torch.sum(torch.abs(fft_1024[:, dl_mask]) ** 2, dim=0)
        dl_freq = torch.clamp(torch.sum(dl_pwr * freqs_slow[dl_mask]) / (torch.sum(dl_pwr) + 1e-6), 0.5, 3.2)

        th_mask = (freqs_slow >= 3.8) & (freqs_slow <= 8.5)
        th_pwr = torch.sum(torch.abs(fft_1024[:, th_mask]) ** 2, dim=0)
        th_freq = torch.clamp(torch.sum(th_pwr * freqs_slow[th_mask]) / (torch.sum(th_pwr) + 1e-6), 3.5, 9.0)

        pos_mask = (self.base_fftfreq_256 >= 0).float()

        f_theta = torch.exp(-0.5 * ((freqs_dev - 6.0) / 1.5) ** 2) * 2.0 * pos_mask
        Z_theta = torch.fft.ifft(fft_clean * f_theta, dim=-1)
        P_theta = Z_theta / (torch.abs(Z_theta) + 1e-12)
        phi_theta_all = torch.angle(torch.mean(P_theta, dim=1))

        f_delta = torch.exp(-0.5 * ((freqs_dev - 1.5) / 0.6) ** 2) * 2.0 * pos_mask
        Z_delta = torch.fft.ifft(fft_clean * f_delta, dim=-1)
        P_delta = Z_delta / (torch.abs(Z_delta) + 1e-12)
        phi_delta_all = torch.angle(torch.mean(P_delta, dim=1))

        dl_phase = phi_delta_all[0, 230]
        th_phase = phi_theta_all[0, 230]

        fft_exp = fft_clean.unsqueeze(1)
        freqs_4d = freqs_dev.unsqueeze(1)

        # Полноранговые 32×120 матрицы для каждой из 5 полос:
        wm_delta     = self._extract_ciplv_band(fft_exp, freqs_4d, pos_mask, self.delta_centers, 0.5, self.w_bank_slow)
        wm_theta     = self._extract_ciplv_band(fft_exp, freqs_4d, pos_mask, self.theta_centers, 0.9, self.w_bank_med)
        wm_beta      = self._extract_ciplv_band(fft_exp, freqs_4d, pos_mask, self.beta_centers,  1.8, self.w_bank_fast)
        gamma_anchor = self._extract_ciplv_band(fft_exp, freqs_4d, pos_mask, self.gamma_centers, 2.8, self.w_bank_fast)
        h_rip        = self._extract_ciplv_band(fft_exp, freqs_4d, pos_mask, self.rip_centers,   2.2, self.w_bank_fast)

        inst_bands = torch.stack([wm_delta, wm_theta, wm_beta, gamma_anchor, h_rip], dim=1)

        if not self._trace_initialized:
            self.smooth_bands_Dx5x32x120[:D].copy_(inst_bands)
            self._trace_initialized = True
        else:
            band_alphas = torch.tensor([0.35, 0.50, 0.65, 0.80, 0.85], device=DEVICE).view(1, 5, 1, 1)
            self.smooth_bands_Dx5x32x120[:D].lerp_(inst_bands, band_alphas)

        bands_Dx5x32x120 = self.smooth_bands_Dx5x32x120[:D]
        gamma_smooth = bands_Dx5x32x120[:, 3]
        rip_smooth   = bands_Dx5x32x120[:, 4]

        traj_2d = torch.matmul(gamma_smooth, self.geom["proj_2d"]) * 8.0
        base_xy = traj_2d[:, 0, :]
        end_xy = traj_2d[:, -1, :] - base_xy
        d_len = torch.hypot(end_xy[:, 0], end_xy[:, 1]) + 1e-6
        lx = torch.where(d_len > 1.0, end_xy[:, 0] / d_len, end_xy[:, 0])
        ly = torch.where(d_len > 1.0, end_xy[:, 1] / d_len, end_xy[:, 1])

        rel_xy = traj_2d[:, 1:-1, :] - base_xy.unsqueeze(1)
        sag_sum = torch.sum(end_xy[:, 0:1] * rel_xy[:, :, 1] - end_xy[:, 1:2] * rel_xy[:, :, 0], dim=1)
        rx = torch.clamp(sag_sum / (d_len * 16.0), -1.0, 1.0)

        mid_xy = traj_2d[:, NUM_SLOTS // 2, :] - base_xy
        l_past = torch.hypot(mid_xy[:, 0], mid_xy[:, 1])
        l_fut = torch.hypot(end_xy[:, 0] - mid_xy[:, 0], end_xy[:, 1] - mid_xy[:, 1])
        ry = (l_fut - l_past) / (l_fut + l_past + 1e-6)
        kin_all = torch.stack([lx, -ly, rx, ry], dim=-1)

        grouped_ip, grouped_rp, grouped_kin, grouped_bands = {}, {}, {}, {}
        raw_roles_present = set()

        for idx_in_sub, raw_role in enumerate(slot_roles):
            raw_roles_present.add(raw_role)
            func_role = EXTENDED_ROLE_TO_FUNCTIONAL.get(raw_role, "AFz")
            if func_role in REGION_ROLES:
                grouped_ip.setdefault(func_role, []).append(gamma_smooth[idx_in_sub])
                grouped_rp.setdefault(func_role, []).append(rip_smooth[idx_in_sub])
                grouped_kin.setdefault(func_role, []).append(kin_all[idx_in_sub])
                grouped_bands.setdefault(func_role, []).append(bands_Dx5x32x120[idx_in_sub])

        iplv_by_role, rip_by_role, kin_by_role, bands_by_role = {}, {}, {}, {}
        for r_name in grouped_ip:
            if len(grouped_ip[r_name]) == 1:
                iplv_by_role[r_name]  = grouped_ip[r_name][0]
                rip_by_role[r_name]   = grouped_rp[r_name][0]
                kin_by_role[r_name]   = grouped_kin[r_name][0]
                bands_by_role[r_name] = grouped_bands[r_name][0]
            else:
                stack_ip = torch.stack(grouped_ip[r_name], dim=0)
                stack_rp = torch.stack(grouped_rp[r_name], dim=0)
                stack_kn = torch.stack(grouped_kin[r_name], dim=0)
                stack_bd = torch.stack(grouped_bands[r_name], dim=0)
                coherence_w = torch.norm(stack_ip.mean(dim=1), dim=-1) + 1e-4
                coherence_w = (coherence_w / coherence_w.sum()).view(-1, 1, 1)
                iplv_by_role[r_name]  = torch.sum(stack_ip * coherence_w, dim=0)
                rip_by_role[r_name]   = torch.sum(stack_rp * coherence_w, dim=0)
                kin_by_role[r_name]   = torch.sum(stack_kn * coherence_w.squeeze(-1), dim=0)
                bands_by_role[r_name] = torch.sum(stack_bd * coherence_w.unsqueeze(1), dim=0)

        unique_users = len(set(slot_users))

        return {
            "num_live": D,
            "num_unique_users": unique_users,
            "raw_roles_present": list(raw_roles_present),
            "th_freq": th_freq,
            "dl_freq": dl_freq,
            "th_phase": th_phase,
            "dl_phase": dl_phase,
            "master_iplv": gamma_smooth.mean(dim=0),
            "master_rip": rip_smooth.mean(dim=0),
            "master_5x32x120": bands_Dx5x32x120.mean(dim=0),
            "default_kin": kin_all[0],
            "iplv_by_role": iplv_by_role,
            "rip_by_role": rip_by_role,
            "kin_by_role": kin_by_role,
            "bands_by_role": bands_by_role,
        }

    @torch.no_grad()
    def pull_and_compute_gpu(self, router) -> dict:
        now = time.time()
        with self._lsl_lock:
            active_slots = [i for i, inl in enumerate(self.inlets) if inl is not None]

        for i in active_slots:
            try:
                inl = self.inlets[i]
                if inl is None:
                    continue
                chunk, _ = inl.pull_chunk(timeout=0.0, max_samples=BUF_SIZE)
                if chunk:
                    self.last_pull_time[i] = now
                    t_chunk = torch.tensor(chunk, dtype=torch.float32, device=DEVICE).T
                    n = t_chunk.shape[1]
                    if n >= BUF_SIZE:
                        self.raw_buf_gpu[i].copy_(t_chunk[:, -BUF_SIZE:])
                    else:
                        self.raw_buf_gpu[i] = torch.roll(self.raw_buf_gpu[i], shifts=-n, dims=1)
                        self.raw_buf_gpu[i, :, -n:].copy_(t_chunk)
            except Exception:
                with self._lsl_lock:
                    self.connected_uids.discard(self.stream_uids[i])
                    self.inlets[i] = None

        with self._lsl_lock:
            fresh_slots = [
                i for i, inl in enumerate(self.inlets)
                if inl is not None and (now - self.last_pull_time[i] <= 2.0)
            ]
            if not fresh_slots:
                fresh_slots = [i for i, inl in enumerate(self.inlets) if inl is not None]

        if fresh_slots:
            active_valid_slots = []
            roles, users = [], []
            dev_map = getattr(router, "device_mappings", {})

            for s_i in fresh_slots:
                sname = self.stream_names[s_i]
                suid = self.stream_uids[s_i]

                mapped = dev_map.get(sname) or dev_map.get(suid)
                if mapped is not None:
                    r_val = mapped.get("role", "FCz")
                    u_val = mapped.get("user", self.stream_users[s_i])
                elif s_i in router.overrides:
                    r_val = router.overrides[s_i]
                    u_val = self.stream_users[s_i]
                else:
                    r_val = router.static_map.get(s_i) or self.stream_roles[s_i]
                    u_val = self.stream_users[s_i]

                if not r_val or str(r_val).upper() in ("NONE", "OFF", "UNASSIGNED"):
                    continue

                active_valid_slots.append(s_i)
                roles.append(r_val)
                users.append(u_val)

            if active_valid_slots:
                sub_buf = self.raw_buf_gpu[active_valid_slots]
                D = sub_buf.shape[0]
                fs_vec = torch.tensor([self.device_fs[i] for i in active_valid_slots], device=DEVICE).view(D, 1, 1)
                self._last_valid_roles = list(roles)
                self._last_valid_users = list(users)
                self._last_valid_slots = list(active_valid_slots)
                return self.compute_from_buffer_gpu(sub_buf, fs_vec, roles, users)

        fallback_slots = getattr(self, "_last_valid_slots", [0])
        sub_buf = self.raw_buf_gpu[fallback_slots]
        D = sub_buf.shape[0]
        fs_vec = torch.tensor([self.device_fs[i] for i in fallback_slots], device=DEVICE).view(D, 1, 1)
        override_r = router.overrides.get(0) or router.static_map.get(0)
        roles = [override_r] * D if override_r in EXTENDED_ROLE_TO_FUNCTIONAL else getattr(self, "_last_valid_roles", ["FCz"] * D)
        users = getattr(self, "_last_valid_users", ["User1"] * D)
        return self.compute_from_buffer_gpu(sub_buf, fs_vec, roles, users)

```

# neuro_engine.py
```neuro_engine.py
#!/usr/bin/env python3
"""
neuro_engine.py — Единый Параметризуемый 3D-DiT Движок на Рабочей Памяти
========================================================================
- context_mode:
    * "overlap": официальный soft-tail overlap с video_coords (как pipeline_ltx_i2v_long_multi_prompt.py) —
                 0 циклов VAE-мыла, 0 конфликта 1-кадрового слота 0, 0 пластилиновых артефактов!
    * "pixel":   1-кадровый/N-кадровый якорь через VAE.encode (идеально для 2D-LoRA лабиринта).
    * "auto":    "pixel" если подключён LoRA, иначе "overlap".
- Удалён раздувающий контраст stabilize_latent_spatial_std; опционально доступен --adain-factor (0.0).
========================================================================
"""

from __future__ import annotations
from collections import deque
import gc
import io
import multiprocessing as mp
from multiprocessing.connection import Client
import os
import threading
import time
import cv2
import numpy as np
from PIL import Image
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
mp.current_process().authkey = b"video_world"

from neuro_world import GameWorldManifest, StageEntitySlot
from neuro_t5_manifold import (
    DEFAULT_REGION_BINDINGS,
    multiplex_t5_concept_slots,
    synthesize_empty_t5_from_kent_manifold,
    build_lowdin_region_operator_Kx19200,
    decode_wm_field_to_t5,
)
from neuro_controller import SymmetricBotController
from neuro_game_master import WMGameMasterEmulator
from neuro_ltx_backend import LTXModelBackend, RemoteLTXModelBackend
from neuro_referee import (
    CoordinateFreeHistoryReferee,
    LatentIdentityFrameTelemetry,
    R_EDGE_OF_CHAOS,
)
from neuro_solver_stepper import LatentFlowWindowStepper, adain_stabilize_latents

SLOT_MACRO_TO_MICRO_RANK = {4: 0, 1: 1, 2: 2, 3: 3, 0: 4}


class UniversalLatentAutobattlerEngine:

    def __init__(
        self,
        manifest: GameWorldManifest,
        width: int = 384,
        height: int = 256,
        prep_seconds: float = 1.0,
        combat_seconds: float = 1.0,
        game_mode: str = "strict_ko",
        max_overtime_chunks: int = 12,
        steps: int = 8,
        cfg_scale: float = 1.0,
        seed: int = 42,
        video_server_port: int = 6006,
        battle_server_port: int | None = None,
        force_local: bool = False,
        monochrome: bool = False,
        context_lat_frames: int = 1,
        step_lat_frames: int = 2,
        stochastic: float = 0.0,
        wm_radius: float = 0.35,
        # Вынесенные параметры стабильности, декодера, T5 и Гейммастера:
        context_mode: str = "auto",         # "auto" | "overlap" | "pixel"
        overlap_strength: float = 0.75,     # сила мягкого overlap-хвоста (0.5..0.85)
        decode_t: float | None = None,      # None -> авто (0.05/0.025 для overlap, 0.0/0.0 для pixel)
        decode_noise_scale: float | None = None,
        last_frame_fix: bool | None = None,
        anchor_sharpen: float = 0.35,       # используется в pixel-режиме (0.0 = выкл)
        adain_factor: float = 0.0,          # мягкий объёмный AdaIN (0.0 = выкл, 0.10..0.25 опц.)
        static_hold_thresh: float = 0.35,
        t5_steer_scale: float = 0.045,
        allow_dynamic_subagents: bool = False,
        gm_max_agents: int = 2,
        gm_seal_steps: int = 4,
        gm_surprise_thresh: float = 1.55,
        gm_cooldown_steps: int = 4,
    ):
        self.manifest = manifest
        self.width = max(256, (width // 32) * 32)
        self.height = max(192, (height // 32) * 32)
        self.monochrome = bool(monochrome)

        self.game_mode = game_mode
        self.steps = max(2, int(steps))
        self.cfg_scale = float(cfg_scale)
        self.base_seed = int(seed)
        self.video_server_port = int(battle_server_port if battle_server_port is not None else video_server_port)
        self.force_local = bool(force_local)

        self.context_lat_frames = max(1, int(context_lat_frames))
        self.step_lat_frames = max(1, int(step_lat_frames))
        self.stochastic = float(np.clip(stochastic, 0.0, 1.0))
        self.unassigned_stochastic: float = 0.0
        self.monty_mode: str = "off"
        self.wm_radius = float(np.clip(wm_radius, 0.0, 1.0))
        self.is_shared_flat_lore: bool = bool(getattr(manifest, "is_shared_flat", False))
        self.latest_agents_state: list[dict] = []

        # Параметры стабильности и рендера
        self.context_mode: str = str(context_mode).strip().lower()
        self.overlap_strength: float = float(np.clip(overlap_strength, 0.10, 0.95))
        self.decode_t: float | None = None if decode_t is None else float(np.clip(decode_t, 0.0, 0.20))
        self.decode_noise_scale: float | None = None if decode_noise_scale is None else float(np.clip(decode_noise_scale, 0.0, 0.20))
        self.last_frame_fix: bool | None = last_frame_fix
        self.anchor_sharpen: float = float(np.clip(anchor_sharpen, 0.0, 1.0))
        self.adain_factor: float = float(np.clip(adain_factor, 0.0, 0.50))
        self.static_hold_thresh: float = float(np.clip(static_hold_thresh, 0.0, 1.0))
        self.t5_steer_scale: float = float(np.clip(t5_steer_scale, 0.0, 0.20))
        self.allow_dynamic_subagents: bool = bool(allow_dynamic_subagents)

        self.eeg_wm_gain: float = 1.0
        self.gamepad_wm_mix: float = 1.0
        self._gp_lock = threading.Lock()
        self.gamepad_channels: dict[str, float] = {}
        self._latched_gamepad_channels: dict[str, float] = {}
        self.concept_bindings_by_region: dict[str, list[str]] = {
            k: list(v) for k, v in DEFAULT_REGION_BINDINGS.items()
        }

        self._cmd_lock = threading.Lock()
        self._pending_manifest: tuple[GameWorldManifest, str] | None = None
        self._pending_sections_fn = None
        self._pending_agent_fn = None
        self._pending_init_image: bytes | None = None
        self._pending_reset_genesis: bool = False
        self._just_reset_visual_stream: bool = False

        self.curr_idx = 0
        self.block_idx = 0
        self.total_rendered_frames = 0
        self.maneuver_phase: int = 0
        self.quest_progress_pct: float = 0.0
        self.need_hard_genesis: bool = True

        self.active_entity_parties: list[list[str]] = []
        self.persistent_entity_states: dict[str, str] = {}
        self.last_active_pos_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        self.entity_coherences: list[float] = []
        self.entity_transitions: list[float] = []

        self.active_concept_idx_by_region: dict[str, int] = {"Fpz": -1, "AFz": -1, "F3": -1, "F4": -1, "FCz": -1}
        self.active_concept_indices_by_region: dict[str, list[int]] = {"Fpz": [], "AFz": [], "F3": [], "F4": [], "FCz": []}
        self.region_choice_probs: dict[str, list[float]] = {"Fpz": [], "AFz": [], "F3": [], "F4": [], "FCz": []}

        self.entity_controllers: dict[str, SymmetricBotController] = {}
        self.source_mode_overrides: dict[str, str] = {}
        self.game_master = WMGameMasterEmulator(
            max_gm_agents=gm_max_agents,
            seal_hold_steps=gm_seal_steps,
            surprise_flux_ratio=gm_surprise_thresh,
            cooldown_steps=gm_cooldown_steps,
        )

        self.local_genesis_5d: torch.Tensor | None = None
        self.local_context_latents_5d: torch.Tensor | None = None
        self.recent_clean_frames_rgb: deque[np.ndarray] = deque(maxlen=41)
        self._has_init_image_anchor: bool = False

        self.backend = None
        if not self.force_local and self.video_server_port > 0:
            try:
                conn = Client(("localhost", self.video_server_port), authkey=b"video_world")
                conn.send({"cmd": "ping"})
                ping_resp = conn.recv()
                if isinstance(ping_resp, dict) and ping_resp.get("status") == "ok":
                    self.backend = RemoteLTXModelBackend(conn=conn, ping_info=ping_resp)
                    print(
                        f"⚡ [ENGINE] Подключено к video_world_server (localhost:{self.video_server_port}, "
                        f"distilled={self.backend.is_distilled}, lora={self.backend.lora_path or 'none'}, "
                        f"ctx_mode={self.effective_context_mode()})."
                    )
            except Exception:
                self.backend = None

        if self.backend is None:
            print("ℹ️ [ENGINE] Запуск локального LTX-Video в VRAM...")
            self.backend = LTXModelBackend()

        self.device = self.backend.device
        self.dtype = self.backend.dtype
        self.has_lora = bool(str(getattr(self.backend, "lora_path", "") or "").strip())
        self.t5_manifold = self.backend.get_t5_output_manifold(max_rank=128)

        is_dist = bool(getattr(self.backend, "is_distilled", False))
        self.referee = CoordinateFreeHistoryReferee(
            self.backend.transformer,
            self.device,
            self.dtype,
            probe_sigma=0.725 if is_dist else 0.55,
            n_noise_probes=2,
            max_batch=4,
        )
        self.stepper = LatentFlowWindowStepper(
            backend=self.backend,
            referee=self.referee,
            steps=self.steps,
            cfg_scale=self.cfg_scale,
            guidance_rescale=0.7,
            image_cond_noise_scale=0.0,
        )

        self._warmup_manifest_semantics()

    def effective_context_mode(self) -> str:
        if self.context_mode in ("overlap", "pixel"):
            return self.context_mode
        if self.context_mode == "latent":
            return "overlap"
        has_l = bool(str(getattr(self.backend, "lora_path", "") or "").strip()) if self.backend is not None else False
        return "pixel" if has_l else "overlap"

    def request_manifest_switch(self, new_manifest: GameWorldManifest, label: str = ""):
        with self._cmd_lock:
            self._pending_manifest = (new_manifest, label)
            self._pending_sections_fn = None
            self._pending_agent_fn = None

    def request_lore_sections_update(self, apply_fn):
        with self._cmd_lock:
            self._pending_sections_fn = apply_fn

    def request_agent_manage(self, apply_fn):
        with self._cmd_lock:
            self._pending_agent_fn = apply_fn

    def request_init_image_bytes(self, img_bytes: bytes):
        with self._cmd_lock:
            self._pending_init_image = img_bytes

    def request_reset_genesis(self):
        with self._cmd_lock:
            self._pending_reset_genesis = True

    def consume_visual_reset_flag(self) -> bool:
        val = self._just_reset_visual_stream
        self._just_reset_visual_stream = False
        return val

    @torch.no_grad()
    def _apply_pending_commands(self):
        with self._cmd_lock:
            pend_manifest = self._pending_manifest
            pend_sec_fn = self._pending_sections_fn
            pend_agent_fn = self._pending_agent_fn
            pend_img = self._pending_init_image
            pend_reset = self._pending_reset_genesis
            self._pending_manifest = None
            self._pending_sections_fn = None
            self._pending_agent_fn = None
            self._pending_init_image = None
            self._pending_reset_genesis = False

        if pend_manifest is not None:
            new_m, label = pend_manifest
            self.manifest = new_m
            self.is_shared_flat_lore = bool(getattr(new_m, "is_shared_flat", False))
            self.curr_idx = 0
            self.maneuver_phase = 0
            self.quest_progress_pct = 0.0
            self.need_hard_genesis = True
            self.active_entity_parties = []
            self.persistent_entity_states.clear()
            self.last_active_pos_pair = None
            self.entity_controllers.clear()
            self.source_mode_overrides.clear()
            self.game_master.reset()
            self.local_genesis_5d = None
            self.local_context_latents_5d = None
            self._has_init_image_anchor = False
            self.recent_clean_frames_rgb.clear()
            self.stepper.smooth_wm_drift_5x5x32x120 = None
            self._warmup_manifest_semantics()
            self._just_reset_visual_stream = True
            print(f"🌍 [ENGINE WORLD SWITCH] Применён мир: {label or new_m.world_name}", flush=True)

        if pend_sec_fn is not None:
            pend_sec_fn(self.manifest)
            self.active_entity_parties = []
            self.persistent_entity_states.clear()
            self.last_active_pos_pair = None
            self._warmup_manifest_semantics()

        if pend_agent_fn is not None:
            pend_agent_fn(self)
            self.active_entity_parties = []
            self.persistent_entity_states.clear()
            self.last_active_pos_pair = None
            self._warmup_manifest_semantics()

        if pend_reset:
            self.need_hard_genesis = True
            self.maneuver_phase = 0
            self.quest_progress_pct = 0.0
            self.last_active_pos_pair = None
            self.local_genesis_5d = None
            self.local_context_latents_5d = None
            self._has_init_image_anchor = False
            self.recent_clean_frames_rgb.clear()
            self.stepper.smooth_wm_drift_5x5x32x120 = None
            self.game_master.reset()
            for ctrl in self.entity_controllers.values():
                ctrl.autonomous_wm_field_5x32x120 = None
            self._just_reset_visual_stream = True
            print("🔄 [ENGINE RESET] Сброс генезиса 3D-DiT выполнен!", flush=True)

        if pend_img:
            self.set_init_image_bytes(pend_img)
            self._just_reset_visual_stream = True

    @torch.no_grad()
    def set_init_image_bytes(self, img_bytes: bytes):
        try:
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((self.width, self.height), Image.Resampling.LANCZOS)
            rgb_np = np.array(pil_img, dtype=np.uint8)
            lat_5d = self.backend.encode_frame_to_latent(rgb_np)
            self.local_context_latents_5d = lat_5d.detach().clone()
            self.local_genesis_5d = lat_5d.detach().clone()
            self._has_init_image_anchor = True
            self.recent_clean_frames_rgb.clear()
            self.recent_clean_frames_rgb.append(rgb_np)
            self.need_hard_genesis = False
            self.maneuver_phase = 0
            print(f"🖼️ [ENGINE] Стартовая сцена закодирована в z[0] ({self.width}x{self.height})!", flush=True)
        except Exception as e:
            print(f"⚠️ [ENGINE Init Image Error]: {e}", flush=True)

    def set_gamepad_channels(self, channels: dict[str, float]):
        cleaned = {str(k).upper(): float(np.clip(float(v), 0.0, 1.0)) for k, v in (channels or {}).items() if float(v) > 0.04}
        with self._gp_lock:
            self.gamepad_channels = cleaned
            if cleaned:
                self._latched_gamepad_channels = dict(cleaned)

    def _consume_step_gamepad_channels(self) -> dict[str, float]:
        with self._gp_lock:
            if self.gamepad_channels:
                live = dict(self.gamepad_channels)
                self._latched_gamepad_channels = {}
                return live
            latched = dict(self._latched_gamepad_channels)
            self._latched_gamepad_channels = {}
            return latched

    def _peek_live_gamepad_channels(self) -> dict[str, float]:
        with self._gp_lock:
            return dict(self.gamepad_channels)

    def set_concept_bindings(self, bindings_by_region: dict[str, list[str]]):
        for reg_k, b_list in (bindings_by_region or {}).items():
            if isinstance(b_list, list):
                self.concept_bindings_by_region[str(reg_k).upper()] = [str(x).strip().upper() for x in b_list]

    def set_gamepad_input(self, lx=0.0, ly=0.0, rx=0.0, ry=0.0, manual_idx=-1, target_slot="e0", channels=None):
        if channels is not None:
            self.set_gamepad_channels(channels)
            return
        ch: dict[str, float] = {}
        if ly > 0.08: ch["LS_UP"] = float(ly)
        elif ly < -0.08: ch["LS_DOWN"] = float(-ly)
        if lx < -0.08: ch["LS_LEFT"] = float(-lx)
        elif lx > 0.08: ch["LS_RIGHT"] = float(lx)
        if ry > 0.08: ch["RS_UP"] = float(ry)
        elif ry < -0.08: ch["RS_DOWN"] = float(-ry)
        if rx < -0.08: ch["RS_LEFT"] = float(-rx)
        elif rx > 0.08: ch["RS_RIGHT"] = float(rx)
        self.set_gamepad_channels(ch)

    def _format_concept_text(self, essence: str, action: str) -> str:
        sentence = f"{essence} {action}".strip()
        if sentence and not sentence.endswith("."):
            sentence += "."
        if self.manifest.arena_context_desc.strip():
            return f"{self.manifest.arena_context_desc}. {sentence}".strip()
        return sentence

    @torch.no_grad()
    def _warmup_manifest_semantics(self):
        t0 = time.perf_counter()
        self.backend.encode_semantics("", max_len=128)
        if self.manifest.negative_desc:
            self.backend.encode_semantics(self.manifest.negative_desc, max_len=128)

        active_arch_ids: set[str] = set()
        for st in self.manifest.stages:
            for slot in st.entities:
                active_arch_ids.update(slot.allowed_pool)

        prompts_to_warm: set[str] = set()
        if self.manifest.static_hold_desc:
            prompts_to_warm.add(self.manifest.static_hold_desc)
        if self.manifest.arena_context_desc:
            prompts_to_warm.add(self.manifest.arena_context_desc)

        for aid in active_arch_ids:
            arch = self.manifest.archetypes.get(aid)
            if arch:
                p = self._format_concept_text(arch.essence_desc, arch.action_desc)
                if p:
                    prompts_to_warm.add(p)

        prefix = f"{self.manifest.arena_context_desc}. " if self.manifest.arena_context_desc else ""
        for st in self.manifest.stages:
            for h in (st.quest.ongoing_hypothesis, st.quest.completed_hypothesis, st.quest.failed_hypothesis):
                if h.strip():
                    prompts_to_warm.add(f"{prefix}{h.strip()}".strip())

        if prompts_to_warm:
            print(f"🔥 [T5 WARMUP] Предвычисление {len(prompts_to_warm)} тензоров эмбеддингов...", flush=True)
            for p in prompts_to_warm:
                self.backend.encode_semantics(p, max_len=128)
            print(f"✅ [T5 WARMUP] Готово за {time.perf_counter() - t0:.1f}с!", flush=True)
        else:
            print("🔥 [T5 WARMUP] Пул пуст (\"\") -> режим свободного Content+EOS многообразия.", flush=True)

        vram_after = self.backend.offload_t5_to_cpu()
        if vram_after:
            print(f"🧹 [T5 WARMUP] T5 выгружен из VRAM (сервер: {vram_after:.2f} GB).", flush=True)

    def set_entity_source(self, slot_id: str, source_mode: str):
        clean_mode = str(source_mode).strip()
        if clean_mode.lower() == "auto":
            self.source_mode_overrides.pop(slot_id, None)
            return
        self.source_mode_overrides[slot_id] = clean_mode
        if slot_id in self.entity_controllers:
            self.entity_controllers[slot_id].source_mode = clean_mode

    def set_all_entities_source(self, source_mode: str):
        clean_mode = str(source_mode).strip()
        if clean_mode.lower() == "auto":
            self.source_mode_overrides.pop("*", None)
            return
        self.source_mode_overrides["*"] = clean_mode
        for ctrl in self.entity_controllers.values():
            ctrl.source_mode = clean_mode

    def _get_effective_binding(self, slot: StageEntitySlot, idx: int) -> str:
        slot_key = slot.slot_id or f"e{idx}"
        ov_slot = self.source_mode_overrides.get(slot_key)
        ov_all = self.source_mode_overrides.get("*")
        if ov_slot and ov_slot.lower() != "auto":
            return ov_slot
        if ov_all and ov_all.lower() != "auto":
            return ov_all
        return slot.control_binding

    def _get_controller(self, slot: StageEntitySlot, idx: int, step_gp_channels=None) -> SymmetricBotController:
        slot_key = slot.slot_id or f"e{idx}"
        binding = self._get_effective_binding(slot, idx)
        if slot_key not in self.entity_controllers:
            self.entity_controllers[slot_key] = SymmetricBotController(
                slot_key,
                self.manifest.archetypes,
                source_mode=binding,
                stochastic=self.stochastic,
                wm_radius=self.wm_radius,
                static_hold_thresh=self.static_hold_thresh,
                t5_steer_scale=self.t5_steer_scale,
                allow_dynamic_subagents=self.allow_dynamic_subagents,
            )
        ctrl = self.entity_controllers[slot_key]
        ctrl.source_mode = binding
        ctrl.stochastic = self.stochastic
        ctrl.unassigned_stochastic = self.unassigned_stochastic
        ctrl.monty_mode = self.monty_mode
        ctrl.wm_radius = self.wm_radius
        ctrl.static_hold_thresh = self.static_hold_thresh
        ctrl.t5_steer_scale = self.t5_steer_scale
        ctrl.allow_dynamic_subagents = self.allow_dynamic_subagents
        ctrl.eeg_wm_gain = self.eeg_wm_gain
        ctrl.gamepad_wm_mix = self.gamepad_wm_mix
        ctrl.gamepad_channels = step_gp_channels if step_gp_channels is not None else self.gamepad_channels
        ctrl.concept_bindings_by_region = self.concept_bindings_by_region
        ctrl.t5_manifold = self.t5_manifold
        ctrl.attempt_num = self.block_idx + 1
        return ctrl

    def _build_pool_candidates_payload(self, stage) -> tuple[list[list[dict]], list[str]]:
        pool_payload: list[list[dict]] = []
        curr_states: list[str] = []
        st0 = self.manifest.stages[0] if self.manifest.stages else stage

        for idx_s, slot in enumerate(stage.entities):
            s_key = slot.slot_id or f"e{idx_s}"
            pool_ids = list(st0.entities[idx_s].allowed_pool) if idx_s < len(st0.entities) else list(slot.allowed_pool)
            if s_key not in self.persistent_entity_states and pool_ids:
                self.persistent_entity_states[s_key] = pool_ids[0]
            curr_states.append(self.persistent_entity_states.get(s_key, pool_ids[0] if pool_ids else ""))

            slot_candidates = []
            for aid in pool_ids:
                arch = self.manifest.archetypes.get(aid)
                if arch:
                    raw_text = f"{arch.essence_desc} {arch.action_desc}".strip()
                    slot_candidates.append(
                        {
                            "state_id": aid,
                            "display_name": arch.display_name,
                            "raw_text": raw_text,
                            "probe_prompt": self._format_concept_text(arch.essence_desc, arch.action_desc),
                        }
                    )
            pool_payload.append(slot_candidates)
        return pool_payload, curr_states

    def _build_candidate_branches_payload(self):
        branches, hyp_pairs = [], []
        prefix = f"{self.manifest.arena_context_desc}. " if self.manifest.arena_context_desc else ""
        for s_idx, st in enumerate(self.manifest.stages):
            if not st.quest.completed_hypothesis.strip():
                continue
            branches.append(
                {
                    "stage_idx": s_idx,
                    "global_stage": st.global_stage,
                    "driver_tag": st.quest.driver_tag,
                    "reaction_formula": st.quest.reaction_formula,
                    "active_slot_idx": st.quest.active_slot_idx,
                    "catalyst_slot_idx": st.quest.catalyst_slot_idx,
                }
            )
            hyp_pairs.append(self.backend.encode_semantics(f"{prefix}{st.quest.completed_hypothesis.strip()}".strip(), max_len=128))
        return branches, hyp_pairs

    @torch.no_grad()
    def _detect_any_live_eeg_on_bus(self, stage) -> bool:
        if not stage.entities:
            return False
        ctrl0 = self._get_controller(stage.entities[0], 0)
        ctrl0.vram_bus.try_attach_to_existing_vram()
        if ctrl0.vram_bus.attached_pid <= 0:
            return False
        meta = ctrl0.vram_bus.meta_64
        wm = ctrl0.vram_bus.wm_field_5x5x32x120
        for r_i in range(5):
            if float(meta[21 + r_i].item()) > 0.5 and float(wm[r_i].abs().max().item()) > 1e-4:
                return True
        return False

    @torch.no_grad()
    def _decode_gm_emulated_agents(
        self,
        empty_pair: tuple[torch.Tensor, torch.Tensor],
        shared_pool_bank: tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor] | None,
        full_wm_5x5x32x120: torch.Tensor,
        active_region_flags: list[float],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float], list[dict]]:
        embs, masks, weights, snaps = [], [], [], []
        if self.monty_mode == "off" or self.game_master.max_gm_agents <= 0:
            return embs, masks, weights, snaps

        p_ids, b_f, m_K, A_op = shared_pool_bank if shared_pool_bank is not None else ([], None, None, None)

        for ag in self.game_master.get_active_wm_agents():
            r_idx = ag.bus_reg_idx
            full_wm_5x5x32x120[r_idx] = full_wm_5x5x32x120[r_idx] + ag.wm_5x32x120.to(self.device) * (ag.agency_gate * 0.50)
            active_region_flags[r_idx] = 1.0

            gm_e, gm_m, _, gm_probs, gm_act, _ = decode_wm_field_to_t5(
                wm_5x32x120=ag.wm_5x32x120,
                pool_ids=p_ids,
                bank_float=b_f,
                masks_K=m_K,
                A_Kx19200=A_op,
                empty_pair=empty_pair,
                t5_manifold=self.t5_manifold,
                wm_radius=self.wm_radius,
                stochastic=self.stochastic,
                region_key=ag.region_key,
                static_hold_thresh=self.static_hold_thresh,
                t5_steer_scale=self.t5_steer_scale,
                allow_dynamic_subagents=self.allow_dynamic_subagents,
            )
            embs.append(gm_e.to(self.dtype))
            masks.append(gm_m.to(torch.bool))
            weights.append(float(ag.agency_gate))
            snaps.append(
                {
                    "slot_id": ag.agent_id,
                    "binding": f"npc:{ag.region_key}",
                    "region": ag.region_key,
                    "active": True,
                    "source_tag": f"{ag.origin}(g={ag.agency_gate:.2f})",
                    "concepts": [p_ids[i] for i in gm_act] if (p_ids and gm_act) else [f"FREE_WM:{ag.origin}"],
                    "probs": [gm_probs.get(p, 0.0) for p in p_ids] if p_ids else [round(ag.agency_gate * 100.0, 1)],
                    "active_indices": gm_act if gm_act else [0],
                }
            )
        return embs, masks, weights, snaps

    @torch.no_grad()
    def _compose_all_active_agents_t5(
        self,
        active_slots: list[int],
        steered_probe_pairs: list[tuple[torch.Tensor, torch.Tensor]],
        slot_weights: list[float],
        gm_embs: list[torch.Tensor],
        gm_masks: list[torch.Tensor],
        gm_weights: list[float],
        full_wm_5x5x32x120: torch.Tensor,
        empty_pair: tuple[torch.Tensor, torch.Tensor],
        passive_pair: tuple[torch.Tensor, torch.Tensor],
        has_any_pool_items: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ordered = sorted(set(active_slots), key=lambda s_i: SLOT_MACRO_TO_MICRO_RANK.get(s_i, 10 + s_i))
        all_e = [steered_probe_pairs[s_i][0] for s_i in ordered] + list(gm_embs)
        all_m = [steered_probe_pairs[s_i][1] for s_i in ordered] + list(gm_masks)
        all_w = [slot_weights[s_i] for s_i in ordered] + list(gm_weights)

        if not all_e:
            if not has_any_pool_items and not self.manifest.static_hold_desc.strip():
                return synthesize_empty_t5_from_kent_manifold(
                    empty_pair=empty_pair,
                    t5_manifold=self.t5_manifold,
                    wm_reg_5x32x120=full_wm_5x5x32x120,
                    wm_radius=self.wm_radius,
                    stochastic=self.stochastic,
                    n_content_slots=4,
                )
            if self.manifest.static_hold_desc.strip():
                return passive_pair[0], passive_pair[1]
            return self.last_active_pos_pair if self.last_active_pos_pair is not None else passive_pair

        if len(all_e) == 1:
            pos_e, pos_m = all_e[0], all_m[0]
        else:
            pos_e, pos_m = multiplex_t5_concept_slots(all_e, all_m, all_w, max_len=128)
        self.last_active_pos_pair = (pos_e.detach().clone(), pos_m.detach().clone())
        return pos_e, pos_m

    @torch.no_grad()
    def _evaluate_agents_for_step(
        self,
        stage,
        entity_pool_candidates: list[list[dict]],
        entity_current_states: list[str],
        step_gp_channels: dict[str, float],
        empty_pair: tuple[torch.Tensor, torch.Tensor],
        passive_pair: tuple[torch.Tensor, torch.Tensor],
    ):
        n_ents = len(stage.entities)
        has_any_live_eeg = self._detect_any_live_eeg_on_bus(stage)
        has_static_hold = bool(self.manifest.static_hold_desc.strip())
        first_nonempty_idx = next((i for i, p in enumerate(entity_pool_candidates) if len(p) > 0), 0)

        steered_probe_pairs: list[tuple[torch.Tensor, torch.Tensor]] = [empty_pair for _ in range(n_ents)]
        entity_choice_distributions: list[dict[str, float]] = [{} for _ in range(n_ents)]
        dynamic_state_labels: list[str] = ["" for _ in range(n_ents)]
        slot_weights: list[float] = [1.0 for _ in range(n_ents)]
        active_driven_slots: list[int] = []
        active_player_reg_indices: list[int] = []
        full_wm_5x5x32x120 = torch.zeros((5, 5, 32, 120), device=self.device, dtype=torch.float32)
        active_region_flags = [0.0, 0.0, 0.0, 0.0, 0.0]
        cached_slot_banks: list[tuple[list[str], torch.Tensor, torch.Tensor] | None] = []
        agents_snapshot: list[dict] = []

        for rk in ("Fpz", "AFz", "F3", "F4", "FCz"):
            self.active_concept_idx_by_region[rk] = -1
            self.active_concept_indices_by_region[rk] = []
            self.region_choice_probs[rk] = []

        gm_shared_ids: list[str] = []
        gm_shared_prompts: list[str] = []

        for idx_e in range(n_ents):
            slot = stage.entities[idx_e]
            s_key = slot.slot_id or f"e{idx_e}"
            ctrl = self._get_controller(slot, idx_e, step_gp_channels)
            pool_items = entity_pool_candidates[idx_e]
            cur_st_id = entity_current_states[idx_e]
            reg_bus_idx, reg_ui_name, _, _ = ctrl._get_region_specs()
            ctrl.pool_size_hint = max(1, len(pool_items))

            for it in pool_items:
                if it["state_id"] not in gm_shared_ids:
                    gm_shared_ids.append(it["state_id"])
                    gm_shared_prompts.append(it["probe_prompt"])

            concept_texts = [item["raw_text"] for item in pool_items]
            is_slot_active, act_tag = ctrl.is_slot_active_for_concepts(
                has_any_live_eeg=has_any_live_eeg,
                is_primary_fallback=(idx_e == first_nonempty_idx),
                device=self.device,
            )

            if not is_slot_active:
                cached_slot_banks.append(None)
                dynamic_state_labels[idx_e] = f"{s_key}:IDLE"
                agents_snapshot.append(
                    {"slot_id": s_key, "binding": ctrl.source_mode, "region": reg_ui_name, "active": False,
                     "source_tag": act_tag, "concepts": concept_texts, "probs": [], "active_indices": []}
                )
                continue

            if not pool_items:
                cached_slot_banks.append(None)
                _, free_tag, st_emb, st_msk, _, _ = ctrl.select_concept_full_rank_524288d(
                    pool_ids=[],
                    candidate_embeds_Kx128x4096=empty_pair[0],
                    device=self.device,
                    candidate_masks_Kx128=empty_pair[1],
                    empty_pair=empty_pair,
                )
                if ctrl.latest_region_wm_5x32x120 is not None:
                    full_wm_5x5x32x120[reg_bus_idx] = ctrl.latest_region_wm_5x32x120
                    if float(ctrl.latest_region_wm_5x32x120.abs().max().item()) > 1e-4:
                        active_region_flags[reg_bus_idx] = 1.0
                        active_driven_slots.append(idx_e)
                        if not ctrl.is_npc_binding():
                            active_player_reg_indices.append(reg_bus_idx)
                steered_probe_pairs[idx_e] = (st_emb.to(self.dtype), st_msk)
                dynamic_state_labels[idx_e] = f"{s_key}:{free_tag}"
                agents_snapshot.append(
                    {"slot_id": s_key, "binding": ctrl.source_mode, "region": reg_ui_name, "active": True,
                     "source_tag": ctrl.latest_source_tag, "concepts": [], "probs": [], "active_indices": []}
                )
                continue

            pool_ids = [item["state_id"] for item in pool_items]
            enc_pairs = [self.backend.encode_semantics(item["probe_prompt"], max_len=128) for item in pool_items]
            bank_K = torch.cat([ep[0] for ep in enc_pairs], dim=0)
            masks_K = torch.cat([ep[1] for ep in enc_pairs], dim=0)
            cached_slot_banks.append((pool_ids, bank_K, masks_K))

            start_id, target_id, steered_emb, steered_mask, probs_dict, active_indices = (
                ctrl.select_concept_full_rank_524288d(
                    pool_ids=pool_ids,
                    candidate_embeds_Kx128x4096=bank_K,
                    device=self.device,
                    current_state_id=cur_st_id,
                    candidate_masks_Kx128=masks_K,
                    passive_pair=passive_pair if has_static_hold else None,
                    has_static_hold=has_static_hold,
                    empty_pair=empty_pair,
                )
            )
            probs_ordered = [probs_dict.get(pid, 0.0) for pid in pool_ids]
            if ctrl.latest_region_wm_5x32x120 is not None:
                full_wm_5x5x32x120[reg_bus_idx] = ctrl.latest_region_wm_5x32x120
                slot_weights[idx_e] = max(0.15, min(1.0, (max(probs_ordered) / 100.0) if probs_ordered else 0.0))

            if not active_indices:
                steered_probe_pairs[idx_e] = (steered_emb.to(self.dtype), steered_mask)
                entity_choice_distributions[idx_e] = probs_dict
                self.region_choice_probs[reg_ui_name] = probs_ordered
                dynamic_state_labels[idx_e] = f"{s_key}:0"
                agents_snapshot.append(
                    {"slot_id": s_key, "binding": ctrl.source_mode, "region": reg_ui_name, "active": False,
                     "source_tag": ctrl.latest_source_tag, "concepts": concept_texts, "probs": probs_ordered, "active_indices": []}
                )
                continue

            top_idx = active_indices[0]
            steered_probe_pairs[idx_e] = (steered_emb.to(self.dtype), steered_mask)
            entity_choice_distributions[idx_e] = probs_dict
            self.active_concept_idx_by_region[reg_ui_name] = int(top_idx)
            self.active_concept_indices_by_region[reg_ui_name] = [int(i) for i in active_indices]
            self.region_choice_probs[reg_ui_name] = probs_ordered
            self.persistent_entity_states[s_key] = pool_ids[top_idx]
            active_driven_slots.append(idx_e)
            active_region_flags[reg_bus_idx] = 1.0
            if not ctrl.is_npc_binding():
                active_player_reg_indices.append(reg_bus_idx)

            dynamic_state_labels[idx_e] = (
                f"{s_key}:{start_id}->{target_id}"
                if (idx_e == stage.quest.active_slot_idx and start_id and start_id != target_id)
                else f"{s_key}:{target_id}"
            )
            agents_snapshot.append(
                {"slot_id": s_key, "binding": ctrl.source_mode, "region": reg_ui_name, "active": True,
                 "source_tag": ctrl.latest_source_tag, "concepts": concept_texts,
                 "probs": probs_ordered, "active_indices": [int(i) for i in active_indices]}
            )

        shared_gm_bank = None
        if gm_shared_ids and self.monty_mode != "off" and self.game_master.max_gm_agents > 0:
            gm_enc = [self.backend.encode_semantics(p, max_len=128) for p in gm_shared_prompts]
            gm_bf = torch.cat([x[0] for x in gm_enc], dim=0).to(device=self.device, dtype=torch.float32)
            gm_mk = torch.cat([x[1] for x in gm_enc], dim=0).to(device=self.device, dtype=torch.bool)
            gm_A = build_lowdin_region_operator_Kx19200(gm_bf, gm_mk, reg_idx=0)
            shared_gm_bank = (gm_shared_ids, gm_bf, gm_mk, gm_A)

        gm_embs, gm_masks, gm_ws, gm_snaps = self._decode_gm_emulated_agents(
            empty_pair=empty_pair,
            shared_pool_bank=shared_gm_bank,
            full_wm_5x5x32x120=full_wm_5x5x32x120,
            active_region_flags=active_region_flags,
        )
        agents_snapshot.extend(gm_snaps)
        self.latest_agents_state = agents_snapshot

        return (
            steered_probe_pairs, entity_choice_distributions, dynamic_state_labels,
            slot_weights, active_driven_slots, active_player_reg_indices,
            full_wm_5x5x32x120, active_region_flags, cached_slot_banks,
            gm_embs, gm_masks, gm_ws,
        )

    def _apply_anchor_sharpen(self, rgb_frame: np.ndarray) -> np.ndarray:
        s = float(self.anchor_sharpen)
        if s <= 1e-4:
            return rgb_frame
        blur = cv2.GaussianBlur(rgb_frame, (0, 0), 1.2)
        return cv2.addWeighted(rgb_frame, 1.0 + s, blur, -s, 0)

    @torch.no_grad()
    def execute_turn_step(self):
        t0 = time.perf_counter()
        self._apply_pending_commands()
        if not self.manifest.stages:
            raise RuntimeError("Manifest has no stages")
        self.curr_idx = self.curr_idx % len(self.manifest.stages)
        stage = self.manifest.stages[self.curr_idx]
        n_ents = max(1, len(stage.entities))

        step_gp_channels = self._consume_step_gamepad_channels()
        entity_pool_candidates, entity_current_states = self._build_pool_candidates_payload(stage)
        has_any_pool_items = any(len(p) > 0 for p in entity_pool_candidates)
        has_static_hold = bool(self.manifest.static_hold_desc.strip())

        if self.maneuver_phase == 0 or not self.active_entity_parties:
            self.active_entity_parties = [[item["state_id"] for item in pool] for pool in entity_pool_candidates]
            self.entity_coherences = [100.0] * n_ents
            self.entity_transitions = [0.0 if i == stage.quest.active_slot_idx else 100.0 for i in range(n_ents)]
            self.quest_progress_pct = 0.0

        reset_stage_stream = self.need_hard_genesis
        self.need_hard_genesis = False
        if reset_stage_stream:
            self.recent_clean_frames_rgb.clear()
            self.local_context_latents_5d = None
            self._has_init_image_anchor = False

        candidate_branch_specs, candidate_branch_hyp_pairs = self._build_candidate_branches_payload()
        has_catalytic_oracle = bool(stage.quest.completed_hypothesis.strip() or len(candidate_branch_specs) > 0)

        prefix_ctx = f"{self.manifest.arena_context_desc}. " if self.manifest.arena_context_desc else ""
        ongoing_hyp = f"{prefix_ctx}{stage.quest.ongoing_hypothesis}".strip()
        completed_hyp = f"{prefix_ctx}{stage.quest.completed_hypothesis}".strip()
        failed_hyp = f"{prefix_ctx}{stage.quest.failed_hypothesis}".strip() if stage.quest.failed_hypothesis else ""

        step_seed = (
            (self.base_seed + stage.global_stage * 1009) % 2147483647
            if (self.stochastic <= 0.001 and self.unassigned_stochastic <= 0.001)
            else (self.base_seed + stage.global_stage * 1009 + int(self.block_idx * 53)) % 2147483647
        )
        spin_seed = self.base_seed + stage.global_stage
        h_lat, w_lat = self.height // self.backend.spatial_ratio, self.width // self.backend.spatial_ratio
        eff_ctx_mode = self.effective_context_mode()

        if reset_stage_stream or self.local_context_latents_5d is None:
            anchor_latent, is_cont = None, False
            use_soft_overlap = False
            total_lat_frames = max(3, self.context_lat_frames + self.step_lat_frames)
        else:
            anchor_latent = self.local_context_latents_5d.clone()
            is_cont = True
            # Если первый шаг идёт от --init-image (1-кадровый жёсткий якорь), используем hard I2V,
            # а на всех следующих шагах в режиме overlap — мягкий video_coords overlap!
            use_soft_overlap = (eff_ctx_mode == "overlap") and (not self._has_init_image_anchor)
            self._has_init_image_anchor = False
            total_lat_frames = anchor_latent.shape[2] + self.step_lat_frames

        empty_pair = self.backend.encode_semantics("", max_len=128)
        neg_emb, neg_mask = self.backend.encode_semantics(self.manifest.negative_desc, max_len=128)
        passive_pair = (
            self.backend.encode_semantics(self.manifest.static_hold_desc, max_len=128)
            if has_static_hold
            else (
                self.backend.encode_semantics(self.manifest.arena_context_desc, max_len=128)
                if self.manifest.arena_context_desc.strip()
                else empty_pair
            )
        )

        (
            steered_probe_pairs, entity_choice_distributions, dynamic_state_labels,
            slot_weights, active_driven_slots, active_player_reg_indices,
            full_wm_5x5x32x120, active_region_flags, cached_slot_banks,
            gm_embs, gm_masks, gm_ws,
        ) = self._evaluate_agents_for_step(
            stage, entity_pool_candidates, entity_current_states,
            step_gp_channels, empty_pair, passive_pair,
        )

        pos_emb, pos_mask = self._compose_all_active_agents_t5(
            active_driven_slots, steered_probe_pairs, slot_weights,
            gm_embs, gm_masks, gm_ws,
            full_wm_5x5x32x120, empty_pair, passive_pair, has_any_pool_items,
        )

        matchup_tag = " | ".join(dynamic_state_labels)
        active_set_step = set(active_driven_slots)

        def _live_wm_step_fn(step_i: int, total_steps: int):
            if self.stochastic >= 0.999 or not active_set_step:
                return None
            live_gp = self._peek_live_gamepad_channels()
            live_wm = torch.zeros((5, 5, 32, 120), device=self.device, dtype=torch.float32)
            live_flags = [0.0, 0.0, 0.0, 0.0, 0.0]
            live_active: list[int] = []
            live_pairs = list(steered_probe_pairs)
            live_weights = list(slot_weights)

            for idx_e in active_driven_slots:
                ctrl_e = self._get_controller(stage.entities[idx_e], idx_e, live_gp)
                r_bus_idx, _, _, _ = ctrl_e._get_region_specs()
                bank_entry = cached_slot_banks[idx_e]
                if bank_entry is None:
                    _, _, st_e, st_m, _, _ = ctrl_e.select_concept_full_rank_524288d(
                        pool_ids=[], candidate_embeds_Kx128x4096=empty_pair[0], device=self.device,
                        candidate_masks_Kx128=empty_pair[1], empty_pair=empty_pair,
                    )
                    if ctrl_e.latest_region_wm_5x32x120 is not None and float(ctrl_e.latest_region_wm_5x32x120.abs().max().item()) > 1e-4:
                        live_wm[r_bus_idx] = ctrl_e.latest_region_wm_5x32x120
                        live_flags[r_bus_idx] = 1.0
                        live_active.append(idx_e)
                        live_pairs[idx_e] = (st_e.to(self.dtype), st_m)
                    continue

                p_ids, b_K, m_K = bank_entry
                _, _, st_e, st_m, p_dict, act_idxs = ctrl_e.select_concept_full_rank_524288d(
                    pool_ids=p_ids, candidate_embeds_Kx128x4096=b_K, device=self.device,
                    current_state_id=entity_current_states[idx_e], candidate_masks_Kx128=m_K,
                    passive_pair=passive_pair if has_static_hold else None,
                    has_static_hold=has_static_hold, empty_pair=empty_pair,
                )
                if ctrl_e.latest_region_wm_5x32x120 is not None:
                    live_wm[r_bus_idx] = ctrl_e.latest_region_wm_5x32x120
                    live_weights[idx_e] = max(0.15, min(1.0, (max(p_dict.values()) / 100.0) if p_dict else 0.0))
                if act_idxs:
                    live_active.append(idx_e)
                    live_flags[r_bus_idx] = 1.0
                    live_pairs[idx_e] = (st_e.to(self.dtype), st_m)

            fresh_e, fresh_m = self._compose_all_active_agents_t5(
                live_active, live_pairs, live_weights,
                gm_embs, gm_masks, gm_ws,
                live_wm, empty_pair, passive_pair, has_any_pool_items,
            )
            return fresh_e, fresh_m, live_wm, live_flags

        gen = torch.Generator(device=self.device).manual_seed(step_seed)
        rope_scale = (self.backend.temporal_ratio / 16.0, float(self.backend.spatial_ratio), float(self.backend.spatial_ratio))
        self.stepper.steps, self.stepper.cfg_scale = self.steps, self.cfg_scale

        unpacked_z0, dom_ratio = self.stepper.run_window(
            anchor_latent_0=anchor_latent,
            genesis_ref_latent_5d=self.local_genesis_5d,
            walk_in_emb=pos_emb, walk_in_mask=pos_mask,
            pos_emb=pos_emb, pos_mask=pos_mask,
            neg_emb=neg_emb, neg_mask=neg_mask,
            entity_probes=steered_probe_pairs,
            passive_emb=passive_pair[0], passive_mask=passive_pair[1],
            total_lat_frames=total_lat_frames, h_lat=h_lat, w_lat=w_lat,
            gen=gen, is_continuation_block=is_cont,
            soft_overlap_tail=use_soft_overlap,
            overlap_strength=self.overlap_strength,
            stochastic=self.stochastic, unassigned_stochastic=self.unassigned_stochastic,
            wm_radius=self.wm_radius, base_seed=spin_seed,
            wm_5x5x32x120=full_wm_5x5x32x120, active_region_flags=active_region_flags,
            live_wm_step_fn=_live_wm_step_fn,
        )

        # Опциональный мягкий объёмный AdaIN (только если задан --adain-factor > 0)
        if not is_cont:
            self.local_genesis_5d = unpacked_z0.detach().clone()
        elif self.adain_factor > 0.0 and self.local_genesis_5d is not None:
            unpacked_z0 = adain_stabilize_latents(unpacked_z0, self.local_genesis_5d, factor=self.adain_factor)

        # Обратная связь скорости 3D-DiT -> NPC и D&D Гейммастер
        if self.stepper.last_velocity_5d is not None:
            for idx_s, slot_s in enumerate(stage.entities):
                self._get_controller(slot_s, idx_s, step_gp_channels).inject_dit_velocity_feedback(self.stepper.last_velocity_5d)
        if self.monty_mode != "off" and self.game_master.max_gm_agents > 0:
            self.game_master.observe_world_step(
                unpacked_z0=unpacked_z0,
                last_velocity_5d=self.stepper.last_velocity_5d,
                player_wm_5x5x32x120=full_wm_5x5x32x120,
                active_player_reg_indices=active_player_reg_indices,
            )

        # 1. Дисплейный декодер (для overlap: официальный Denoising VAE 0.05/0.025 + last_frame_fix=True;
        #    для pixel/LoRA: 0.0/0.0 + last_frame_fix=False; всё переопределяется флагами CLI!)
        eff_dec_t = self.decode_t if self.decode_t is not None else (0.05 if eff_ctx_mode == "overlap" else 0.0)
        eff_dec_n = self.decode_noise_scale if self.decode_noise_scale is not None else (0.025 if eff_ctx_mode == "overlap" else 0.0)
        eff_lff = self.last_frame_fix if self.last_frame_fix is not None else (eff_ctx_mode == "overlap")

        tsf = int(self.backend.temporal_ratio)
        decoded_chunk = self.backend.decode_latents_chunk(
            unpacked_z0,
            generator=gen,
            decode_t=eff_dec_t,
            decode_noise_scale=eff_dec_n,
            last_frame_fix=eff_lff,
        )
        if not is_cont:
            clean_video_frames = decoded_chunk
        else:
            n_new_px = self.step_lat_frames * tsf
            clean_video_frames = decoded_chunk[-n_new_px:] if len(decoded_chunk) > n_new_px else decoded_chunk[1:]

        if clean_video_frames:
            for fr in clean_video_frames:
                self.recent_clean_frames_rgb.append(fr)

        # 2. Обновление контекста для следующего окна
        if eff_ctx_mode == "overlap" or not clean_video_frames:
            self.local_context_latents_5d = unpacked_z0[:, :, -self.context_lat_frames :].detach().clone()
        else:
            req_ctx_px = 1 + max(0, self.context_lat_frames - 1) * tsf
            avail_px = len(self.recent_clean_frames_rgb)
            if self.context_lat_frames <= 1 or avail_px < (1 + tsf):
                try:
                    self.local_context_latents_5d = self.backend.encode_frame_to_latent(
                        self._apply_anchor_sharpen(clean_video_frames[-1])
                    )
                except Exception:
                    self.local_context_latents_5d = unpacked_z0[:, :, -1:].detach().clone()
            else:
                use_px = min(req_ctx_px, ((avail_px - 1) // tsf) * tsf + 1)
                try:
                    self.local_context_latents_5d = self.backend.encode_frames_to_latent(
                        [self._apply_anchor_sharpen(fr) for fr in list(self.recent_clean_frames_rgb)[-use_px:]]
                    )
                except Exception:
                    self.local_context_latents_5d = unpacked_z0[:, :, -self.context_lat_frames :].detach().clone()

        if self.monochrome:
            clean_video_frames = [cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB) for f in clean_video_frames]

        dur_s = len(clean_video_frames) / 16.0

        if not has_catalytic_oracle:
            self.maneuver_phase += 1
            traj = [
                LatentIdentityFrameTelemetry(
                    frame_idx=f_i, time_sec=round(f_i / 16.0, 2), phase_label="PURE_WM_STREAM",
                    primary_coherence_pct=100.0, quest_progress_pct=0.0, quest_remaining_pct=100.0,
                    prob_completed_pct=50.0, prob_ongoing_pct=50.0, semantic_flux_pct=0.0,
                    matchup_tag=matchup_tag, feigenbaum_r=R_EDGE_OF_CHAOS, catalytic_resonance_pct=100.0,
                    chaos_regime="PURE_WM_FLOW", entity_coherences=[100.0] * n_ents, entity_works=[0.0] * n_ents,
                    entity_transition_pcts=[0.0] * n_ents, entity_state_labels=dynamic_state_labels,
                    entity_choice_distributions=entity_choice_distributions, reaction_branch_scores={},
                )
                for f_i in range(max(1, len(clean_video_frames)))
            ]
            decision_log = f"PURE_WM #{self.maneuver_phase} (ctx={eff_ctx_mode}, GM={len(self.game_master.agents)}) | {matchup_tag}"
            high_dim_ctx_dict = {
                "reaction_branch_scores": {}, "feigenbaum_r": R_EDGE_OF_CHAOS, "catalytic_resonance_pct": 100.0,
                "chaos_Window_regime": "PURE_WM_FLOW", "prob_completed_peak": 50.0, "prob_ongoing_mean": 50.0,
                "prediction_error_mse": 0.0, "rf_t_stat": 0.0, "entity_coherence_end": [100.0] * n_ents,
                "entity_work_done": [0.0] * n_ents,
                "transformer_physics_explanation": f"LOWDIN_WM + {eff_ctx_mode.upper()}_CTX",
                "entity_state_labels": dynamic_state_labels, "entity_choice_distributions": entity_choice_distributions,
            }
        else:
            ongoing_pair = self.backend.encode_semantics(ongoing_hyp, max_len=128)
            completed_pair = self.backend.encode_semantics(completed_hyp, max_len=128)
            failed_pair = self.backend.encode_semantics(failed_hyp, max_len=128) if failed_hyp else None
            n_cond_for_ref = anchor_latent.shape[2] if (is_cont and anchor_latent is not None) else 0

            traj, high_dim_ctx = self.referee.evaluate_generative_quest_and_entities(
                unpacked_latents_5d=unpacked_z0, n_cond_frames=n_cond_for_ref,
                origin_anchor_5d=anchor_latent if anchor_latent is not None else self.local_genesis_5d,
                entity_probe_embeds_list=steered_probe_pairs,
                ongoing_hyp_embeds=ongoing_pair, completed_hyp_embeds=completed_pair,
                failed_hyp_embeds=failed_pair, passive_void_embeds=passive_pair,
                rope_scale=rope_scale, total_video_frames=len(clean_video_frames),
                matchup_tag=matchup_tag, dom_ratio=dom_ratio, gen=gen,
                init_entity_coherences=self.entity_coherences, init_quest_progress=self.quest_progress_pct,
                completion_gain=stage.quest.completion_gain, entropy_drain=stage.quest.entropy_drain,
                maneuver_phase=self.maneuver_phase, active_slot_idx=stage.quest.active_slot_idx,
                catalyst_slot_idx=stage.quest.catalyst_slot_idx, driver_tag=stage.quest.driver_tag,
                entity_state_labels=dynamic_state_labels, init_entity_transitions=self.entity_transitions,
                entity_choice_distributions=entity_choice_distributions,
                candidate_branch_specs=candidate_branch_specs, candidate_branch_hyp_pairs=candidate_branch_hyp_pairs,
                current_stage_idx=self.curr_idx, last_velocity_5d=self.stepper.last_velocity_5d,
            )

            win_stg_idx = high_dim_ctx.winning_branch_stage_idx
            win_stage_obj = self.manifest.stages[win_stg_idx] if 0 <= win_stg_idx < len(self.manifest.stages) else stage
            for idx_s, slot_s in enumerate(stage.entities):
                ctrl_s = self._get_controller(slot_s, idx_s, step_gp_channels)
                if ctrl_s.is_npc_binding() and self.monty_mode != "off":
                    rew = (abs(high_dim_ctx.oracle_advantage) + 0.25) if idx_s == win_stage_obj.quest.catalyst_slot_idx else (-abs(high_dim_ctx.oracle_advantage) - 0.15)
                    ctrl_s.observe_oracle_feedback(rew)

            fin = traj[-1]
            self.entity_coherences, self.entity_transitions, self.quest_progress_pct = list(fin.entity_coherences), list(fin.entity_transition_pcts), float(fin.quest_progress_pct)
            quest_completed = self.quest_progress_pct >= 95.0
            branch_switched = (
                not quest_completed
                and 0 <= win_stg_idx < len(self.manifest.stages)
                and win_stg_idx != self.curr_idx
                and high_dim_ctx.winning_branch_t_stat > 0.85
                and (high_dim_ctx.winning_branch_t_stat - high_dim_ctx.rf_t_stat) > 0.65
            )
            if branch_switched:
                self.curr_idx, self.maneuver_phase = win_stg_idx, 1
                self.quest_progress_pct = min(45.0, max(15.0, high_dim_ctx.winning_branch_t_stat * 15.0))
                decision_log = f"BRANCH_SWITCH -> S{self.manifest.stages[self.curr_idx].global_stage}"
            elif not quest_completed:
                self.maneuver_phase += 1
                decision_log = f"BLOCK #{self.maneuver_phase} | dS={self.quest_progress_pct:.1f}% | t={high_dim_ctx.rf_t_stat:+.2f}"
            else:
                self.maneuver_phase = 0
                next_idx = high_dim_ctx.chosen_next_stage_idx if (0 <= high_dim_ctx.chosen_next_stage_idx < len(self.manifest.stages) and high_dim_ctx.chosen_next_stage_idx != self.curr_idx) else (self.curr_idx + 1) % len(self.manifest.stages)
                decision_log = f"STAGE_DONE -> Stage {self.manifest.stages[next_idx].global_stage}"
                self.curr_idx = next_idx

            high_dim_ctx_dict = {
                "reaction_branch_scores": high_dim_ctx.reaction_branch_scores, "feigenbaum_r": high_dim_ctx.feigenbaum_r,
                "catalytic_resonance_pct": high_dim_ctx.catalytic_resonance_pct, "chaos_Window_regime": high_dim_ctx.chaos_Window_regime,
                "prob_completed_peak": high_dim_ctx.prob_completed_peak, "prob_ongoing_mean": high_dim_ctx.prob_ongoing_mean,
                "prediction_error_mse": high_dim_ctx.prediction_error_mse, "rf_t_stat": high_dim_ctx.rf_t_stat,
                "entity_coherence_end": high_dim_ctx.entity_coherence_end, "entity_work_done": high_dim_ctx.entity_work_done,
                "transformer_physics_explanation": high_dim_ctx.transformer_physics_explanation,
                "entity_state_labels": high_dim_ctx.entity_state_labels, "entity_choice_distributions": high_dim_ctx.entity_choice_distributions,
            }

        t_start = self.total_rendered_frames / 16.0
        self.total_rendered_frames += len(clean_video_frames)
        t_end = self.total_rendered_frames / 16.0
        self.block_idx += 1
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        fps = len(clean_video_frames) / max(0.001, gen_ms / 1000.0)

        per_entity_choice_debug = {}
        for idx_c, c_dist in enumerate(high_dim_ctx_dict["entity_choice_distributions"]):
            s_id = stage.entities[idx_c].slot_id if idx_c < len(stage.entities) else f"e{idx_c}"
            if c_dist:
                sorted_c = sorted(c_dist.items(), key=lambda x: x[1], reverse=True)
                if sorted_c[0][1] > 0.0:
                    per_entity_choice_debug[s_id] = {"chosen": {sorted_c[0][0]: sorted_c[0][1]}, "rejected_alternatives": {k: v for k, v in sorted_c[1:]}}

        telemetry_record = {
            "step": self.block_idx, "t": f"{t_start:.1f}-{t_end:.1f}", "duration_sec": round(dur_s, 2),
            "global_stage": stage.global_stage, "stage_title": stage.stage_title,
            "reaction_formula": stage.quest.reaction_formula, "driver_tag": stage.quest.driver_tag,
            "active_entities": matchup_tag, "agents": list(self.latest_agents_state),
            "gm_active_count": len(self.game_master.agents),
            "context_mode": eff_ctx_mode,
            "is_shared_flat_lore": bool(self.is_shared_flat_lore), "monty_mode": self.monty_mode,
            "unassigned_stochastic": self.unassigned_stochastic,
            "entity_state_transitions_pct": dict(zip(high_dim_ctx_dict["entity_state_labels"], self.entity_transitions)),
            "wm_524288d_choice_debug": per_entity_choice_debug,
            "active_concept_idx": dict(self.active_concept_idx_by_region),
            "active_concept_indices": dict(self.active_concept_indices_by_region),
            "region_choice_probs": dict(self.region_choice_probs),
            "concept_bindings": dict(self.concept_bindings_by_region),
            "eeg_wm_gain": round(self.eeg_wm_gain, 2), "gamepad_wm_mix": round(self.gamepad_wm_mix, 2),
            "reaction_branch_competition_128d": high_dim_ctx_dict["reaction_branch_scores"],
            "latent_dominance_ratio": round(dom_ratio, 3),
            "feigenbaum_chaos_metrics": {
                "feigenbaum_r": round(high_dim_ctx_dict["feigenbaum_r"], 4),
                "feigenbaum_delta_const": 4.669201609,
                "catalytic_resonance_pct": round(high_dim_ctx_dict["catalytic_resonance_pct"], 1),
                "chaos_regime": high_dim_ctx_dict["chaos_Window_regime"],
            },
            "quest_oracle_metrics": {
                "quest_progress_pct": round(self.quest_progress_pct, 1),
                "prob_completed_peak_pct": round(high_dim_ctx_dict["prob_completed_peak"], 1),
                "prob_ongoing_mean_pct": round(high_dim_ctx_dict["prob_ongoing_mean"], 1),
                "prediction_error_mse": round(high_dim_ctx_dict["prediction_error_mse"], 5),
                "rf_t_stat": round(high_dim_ctx_dict["rf_t_stat"], 3),
                "entity_coherence_end": high_dim_ctx_dict["entity_coherence_end"],
                "entity_work_done": high_dim_ctx_dict["entity_work_done"],
            },
            "transformer_physics_explanation": high_dim_ctx_dict["transformer_physics_explanation"],
            "decision": decision_log, "prompt": matchup_tag,
        }
        if self.block_idx % 20 == 0:
            gc.collect()
        return clean_video_frames, traj, gen_ms, fps, f"[S{stage.global_stage} | {dur_s:.1f}s] {decision_log}", telemetry_record

```

# neuro_world.py
```neuro_world.py
#!/usr/bin/env python3
"""
neuro_world.py — Онтология N агентов рабочей памяти с поддержкой циклического катализа
"""

from __future__ import annotations
from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass
class ArchetypeSpec:
    archetype_id: str
    element_tag: str = "WM"
    role_tag: str = "WM_ENTITY"
    display_name: str = "WM-Entity"
    essence_desc: str = ""
    action_desc: str = ""
    defense_desc: str = ""
    impact_effect_desc: str = ""


@dataclass
class StageEntitySlot:
    slot_id: str
    control_binding: str = "eeg:FCz"
    party_size: int = 1
    allowed_pool: list[str] = field(default_factory=list)

    @property
    def start_state_id(self) -> str:
        return self.allowed_pool[0] if self.allowed_pool else ""

    @property
    def target_state_id(self) -> str:
        return self.allowed_pool[-1] if self.allowed_pool else ""


@dataclass
class GenerativeQuestSpec:
    ongoing_hypothesis: str = ""
    completed_hypothesis: str = ""
    failed_hypothesis: str = ""
    completion_gain: float = 3.5
    entropy_drain: float = 0.2
    active_slot_idx: int = 0
    catalyst_slot_idx: int = -1
    driver_tag: str = "SELF_WM"
    reaction_formula: str = ""


@dataclass
class StageSpec:
    global_stage: int
    stage_title: str
    entities: list[StageEntitySlot]
    quest: GenerativeQuestSpec


@dataclass
class GameWorldManifest:
    world_name: str
    arena_context_desc: str = ""
    static_hold_desc: str = ""
    negative_desc: str = ""
    archetypes: dict[str, ArchetypeSpec] = field(default_factory=dict)
    stages: list[StageSpec] = field(default_factory=list)


def load_game_manifest(manifest_path: str) -> GameWorldManifest:
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: '{manifest_path}'")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    archetypes: dict[str, ArchetypeSpec] = {}
    for k, v in raw.get("archetypes", {}).items():
        archetypes[k] = ArchetypeSpec(
            archetype_id=k,
            element_tag=str(v.get("element_tag", "WM")),
            role_tag=str(v.get("role_tag", "WM_ENTITY")),
            display_name=str(v.get("display_name", k)),
            essence_desc=str(v.get("essence_desc", "")),
            action_desc=str(v.get("action_desc", "")),
            defense_desc=str(v.get("defense_desc", "")),
            impact_effect_desc=str(v.get("impact_effect_desc", "")),
        )

    stages: list[StageSpec] = []
    for s_raw in raw.get("stages", []):
        st_num = int(s_raw.get("global_stage", len(stages) + 1))
        st_title = str(s_raw.get("stage_title", f"Stage_{st_num}"))

        entities_list: list[StageEntitySlot] = []
        for idx_e, e_raw in enumerate(s_raw.get("entities", [])):
            entities_list.append(
                StageEntitySlot(
                    slot_id=str(e_raw.get("slot_id", f"e{idx_e}")),
                    control_binding=str(e_raw.get("control_binding", "eeg:FCz")),
                    party_size=int(e_raw.get("party_size", 1)),
                    allowed_pool=list(e_raw.get("allowed_pool", [])),
                )
            )

        q_raw = s_raw.get("quest", {})
        quest_spec = GenerativeQuestSpec(
            ongoing_hypothesis=str(q_raw.get("ongoing_hypothesis", "")),
            completed_hypothesis=str(q_raw.get("completed_hypothesis", "")),
            failed_hypothesis=str(q_raw.get("failed_hypothesis", "")),
            completion_gain=float(q_raw.get("completion_gain", 3.5)),
            entropy_drain=float(q_raw.get("entropy_drain", 0.2)),
            active_slot_idx=int(q_raw.get("active_slot_idx", 0)),
            catalyst_slot_idx=int(q_raw.get("catalyst_slot_idx", -1)),
            driver_tag=str(q_raw.get("driver_tag", "SELF_WM")),
            reaction_formula=str(q_raw.get("reaction_formula", st_title)),
        )

        stages.append(StageSpec(global_stage=st_num, stage_title=st_title, entities=entities_list, quest=quest_spec))

    return GameWorldManifest(
        world_name=str(raw.get("world_name", "")),
        arena_context_desc=str(raw.get("arena_context_desc", "")),
        static_hold_desc=str(raw.get("static_hold_desc", "")),
        negative_desc=str(raw.get("negative_desc", "")),
        archetypes=archetypes,
        stages=stages,
    )


def compose_entity_semantics(
    entity_parties: list[list[str]],
    manifest: GameWorldManifest,
    stage: StageSpec | None = None,
) -> tuple[str, str, list[str], list[str], str]:
    """
    Формирует индивидуальные семантические зонды для всех N агентов, а в визуальном промпте
    фокусируется на взаимодействующей паре (Активный Агент + Катализатор), чтобы избежать
    текстурного слипания при большом числе N сущностей.
    """
    start_probes, target_probes, tags = [], [], []
    focused_start_sentences, focused_target_sentences = [], []

    if stage is not None:
        act_idx = stage.quest.active_slot_idx
        cat_idx = stage.quest.catalyst_slot_idx
        for idx, slot in enumerate(stage.entities):
            s0_id = slot.start_state_id
            s1_id = slot.target_state_id
            arch0 = manifest.archetypes.get(s0_id)
            arch1 = manifest.archetypes.get(s1_id, arch0)
            if arch0 and arch1:
                p0 = f"{manifest.arena_context_desc}. {arch0.essence_desc} {arch0.action_desc}."
                p1 = f"{manifest.arena_context_desc}. {arch1.essence_desc} {arch1.action_desc}."
                start_probes.append(p0)
                target_probes.append(p1)
                if s0_id != s1_id:
                    tags.append(f"{slot.slot_id}:{s0_id}->{s1_id}")
                else:
                    tags.append(f"{slot.slot_id}:{s0_id}")

                if idx == act_idx or idx == cat_idx:
                    focused_start_sentences.append(f"{arch0.essence_desc} {arch0.action_desc}.")
                    focused_target_sentences.append(f"{arch1.essence_desc} {arch1.action_desc}.")
    else:
        for party in entity_parties:
            for aid in party:
                arch = manifest.archetypes.get(aid)
                if arch:
                    s_txt = f"{arch.essence_desc} {arch.action_desc}."
                    focused_start_sentences.append(s_txt)
                    focused_target_sentences.append(s_txt)
                    p_txt = f"{manifest.arena_context_desc}. {s_txt}"
                    start_probes.append(p_txt)
                    target_probes.append(p_txt)
                    tags.append(arch.display_name)

    walk_in_prompt = f"{manifest.arena_context_desc}. " + " ".join(focused_start_sentences)
    scene_prompt = f"{manifest.arena_context_desc}. " + " ".join(focused_target_sentences)
    matchup_tag = " | ".join(tags)

    return scene_prompt, walk_in_prompt, start_probes, target_probes, matchup_tag

```

# neuro_build_push_musicgen.sh
```neuro_build_push_musicgen.sh
# 1. Авторизация в Docker Hub (если не логинились ранее)
docker login

# 2. Сборка с BuildKit (сборка займёт несколько минут из-за компиляции wheels)
DOCKER_BUILDKIT=1 docker build \
    -f Dockerfile.musicgen \
    -t neuroidss/neuro_heterarchy_musicgen:latest .

# 3. Пуш единого образа в реестр
docker push neuroidss/neuro_heterarchy_musicgen:latest


# ── Diffusion (Python 3.10, оригинальный) ──────────────────────
#docker push neuroidss/neuro_heterarchy_diffusion:latest

# ── MusicGen (Python 3.9) ──────────────────────────────────────
#docker push neuroidss/neuro_heterarchy_musicgen:latest

```

# brain_server.sh
```brain_server.sh
source venv/bin/activate

export all_proxy=""

python brain_server.py 



```

# neuro_recorder.py
```neuro_recorder.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS SESSION RECORDER (AUTO-RECONNECTING ZERO-LOSS MULTIMODAL CAPTURE)
===================================================================================
- НЕПРЕРЫВНЫЙ АВТО-ПОИСК LSL (resolve_streams каждые 0.5с):
  Поток ЭЭГ подхватывается на лету, даже если донгл/BLE включили ПОСЛЕ старта записи!
- ЛЕНИВЫЙ LSL OUTLET: Не создаёт дублирующихся LSL-аутлетов при обычном импорте модуля.
- БУФЕР 360 СЕКУНД: Ноль потерь пакетов при любой нагрузке GPU.
- ИСТИННЫЙ 1:1 ХРОНОМЕТРАЖ: Видео и ЭЭГ привязаны к аппаратному local_clock().
===================================================================================
"""

from __future__ import annotations
import os
import tempfile

if "LSLAPICFG" not in os.environ:
    _lsl_cfg = os.path.join(tempfile.gettempdir(), "lsl_api.cfg")
    try:
        with open(_lsl_cfg, "w", encoding="utf-8") as _f:
            _f.write("[logging]\nlevel = -2\n")
        os.environ["LSLAPICFG"] = _lsl_cfg
    except Exception:
        pass
os.environ.setdefault("LIBLSL_LOG_LEVEL", "-2")

import time
import json
import csv
import threading
import numpy as np
from pathlib import Path
from pylsl import local_clock, StreamInfo, StreamOutlet, resolve_streams, StreamInlet

try:
    import cv2
except ImportError:
    cv2 = None


class NeuroSessionRecorder:
    def __init__(self, output_root="sessions", video_fps=30.0):
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)

        self.is_recording = False
        self.session_dir = None
        self.lock = threading.Lock()

        self.eeg_thread = None
        self.stop_eeg_event = threading.Event()
        self.eeg_timestamps = []
        self.eeg_samples = []

        self.video_fps = float(video_fps)
        self.video_writer = None
        self.video_path = None
        self.video_dims = None

        self.t_session_start = None
        self.last_frame_bgr = None
        self.last_frame_t = None
        self.last_frame_id = -1
        self.last_telemetry = None
        self.total_video_ticks = 0
        self.unique_frames_count = 0

        self.events_file = None
        self.events_writer = None

        # Создаётся лениво только при старте реальной записи, чтобы не спамить LSL при импорте:
        self.marker_outlet = None

    def _ensure_marker_outlet(self):
        if self.marker_outlet is None:
            info = StreamInfo(
                'NeuroCanvas_Markers',
                'Markers',
                1,
                0,
                'string',
                f'neurocanvas_mark_{os.getpid()}'
            )
            self.marker_outlet = StreamOutlet(info)

    def _eeg_capture_loop(self):
        inlets = []
        connected_uids = set()
        last_resolve_t = 0.0

        while not self.stop_eeg_event.is_set():
            now = time.time()
            # Каждые 0.5с проверяем наличие новых/переподключенных LSL потоков ЭЭГ!
            if now - last_resolve_t >= 0.50:
                last_resolve_t = now
                try:
                    all_streams = resolve_streams(wait_time=0.05)
                    live_uids = {s.source_id() for s in all_streams}

                    # Убираем отключенные
                    inlets = [inl for inl in inlets if inl.info().source_id() in live_uids]
                    connected_uids = {inl.info().source_id() for inl in inlets}

                    for s in all_streams:
                        uid = s.source_id()
                        stype = s.type().upper()
                        sname = s.name().upper()
                        if uid not in connected_uids and (stype == 'EEG' or 'FREEEEG' in sname or 'USER' in sname):
                            # Буфер 360 секунд, чтобы ни один сэмпл не пропал!
                            inl = StreamInlet(s, max_buflen=360, max_chunklen=64, recover=True)
                            inlets.append(inl)
                            connected_uids.add(uid)
                            print(f"⚡ [RECORDER LSL] Захвачен поток ЭЭГ: '{s.name()}' ({s.channel_count()} кан, {s.nominal_srate():.0f} Гц)")
                except Exception:
                    pass

            pulled_any = False
            for inl in list(inlets):
                try:
                    chunk, timestamps = inl.pull_chunk(timeout=0.0, max_samples=128)
                    if timestamps and len(timestamps) > 0:
                        pulled_any = True
                        with self.lock:
                            self.eeg_timestamps.extend(timestamps)
                            self.eeg_samples.extend(chunk)
                except Exception:
                    pass

            if not pulled_any:
                time.sleep(0.005)

    def start_session(self, session_name=None):
        with self.lock:
            if self.is_recording:
                return str(self.session_dir)

            self._ensure_marker_outlet()

            ts_str = time.strftime("%Y%m%d_%H%M%S")
            s_name = f"session_{ts_str}" if not session_name else f"{session_name}_{ts_str}"
            self.session_dir = self.output_root / s_name
            self.session_dir.mkdir(parents=True, exist_ok=True)
            (self.session_dir / "frames").mkdir(exist_ok=True)

            csv_path = self.session_dir / "events.csv"
            self.events_file = open(csv_path, mode="w", newline="", encoding="utf-8")
            self.events_writer = csv.writer(self.events_file)
            self.events_writer.writerow([
                "unique_frame_id", "lsl_timestamp", "wall_time", "duration_ms",
                "video_tick_start", "video_tick_end", "event_type",
                "root_concept", "child_concept", "dag_relation",
                "x_local", "y_global", "dyn_strength", "active_pool"
            ])
            self.events_file.flush()

            self.video_path = self.session_dir / "video_timeline.mp4"
            self.video_writer = None
            self.video_dims = None

            self.eeg_timestamps.clear()
            self.eeg_samples.clear()

            self.t_session_start = local_clock()
            self.last_frame_bgr = None
            self.last_frame_t = None
            self.last_frame_id = -1
            self.last_telemetry = None
            self.total_video_ticks = 0
            self.unique_frames_count = 0

            self.is_recording = True
            self.stop_eeg_event.clear()

            self.eeg_thread = threading.Thread(target=self._eeg_capture_loop, daemon=True)
            self.eeg_thread.start()

            if self.marker_outlet is not None:
                self.marker_outlet.push_sample([f"SESSION_START|{s_name}"], timestamp=self.t_session_start)
            print(f"\n🔴 [RECORDER] Сессия запущена: {self.session_dir}")
            return str(self.session_dir)

    def _flush_previous_frame_ticks(self, current_t: float):
        if self.last_frame_bgr is None or self.video_writer is None:
            return

        elapsed_sec = current_t - self.t_session_start
        target_total_ticks = int(round(elapsed_sec * self.video_fps))
        ticks_to_write = max(1, target_total_ticks - self.total_video_ticks)

        tick_start = self.total_video_ticks
        for _ in range(ticks_to_write):
            self.video_writer.write(self.last_frame_bgr)
        self.total_video_ticks += ticks_to_write
        tick_end = self.total_video_ticks - 1

        duration_ms = (current_t - self.last_frame_t) * 1000.0

        telem = self.last_telemetry or {}
        dag = telem.get("dag_log_parts", ["NONE"])
        root_c = dag[0] if len(dag) > 0 else "NONE"
        child_c = dag[1] if len(dag) > 1 else ""
        dag_rel = "⊃" if "⊃" in " ".join(dag) else ("∥" if "∥" in " ".join(dag) else "●")
        xl = telem.get("f3_x_local", 0.0)
        yg = telem.get("f3_y_global", 0.0)
        dyn_str = telem.get("dyn_strength", 0.60)
        active_pool = "|".join(telem.get("slot_names", []))

        self.events_writer.writerow([
            self.last_frame_id, f"{self.last_frame_t:.6f}", f"{time.time():.4f}", f"{duration_ms:.1f}",
            tick_start, tick_end, "FRAME_DISPLAYED",
            root_c, child_c, dag_rel,
            f"{xl:.4f}", f"{yg:.4f}", f"{dyn_str:.4f}", active_pool
        ])
        self.events_file.flush()

    def push_frame(self, frame_bgr: np.ndarray, telemetry: dict):
        if not self.is_recording or frame_bgr is None or cv2 is None:
            return
        t_now = local_clock()

        with self.lock:
            h, w = frame_bgr.shape[:2]

            if self.video_writer is None:
                self.video_dims = (w, h)
                for codec in ['mp4v', 'avc1', 'MJPG']:
                    fourcc = cv2.VideoWriter_fourcc(*codec)
                    writer = cv2.VideoWriter(str(self.video_path), fourcc, self.video_fps, (w, h))
                    if writer.isOpened():
                        self.video_writer = writer
                        break

            if self.last_frame_bgr is not None:
                self._flush_previous_frame_ticks(t_now)

            f_id = self.unique_frames_count
            self.unique_frames_count += 1
            frame_jpg_path = self.session_dir / "frames" / f"frame_{f_id:06d}.jpg"
            cv2.imwrite(str(frame_jpg_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

            self.last_frame_bgr = frame_bgr.copy()
            self.last_frame_t = t_now
            self.last_frame_id = f_id
            self.last_telemetry = telemetry.copy() if telemetry else {}

            root_c = telemetry.get("dag_log_parts", ["NONE"])[0] if telemetry else "NONE"
            if self.marker_outlet is not None:
                self.marker_outlet.push_sample([f"FRAME:{f_id}|{root_c}"], timestamp=t_now)

    def log_custom_event(self, event_name: str, payload_str: str = ""):
        if not self.is_recording:
            return
        t_lsl = local_clock()
        with self.lock:
            self.events_writer.writerow([
                -1, f"{t_lsl:.6f}", f"{time.time():.4f}", "0.0",
                self.total_video_ticks, self.total_video_ticks, event_name,
                "", "", "", "", "", "", payload_str
            ])
            self.events_file.flush()
            if self.marker_outlet is not None:
                self.marker_outlet.push_sample([f"EVENT:{event_name}|{payload_str}"], timestamp=t_lsl)

    def stop_session(self):
        with self.lock:
            if not self.is_recording:
                return None
            self.is_recording = False
            t_stop = local_clock()
            self.stop_eeg_event.set()

            if self.last_frame_bgr is not None:
                self._flush_previous_frame_ticks(t_stop)

            if self.marker_outlet is not None:
                self.marker_outlet.push_sample(["SESSION_STOP"], timestamp=t_stop)

            if self.events_file:
                self.events_file.close()
                self.events_file = None
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None

            total_sec = float(t_stop - self.t_session_start) if self.t_session_start else 0.0

            if cv2 is not None and self.video_path.exists() and self.video_path.stat().st_size < 1000 and self.unique_frames_count > 0:
                self._rebuild_timeline_video()

            # Сохранение массива ЭЭГ
            n_samples = len(self.eeg_samples)
            if n_samples > 0:
                eeg_arr = np.array(self.eeg_samples, dtype=np.float32)
                ts_arr = np.array(self.eeg_timestamps, dtype=np.float64)
                eeg_dur = float(ts_arr[-1] - ts_arr[0]) if len(ts_arr) > 1 else 0.0
                ch_count = eeg_arr.shape[1] if eeg_arr.ndim > 1 else 16
                print(f"💾 [RECORDER] Успешно записано ЭЭГ: {n_samples} сэмплов ({ch_count} каналов, {eeg_dur:.2f} сек)")
            else:
                print(f"⚠️ [RECORDER ПРЕДУПРЕЖДЕНИЕ] За сессию не пришло ни одного сэмпла ЭЭГ! (Проверьте, что LSL-поток был активен)")
                eeg_arr = np.zeros((0, 16), dtype=np.float32)
                ts_arr = np.zeros((0,), dtype=np.float64)
                eeg_dur = 0.0

            np.savez_compressed(
                self.session_dir / "eeg_raw.npz",
                data=eeg_arr,
                timestamps=ts_arr,
                channels=[f"Ch_{i+1}" for i in range(16)]
            )

            manifest = {
                "session_path": str(self.session_dir),
                "unique_generated_frames": self.unique_frames_count,
                "video_timeline_frames": self.total_video_ticks,
                "video_fps": self.video_fps,
                "duration_seconds": total_sec,
                "video_duration_seconds": self.total_video_ticks / self.video_fps,
                "eeg_samples_count": n_samples,
                "eeg_duration_seconds": eeg_dur,
                "created_at": time.ctime()
            }
            with open(self.session_dir / "manifest.json", "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False)

            print(f"⏹️ [RECORDER] Сессия полностью закрыта и запечатана: {self.session_dir}")
            res_dir = str(self.session_dir)
            self.session_dir = None
            return res_dir

    def _rebuild_timeline_video(self):
        if cv2 is None:
            return
        try:
            csv_path = self.session_dir / "events.csv"
            if not csv_path.exists():
                return
            first_img = cv2.imread(str(self.session_dir / "frames" / "frame_000000.jpg"))
            if first_img is None:
                return
            h, w = first_img.shape[:2]

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            re_writer = cv2.VideoWriter(str(self.video_path), fourcc, self.video_fps, (w, h))

            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get('event_type') != 'FRAME_DISPLAYED':
                        continue
                    f_id = int(row['unique_frame_id'])
                    t_start = int(row['video_tick_start'])
                    t_end = int(row['video_tick_end'])
                    repeats = max(1, t_end - t_start + 1)
                    im_file = self.session_dir / "frames" / f"frame_{f_id:06d}.jpg"
                    if im_file.exists():
                        img = cv2.imread(str(im_file))
                        for _ in range(repeats):
                            re_writer.write(img)
            re_writer.release()
        except Exception as e:
            print(f"❌ [RECORDER ERROR]: {e}")


recorder_instance = NeuroSessionRecorder()


```

# neuro_heterarchy_musicgen.sh
```neuro_heterarchy_musicgen.sh
source venv/bin/activate

export all_proxy=""

#python neuro_heterarchy_musicgen.py --lore lore/music_lore_psy.txt --deterministic --users "User1:FCz=0"
python neuro_heterarchy_musicgen.py --lore lore/music_lore_psy.txt --stochastic --users "User1:FCz=0"


```

# neuro_hud.py
```neuro_hud.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS HUD (ДЕКУПЛИРОВАННЫЙ МОДУЛЬ ВИЗУАЛИЗАЦИИ)
===================================================================================
- Все приборы показывают ЧИСТЫЕ ФАЗОВЫЕ МЕТРИКИ (ноль скалярной мощности).
- F3:  2D-манифолд рангов (скользящая шайба [x_local, y_global]) + фазовый замок.
- F4:  Диафрагма фазовой энтропии (Курамото R_sync).
- FCz: 4D-радар: [lx, ly] + кольцо сагитты rx + стрела темпоральности ry.
- AFz: Резонансный туннель Дельты (ciPLV).
- Fpz: Эпистемический склон напряжения воли (фазовый дрейф).
- Горячее переключение: TAB (выбор девайса), 1-5 (роли), 0 (выкл).
===================================================================================
"""

import math
import colorsys
import numpy as np
import pygame
import torch

WIDTH, HEIGHT = 1800, 960

class GPUDynamicGraph:
    def __init__(self, max_nodes=16, cx=1340, cy=280, width=820, height=440, speed=4.5, repulsion=5500.0, attraction=0.45, device="cuda"):
        self.max_nodes, self.cx, self.cy = max_nodes, cx, cy
        self.half_w, self.half_h = width * 0.46, height * 0.44
        self.speed, self.repulsion_k, self.attraction_k = speed, repulsion, attraction
        self.device = device
        angles = torch.linspace(0, 2.0 * math.pi, max_nodes + 1, device=device)[:max_nodes]
        self.pos = torch.stack([self.cx + torch.cos(angles) * (self.half_w * 0.55), self.cy + torch.sin(angles) * (self.half_h * 0.55)], dim=-1)
        self.vel = torch.zeros((max_nodes, 2), device=device)
        self.radii_gpu = torch.full((max_nodes,), 22.0, device=device, dtype=torch.float32)
        self.center_t = torch.tensor([self.cx, self.cy], device=device)

    def update_physics(self, active_count, causal_flow_np, dt=0.016):
        flow_sub = torch.from_numpy(causal_flow_np[:active_count, :active_count]).to(self.device)
        net_lead = torch.sum(flow_sub, dim=1) - torch.sum(flow_sub, dim=0)
        self.radii_gpu[:active_count] = torch.clamp(20.0 + net_lead * 35.0, 16.0, 38.0)

        sub_steps = 2
        sub_dt = (dt * self.speed) / sub_steps
        for _ in range(sub_steps):
            p_sub = self.pos[:active_count]
            diff = p_sub.unsqueeze(1) - p_sub.unsqueeze(0)
            dist_sq = torch.sum(diff**2, dim=-1).clamp(min=25.0)
            dist = torch.sqrt(dist_sq)

            repulsion = (diff / (dist_sq.unsqueeze(-1) * dist.unsqueeze(-1))) * self.repulsion_k
            rep_force = torch.sum(torch.nan_to_num(repulsion), dim=1)
            flow_w = torch.clamp(torch.abs(flow_sub), 0.0, 1.0).unsqueeze(-1)
            attr_force = torch.sum(diff * flow_w * self.attraction_k, dim=1)
            grav_force = (self.center_t - p_sub) * 0.04

            total_force = rep_force + attr_force + grav_force
            self.vel[:active_count] = (self.vel[:active_count] + total_force * sub_dt) * 0.78
            self.pos[:active_count] += self.vel[:active_count] * sub_dt
            self.pos[:active_count, 0] = torch.clamp(self.pos[:active_count, 0], self.cx - self.half_w, self.cx + self.half_w)
            self.pos[:active_count, 1] = torch.clamp(self.pos[:active_count, 1], self.cy - self.half_h, self.cy + self.half_h)

        return self.pos.cpu().numpy(), self.radii_gpu[:active_count].cpu().numpy()

class DeltaSpiralHistory:
    def __init__(self, max_rings=5):
        self.max_rings = max_rings
        self.rings = []

    def push(self, total_sectors, concepts_in_sectors):
        self.rings.insert(0, (total_sectors, list(concepts_in_sectors[:total_sectors])))
        if len(self.rings) > self.max_rings: self.rings.pop()

    def render(self, screen, cx, cy, R_max, R_core, dl_phase, total_sectors, current_concepts, concept_colors, is_active_sec):
        dr = (R_max - R_core) / float(self.max_rings + 1)
        for ring_idx in range(len(self.rings) - 1, -1, -1):
            r_out = R_max - (ring_idx + 1) * dr
            r_in = r_out - dr + 2.0
            n_sec, ring_concepts = self.rings[ring_idx]
            alpha = int(240 * (1.0 - (ring_idx + 1) / float(self.max_rings + 2)))
            sec_step = (2.0 * math.pi) / float(n_sec)

            for s_i in range(n_sec):
                a_start = -math.pi * 0.5 + s_i * sec_step
                a_end = a_start + sec_step
                c_id = ring_concepts[s_i] if s_i < len(ring_concepts) else 0
                c_rgb = concept_colors[c_id % len(concept_colors)]
                arc_pts = []
                for st in range(9):
                    ang = a_start + (a_end - a_start) * (st / 8)
                    arc_pts.append((cx + math.cos(ang) * r_out, cy + math.sin(ang) * r_out))
                for st in range(8, -1, -1):
                    ang = a_start + (a_end - a_start) * (st / 8)
                    arc_pts.append((cx + math.cos(ang) * r_in, cy + math.sin(ang) * r_in))

                surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
                pygame.draw.polygon(surf, (c_rgb[0], c_rgb[1], c_rgb[2], alpha), arc_pts)
                screen.blit(surf, (0, 0))
                pygame.draw.polygon(screen, (15, 20, 30), arc_pts, 1)

        r_out_live = R_max
        r_in_live = R_max - dr + 2.0
        sec_w_live = (2.0 * math.pi) / float(total_sectors)

        for s_i in range(total_sectors):
            a_start = -math.pi * 0.5 + s_i * sec_w_live
            a_end = a_start + sec_w_live
            is_active = (s_i == is_active_sec)
            c_id = current_concepts[s_i % len(current_concepts)] if len(current_concepts) > 0 else 0
            c_rgb = concept_colors[c_id % len(concept_colors)]
            arc_pts = []
            for st in range(11):
                ang = a_start + (a_end - a_start) * (st / 10)
                arc_pts.append((cx + math.cos(ang) * r_out_live, cy + math.sin(ang) * r_out_live))
            for st in range(10, -1, -1):
                ang = a_start + (a_end - a_start) * (st / 10)
                arc_pts.append((cx + math.cos(ang) * r_in_live, cy + math.sin(ang) * r_in_live))

            surf_live = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            pygame.draw.polygon(surf_live, (c_rgb[0], c_rgb[1], c_rgb[2], 255 if is_active else 180), arc_pts)
            screen.blit(surf_live, (0, 0))
            pygame.draw.polygon(screen, (255, 255, 255) if is_active else (40, 55, 70), arc_pts, 2 if is_active else 1)

        dl_norm = (dl_phase + math.pi) % (2.0 * math.pi)
        hand_ang = -math.pi * 0.5 + dl_norm
        hx = cx + math.cos(hand_ang) * (R_max + 6)
        hy = cy + math.sin(hand_ang) * (R_max + 6)
        pygame.draw.line(screen, (0, 255, 255), (cx, cy), (hx, hy), 3)
        pygame.draw.circle(screen, (255, 255, 255), (int(hx), int(hy)), 7)
        pygame.draw.circle(screen, (10, 14, 20), (cx, cy), int(R_core) - 2)
        pygame.draw.circle(screen, (0, 255, 200), (cx, cy), int(R_core) - 2, 2)

class NeuroCanvasHUD:
    def __init__(self, initial_minimal: bool = False, device="cuda"):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.HWSURFACE | pygame.DOUBLEBUF)
        pygame.display.set_caption("NeuroCanvas: Pure Phase-Coherence Heterarchy HUD (TBT 2.0)")
        self.clock = pygame.time.Clock()
        self.font_b = pygame.font.SysFont("consolas", 14, bold=True)
        self.font_s = pygame.font.SysFont("consolas", 11)
        self.font_large = pygame.font.SysFont("consolas", 18, bold=True)
        self.show_minimal = initial_minimal
        self.spiral = DeltaSpiralHistory(max_rings=5)
        self.gpu_graph = GPUDynamicGraph(device=device)
        self.selected_dev_idx = 0
        self.concept_colors = []

    def poll_events(self, num_devices: int) -> tuple[float, list]:
        dt = self.clock.tick(60) / 1000.0
        commands = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT: raise KeyboardInterrupt
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_h: self.show_minimal = not self.show_minimal
                elif event.key == pygame.K_r: commands.append(("reset_seals", None))
                elif event.key == pygame.K_c: commands.append(("flush_canvas", None))
                elif event.key == pygame.K_TAB:
                    if num_devices > 0:
                        self.selected_dev_idx = (self.selected_dev_idx + 1) % num_devices
                        print(f"👉 [ВЫБОР ДЕВАЙСА ДЛЯ СМЕНЫ РОЛИ] Dev {self.selected_dev_idx}")
                elif event.key == pygame.K_1: commands.append(("set_role", (self.selected_dev_idx, "AFz")))
                elif event.key == pygame.K_2: commands.append(("set_role", (self.selected_dev_idx, "F3")))
                elif event.key == pygame.K_3: commands.append(("set_role", (self.selected_dev_idx, "F4")))
                elif event.key == pygame.K_4: commands.append(("set_role", (self.selected_dev_idx, "FCz")))
                elif event.key == pygame.K_5: commands.append(("set_role", (self.selected_dev_idx, "Fpz")))
                elif event.key == pygame.K_0: commands.append(("set_role", (self.selected_dev_idx, None)))
        return dt, commands

    def render_waiting(self):
        self.screen.fill((8, 12, 18))
        self.screen.blit(self.font_large.render("ОЖИДАНИЕ LSL ПОТОКОВ (САМОДОСТАТОЧНАЯ КОРА)...", True, (255, 140, 50)), (380, 175))
        pygame.display.flip()

    def render(self, canvas_rgb: np.ndarray, telemetry: dict, fps: float = 0.0, dt: float = 0.016):
        if not self.concept_colors:
            num_c = max(16, telemetry.get("active_vocab_size", 16))
            for i in range(num_c):
                hue = (i * 0.618033988749895) % 1.0
                r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
                self.concept_colors.append((int(r * 255), int(g * 255), int(b * 255)))

        dag_parts = telemetry.get("dag_log_parts", ["WORLD"])
        if self.show_minimal:
            self.screen.fill((5, 5, 8))
            h, w = canvas_rgb.shape[:2]
            surf = pygame.image.frombuffer(canvas_rgb.tobytes(), (w, h), 'RGB')
            scaled = pygame.transform.scale(surf, (WIDTH - 80, HEIGHT - 80))
            self.screen.blit(scaled, (40, 40))
            hud_txt = self.font_b.render(f"FPS: {fps:.1f} | [H] ВЕРНУТЬ HUD | DAG: {' '.join(dag_parts[:3])}", True, (0, 255, 200))
            self.screen.blit(hud_txt, (50, 15))
            pygame.display.flip()
            return

        self.screen.fill((8, 12, 18))

        # Холст диффузии
        h, w = canvas_rgb.shape[:2]
        surf = pygame.image.frombuffer(canvas_rgb.tobytes(), (w, h), 'RGB')
        if (w, h) != (512, 384): surf = pygame.transform.scale(surf, (512, 384))
        self.screen.blit(surf, (370, 45))
        pygame.draw.rect(self.screen, (40, 55, 75), (370, 45, 512, 384), 2, border_radius=8)

        # -------------------------------------------------------------
        # 1. FPZ (Верхняя панель) — Эпистемический фазовый склон
        # -------------------------------------------------------------
        top_bar = pygame.Rect(370, 8, 512, 32)
        pygame.draw.rect(self.screen, (16, 22, 32), top_bar, border_radius=4)
        fpz_active = telemetry.get("fpz_active", False)
        if fpz_active:
            tension = telemetry.get("fpz_tension", 0.0)
            txt = f"Fpz [ФАКТ: {telemetry.get('fpz_concept', '')}]: {' '.join(dag_parts[:4])}"
            self.screen.blit(self.font_b.render(txt, True, (100, 255, 200)), (380, 12))
            
            # Индикатор натяжения фазового дрейфа
            arc_w = int(np.clip(tension, 0.0, 1.0) * 80)
            pygame.draw.rect(self.screen, (30, 40, 50), (790, 14, 80, 10), border_radius=2)
            col_t = (255, 80, 80) if tension > 0.45 else (100, 255, 180)
            pygame.draw.rect(self.screen, col_t, (790, 14, arc_w, 10), border_radius=2)
        else:
            self.screen.blit(self.font_b.render("Fpz: [ОТКЛЮЧЕН / НЕТ ДАТЧИКА]", True, (70, 80, 95)), (380, 12))

        # -------------------------------------------------------------
        # 2. Левая панель (Слоты первичного региона)
        # -------------------------------------------------------------
        px, py = 20, 45
        pygame.draw.rect(self.screen, (14, 18, 26), (px, py, 330, 555), border_radius=8)
        p_role = telemetry.get("primary_role", "НЕТ")
        p_active = telemetry.get("primary_active", False)
        col = (0, 255, 200) if p_active else (60, 70, 85)
        pygame.draw.rect(self.screen, col, (px, py, 330, 555), 1, border_radius=8)
        self.screen.blit(self.font_large.render(f"{p_role} [ФАКТ]: СЛОТЫ", True, col), (px + 15, py + 10))

        slot_names = telemetry.get("slot_names", [])
        slot_indices = telemetry.get("slot_indices", [])
        sealed_mask = telemetry.get("sealed_mask", [])
        stabs = telemetry.get("slot_stabilities", [])
        n_sectors = telemetry.get("total_clock_sectors", 8)
        cur_sec = telemetry.get("current_clock_sec", 0)

        if p_active:
            row_h = max(24, int(390 / max(1, n_sectors)))
            for s in range(n_sectors):
                sy = py + 52 + s * row_h
                s_box = pygame.Rect(px + 10, sy, 310, row_h - 2)
                name = slot_names[s] if s < len(slot_names) else ""
                c_id = slot_indices[s] if s < len(slot_indices) else 0
                is_seal = sealed_mask[s] if s < len(sealed_mask) else False
                c_rgb = (255, 140, 50) if is_seal else self.concept_colors[c_id % len(self.concept_colors)]

                pygame.draw.rect(self.screen, (20, 35, 45), s_box, border_radius=4)
                pygame.draw.rect(self.screen, c_rgb, s_box, 1, border_radius=4)
                seal_i = "🔒" if is_seal else "●"
                self.screen.blit(self.font_b.render(f"{seal_i}S{s+1} {name[:10]}", True, c_rgb), (px + 14, sy + 3))

                stab_w = int(stabs[s] * 50) if s < len(stabs) else 0
                pygame.draw.rect(self.screen, (30, 45, 40), (px + 185, sy + 6, 50, 7), border_radius=2)
                pygame.draw.rect(self.screen, (80, 255, 160), (px + 185, sy + 6, stab_w, 7), border_radius=2)
                star = " *" if (s == cur_sec) else ""
                self.screen.blit(self.font_s.render(f"Сек {s+1}{star}", True, (150, 160, 170)), (px + 245, sy + 4))

        # -------------------------------------------------------------
        # 3. Правая панель (Каузальный граф 89.5 Гц)
        # -------------------------------------------------------------
        gx, gy, gw, gh = 910, 45, 860, 555
        pygame.draw.rect(self.screen, (12, 16, 24), (gx, gy, gw, gh), border_radius=8)
        c_flow = telemetry.get("causal_flow_np")

        if p_active and c_flow is not None:
            pygame.draw.rect(self.screen, (100, 180, 255), (gx, gy, gw, gh), 1, border_radius=8)
            self.screen.blit(self.font_large.render(f"{p_role}: ГЕТЕРАРХИЯ СЛОТОВ (S={n_sectors})", True, (100, 180, 255)), (gx + 20, gy + 15))
            live_pos, dynamic_radii = self.gpu_graph.update_physics(n_sectors, c_flow, dt=dt)

            for i in range(n_sectors):
                for j in range(n_sectors):
                    if i != j and c_flow[i, j] > 0.015:
                        pygame.draw.line(self.screen, (40, 140, 200), (int(live_pos[i][0]), int(live_pos[i][1])), (int(live_pos[j][0]), int(live_pos[j][1])), 2)

            for s in range(n_sectors):
                pt = (int(live_pos[s][0]), int(live_pos[s][1]))
                name = slot_names[s] if s < len(slot_names) else ""
                c_id = slot_indices[s] if s < len(slot_indices) else 0
                c_rgb = self.concept_colors[c_id % len(self.concept_colors)]
                nr = int(dynamic_radii[s])
                pygame.draw.circle(self.screen, (c_rgb[0]//3, c_rgb[1]//3, c_rgb[2]//3), pt, nr + 6)
                pygame.draw.circle(self.screen, c_rgb, pt, nr)
                pygame.draw.circle(self.screen, (200, 220, 240), pt, nr, 2)
                txt = self.font_b.render(name[:8], True, (10, 20, 30))
                self.screen.blit(txt, (pt[0] - txt.get_width() // 2, pt[1] - 8))
        else:
            pygame.draw.rect(self.screen, (30, 35, 45), (gx, gy, gw, gh), 1, border_radius=8)
            self.screen.blit(self.font_large.render("ГЕТЕРАРХИЯ СЛОТОВ: [ОТКЛЮЧЕНА]", True, (70, 80, 95)), (gx + 20, gy + 15))

        # -------------------------------------------------------------
        # 4. Нижняя панель — ЧИСТЫЕ ФАЗОВЫЕ ПРИБОРЫ (НОЛЬ СКАЛЯРНОГО POWER)
        # -------------------------------------------------------------
        by = 620
        pygame.draw.rect(self.screen, (10, 14, 20), (20, by, 1750, 310), border_radius=8)
        pygame.draw.rect(self.screen, (40, 60, 80), (20, by, 1750, 310), 1, border_radius=8)

        # 4.1 Спираль Дельты
        dl_phase = telemetry.get("dl_phase", 0.0)
        if p_active:
            self.screen.blit(self.font_b.render(f"{p_role} [ФАКТ]: ТУННЕЛЬ ДЕЛЬТЫ", True, (0, 255, 200)), (35, by + 12))
            if telemetry.get("is_delta_tick", False):
                self.spiral.push(n_sectors, slot_indices)
            self.spiral.render(self.screen, 170, by + 160, 115, 26, dl_phase, n_sectors, slot_indices, self.concept_colors, cur_sec)
        else:
            self.screen.blit(self.font_b.render("ДЕЛЬТА: [ОТКЛЮЧЕНА]", True, (70, 80, 95)), (35, by + 12))
            pygame.draw.circle(self.screen, (16, 20, 28), (170, by + 160), 75, 1)

        # 4.2 F3 / F4: 2D Ранги SWM (Fan 2024) + Координатная шайба
        f3f4_x = 350
        f3_act, f4_act = telemetry.get("f3_active", False), telemetry.get("f4_active", False)
        f3_lbl = f"F3 [{telemetry.get('f3_concept','')}]" if f3_act else "F3 [НЕТ]"
        f4_lbl = f"F4 [{telemetry.get('f4_concept','')}]" if f4_act else "F4 [НЕТ]"
        col_f = (255, 200, 100) if (f3_act or f4_act) else (70, 80, 95)
        self.screen.blit(self.font_b.render(f"{f3_lbl} | {f4_lbl}", True, col_f), (f3f4_x, by + 12))

        # Манифолд 2D рангов со скользящей фазовой шайбой (Fan et al. 2024)
        pad_x, pad_y, pad_sz = f3f4_x + 10, by + 45, 190
        pygame.draw.rect(self.screen, (18, 24, 36) if (f3_act or f4_act) else (12, 15, 20), (pad_x, pad_y, pad_sz, pad_sz), border_radius=6)
        pygame.draw.rect(self.screen, (60, 80, 110) if (f3_act or f4_act) else (30, 40, 50), (pad_x, pad_y, pad_sz, pad_sz), 1, border_radius=6)
        pygame.draw.line(self.screen, (40, 55, 75), (pad_x, pad_y + pad_sz // 2), (pad_x + pad_sz, pad_y + pad_sz // 2), 1)
        pygame.draw.line(self.screen, (40, 55, 75), (pad_x + pad_sz // 2, pad_y), (pad_x + pad_sz // 2, pad_y + pad_sz), 1)
        self.screen.blit(self.font_s.render("Локальный (L)", True, (120, 140, 160)), (pad_x + 5, pad_y + pad_sz - 16))
        self.screen.blit(self.font_s.render("Глобал (G)", True, (120, 140, 160)), (pad_x + 5, pad_y + 4))

        if f3_act:
            xl, yg = telemetry.get("f3_x_local", 0.0), telemetry.get("f3_y_global", 0.0)
            puck_x = int(pad_x + (pad_sz / 2.0) + (xl * (pad_sz / 2.0) * 0.85))
            puck_y = int(pad_y + (pad_sz / 2.0) - (yg * (pad_sz / 2.0) * 0.85))
            r_sync = telemetry.get("f3_kuramoto", 0.0)
            puck_col = (int(100 + 155 * r_sync), int(255 * (1.0 - r_sync * 0.5)), 120)
            pygame.draw.circle(self.screen, puck_col, (puck_x, puck_y), 8)
            pygame.draw.circle(self.screen, (255, 255, 255), (puck_x, puck_y), 9, 1)

        # Диафрагма фазовой энтропии F4 (справа от планшета)
        if f4_act:
            ent_x, ent_y = f3f4_x + 280, by + 140
            f4_ent = telemetry.get("f4_entropy", 0.0)
            ent_rad = int(np.clip(20 + f4_ent * 50, 15, 65))
            pygame.draw.circle(self.screen, (30, 20, 40), (ent_x, ent_y), 65)
            pygame.draw.circle(self.screen, (255, 100, 255), (ent_x, ent_y), ent_rad, 2)
            self.screen.blit(self.font_s.render(f"F4 Энтропия: {f4_ent:.2f}", True, (255, 180, 255)), (ent_x - 50, ent_y + 70))

        # 4.3 FCz: 4D Кинематический Гироскоп ([lx, ly] + rx сагитта + ry темпоральность)
        fcz_x = 750
        fcz_act = telemetry.get("fcz_active", False)
        if fcz_act:
            self.screen.blit(self.font_b.render(f"FCz [ФАКТ: {telemetry.get('fcz_concept','')}]", True, (100, 255, 120)), (fcz_x, by + 12))
            rcx, rcy = fcz_x + 100, by + 140
            pygame.draw.circle(self.screen, (20, 30, 42), (rcx, rcy), 70)
            pygame.draw.circle(self.screen, (40, 60, 80), (rcx, rcy), 70, 1)
            
            # Кольцо сагитты (кручение rx)
            rx_tilt = telemetry.get("fcz_rx", 0.0)
            ring_w, ring_h = int(70 * math.cos(rx_tilt * 1.5)), 70
            if ring_w > 5:
                pygame.draw.ellipse(self.screen, (100, 200, 255), (rcx - ring_w//2, rcy - ring_h//2, ring_w, ring_h), 1)

            # Вектор перемещения (lx, ly)
            lx, ly = telemetry.get("fcz_lx", 0.0), telemetry.get("fcz_ly", 0.0)
            # Стрела времени ry (темпоральный цвет)
            ry_val = telemetry.get("fcz_ry", 0.0)
            v_col = (100, 255, 120) if ry_val >= 0 else (100, 180, 255)
            pygame.draw.line(self.screen, v_col, (rcx, rcy), (int(rcx + lx * 60), int(rcy - ly * 60)), 3)
            pygame.draw.circle(self.screen, (255, 255, 255), (int(rcx + lx * 60), int(rcy - ly * 60)), 4)
            self.screen.blit(self.font_s.render(f"rx:{rx_tilt:+.2f} | ry:{ry_val:+.2f}", True, v_col), (fcz_x + 35, by + 235))
        else:
            self.screen.blit(self.font_b.render("FCz: [ОТКЛЮЧЕН]", True, (70, 80, 95)), (fcz_x, by + 12))
            pygame.draw.circle(self.screen, (16, 20, 28), (fcz_x + 100, by + 140), 70, 1)

        # 4.4 Палитра активного лора
        pal_x = 1050
        v_size = telemetry.get("active_vocab_size", 0)
        self.screen.blit(self.font_b.render(f"АКТИВНЫЙ ЛОР ({v_size} КОНЦЕПТОВ):", True, (100, 180, 255)), (pal_x, by + 12))
        for i in range(min(8, n_sectors)):
            name = slot_names[i] if (p_active and i < len(slot_names)) else ""
            c_id = slot_indices[i] if (p_active and i < len(slot_indices)) else 0
            c_col = self.concept_colors[c_id % len(self.concept_colors)] if p_active else (40, 50, 65)
            cx_b = pal_x + (i % 4) * 175
            cy_b = by + 45 + (i // 4) * 85
            pygame.draw.rect(self.screen, (20, 28, 40), (cx_b, cy_b, 165, 70), border_radius=6)
            pygame.draw.rect(self.screen, c_col, (cx_b, cy_b, 165, 70), 1, border_radius=6)
            self.screen.blit(self.font_b.render(f"S{i+1}: {name[:10]}", True, c_col), (cx_b + 10, cy_box := cy_b + 24))

        # Статус переключения ролей
        hot_s = f"👉 [TAB] Девайс: Dev {self.selected_dev_idx} | Роли: [1]AFz [2]F3 [3]F4 [4]FCz [5]Fpz [0]ВЫКЛ | [R]Сброс [C]Очистить"
        self.screen.blit(self.font_s.render(hot_s, True, (0, 255, 200)), (25, HEIGHT - 20))
        pygame.display.flip()

    def close(self):
        pygame.quit()

```

# neuro_clash_hud.py
```neuro_clash_hud.py
#!/usr/bin/env python3
"""
neuro_clash_hud.py — Чистый Дебаг-HUD Всех 524,288-D Выборов Рабочей Памяти и Ветвлений Реакций
===============================================================================================
- Исключительно диагностическая визуализация (0% влияния на расчёты движка).
- В карточке каждого из N агентов показывает:
  1) Текущую роль ([CAT:UNCONSUMED], [SUBSTRATE], [HOLD_WM])
  2) ВЫБРАННЫЙ концепт (★ CHOSEN с %) и ОТВЕРГНУТЫЕ альтернативы из пула (○ REJECTED с %)
- В нижней панели показывает конкуренцию ВСЕХ доступных правил реакций (RPS Branches).
"""

from __future__ import annotations
import colorsys
import cv2
import numpy as np
from neuro_world import GameWorldManifest, StageSpec
from neuro_referee import LatentIdentityFrameTelemetry


def _get_ui_color(idx: int) -> tuple[int, int, int]:
    hue = (0.55 + idx * 0.381966) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.78, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def draw_identity_hud(
    frame_rgb: np.ndarray,
    traj: list[LatentIdentityFrameTelemetry],
    curr_idx: int,
    stage: StageSpec,
    entity_parties: list[list[str]],
    manifest: GameWorldManifest,
    attempt_num: int,
    game_mode: str,
    monochrome: bool = False,
) -> np.ndarray:
    canvas = frame_rgb.copy()
    h, w, _ = canvas.shape

    if monochrome:
        gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)
        canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    cur = traj[curr_idx]
    n_f = len(traj)
    n_total = max(1, len(stage.entities))

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 76), (10, 12, 18), -1)
    cv2.rectangle(overlay, (0, h - 76), (w, h), (10, 12, 18), -1)
    cv2.addWeighted(overlay, 0.84, canvas, 0.16, 0, canvas)

    font = cv2.FONT_HERSHEY_SIMPLEX

    def draw_bar(x0: int, y0: int, bw: int, bh: int, val: float, col: tuple[int, int, int], title: str):
        cv2.rectangle(canvas, (x0, y0), (x0 + bw, y0 + bh), (35, 40, 50), -1)
        f_px = int(bw * np.clip(val / 100.0, 0.0, 1.0))
        if f_px > 0:
            cv2.rectangle(canvas, (x0, y0), (x0 + f_px, y0 + bh), col, -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + bw, y0 + bh), (150, 160, 175), 1)
        cv2.putText(canvas, f"{title}: {val:3.0f}%", (x0, y0 - 3), font, 0.28, (235, 240, 250), 1, cv2.LINE_AA)

    draw_bar(12, 14, 165, 8, cur.catalytic_resonance_pct, (55, 185, 255), "CAT RESONANCE")
    draw_bar(190, 14, 165, 8, cur.prob_completed_pct, (255, 195, 40), "ORACLE P(H+)")
    draw_bar(368, 14, 260, 8, cur.quest_progress_pct, (80, 235, 135), f"SUBSTRATE [{stage.quest.driver_tag}]")

    # Карточки N агентов рабочей памяти с дебагом ВЫБРАННОГО (★) и ОТВЕРГНУТЫХ (○) состояний:
    card_w = min(204, int((w - 24) // n_total) - 4)
    for idx, slot in enumerate(stage.entities):
        x_slot = 12 + idx * (card_w + 4)
        slot_color = _get_ui_color(idx)

        trans_pct = cur.entity_transition_pcts[idx] if idx < len(cur.entity_transition_pcts) else 0.0
        state_lbl = (
            cur.entity_state_labels[idx]
            if idx < len(cur.entity_state_labels)
            else f"{slot.slot_id}:{slot.start_state_id}->{slot.target_state_id}"
        )
        choice_dist = (
            cur.entity_choice_distributions[idx]
            if idx < len(cur.entity_choice_distributions)
            else {}
        )

        is_substrate = (idx == stage.quest.active_slot_idx)
        is_catalyst = (idx == stage.quest.catalyst_slot_idx)

        cv2.rectangle(canvas, (x_slot, 26), (x_slot + card_w, 72), (22, 26, 36), -1)
        fill_w = int(card_w * np.clip((trans_pct if is_substrate else 100.0) / 100.0, 0.0, 1.0))
        if fill_w > 0:
            bar_col = (
                (int(slot_color[0] * 0.65), int(slot_color[1] * 0.65), int(slot_color[2] * 0.65))
                if is_substrate
                else (int(slot_color[0] * 0.35), int(slot_color[1] * 0.35), int(slot_color[2] * 0.35))
            )
            cv2.rectangle(canvas, (x_slot, 26), (x_slot + fill_w, 72), bar_col, -1)

        border_col = (80, 255, 140) if is_substrate else ((255, 215, 50) if is_catalyst else (100, 110, 125))
        cv2.rectangle(canvas, (x_slot, 26), (x_slot + card_w, 72), border_col, 2 if (is_substrate or is_catalyst) else 1)

        if is_substrate:
            role_badge = f"dS:{trans_pct:2.0f}%[SUB]"
        elif is_catalyst:
            role_badge = "INV[CAT]"
        else:
            role_badge = "HOLD_WM"

        # Строка 1: Состояние и привязка региона ЭЭГ
        cv2.putText(
            canvas,
            f"{state_lbl[:22]}",
            (x_slot + 3, 37),
            font,
            0.23,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        # Строка 2: Роль + регион рабочей памяти
        cv2.putText(
            canvas,
            f"{role_badge} ({slot.control_binding})",
            (x_slot + 3, 48),
            font,
            0.21,
            (180, 255, 190) if is_substrate else ((255, 235, 130) if is_catalyst else (190, 200, 215)),
            1,
            cv2.LINE_AA,
        )

        # Строки 3 и 4: ДЕБАГ ВЫБОРА (★ Выбранный vs ○ Невыбранные альтернативы из 524,288-D WM)
        if choice_dist:
            sorted_c = sorted(choice_dist.items(), key=lambda x: x[1], reverse=True)
            win_k, win_v = sorted_c[0]
            short_win = win_k.split("_", 1)[-1] if "_" in win_k else win_k
            cv2.putText(
                canvas,
                f"*WIN: {short_win}({win_v:.0f}%)",
                (x_slot + 3, 59),
                font,
                0.20,
                (120, 255, 160),
                1,
                cv2.LINE_AA,
            )
            if len(sorted_c) > 1:
                alt_str = " ".join([f"{k.split('_', 1)[-1]}:{v:.0f}%" for k, v in sorted_c[1:3]])
                cv2.putText(
                    canvas,
                    f"oALT: {alt_str[:24]}",
                    (x_slot + 3, 69),
                    font,
                    0.19,
                    (170, 180, 200),
                    1,
                    cv2.LINE_AA,
                )

    # Нижняя панель: График + Дебаг конкуренции всех ветвей реакций (RPS Branches)
    gx0, gy0 = 12, h - 70
    gw, gh = w - 24, 62
    cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (20, 24, 32), -1)
    cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (75, 85, 100), 1)

    def to_xy(idx: int, val_100: float) -> tuple[int, int]:
        px = gx0 + int((idx / max(1, n_f - 1)) * gw)
        py = gy0 + gh - int(np.clip(val_100 / 100.0, 0.0, 1.0) * (gh - 22)) - 4
        return px, py

    for idx in range(1, curr_idx + 1):
        cv2.line(canvas, to_xy(idx - 1, traj[idx - 1].catalytic_resonance_pct), to_xy(idx, traj[idx].catalytic_resonance_pct), (55, 185, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, to_xy(idx - 1, traj[idx - 1].prob_completed_pct), to_xy(idx, traj[idx].prob_completed_pct), (255, 200, 40), 2, cv2.LINE_AA)
        cv2.line(canvas, to_xy(idx - 1, traj[idx - 1].quest_progress_pct), to_xy(idx, traj[idx].quest_progress_pct), (80, 235, 135), 2, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"ACTIVE: {stage.quest.reaction_formula} | r={cur.feigenbaum_r:.4f} ({cur.chaos_regime})",
        (gx0 + 6, gy0 + 11),
        font,
        0.23,
        (225, 240, 255),
        1,
        cv2.LINE_AA,
    )

    if cur.reaction_branch_scores:
        b_sorted = sorted(cur.reaction_branch_scores.items(), key=lambda x: x[1], reverse=True)
        b_parts = []
        for b_k, b_v in b_sorted:
            mark = "*" if b_k == stage.quest.driver_tag else "o"
            b_parts.append(f"{mark}{b_k}:{b_v:.0f}%")
        branches_line = "BRANCH CHOICES (128D): " + "  |  ".join(b_parts)
        cv2.putText(
            canvas,
            branches_line[:98],
            (gx0 + 6, gy0 + 22),
            font,
            0.21,
            (255, 220, 120),
            1,
            cv2.LINE_AA,
        )

    return canvas

```

# neuro_solver_stepper.py
```neuro_solver_stepper.py
#!/usr/bin/env python3
"""
neuro_solver_stepper.py — Спектрально-когерентный 3D-DiT Шагатель (LTX-Video 0.9.8-Distilled + Base)
====================================================================================================
- Два чистых режима продолжения без конфликта слота 0 и без раздувания контраста:
  1) soft_overlap_tail=True (канон pipeline_ltx_i2v_long_multi_prompt.py):
     новое окно генерируется с чистого N(0, I), а хвост прошлого окна дописывается сбоку
     через RoPE video_coords (t=0..k-1) с мягкой силой overlap_strength (0.5..0.85) и
     отбрасывается после денойза -> 0 циклов VAE-мыла, 0 пластилиновых артефактов!
  2) soft_overlap_tail=False (канон pipeline_ltx_image2video.py):
     жёсткий 1-кадровый/N-кадровый якорь из VAE.encode (идеально для 2D-LoRA лабиринта).
- Защита расписания DISTILLED_SIGMAS_8: на дистиллированной модели шаги <= 8.
====================================================================================================
"""

from __future__ import annotations
import math
from typing import Any, Callable
import torch
import torch.nn.functional as F

from neuro_ltx_backend import LTXModelBackend, rescale_noise_cfg


@torch.no_grad()
def adain_stabilize_latents(
    curr_latents: torch.Tensor,
    ref_latents: torch.Tensor | None,
    factor: float = 0.0,
) -> torch.Tensor:
    if ref_latents is None or factor <= 0.0:
        return curr_latents
    eps = 1e-6
    mu_curr = curr_latents.mean(dim=(2, 3, 4), keepdim=True)
    std_curr = curr_latents.std(dim=(2, 3, 4), keepdim=True).clamp(min=eps)
    mu_ref = ref_latents.mean(dim=(2, 3, 4), keepdim=True).to(device=curr_latents.device, dtype=curr_latents.dtype)
    std_ref = ref_latents.std(dim=(2, 3, 4), keepdim=True).to(device=curr_latents.device, dtype=curr_latents.dtype).clamp(min=eps)
    mu_blend = (1.0 - float(factor)) * mu_curr + float(factor) * mu_ref
    std_blend = (1.0 - float(factor)) * std_curr + float(factor) * std_ref
    return ((curr_latents - mu_curr) / std_curr) * std_blend + mu_blend


@torch.no_grad()
def build_overlap_video_coords(
    batch_size: int,
    t_win: int,
    k_overlap: int,
    h_lat: int,
    w_lat: int,
    temporal_ratio: int,
    spatial_ratio: int,
    frame_rate: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Точная схема RoPE video_coords из pipeline_ltx_i2v_long_multi_prompt.py:
    основное окно получает временны́е координаты 0..t_win-1, а дописанный хвост prev_tail
    получает координаты 0..k_overlap-1 (перекрываясь с началом нового окна).
    """
    def _coords_for_len(n_f: int) -> torch.Tensor:
        grid = torch.meshgrid(
            torch.arange(0, n_f, 1, device=device, dtype=torch.float32),
            torch.arange(0, h_lat, 1, device=device, dtype=torch.float32),
            torch.arange(0, w_lat, 1, device=device, dtype=torch.float32),
            indexing="ij",
        )
        c = torch.stack(grid, dim=0).unsqueeze(0).repeat(batch_size, 1, 1, 1, 1).flatten(2)
        scales = torch.tensor([float(temporal_ratio), float(spatial_ratio), float(spatial_ratio)], device=device)
        c = c * scales[None, :, None]
        c[:, 0] = (c[:, 0] + 1.0 - float(temporal_ratio)).clamp(min=0.0) / float(frame_rate)
        return c

    c_win = _coords_for_len(t_win)
    if k_overlap > 0:
        return torch.cat([c_win, _coords_for_len(k_overlap)], dim=2).contiguous()
    return c_win.contiguous()


@torch.no_grad()
def imprint_allegiance_spin(origin_anchor_latents: torch.Tensor, base_seed: int = 42) -> torch.Tensor:
    return origin_anchor_latents


class LatentFlowWindowStepper:
    def __init__(
        self,
        backend: LTXModelBackend,
        referee: Any = None,
        steps: int = 8,
        cfg_scale: float = 1.0,
        guidance_rescale: float = 0.7,
        image_cond_noise_scale: float = 0.0,
    ):
        self.backend = backend
        self.referee = referee
        self.steps = max(4, int(steps))
        self.cfg_scale = float(cfg_scale)
        self.guidance_rescale = float(guidance_rescale)
        self.image_cond_noise_scale = float(image_cond_noise_scale)
        self.last_velocity_5d: torch.Tensor | None = None
        self.smooth_wm_drift_5x5x32x120: torch.Tensor | None = None
        self._window_step_idx: int = 0
        self._spatial_dct_cache: dict[tuple[int, int, int, torch.device], torch.Tensor] = {}

    @torch.no_grad()
    def _get_2d_dct_spatial_basis(
        self, H_lat: int, W_lat: int, device: torch.device, k_max: int = 15
    ) -> torch.Tensor:
        key = (int(H_lat), int(W_lat), int(k_max), device)
        if key not in self._spatial_dct_cache:
            ys = (torch.arange(H_lat, device=device, dtype=torch.float32) + 0.5) * (math.pi / float(H_lat))
            xs = (torch.arange(W_lat, device=device, dtype=torch.float32) + 0.5) * (math.pi / float(W_lat))
            modes = []
            for u in range(min(4, H_lat)):
                for v in range(min(4, W_lat)):
                    if u == 0 and v == 0:
                        continue
                    m = torch.outer(torch.cos(u * ys), torch.cos(v * xs))
                    m = (m - m.mean()) / m.std(unbiased=False).clamp(min=1e-5)
                    modes.append(m)
                    if len(modes) >= k_max:
                        break
                if len(modes) >= k_max:
                    break
            if not modes:
                modes.append(torch.zeros((H_lat, W_lat), device=device, dtype=torch.float32))
            self._spatial_dct_cache[key] = torch.stack(modes, dim=0)
        return self._spatial_dct_cache[key]

    @torch.no_grad()
    def unfold_wm_spectral_3d_s3(
        self,
        wm_5x5x32x120: torch.Tensor | None,
        active_region_flags: list[float] | None,
        shape_5d: tuple[int, int, int, int, int],
        base_seed: int,
        stochastic: float,
        wm_radius: float,
        gen_rand: torch.Generator | None,
        device: torch.device,
        unassigned_stochastic: float | None = None,
    ) -> torch.Tensor:
        stoch_act = float(max(0.0, min(1.0, stochastic)))
        stoch_unass = stoch_act if unassigned_stochastic is None else float(max(0.0, min(1.0, unassigned_stochastic)))

        if stoch_act >= 0.999 and stoch_unass >= 0.999:
            return torch.randn(shape_5d, generator=gen_rand, device=device, dtype=torch.float32)

        _, C, F_lat, H_lat, W_lat = shape_5d
        self._window_step_idx += 1
        win_seed = int(base_seed) + self._window_step_idx * 997

        b1 = torch.randn((5, C, F_lat, H_lat, W_lat), generator=torch.Generator(device=device).manual_seed(win_seed + 101), device=device, dtype=torch.float32)
        b2 = torch.randn((5, C, F_lat, H_lat, W_lat), generator=torch.Generator(device=device).manual_seed(win_seed + 202), device=device, dtype=torch.float32)
        b3 = torch.randn((5, C, F_lat, H_lat, W_lat), generator=torch.Generator(device=device).manual_seed(win_seed + 303), device=device, dtype=torch.float32)
        b4 = torch.randn((5, C, F_lat, H_lat, W_lat), generator=torch.Generator(device=device).manual_seed(win_seed + 404), device=device, dtype=torch.float32)

        if wm_5x5x32x120 is not None and wm_5x5x32x120.numel() == 96000:
            wm = wm_5x5x32x120.to(device=device, dtype=torch.float32).view(5, 5, 32, 120)
        elif wm_5x5x32x120 is not None and wm_5x5x32x120.numel() == 19200:
            wm = wm_5x5x32x120.to(device=device, dtype=torch.float32).view(1, 5, 32, 120).expand(5, -1, -1, -1).contiguous()
        else:
            wm = torch.zeros((5, 5, 32, 120), device=device, dtype=torch.float32)

        if self.smooth_wm_drift_5x5x32x120 is None or self.smooth_wm_drift_5x5x32x120.shape != wm.shape:
            self.smooth_wm_drift_5x5x32x120 = wm.clone()
        else:
            self.smooth_wm_drift_5x5x32x120.lerp_(wm, 0.04)

        dyn_wm = wm - self.smooth_wm_drift_5x5x32x120 * 0.85
        sig_gate = math.tanh(float(torch.norm(dyn_wm).item()) * 5.0)

        dyn_5x32x600 = dyn_wm.permute(0, 2, 1, 3).reshape(5, 32, 600)
        chrono_5xFx600 = F.interpolate(dyn_5x32x600.transpose(1, 2), size=F_lat, mode="linear", align_corners=False).transpose(1, 2).contiguous()
        c_std = chrono_5xFx600.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
        w_5xFx600 = (chrono_5xFx600 - chrono_5xFx600.mean(dim=-1, keepdim=True)) / c_std

        ch_3 = F.adaptive_avg_pool1d(w_5xFx600, 3 * C).view(5, F_lat, 3, C).permute(2, 0, 3, 1).unsqueeze(-1).unsqueeze(-1)
        dct_sp = self._get_2d_dct_spatial_basis(H_lat, W_lat, device, k_max=15)
        K_sp = dct_sp.shape[0]
        sp_coeffs = F.adaptive_avg_pool1d(w_5xFx600, 3 * K_sp).view(5, F_lat, 3, K_sp).permute(2, 0, 1, 3)
        sp_3 = torch.einsum("srfk,khw->srfhw", sp_coeffs, dct_sp).unsqueeze(2) / math.sqrt(float(K_sp))

        rad = float(max(0.0, min(1.0, wm_radius)))
        scale_ang = math.pi * 0.85 * rad * sig_gate
        phi_a = (ch_3[0] * 0.65 + sp_3[0] * 0.35) * scale_ang
        phi_b = (ch_3[1] * 0.65 + sp_3[1] * 0.35) * scale_ang
        phi_c = (ch_3[2] * 0.65 + sp_3[2] * 0.35) * (scale_ang * 0.5)

        G_wm_5 = torch.cos(phi_c) * (torch.cos(phi_a) * b1 + torch.sin(phi_a) * b2) + torch.sin(phi_c) * (torch.cos(phi_b) * b3 + torch.sin(phi_b) * b4)

        reg_flags = list(active_region_flags) if (active_region_flags and len(active_region_flags) == 5) else [0.0, 1.0, 0.0, 0.0, 0.0]
        if not any(x > 0.5 for x in reg_flags):
            reg_flags[1] = 1.0

        active_mask_t = torch.tensor(reg_flags, device=device, dtype=torch.float32)
        raw_w = torch.where(active_mask_t > 0.5, torch.tensor(3.0, device=device), torch.tensor(0.35, device=device))
        l2_w5 = (raw_w / torch.norm(raw_w, p=2)).view(5, 1, 1, 1, 1)

        if stoch_act <= 0.001 and stoch_unass <= 0.001:
            return torch.sum(G_wm_5 * l2_w5, dim=0, keepdim=True).contiguous()

        reg_stoch_5 = (active_mask_t * stoch_act + (1.0 - active_mask_t) * stoch_unass).view(5, 1, 1, 1, 1)
        angle_s_5 = reg_stoch_5 * (math.pi * 0.5)
        G_rand_5 = torch.randn((5, C, F_lat, H_lat, W_lat), generator=gen_rand, device=device, dtype=torch.float32)
        return torch.sum((torch.cos(angle_s_5) * G_wm_5 + torch.sin(angle_s_5) * G_rand_5) * l2_w5, dim=0, keepdim=True).contiguous()

    @torch.no_grad()
    def run_window(
        self,
        anchor_latent_0: torch.Tensor | None,
        genesis_ref_latent_5d: torch.Tensor | None,
        walk_in_emb: torch.Tensor,
        walk_in_mask: torch.Tensor,
        pos_emb: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_emb: torch.Tensor,
        neg_mask: torch.Tensor,
        entity_probes: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        rostro_caudal_carriers: list[dict[str, Any]] | None = None,
        passive_emb: torch.Tensor | None = None,
        passive_mask: torch.Tensor | None = None,
        total_lat_frames: int = 3,
        h_lat: int = 8,
        w_lat: int = 12,
        gen: torch.Generator | None = None,
        is_continuation_block: bool = False,
        soft_overlap_tail: bool = False,
        overlap_strength: float = 0.75,
        stochastic: float = 0.0,
        unassigned_stochastic: float | None = None,
        wm_radius: float = 0.35,
        base_seed: int = 42,
        wm_19200_vec: torch.Tensor | None = None,
        wm_5x5x32x120: torch.Tensor | None = None,
        active_region_flags: list[float] | None = None,
        temporal_overlap_cond_strength: float = 0.35,
        live_pos_emb_fn: Callable[[int, int], torch.Tensor | None] | None = None,
        live_wm_step_fn: Callable[[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[float]] | None] | None = None,
    ) -> tuple[torch.Tensor, float]:
        pipe = self.backend.pipe
        device = self.backend.device
        dtype = self.backend.dtype

        in_channels = self.backend.transformer.config.in_channels
        is_distilled = bool(getattr(self.backend, "is_distilled", False))
        # На 0.9.8-Distilled никогда не интерполируем > 8 шагов — держим точные 8 дистиллированных сигм!
        eff_steps = max(4, min(8, self.steps)) if is_distilled else (max(14, self.steps * 2) if not is_continuation_block else self.steps)

        use_soft_overlap = bool(soft_overlap_tail and is_continuation_block and anchor_latent_0 is not None)
        k_ov = int(anchor_latent_0.shape[2]) if use_soft_overlap else 0
        n_cond = 0 if use_soft_overlap else (
            min(anchor_latent_0.shape[2], total_lat_frames - 1) if (is_continuation_block and anchor_latent_0 is not None) else 0
        )

        video_seq_len = (total_lat_frames + k_ov) * h_lat * w_lat
        timesteps = self.backend.set_scheduler_timesteps(eff_steps, video_seq_len)

        shape = (1, in_channels, total_lat_frames, h_lat, w_lat)
        noise_5d = self.unfold_wm_spectral_3d_s3(
            wm_5x5x32x120=wm_5x5x32x120 if wm_5x5x32x120 is not None else wm_19200_vec,
            active_region_flags=active_region_flags,
            shape_5d=shape,
            base_seed=base_seed,
            stochastic=stochastic,
            wm_radius=wm_radius,
            gen_rand=gen,
            device=device,
            unassigned_stochastic=unassigned_stochastic,
        )

        latents_5d = noise_5d.clone()
        use_cfg_overall = self.cfg_scale > 1.05
        rope_scale = (self.backend.temporal_ratio / 16.0, float(self.backend.spatial_ratio), float(self.backend.spatial_ratio))

        # Подготовка soft-overlap хвоста (официальный механизм LTX-Video 0.9.8 long video) или жёсткого якоря
        ov_tail_clean = None
        ov_tail_noise = None
        ov_c_m = max(0.05, min(0.95, 1.0 - float(overlap_strength)))
        video_coords_b = None
        clean_anchor_prefix_5d = None
        conditioning_mask = None
        conditioning_mask_b2 = None

        if use_soft_overlap:
            ov_tail_clean = anchor_latent_0.clone().float()
            ov_tail_noise = torch.randn(ov_tail_clean.shape, generator=gen, device=device, dtype=torch.float32)
            video_coords_b = build_overlap_video_coords(
                batch_size=2 if use_cfg_overall else 1,
                t_win=total_lat_frames,
                k_overlap=k_ov,
                h_lat=h_lat,
                w_lat=w_lat,
                temporal_ratio=int(self.backend.temporal_ratio),
                spatial_ratio=int(self.backend.spatial_ratio),
                frame_rate=16.0,
                device=device,
            )
            cm_free = torch.ones((1, total_lat_frames * h_lat * w_lat), device=device, dtype=torch.float32)
            cm_tail = torch.full((1, k_ov * h_lat * w_lat), ov_c_m, device=device, dtype=torch.float32)
            ov_t_mult = torch.cat([cm_free, cm_tail], dim=1)
            if use_cfg_overall:
                ov_t_mult = torch.cat([ov_t_mult, ov_t_mult], dim=0)
        else:
            cond_mask_5d = torch.zeros((1, 1, total_lat_frames, h_lat, w_lat), device=device, dtype=torch.float32)
            if is_continuation_block and anchor_latent_0 is not None and n_cond > 0:
                clean_anchor_prefix_5d = anchor_latent_0[:, :, :n_cond].clone().float()
                cond_mask_5d[:, :, :n_cond] = 1.0
                latents_5d[:, :, :n_cond] = clean_anchor_prefix_5d
            conditioning_mask = pipe._pack_latents(cond_mask_5d, 1, 1).squeeze(-1).to(device)
            conditioning_mask_b2 = torch.cat([conditioning_mask, conditioning_mask], dim=0) if use_cfg_overall else conditioning_mask

        curr_pos_emb, curr_pos_mask = pos_emb, pos_mask
        noise_pred_final = None
        n_total_steps = len(timesteps)
        sigmas_schedule = self.backend.scheduler.sigmas.to(device=device, dtype=torch.float32)

        for i, t in enumerate(timesteps):
            sigma_cur = float(sigmas_schedule[i].item()) if i < len(sigmas_schedule) else (float(t.item()) / 1000.0)

            if i > 0 and live_wm_step_fn is not None:
                live_pack = live_wm_step_fn(i, n_total_steps)
                if live_pack is not None:
                    fresh_emb, fresh_mask, _, _ = live_pack
                    if fresh_mask.shape == curr_pos_mask.shape and torch.equal(fresh_mask, curr_pos_mask):
                        ref_n = torch.norm(curr_pos_emb.float(), p=2, dim=-1, keepdim=True).clamp(min=1e-4)
                        blended = curr_pos_emb.float() * 0.65 + fresh_emb.float() * 0.35
                        curr_pos_emb = (F.normalize(blended, p=2, dim=-1) * ref_n).to(dtype)
                    else:
                        curr_pos_emb = fresh_emb.to(dtype)
                        curr_pos_mask = fresh_mask.to(torch.bool)
            elif i > 0 and live_pos_emb_fn is not None:
                fresh_pos = live_pos_emb_fn(i, n_total_steps)
                if fresh_pos is not None and fresh_pos.shape == curr_pos_emb.shape:
                    ref_n = torch.norm(curr_pos_emb.float(), p=2, dim=-1, keepdim=True).clamp(min=1e-4)
                    blended = curr_pos_emb.float() * 0.65 + fresh_pos.float() * 0.35
                    curr_pos_emb = (F.normalize(blended, p=2, dim=-1) * ref_n).to(dtype)

            if use_soft_overlap:
                sigma_tail = sigma_cur * ov_c_m
                tail_at_t = (1.0 - sigma_tail) * ov_tail_clean + sigma_tail * ov_tail_noise
                step_latents_5d = torch.cat([latents_5d, tail_at_t], dim=2)
                t_eff_frames = total_lat_frames + k_ov
                latents_packed = pipe._pack_latents(step_latents_5d, 1, 1)
                if use_cfg_overall:
                    latent_input = torch.cat([latents_packed, latents_packed], dim=0).to(dtype)
                    t_per_token = t.expand(2).unsqueeze(-1).float() * ov_t_mult
                    p_emb = torch.cat([neg_emb, curr_pos_emb], dim=0)
                    p_msk = torch.cat([neg_mask, curr_pos_mask], dim=0)
                else:
                    latent_input = latents_packed.to(dtype)
                    t_per_token = t.expand(1).unsqueeze(-1).float() * ov_t_mult
                    p_emb, p_msk = curr_pos_emb, curr_pos_mask

                noise_pred_raw = self.backend.transformer(
                    hidden_states=latent_input,
                    encoder_hidden_states=p_emb,
                    timestep=t_per_token,
                    encoder_attention_mask=p_msk,
                    num_frames=1,
                    height=1,
                    width=1,
                    rope_interpolation_scale=rope_scale,
                    video_coords=video_coords_b,
                    return_dict=False,
                )[0].float()

                if use_cfg_overall:
                    noise_uncond, noise_text = noise_pred_raw.chunk(2)
                    noise_cfg = noise_uncond + self.cfg_scale * (noise_text - noise_uncond)
                    noise_pred_final = rescale_noise_cfg(noise_cfg, noise_text, guidance_rescale=self.guidance_rescale)
                else:
                    noise_pred_final = noise_pred_raw

                noise_pred_full = pipe._unpack_latents(noise_pred_final, t_eff_frames, h_lat, w_lat, 1, 1).float()
                v_free_5d = noise_pred_full[:, :, :total_lat_frames]
                latents_5d = self.backend.scheduler.step(v_free_5d, t, latents_5d, return_dict=False)[0].float()
            else:
                step_latents_5d = latents_5d
                if is_continuation_block and n_cond > 0 and clean_anchor_prefix_5d is not None:
                    eff_cond_noise = max(self.image_cond_noise_scale, 0.08) if n_cond > 1 else self.image_cond_noise_scale
                    if eff_cond_noise > 0.0 and sigma_cur > 0.50:
                        t_norm = float(t.item()) / 1000.0
                        jit = torch.randn(clean_anchor_prefix_5d.shape, generator=gen, device=device, dtype=torch.float32)
                        step_latents_5d = latents_5d.clone()
                        step_latents_5d[:, :, :n_cond] = clean_anchor_prefix_5d + eff_cond_noise * jit * (t_norm ** 2)

                latents_packed = pipe._pack_latents(step_latents_5d, 1, 1)
                if use_cfg_overall:
                    latent_input = torch.cat([latents_packed, latents_packed], dim=0).to(dtype)
                    t_per_token = t.expand(2).unsqueeze(-1).float() * (1.0 - conditioning_mask_b2)
                    p_emb = torch.cat([neg_emb, curr_pos_emb], dim=0)
                    p_msk = torch.cat([neg_mask, curr_pos_mask], dim=0)
                else:
                    latent_input = latents_packed.to(dtype)
                    t_per_token = t.expand(1).unsqueeze(-1).float() * (1.0 - conditioning_mask)
                    p_emb, p_msk = curr_pos_emb, curr_pos_mask

                noise_pred_raw = self.backend.transformer(
                    hidden_states=latent_input,
                    encoder_hidden_states=p_emb,
                    timestep=t_per_token,
                    encoder_attention_mask=p_msk,
                    num_frames=total_lat_frames,
                    height=h_lat,
                    width=w_lat,
                    rope_interpolation_scale=rope_scale,
                    return_dict=False,
                )[0].float()

                if use_cfg_overall:
                    noise_uncond, noise_text = noise_pred_raw.chunk(2)
                    noise_cfg = noise_uncond + self.cfg_scale * (noise_text - noise_uncond)
                    noise_pred_final = rescale_noise_cfg(noise_cfg, noise_text, guidance_rescale=self.guidance_rescale)
                else:
                    noise_pred_final = noise_pred_raw

                noise_pred_5d = pipe._unpack_latents(noise_pred_final, total_lat_frames, h_lat, w_lat, 1, 1).float()

                if is_continuation_block and n_cond > 0 and clean_anchor_prefix_5d is not None:
                    pred_gen_5d = self.backend.scheduler.step(
                        noise_pred_5d[:, :, n_cond:], t, latents_5d[:, :, n_cond:], return_dict=False
                    )[0].float()
                    latents_5d = torch.cat([clean_anchor_prefix_5d, pred_gen_5d], dim=2)
                else:
                    latents_5d = self.backend.scheduler.step(noise_pred_5d, t, latents_5d, return_dict=False)[0].float()

        if noise_pred_final is not None:
            t_v = (total_lat_frames + k_ov) if use_soft_overlap else total_lat_frames
            v_unp = pipe._unpack_latents(noise_pred_final, t_v, h_lat, w_lat, 1, 1).float()
            self.last_velocity_5d = v_unp[:, :, :total_lat_frames]

        return latents_5d.float(), 1.0

```

# neuro_amodal_engine.py
```neuro_amodal_engine.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: MODULAR AMODAL COGNITIVE ENGINE ORCHESTRATOR (neuro_amodal_engine.py)
===================================================================================
Компактный оркестратор, объединяющий 3 независимых подмодуля:
  1) neuro_vram_bus.py          — HardwareVRAMBus и universal_full_rank_manifold_step.
  2) neuro_spectral_frontend.py — GEOM_GPU и DirectGPUSpectralFrontend.
  3) neuro_monty_columns.py     — AmodalMontyColumnGPU, GPUSealEngine, AmodalActionIntegratorGPU.
===================================================================================
"""

from __future__ import annotations
from typing import Optional
import os
import time
import math
import torch
import torch.nn as nn

from neuro_heterarchy_core import DEVICE
from neuro_vram_bus import (
    MAX_SLOTS,
    MAX_CLOCK_SECTORS,
    NUM_REGIONS,
    NUM_BANDS,
    NUM_SLOTS,
    NUM_PAIRS,
    NUM_COLUMNS,
    K_ACTIVE,
    BAND_DELTA,
    BAND_THETA,
    BAND_BETA,
    BAND_GAMMA,
    BAND_RIPPLES,
    REGION_ROLES,
    EXTENDED_ROLE_TO_FUNCTIONAL,
    REGION_TAU_SEC,
    MONTY_MODE_MAP,
    MONTY_CODE_TO_STR,
    IPC_HANDLE_FILE,
    TOTAL_AMODAL_FLOATS,
    HardwareVRAMBus,
    universal_full_rank_manifold_step,
)
from neuro_spectral_frontend import (
    BUF_SIZE,
    FFT_SLOW,
    NUM_CHANNELS,
    NUM_MAX_DEVICES,
    TWO_PI,
    GEOM_GPU,
    build_scalable_dipole_geometry_gpu,
    build_cortical_dipole_geometry_gpu,
    DirectGPUSpectralFrontend,
)
from neuro_monty_columns import (
    GPUSealEngine,
    AmodalActionIntegratorGPU,
    AmodalMontyColumnGPU,
)

PHYSICAL_PROJECTION_768x120 = GEOM_GPU["proj_768xP"]


class SelfSufficientHeterarchyRouter:
    """Маршрутизатор Control Plane: сопоставляет физические потоки FreeEEG_<ID> с ролями 10-20."""
    ALL_ROLES = ["AFz", "F3", "F4", "FCz", "Fpz"]

    def __init__(self, users_setup=None):
        self.device_mappings: dict[str, dict] = {}
        self.overrides = {}
        self.static_map = {}
        if users_setup and users_setup.strip().lower() not in ["none", "auto"]:
            for u in users_setup.split(";"):
                if ":" in u:
                    for pair in u.split(":")[1].split(","):
                        if "=" in pair:
                            r, d = pair.split("=")
                            if d.strip().isdigit():
                                self.static_map[int(d.strip())] = r.strip()

    def set_device_mapping(self, stream_name: str, role: str, user: str = "User1"):
        clean_name = str(stream_name).strip()
        clean_role = str(role).strip()
        clean_user = str(user).strip() or "User1"
        self.device_mappings[clean_name] = {"role": clean_role, "user": clean_user}

    def set_role(self, dev_idx: int, role: Optional[str] = None):
        self.overrides[dev_idx] = role

    def resolve(self, nodes):
        res = {r: [] for r in self.ALL_ROLES}
        for nd in nodes:
            r = self.overrides.get(nd.device_id) or self.static_map.get(nd.device_id) or nd.assigned_role
            if r in res:
                res[r].append(nd)
        return res


class SharedAmodalCognitiveEngine:
    def __init__(self, router, gamma_max: float = 100.0, strength_low: float = 0.50,
                 strength_high: float = 0.85, cross_region_bleed: float = 0.65,
                 monty_mode: str = "missing_only"):
        self.router = router
        self.gamma_max = gamma_max
        self.strength_low = strength_low
        self.strength_high = strength_high
        self.cross_region_bleed = cross_region_bleed
        self.monty_mode = monty_mode if monty_mode in MONTY_MODE_MAP else "missing_only"
        self.bus = HardwareVRAMBus()
        self.high_pri_stream = torch.cuda.Stream(device=DEVICE, priority=-1) if DEVICE.type == "cuda" else None

        self.is_host = False
        self.spectral_gpu: Optional[DirectGPUSpectralFrontend] = None
        self.columns: Optional[nn.ModuleDict] = None
        self.measured_ratio = 4.0
        self.delta_armed = False

    def set_monty_mode(self, mode: str):
        clean_m = str(mode).strip().lower()
        if clean_m in ("0", "false", "none", "off", "no_monty", "pure_wm"):
            new_mode = "off"
        elif clean_m in ("1", "missing", "missing_only", "operator"):
            new_mode = "missing_only"
        else:
            new_mode = "full"

        if new_mode == self.monty_mode:
            return

        self.monty_mode = new_mode
        self.bus.meta_64[27] = MONTY_MODE_MAP[self.monty_mode]
        print(f"🧠 [MONTY MODE] Установлен режим Монти: '{self.monty_mode.upper()}'", flush=True)

    def _ensure_host_initialized(self):
        if self.spectral_gpu is None:
            print(f"🧠 [100% GPU AMODAL ENGINE] Старт LSL->VRAM конвейера (MontyMode={self.monty_mode})...")
            self.bus.allocate_and_publish_vram_handle()
            self.spectral_gpu = DirectGPUSpectralFrontend(GEOM_GPU, gamma_max=self.gamma_max).to(DEVICE)
            self.columns = nn.ModuleDict({
                r: AmodalMontyColumnGPU(r, GEOM_GPU).to(DEVICE) for r in REGION_ROLES
            })
            self.bus.meta_64[27] = MONTY_MODE_MAP[self.monty_mode]
        self.is_host = True

    @torch.no_grad()
    def reset_seals(self):
        if self.columns is not None:
            for col in self.columns.values():
                col.seals.reset_gpu()

    @torch.no_grad()
    def _update_bus_from_eeg_dict(self, eeg_out: dict, dt: float) -> tuple[HardwareVRAMBus, bool]:
        th_hz_t = eeg_out["th_freq"]
        dl_hz_t = eeg_out["dl_freq"]
        dl_phase_t = eeg_out["dl_phase"]
        th_phase_t = eeg_out["th_phase"]

        ratio_now = float((th_hz_t / dl_hz_t).item())
        dl_phase = float(dl_phase_t.item())

        self.measured_ratio = self.measured_ratio * 0.95 + ratio_now * 0.05
        k_th = int(min(8, max(2, round(self.measured_ratio))))
        n_sec = k_th * 2
        sec_w = (2.0 * math.pi) / float(n_sec)
        cur_sec = int(min(n_sec - 1, max(0, int(((dl_phase + math.pi) % (2.0 * math.pi)) / sec_w))))

        is_tick = False
        if dl_phase < -1.5:
            self.delta_armed = True
        elif dl_phase > 0.5 and self.delta_armed:
            is_tick = True
            self.delta_armed = False

        real_iplv  = eeg_out["iplv_by_role"]
        real_rip   = eeg_out["rip_by_role"]
        real_kin   = eeg_out["kin_by_role"]
        real_bands = eeg_out["bands_by_role"]
        master_iplv = eeg_out["master_iplv"]
        master_rip  = eeg_out["master_rip"]
        master_5x32x120 = eeg_out["master_5x32x120"]

        sdr_fcz = self.columns["FCz"].l23_pooled_sdr
        sdr_f3  = self.columns["F3"].l23_pooled_sdr
        sdr_f4  = self.columns["F4"].l23_pooled_sdr
        sdr_afz = self.columns["AFz"].l23_pooled_sdr
        sdr_fpz = self.columns["Fpz"].l23_pooled_sdr

        anom_fcz = self.columns["FCz"].upward_sdr_anomaly
        anom_f34 = 0.5 * (self.columns["F3"].upward_sdr_anomaly + self.columns["F4"].upward_sdr_anomaly)
        anom_afz = self.columns["AFz"].upward_sdr_anomaly

        parent_map = {"FCz": 0.5 * (sdr_f3 + sdr_f4), "F3": sdr_afz, "F4": sdr_afz, "AFz": sdr_fpz, "Fpz": None}
        child_map  = {"FCz": None, "F3": anom_fcz, "F4": anom_fcz, "AFz": anom_f34, "Fpz": anom_afz}

        parent_field_32xP = {
            "FCz": 0.5 * (self.columns["F3"].predicted_32xP + self.columns["F4"].predicted_32xP),
            "F3":  self.columns["AFz"].predicted_32xP,
            "F4":  self.columns["AFz"].predicted_32xP,
            "AFz": self.columns["Fpz"].predicted_32xP,
            "Fpz": None,
        }
        child_anom_32xP = {
            "FCz": None,
            "F3":  self.columns["FCz"].anomaly_32xP,
            "F4":  self.columns["FCz"].anomaly_32xP,
            "AFz": 0.5 * (self.columns["F3"].anomaly_32xP + self.columns["F4"].anomaly_32xP),
            "Fpz": self.columns["AFz"].anomaly_32xP,
        }

        res = {}
        meta = self.bus.meta_64
        for r_idx, r in enumerate(REGION_ROLES):
            is_phys = (r in real_iplv)
            meta[21 + r_idx] = 1.0 if is_phys else 0.0

            if self.monty_mode == "off":
                run_monty_here = False
            elif self.monty_mode == "missing_only":
                run_monty_here = not is_phys
            else:
                run_monty_here = True

            if is_phys:
                ip_r, rp_r = real_iplv[r], real_rip[r]
                b_5x32x120 = real_bands[r]
            else:
                eff_bleed = max(0.85, self.cross_region_bleed) if self.monty_mode == "off" else self.cross_region_bleed
                ip_r, rp_r, b_5x32x120 = self.columns[r].synthesize_virtual_gpu(
                    master_iplv, master_rip, master_5x32x120,
                    bleed_scale=eff_bleed,
                    parent_topdown_32xP=parent_field_32xP[r],
                    child_anomaly_32xP=child_anom_32xP[r],
                    use_monty_operator=(self.monty_mode != "off"),
                    dt=dt
                )

            res[r] = self.columns[r].forward_gpu(
                ip_r, rp_r, b_5x32x120, n_sec=n_sec, cur_sec=cur_sec, is_tick=is_tick, dt=dt,
                top_down_parent_sdr=parent_map[r] if run_monty_here else None,
                bottom_up_child_anomaly=child_map[r] if run_monty_here else None,
                enable_monty_sdr=run_monty_here
            )
            self.bus.wm_field_5x5x32x120[r_idx].copy_(b_5x32x120)
            self.bus.monty_l23_5x4096[r_idx].copy_(self.columns[r].l23_pooled_sdr)
            self.bus.monty_anom_5x4096[r_idx].copy_(self.columns[r].upward_sdr_anomaly)
            self.bus.ripple_dag_5x16x16[r_idx].zero_()
            self.bus.ripple_dag_5x16x16[r_idx, :n_sec, :n_sec].copy_(res[r]["c_flow_mat"])
            self.bus.seals_and_stabs_5x3x16[r_idx, 0, :n_sec].copy_(self.columns[r].seals.stabs[:n_sec])
            self.bus.seals_and_stabs_5x3x16[r_idx, 1, :n_sec].copy_(self.columns[r].seals.charge[:n_sec])
            self.bus.seals_and_stabs_5x3x16[r_idx, 2, :n_sec].copy_(self.columns[r].seals.mask[:n_sec])

        apex_idx = next((i for i, r in enumerate(REGION_ROLES) if r in real_iplv), 0)
        apex_role = REGION_ROLES[apex_idx]
        primary = res[apex_role]
        fcz_kin = real_kin.get("FCz", eeg_out["default_kin"])

        raw_fcz_wave = (
            res["FCz"]["sagitta_16x768"] * 0.55 +
            res["FCz"]["z_on_16x768"] * 0.25 +
            res["FCz"]["tree_16x768"] * 0.20
        )
        fcz_act_16x768, fcz_pers = self.columns["FCz"].action_integrator.step_gpu(raw_fcz_wave, fcz_kin[3])

        max_surp = torch.stack([res[r]["surprise"] for r in REGION_ROLES]).max()
        fpz_tension = torch.clamp(max_surp * 0.55 + torch.abs(res["Fpz"]["temp_asym_scalar"]) * 0.45, 0.0, 1.0)
        active_drive = torch.clamp(
            fcz_pers.squeeze(0) * 0.55 +
            torch.clamp(max_surp, max=1.0) * 0.25 +
            primary["gamma_gate"] * 0.20,
            0.0, 1.0
        )
        dyn_str = torch.clamp(
            self.strength_low + (self.strength_high - self.strength_low) * active_drive,
            self.strength_low, 0.95
        )

        m = self.bus.amodal_manifold_77x768
        m.zero_()
        m[1:5].copy_(res["Fpz"]["tree_16x768"][:4])
        m[5:21].copy_(res["AFz"]["tree_16x768"])
        m[21:37].copy_(res["F3"]["z_on_16x768"] * 0.65 + res["F3"]["tree_16x768"] * 0.35)
        m[37:53].copy_(res["F4"]["z_off_16x768"] * 0.45 + res["F4"]["temp_asym_16x768"] * 0.30 + res["F4"]["tree_16x768"] * 0.25)
        m[53:69].copy_(fcz_act_16x768)
        m[69:76].copy_(primary["sdr_tokens_7x768"])

        self.bus.z_slots_16x768.zero_()
        self.bus.z_slots_16x768[:n_sec].copy_(primary["z_slots"])
        self.bus.causal_flow_16x16.zero_()
        self.bus.causal_flow_16x16[:n_sec, :n_sec].copy_(primary["c_flow_mat"])
        self.bus.slot_order_16[:n_sec].copy_(primary["order_gpu"].float())
        self.bus.slot_stabs_16[:n_sec].copy_(self.columns[apex_role].seals.stabs[:n_sec])
        self.bus.slot_seals_16[:n_sec].copy_(self.columns[apex_role].seals.mask[:n_sec])
        self.bus.slot_norm_coord_16[:n_sec].copy_(primary["slot_norm_coord"])

        meta[0]  = th_hz_t
        meta[1]  = float(n_sec)
        meta[2]  = float(cur_sec)
        meta[3]  = dl_phase_t
        meta[4]  = 1.0 if is_tick else 0.0
        meta[5]  = dyn_str
        meta[6]  = fcz_pers.squeeze(0)
        meta[7]  = max_surp
        meta[8]  = primary["loss"]
        meta[9]  = primary["x_local"]
        meta[10] = primary["y_global"]
        meta[11] = primary["kuramoto_r"]
        meta[12:16].copy_(fcz_kin)
        meta[16] = fpz_tension
        meta[17] = float(eeg_out["num_live"])
        meta[18] = float(apex_idx)
        meta[19] = dl_hz_t
        meta[20] = th_phase_t
        meta[26] = primary["gamma_gate"]
        meta[27] = MONTY_MODE_MAP[self.monty_mode]
        meta[28] = float(eeg_out.get("num_unique_users", 1))

        return self.bus, True

    @torch.no_grad()
    def step(self, dt: float) -> tuple[HardwareVRAMBus, bool]:
        if not self.is_host:
            if self.bus.try_attach_to_existing_vram():
                return self.bus, True

        self._ensure_host_initialized()
        ctx = torch.cuda.stream(self.high_pri_stream) if self.high_pri_stream is not None else torch.no_grad()
        with ctx:
            eeg_out = self.spectral_gpu.pull_and_compute_gpu(self.router)
            return self._update_bus_from_eeg_dict(eeg_out, dt)

    @torch.no_grad()
    def step_from_raw_eeg_gpu(self, raw_eeg_16x256: torch.Tensor, dt: float = 0.20, sps: float = 250.0,
                              role: str = "AFz") -> HardwareVRAMBus:
        self._ensure_host_initialized()
        sub_buf = raw_eeg_16x256.unsqueeze(0)
        fs_vec = torch.tensor([[[sps]]], dtype=torch.float32, device=DEVICE)
        eeg_out = self.spectral_gpu.compute_from_buffer_gpu(sub_buf, fs_vec, [role])
        self._update_bus_from_eeg_dict(eeg_out, dt)
        return self.bus

    def stop(self):
        if self.bus.is_owner:
            try:
                os.remove(IPC_HANDLE_FILE)
            except OSError:
                pass

```

# Dockerfile.diffusion
```Dockerfile.diffusion
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV SDL_VIDEODRIVER=dummy

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    libgl1 \
    libglib2.0-0 \
    libasound2 \
    libx11-6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip3 install --no-cache-dir --upgrade pip

COPY requirements_diffusion.txt .
RUN pip3 install --no-cache-dir -r requirements_diffusion.txt

RUN apt-get update && apt-get install -y openssh-server git curl

COPY . .

EXPOSE 6000 6002 8080

# По умолчанию запускаем SSH демон
CMD ["/usr/sbin/sshd", "-D"]

```

# render_logic.py
```render_logic.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: ANALYTIC S^3 ROTATION DIFFUSION RENDERER (FULL-FRAME REGIONAL MIXING)
===================================================================================
- Исправлена заморозка активного региона: каждый из 5 регионов (Fpz, AFz, F3, F4, FCz)
  вносит вклад во все 4 канала латента [1, 4, H, W] (включая каналы яркости и формы!).
- Ползунок стохастики активного региона (stochastic) напрямую управляет стохастичностью
  всех активных регионов (даже если подключен всего 1 девайс на FCz и все пустые
  регионы заморожены в unassigned_stochastic = 0.0).
- При stochastic = 0.0 изменение фазовой картины ЭЭГ детерминированно поворачивает
  латентное поле на угол, пропорциональный ползунку wm_radius ∈ [0.0, 1.0].
===================================================================================
"""

from __future__ import annotations
from typing import Optional, List
import gc
import math
import types
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from transformers import CLIPTextModel
from diffusers import (
    StableDiffusionImg2ImgPipeline,
    AutoPipelineForImage2Image,
    LCMScheduler,
    AutoencoderTiny
)
from neuro_vram_bus import HardwareVRAMBus

GW, GH = 512, 384


class NeuroRender:
    def __init__(self, mode="lcm", compile_unet=False, remote_conn=None, use_taesd=True,
                 stochastic: float = 0.0, unassigned_stochastic: float = 1.0,
                 wm_radius: float = 0.25, seed: int = 0):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16
        self.mode = mode.lower().replace("_", "-")
        self.remote_conn = remote_conn
        self.use_taesd = use_taesd
        self.stochastic_level = float(np.clip(stochastic, 0.0, 1.0))
        self.unassigned_stochastic = float(np.clip(unassigned_stochastic, 0.0, 1.0))
        self.wm_radius = float(np.clip(wm_radius, 0.0, 1.0))
        self.active_region_flags: List[float] = [0.0, 1.0, 0.0, 0.0, 0.0]  # [AFz, FCz, F3, F4, Fpz]
        self.base_seed = int(seed)
        self.vae_full = None
        self.vae_tiny = None
        self.vram_bus = HardwareVRAMBus()

        self.active_wm_5x5x32x120: Optional[torch.Tensor] = None
        self.smooth_wm_drift: Optional[torch.Tensor] = None
        self.accum_wm_phase: float = 0.0
        self.active_seed_val: int = self.base_seed
        self._gaussian_basis_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        self.proj_768_to_1024 = None
        self.proj_768_to_1280 = None
        self.proj_768_to_pooled = None

        if self.remote_conn is not None:
            return

        if self.mode in ["sdxl-turbo", "sdxl"]:
            self.mode = "sdxl-turbo"
            self.pipe = AutoPipelineForImage2Image.from_pretrained(
                "stabilityai/sdxl-turbo",
                torch_dtype=self.dtype,
                variant="fp16"
            ).to(self.device)
            self._build_sdxl_bridge()

        elif self.mode in ["turbo", "sd-turbo"]:
            self.mode = "sd-turbo"
            self.pipe = AutoPipelineForImage2Image.from_pretrained(
                "stabilityai/sd-turbo",
                torch_dtype=self.dtype,
                variant="fp16"
            ).to(self.device)
            self._build_sdxl_or_turbo_bridge()

        else:
            self.mode = "lcm"
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                "SimianLuo/LCM_Dreamshaper_v7",
                torch_dtype=self.dtype
            ).to(self.device)
            self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)

        self.is_sdxl = hasattr(self.pipe, "text_encoder_2")
        self.vae_full = self.pipe.vae
        try:
            taesd_id = "madebyollin/taesdxl" if self.is_sdxl else "madebyollin/taesd"
            self.vae_tiny = AutoencoderTiny.from_pretrained(taesd_id, torch_dtype=self.dtype).to(self.device)
        except Exception:
            self.vae_tiny = None

        self.set_taesd(self.use_taesd)
        self.pipe.safety_checker = None
        self.pipe.set_progress_bar_config(disable=True)
        self._install_direct_wm_prepare_latents()

        if compile_unet and self.device == 'cuda':
            try:
                self.pipe.unet = torch.compile(self.pipe.unet, mode="reduce-overhead", fullgraph=False)
            except Exception:
                pass

        self._warmup()

    @torch.no_grad()
    def _get_regional_gaussian_bases(self, shape: tuple, device: torch.device):
        """
        Создает 4 взаимно ортогональных гауссовых базиса N(0, I) размера [5, 4, H, W]
        на сфере S^3 для всех 5 регионов коры.
        """
        key = (shape, device, self.active_seed_val)
        if key not in self._gaussian_basis_cache:
            B, C, H, W = shape
            g1 = torch.Generator(device=device).manual_seed(101 + self.active_seed_val)
            g2 = torch.Generator(device=device).manual_seed(202 + self.active_seed_val)
            g3 = torch.Generator(device=device).manual_seed(303 + self.active_seed_val)
            g4 = torch.Generator(device=device).manual_seed(404 + self.active_seed_val)
            b1 = torch.randn((5, C, H, W), generator=g1, device=device, dtype=torch.float32)
            b2 = torch.randn((5, C, H, W), generator=g2, device=device, dtype=torch.float32)
            b3 = torch.randn((5, C, H, W), generator=g3, device=device, dtype=torch.float32)
            b4 = torch.randn((5, C, H, W), generator=g4, device=device, dtype=torch.float32)

            # Детерминированные индексы перестановки для прямого 1-в-1 отображения
            # всех 19,200 измерений региона (5 * 32 * 120) в C * H * W вокселей латента без .mean()!
            gp = torch.Generator(device=device).manual_seed(707 + self.active_seed_val)
            n_vox = C * H * W
            perm_a = torch.randint(0, 19200, (5, n_vox), generator=gp, device=device)
            perm_b = torch.randint(0, 19200, (5, n_vox), generator=gp, device=device)
            perm_c = torch.randint(0, 19200, (5, n_vox), generator=gp, device=device)
            self._gaussian_basis_cache[key] = (b1, b2, b3, b4, perm_a, perm_b, perm_c)
        return self._gaussian_basis_cache[key]

    @torch.no_grad()
    def unfold_wm_to_latent_tensor_4xHxW(self, wm_5x5x32x120: Optional[torch.Tensor],
                                         target_shape: tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        b1, b2, b3, b4, perm_a, perm_b, perm_c = self._get_regional_gaussian_bases(target_shape, device)
        stoch_act = float(np.clip(self.stochastic_level, 0.0, 1.0))
        stoch_unass = float(np.clip(self.unassigned_stochastic, 0.0, 1.0))
        rad = float(np.clip(self.wm_radius, 0.0, 1.0))
        B, C, H, W = target_shape

        wm = (
            wm_5x5x32x120.to(device=device, dtype=torch.float32)
            if wm_5x5x32x120 is not None
            else torch.zeros((5, 5, 32, 120), device=device, dtype=torch.float32)
        )

        # Отделяем медленный анатомический фон (smooth_wm_drift) от живой мысли:
        # Если девайс выключен (wm == const), то diff_wm == 0 и картинка стоит.
        # Как только на девайсе меняются любые из 96,000 мод — они усиливаются на 100%!
        if self.smooth_wm_drift is None or self.smooth_wm_drift.shape != wm.shape:
            self.smooth_wm_drift = wm.clone()
        else:
            self.smooth_wm_drift.lerp_(wm, 0.04)

        reg_flags = list(self.active_region_flags)
        if self.vram_bus.attached_pid > 0:
            meta = self.vram_bus.meta_64
            monty_code = int(round(float(meta[27].item())))
            unass_m = 0.0 if monty_code == 0 else 1.0
            bus_flags = [
                1.0 if float(meta[21 + i].item()) > 0.5 else unass_m
                for i in range(5)
            ]
            if any(x > 0.5 for x in bus_flags):
                reg_flags = bus_flags

        if not any(x > 0.5 for x in reg_flags):
            reg_flags[1] = 1.0

        active_mask_t = torch.tensor(reg_flags, device=device, dtype=torch.float32)
        raw_weights = torch.where(active_mask_t > 0.5, torch.tensor(3.0, device=device), torch.tensor(0.35, device=device))
        l2_weights_5 = (raw_weights / torch.norm(raw_weights, p=2)).view(5, 1, 1, 1)

        reg_stoch_5 = (active_mask_t * stoch_act + (1.0 - active_mask_t) * stoch_unass).view(5, 1, 1, 1)

        # БЕРЕМ ВСЕ 96,000 ИЗМЕРЕНИЙ [5 регионов, 19200 мод] БЕЗ ЕДИНОГО .mean()!
        # Вычитаем 85% медленного статического пьедестала, чтобы динамика мыслей
        # использовала весь фазовый круг [-pi, +pi]:
        dynamic_wm_5x19200 = (wm - self.smooth_wm_drift * 0.85).reshape(5, 19200)
        wm_energy = float(torch.norm(dynamic_wm_5x19200).item())
        sig_gate = math.tanh(wm_energy * 5.0)

        # Z-score whitening по всем 19,200 измерениям каждого региона:
        wm_mean = dynamic_wm_5x19200.mean(dim=-1, keepdim=True)
        wm_std = dynamic_wm_5x19200.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
        whitened_5x19200 = (dynamic_wm_5x19200 - wm_mean) / wm_std

        # Прямая выборка всех 19,200 измерений в 3 независимые фазовые решетки [5, C, H, W]:
        f1 = torch.gather(whitened_5x19200, 1, perm_a).view(5, C, H, W)
        f2 = torch.gather(whitened_5x19200, 1, perm_b).view(5, C, H, W)
        f3 = torch.gather(whitened_5x19200, 1, perm_c).view(5, C, H, W)

        # Полное вращение на сфере S^3 по трем углам Эйлера-Хопфа (phi_a, phi_b, phi_c),
        # масштабируемое ползунком wm_radius (rad ∈ [0.0, 1.0]):
        scale_ang = math.pi * 1.25 * rad * sig_gate
        phi_a = f1 * scale_ang
        phi_b = f2 * scale_ang
        phi_c = f3 * (scale_ang * 0.5)

        g_12 = torch.cos(phi_a) * b1 + torch.sin(phi_a) * b2
        g_34 = torch.cos(phi_b) * b3 + torch.sin(phi_b) * b4
        G_wm_5 = torch.cos(phi_c) * g_12 + torch.sin(phi_c) * g_34  # Точное N(0, I) во всех точках!

        G_rand_5 = torch.randn((5, C, H, W), device=device, dtype=torch.float32)

        angle_s_5 = reg_stoch_5 * (math.pi * 0.5)
        reg_noise_5 = torch.cos(angle_s_5) * G_wm_5 + torch.sin(angle_s_5) * G_rand_5

        noise_out = torch.sum(reg_noise_5 * l2_weights_5, dim=0, keepdim=True)

        if B > 1:
            noise_out = noise_out.expand(B, -1, -1, -1)
        return noise_out.to(device=device, dtype=dtype)

    def _install_direct_wm_prepare_latents(self):
        render_self = self

        def hooked_prepare_latents(pipe_self, image, timestep, batch_size, num_images_per_prompt, dtype, device, generator=None, *args, **kwargs):
            image = image.to(device=device, dtype=dtype)
            batch_size_eff = batch_size * num_images_per_prompt

            if image.shape[1] == 4:
                init_latents = image
            else:
                vae_out = pipe_self.vae.encode(image)
                if hasattr(vae_out, "latent_dist"):
                    init_latents = vae_out.latent_dist.mode()
                elif hasattr(vae_out, "latents"):
                    init_latents = vae_out.latents
                else:
                    init_latents = vae_out[0]
                scaling_factor = getattr(pipe_self.vae.config, "scaling_factor", 0.18215)
                init_latents = scaling_factor * init_latents

            if batch_size_eff > init_latents.shape[0] and batch_size_eff % init_latents.shape[0] == 0:
                init_latents = torch.cat([init_latents] * (batch_size_eff // init_latents.shape[0]), dim=0)
            else:
                init_latents = torch.cat([init_latents], dim=0)

            noise = render_self.unfold_wm_to_latent_tensor_4xHxW(
                render_self.active_wm_5x5x32x120, init_latents.shape, dtype, device
            )
            latents = pipe_self.scheduler.add_noise(init_latents, noise, timestep)
            return latents

        self.pipe.prepare_latents = types.MethodType(hooked_prepare_latents, self.pipe)

    @torch.no_grad()
    def _build_sdxl_bridge(self):
        try:
            w_l = self.pipe.text_encoder.get_input_embeddings().weight.detach().float()
            w_g = self.pipe.text_encoder_2.get_input_embeddings().weight.detach().float()
            n = min(w_l.shape[0], w_g.shape[0])
            sol = torch.linalg.lstsq(w_l[:n], w_g[:n]).solution
            self.proj_768_to_1280 = sol.to(device=self.device, dtype=self.dtype)
            if hasattr(self.pipe.text_encoder_2, "text_projection"):
                t_proj = self.pipe.text_encoder_2.text_projection.weight.detach().float()
                self.proj_768_to_pooled = (sol @ t_proj.T).to(device=self.device, dtype=self.dtype)
            else:
                self.proj_768_to_pooled = self.proj_768_to_1280
        except Exception:
            pass

    @torch.no_grad()
    def _build_sdxl_or_turbo_bridge(self):
        try:
            clip_l = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float32).to(self.device)
            w_l = clip_l.get_input_embeddings().weight.detach().float()
            w_h = self.pipe.text_encoder.get_input_embeddings().weight.detach().float()
            n = min(w_l.shape[0], w_h.shape[0])
            sol = torch.linalg.lstsq(w_l[:n], w_h[:n]).solution
            self.proj_768_to_1024 = sol.to(device=self.device, dtype=self.dtype)
            del clip_l
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    def set_taesd(self, enable_taesd: bool):
        self.use_taesd = bool(enable_taesd)
        if self.use_taesd and self.vae_tiny is not None:
            self.pipe.vae = self.vae_tiny
        elif self.vae_full is not None:
            self.pipe.vae = self.vae_full

    @torch.no_grad()
    def ensure_non_black_init_image(self, pil_img: Image.Image) -> Image.Image:
        arr = np.array(pil_img, dtype=np.float32)
        if np.max(arr) < 4.0:
            h, w, _ = arr.shape
            ys = np.linspace(-math.pi, math.pi, h, dtype=np.float32)[:, None]
            xs = np.linspace(-math.pi, math.pi, w, dtype=np.float32)[None, :]
            base_r = 127.5 + 45.0 * np.sin(xs * 2.0 + ys)
            base_g = 127.5 + 45.0 * np.cos(xs - ys * 2.0)
            base_b = 127.5 + 45.0 * np.sin(xs * 1.5 - ys * 1.5)
            arr = np.stack([base_r, base_g, base_b], axis=-1)
            return Image.fromarray(arr.astype(np.uint8), mode="RGB")
        return pil_img

    @torch.no_grad()
    def adapt_prompt_embeds(self, t_emb: torch.Tensor, pooled_emb: Optional[torch.Tensor] = None):
        if t_emb.ndim == 2:
            t_emb = t_emb.unsqueeze(0)
        t_emb = t_emb.to(device=self.device, dtype=self.dtype)
        t_emb = torch.nan_to_num(t_emb, nan=0.0, posinf=1.0, neginf=-1.0)
        dim = t_emb.shape[-1]

        if self.is_sdxl:
            if dim == 768:
                if self.proj_768_to_1280 is not None:
                    emb_1280 = torch.matmul(t_emb, self.proj_768_to_1280)
                    norm_ref = torch.norm(t_emb, p=2, dim=-1, keepdim=True) * (1280.0 / 768.0) ** 0.5
                    emb_1280 = F.normalize(emb_1280, p=2, dim=-1) * norm_ref
                else:
                    emb_1280 = F.pad(t_emb, (0, 1280 - 768))
                if pooled_emb is None:
                    if self.proj_768_to_pooled is not None:
                        pooled_emb = torch.matmul(t_emb[:, -1, :], self.proj_768_to_pooled)
                    else:
                        pooled_emb = emb_1280.mean(dim=1)
                t_emb = torch.cat([t_emb, emb_1280], dim=-1)
            elif pooled_emb is None:
                pooled_emb = torch.zeros((t_emb.shape[0], 1280), dtype=self.dtype, device=self.device)
            return t_emb, pooled_emb

        elif self.mode == "sd-turbo":
            if dim == 768:
                if self.proj_768_to_1024 is not None:
                    emb_1024 = torch.matmul(t_emb, self.proj_768_to_1024)
                    norm_ref = torch.norm(t_emb, p=2, dim=-1, keepdim=True) * (1024.0 / 768.0) ** 0.5
                    t_emb = F.normalize(emb_1024, p=2, dim=-1) * norm_ref
                else:
                    t_emb = F.pad(t_emb, (0, 1024 - 768))
            return t_emb, None

        return t_emb, None

    def _warmup(self):
        dummy_image = Image.fromarray(np.full((GH, GW, 3), 128, dtype=np.uint8))
        dummy_768 = torch.randn((1, 77, 768), device=self.device, dtype=self.dtype)
        with torch.no_grad():
            self.generate(image=dummy_image, prompt_embeds=dummy_768, strength=0.7, num_inference_steps=2)

    def encode_prompts_universal(self, prompt_list):
        p_embeds_list, pooled_list = [], []
        with torch.no_grad():
            for p in prompt_list:
                if self.is_sdxl:
                    p_emb, _, pool, _ = self.pipe.encode_prompt(
                        prompt=p, device=self.device, num_images_per_prompt=1, do_classifier_free_guidance=False
                    )
                    p_embeds_list.append(p_emb[0].cpu().numpy())
                    pooled_list.append(pool[0].cpu().numpy())
                else:
                    p_emb, _ = self.pipe.encode_prompt(
                        prompt=p, device=self.device, num_images_per_prompt=1, do_classifier_free_guidance=False
                    )
                    p_embeds_list.append(p_emb[0].cpu().numpy())
        return {
            'c_bases': p_embeds_list,
            'pooled_bases': pooled_list if self.is_sdxl else None,
            'is_sdxl': self.is_sdxl,
            'mode': self.mode
        }

    def generate(self, **kwargs):
        req_stoch = kwargs.pop('stochastic', None)
        req_unass_stoch = kwargs.pop('unassigned_stochastic', None)
        req_wm_radius = kwargs.pop('wm_radius', None)
        req_reg_flags = kwargs.pop('active_region_flags', None)
        req_seed = kwargs.pop('seed', None)
        wm_tensor = kwargs.pop('wm_5x5x32x120', None)

        self.vram_bus.try_attach_to_existing_vram()
        has_vram_bus = (self.vram_bus.attached_pid > 0)

        if req_stoch is not None:
            self.stochastic_level = float(np.clip(float(req_stoch), 0.0, 1.0))
        if req_unass_stoch is not None:
            self.unassigned_stochastic = float(np.clip(float(req_unass_stoch), 0.0, 1.0))
        if req_wm_radius is not None:
            self.wm_radius = float(np.clip(float(req_wm_radius), 0.0, 1.0))
        if req_reg_flags is not None and len(req_reg_flags) == 5:
            self.active_region_flags = [float(x) for x in req_reg_flags]

        active_seed = int(req_seed) if req_seed is not None else self.base_seed

        if 'use_taesd' in kwargs:
            req_t = bool(kwargs.pop('use_taesd'))
            if req_t != self.use_taesd:
                self.set_taesd(req_t)

        if ('prompt_embeds' not in kwargs or kwargs['prompt_embeds'] is None) and has_vram_bus:
            kwargs['prompt_embeds'] = self.vram_bus.live_clip_77x768.unsqueeze(0)

        if wm_tensor is None and has_vram_bus:
            wm_tensor = self.vram_bus.wm_field_5x5x32x120

        steps = int(kwargs.get("num_inference_steps", 2))
        strength = float(np.clip(kwargs.get("strength", 0.65), 0.25, 0.98))
        if int(steps * strength) < 1:
            steps = max(2, int(np.ceil(1.0 / max(0.25, strength))))
        kwargs["num_inference_steps"] = steps
        kwargs["strength"] = strength

        self.active_wm_5x5x32x120 = wm_tensor
        self.active_seed_val = active_seed

        if 'image' in kwargs and kwargs['image'] is not None:
            kwargs['image'] = self.ensure_non_black_init_image(kwargs['image'])

        if 'prompt_embeds' in kwargs and kwargs['prompt_embeds'] is not None:
            t_emb, pool_emb = self.adapt_prompt_embeds(
                kwargs['prompt_embeds'],
                kwargs.get('pooled_prompt_embeds')
            )
            kwargs['prompt_embeds'] = t_emb
            if self.is_sdxl:
                kwargs['pooled_prompt_embeds'] = pool_emb
            else:
                kwargs.pop('pooled_prompt_embeds', None)

        if self.mode in ["turbo", "sd-turbo", "sdxl-turbo", "sdxl"]:
            kwargs["guidance_scale"] = 0.0
        else:
            kwargs.setdefault("guidance_scale", 1.35)

        kwargs.pop("generator", None)

        if has_vram_bus and steps > 1:
            def _live_wm_step_callback(pipe_obj, step_index, timestep, callback_kwargs):
                live_77 = self.vram_bus.live_clip_77x768
                if torch.norm(live_77) > 1.0:
                    new_pe, _ = self.adapt_prompt_embeds(live_77.unsqueeze(0))
                    if "prompt_embeds" in callback_kwargs and callback_kwargs["prompt_embeds"] is not None:
                        old_pe = callback_kwargs["prompt_embeds"]
                        if old_pe.shape == new_pe.shape:
                            callback_kwargs["prompt_embeds"] = old_pe * 0.45 + new_pe * 0.55
                return callback_kwargs

            kwargs["callback_on_step_end"] = _live_wm_step_callback
            kwargs["callback_on_step_end_tensor_inputs"] = ["latents", "prompt_embeds"]

        return self.pipe(**kwargs).images[0]

```

# Dockerfile.musicgen
```Dockerfile.musicgen
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV SDL_VIDEODRIVER=dummy

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    curl \
    build-essential \
    pkg-config \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libavfilter-dev \
    libswscale-dev \
    libswresample-dev \
    ffmpeg \
    && add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.9 \
    python3.9-dev \
    python3.9-distutils \
    git \
    libgl1 \
    libglib2.0-0 \
    libasound2 \
    libx11-6 \
    libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sS https://bootstrap.pypa.io/pip/3.9/get-pip.py -o /tmp/get-pip.py \
    && python3.9 /tmp/get-pip.py \
    && rm /tmp/get-pip.py

RUN ln -sf /usr/bin/python3.9 /usr/local/bin/python3 \
 && ln -sf /usr/bin/python3.9 /usr/local/bin/python \
 && ln -sf /usr/local/bin/pip3.9 /usr/local/bin/pip3

WORKDIR /app

RUN pip3 install --no-cache-dir --upgrade "pip<24" setuptools wheel

COPY requirements_musicgen.txt .
RUN pip3 install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cu121 \
        -r requirements_musicgen.txt

RUN apt-get update && apt-get install -y openssh-server git curl

RUN pip install --no-cache-dir "opencv-python-headless==4.9.0.80" "numpy<2.0"

COPY . .

EXPOSE 6005

# По умолчанию запускаем SSH демон
CMD ["/usr/sbin/sshd", "-D"]

```

# neuro_referee.py
```neuro_referee.py
#!/usr/bin/env python3
"""
neuro_referee.py — Многоветвевой Rectified-Flow 3D-DiT World-Model Оракул (100% Аконцептуальный)
================================================================================================
- Оценивает условное правдоподобие реального видео-перехода P(z_new | z_prev, H_k)
  для [H_stay, H_branch_1, ..., H_branch_M] на полных [1, 128, 4096] T5-эмбеддингах.
- Усредняет по n_noise_probes=2 общим шумам eps (Common Random Numbers) и использует
  корректное эффективное число степеней свободы (n_eff = n_tok / 16.0) без скачков по выбросам.
================================================================================================
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
import torch
import torch.nn.functional as F

FEIGENBAUM_DELTA: float = 4.669201609102990
FEIGENBAUM_ALPHA: float = 2.502907875095892
R_EDGE_OF_CHAOS: float = 3.569945671870944


def _pack_latents_p1(latents_5d: torch.Tensor) -> torch.Tensor:
    return latents_5d.permute(0, 2, 3, 4, 1).flatten(1, 3).contiguous()


def _unpack_latents_p1(packed_3d: torch.Tensor, f: int, h: int, w: int) -> torch.Tensor:
    b = packed_3d.size(0)
    return packed_3d.reshape(b, f, h, w, -1).permute(0, 4, 1, 2, 3).contiguous()


@dataclass
class HighDimBattleContextTensor:
    entity_trajectories_128d: torch.Tensor | np.ndarray
    entity_action_streams_128d: torch.Tensor | np.ndarray
    interaction_matrix_NxN: torch.Tensor | np.ndarray
    entity_coherence_end: list[float] = field(default_factory=list)
    entity_work_done: list[float] = field(default_factory=list)
    entity_transition_pcts: list[float] = field(default_factory=list)
    entity_state_labels: list[str] = field(default_factory=list)
    entity_choice_distributions: list[dict[str, float]] = field(default_factory=list)
    reaction_branch_scores: dict[str, float] = field(default_factory=dict)
    chosen_next_stage_idx: int = -1
    winning_branch_stage_idx: int = -1
    winning_branch_t_stat: float = 0.0
    oracle_advantage: float = 0.0
    quest_progress_end: float = 0.0
    prob_completed_peak: float = 50.0
    prob_ongoing_mean: float = 50.0
    latent_dominance_ratio: float = 1.0
    feigenbaum_r: float = R_EDGE_OF_CHAOS
    catalytic_resonance_pct: float = 50.0
    chaos_Window_regime: str = "EDGE_OF_CHAOS"
    transformer_physics_explanation: str = ""
    prediction_error_mse: float = 0.0
    rf_t_stat: float = 0.0

    @staticmethod
    def _to_np(x: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().float().numpy()
        return np.asarray(x, dtype=np.float32)

    @staticmethod
    def _to_tensor(x: torch.Tensor | np.ndarray) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x)
        return x

    def to_ipc_safe(self) -> HighDimBattleContextTensor:
        return HighDimBattleContextTensor(
            entity_trajectories_128d=self._to_np(self.entity_trajectories_128d),
            entity_action_streams_128d=self._to_np(self.entity_action_streams_128d),
            interaction_matrix_NxN=self._to_np(self.interaction_matrix_NxN),
            entity_coherence_end=list(self.entity_coherence_end),
            entity_work_done=list(self.entity_work_done),
            entity_transition_pcts=list(self.entity_transition_pcts),
            entity_state_labels=list(self.entity_state_labels),
            entity_choice_distributions=list(self.entity_choice_distributions),
            reaction_branch_scores=dict(self.reaction_branch_scores),
            chosen_next_stage_idx=int(self.chosen_next_stage_idx),
            winning_branch_stage_idx=int(self.winning_branch_stage_idx),
            winning_branch_t_stat=float(self.winning_branch_t_stat),
            oracle_advantage=float(self.oracle_advantage),
            quest_progress_end=float(self.quest_progress_end),
            prob_completed_peak=float(self.prob_completed_peak),
            prob_ongoing_mean=float(self.prob_ongoing_mean),
            latent_dominance_ratio=float(self.latent_dominance_ratio),
            feigenbaum_r=float(self.feigenbaum_r),
            catalytic_resonance_pct=float(self.catalytic_resonance_pct),
            chaos_Window_regime=str(self.chaos_Window_regime),
            transformer_physics_explanation=str(self.transformer_physics_explanation),
            prediction_error_mse=float(self.prediction_error_mse),
            rf_t_stat=float(self.rf_t_stat),
        )

    def from_ipc_safe(self) -> HighDimBattleContextTensor:
        return HighDimBattleContextTensor(
            entity_trajectories_128d=self._to_tensor(self.entity_trajectories_128d),
            entity_action_streams_128d=self._to_tensor(self.entity_action_streams_128d),
            interaction_matrix_NxN=self._to_tensor(self.interaction_matrix_NxN),
            entity_coherence_end=list(self.entity_coherence_end),
            entity_work_done=list(self.entity_work_done),
            entity_transition_pcts=list(self.entity_transition_pcts),
            entity_state_labels=list(self.entity_state_labels),
            entity_choice_distributions=list(self.entity_choice_distributions),
            reaction_branch_scores=dict(self.reaction_branch_scores),
            chosen_next_stage_idx=int(self.chosen_next_stage_idx),
            winning_branch_stage_idx=int(self.winning_branch_stage_idx),
            winning_branch_t_stat=float(self.winning_branch_t_stat),
            oracle_advantage=float(self.oracle_advantage),
            quest_progress_end=float(self.quest_progress_end),
            prob_completed_peak=float(self.prob_completed_peak),
            prob_ongoing_mean=float(self.prob_ongoing_mean),
            latent_dominance_ratio=float(self.latent_dominance_ratio),
            feigenbaum_r=float(self.feigenbaum_r),
            catalytic_resonance_pct=float(self.catalytic_resonance_pct),
            chaos_Window_regime=str(self.chaos_Window_regime),
            transformer_physics_explanation=str(self.transformer_physics_explanation),
            prediction_error_mse=float(self.prediction_error_mse),
            rf_t_stat=float(self.rf_t_stat),
        )


@dataclass
class LatentIdentityFrameTelemetry:
    frame_idx: int
    time_sec: float
    phase_label: str
    primary_coherence_pct: float
    quest_progress_pct: float
    quest_remaining_pct: float
    prob_completed_pct: float
    prob_ongoing_pct: float
    semantic_flux_pct: float
    matchup_tag: str
    feigenbaum_r: float = R_EDGE_OF_CHAOS
    catalytic_resonance_pct: float = 50.0
    chaos_regime: str = "EDGE_OF_CHAOS"
    entity_coherences: list[float] = field(default_factory=list)
    entity_works: list[float] = field(default_factory=list)
    entity_transition_pcts: list[float] = field(default_factory=list)
    entity_state_labels: list[str] = field(default_factory=list)
    entity_choice_distributions: list[dict[str, float]] = field(default_factory=list)
    reaction_branch_scores: dict[str, float] = field(default_factory=dict)


class CoordinateFreeHistoryReferee:

    def __init__(
        self,
        transformer: any,
        device: torch.device,
        dtype: torch.dtype,
        probe_sigma: float = 0.55,
        n_noise_probes: int = 2,
        max_batch: int = 4,
    ):
        self.transformer = transformer
        self.device = device
        self.dtype = dtype
        self.probe_sigma = float(np.clip(probe_sigma, 0.25, 0.80))
        self.n_noise_probes = max(1, int(n_noise_probes))
        self.max_batch = max(1, int(max_batch))

    @torch.no_grad()
    def _score_hypotheses_rectified_flow_3d_dit(
        self,
        z0_full_5d: torch.Tensor,
        n_cond: int,
        hyp_pairs: list[tuple[torch.Tensor, torch.Tensor]],
        rope_scale: tuple[float, float, float],
        gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, t_lat, h_lat, w_lat = z0_full_5d.shape
        m_hyps = len(hyp_pairs)
        n_cond_safe = max(0, min(int(n_cond), t_lat - 1))

        z0_f = z0_full_5d.to(device=self.device, dtype=torch.float32)
        sigma = self.probe_sigma
        t_val = sigma * 1000.0

        cond_mask_5d = torch.zeros(
            (1, 1, t_lat, h_lat, w_lat), device=self.device, dtype=torch.float32
        )
        if n_cond_safe > 0:
            cond_mask_5d[:, :, :n_cond_safe] = 1.0
        cond_packed = _pack_latents_p1(cond_mask_5d).squeeze(-1)

        enc_embeds_all = torch.cat(
            [p[0].to(device=self.device, dtype=self.dtype) for p in hyp_pairs], dim=0
        )
        enc_masks_all = torch.cat(
            [p[1].to(device=self.device, dtype=torch.bool) for p in hyp_pairs], dim=0
        )

        if n_cond_safe > 0:
            ref_anchor = z0_f[:, :, n_cond_safe - 1 : n_cond_safe]
            motion = (z0_f[:, :, n_cond_safe:] - ref_anchor).pow(2).mean(dim=1).sqrt()
        elif t_lat >= 2:
            diff_m = (z0_f[:, :, 1:] - z0_f[:, :, :-1]).pow(2).mean(dim=1).sqrt()
            motion = torch.cat([diff_m[:, :1], diff_m], dim=1)
        else:
            motion = torch.ones((1, t_lat - n_cond_safe, h_lat, w_lat), device=self.device)

        w_raw = 0.25 + 0.75 * (motion / (motion.mean() + 1e-5))
        w_tok = w_raw / (w_raw.mean() + 1e-6)

        sq_err_accum = torch.zeros(
            (m_hyps, t_lat - n_cond_safe, h_lat, w_lat),
            device=self.device,
            dtype=torch.float32,
        )

        for _ in range(self.n_noise_probes):
            eps_5d = torch.randn(
                z0_f.shape, generator=gen, device=self.device, dtype=torch.float32
            )
            z_sigma_5d = (1.0 - sigma) * z0_f + sigma * eps_5d
            z_input_5d = cond_mask_5d * z0_f + (1.0 - cond_mask_5d) * z_sigma_5d
            z_packed_1 = _pack_latents_p1(z_input_5d).to(self.dtype)
            v_target_gen = (eps_5d - z0_f)[:, :, n_cond_safe:]

            for start_i in range(0, m_hyps, self.max_batch):
                end_i = min(m_hyps, start_i + self.max_batch)
                b_cur = end_i - start_i
                z_b = z_packed_1.expand(b_cur, -1, -1)
                t_b = ((1.0 - cond_packed) * t_val).expand(b_cur, -1).contiguous()
                v_pred_packed = self.transformer(
                    hidden_states=z_b,
                    encoder_hidden_states=enc_embeds_all[start_i:end_i],
                    timestep=t_b,
                    encoder_attention_mask=enc_masks_all[start_i:end_i],
                    num_frames=t_lat,
                    height=h_lat,
                    width=w_lat,
                    rope_interpolation_scale=rope_scale,
                    return_dict=False,
                )[0].float()
                v_pred_5d = _unpack_latents_p1(v_pred_packed, t_lat, h_lat, w_lat)
                v_pred_gen = v_pred_5d[:, :, n_cond_safe:]
                sq_err_accum[start_i:end_i] += (v_pred_gen - v_target_gen).pow(2).mean(dim=1)

        sq_err_tok = sq_err_accum / float(self.n_noise_probes)
        mse_per_hyp = (sq_err_tok * w_tok).mean(dim=(1, 2, 3))
        return mse_per_hyp, sq_err_tok, w_tok

    @staticmethod
    def _paired_t_stat(
        err_a: torch.Tensor, err_b: torch.Tensor, w_tok: torch.Tensor
    ) -> float:
        diff = (err_a - err_b) * w_tok[0]
        n_eff = max(1.0, float(diff.numel()) / 16.0)
        se = float(diff.std(unbiased=False).item()) / math.sqrt(n_eff) + 1e-6
        return float(diff.mean().item()) / se

    @torch.no_grad()
    def evaluate_generative_quest_and_entities(
        self,
        unpacked_latents_5d: torch.Tensor,
        origin_anchor_5d: torch.Tensor | None,
        entity_probe_embeds_list: list[tuple[torch.Tensor, torch.Tensor]],
        ongoing_hyp_embeds: tuple[torch.Tensor, torch.Tensor],
        completed_hyp_embeds: tuple[torch.Tensor, torch.Tensor],
        failed_hyp_embeds: tuple[torch.Tensor, torch.Tensor] | None,
        passive_void_embeds: tuple[torch.Tensor, torch.Tensor],
        rope_scale: tuple[float, float, float],
        total_video_frames: int,
        matchup_tag: str,
        dom_ratio: float,
        gen: torch.Generator,
        init_entity_coherences: list[float] | None = None,
        init_quest_progress: float = 0.0,
        completion_gain: float = 3.2,
        entropy_drain: float = 0.2,
        maneuver_phase: int = 0,
        active_slot_idx: int = 0,
        catalyst_slot_idx: int = -1,
        driver_tag: str = "SELF_WM",
        entity_state_labels: list[str] | None = None,
        init_entity_transitions: list[float] | None = None,
        entity_choice_distributions: list[dict[str, float]] | None = None,
        candidate_branch_specs: list[dict] | None = None,
        candidate_branch_hyp_pairs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        current_stage_idx: int = 0,
        last_velocity_5d: torch.Tensor | None = None,
        n_cond_frames: int | None = None,
        **unused_kwargs,
    ) -> tuple[list[LatentIdentityFrameTelemetry], HighDimBattleContextTensor]:
        _, c_lat, t_lat, h_lat, w_lat = unpacked_latents_5d.shape
        n_ent = max(1, len(entity_probe_embeds_list))

        if n_cond_frames is not None:
            z0_full = unpacked_latents_5d
            n_cond = int(n_cond_frames)
        elif origin_anchor_5d is not None:
            anc_tail = origin_anchor_5d[:, :, -1:].to(
                device=unpacked_latents_5d.device, dtype=unpacked_latents_5d.dtype
            )
            if float((unpacked_latents_5d[:, :, :1] - anc_tail).abs().max().item()) < 1e-4:
                z0_full = unpacked_latents_5d
                n_cond = 1 if t_lat >= 2 else 0
            else:
                z0_full = torch.cat([anc_tail, unpacked_latents_5d], dim=2)
                n_cond = 1
        else:
            z0_full = unpacked_latents_5d
            n_cond = 1 if t_lat >= 2 else 0

        pas_524k = passive_void_embeds[0][0].float()
        ent_deltas_flat = []
        interaction_mat = torch.zeros((n_ent, n_ent), device=self.device)
        for u_i in range(n_ent):
            e_524k = entity_probe_embeds_list[u_i][0][0].float() - pas_524k
            ent_deltas_flat.append(F.normalize(e_524k.reshape(1, -1), p=2, dim=-1))
        for i in range(n_ent):
            for j in range(i + 1, n_ent):
                cos_524k = float(torch.mm(ent_deltas_flat[i], ent_deltas_flat[j].T).item())
                interaction_mat[i, j] = float(np.clip((cos_524k + 0.35) * 80.0, 10.0, 100.0))
                interaction_mat[j, i] = interaction_mat[i, j]

        cat_resonance = 0.65
        if 0 <= catalyst_slot_idx < n_ent and 0 <= active_slot_idx < n_ent and catalyst_slot_idx != active_slot_idx:
            cat_resonance = float(interaction_mat[catalyst_slot_idx, active_slot_idx].item()) / 100.0

        has_multi_branches = (
            candidate_branch_specs is not None
            and candidate_branch_hyp_pairs is not None
            and len(candidate_branch_specs) == len(candidate_branch_hyp_pairs)
            and len(candidate_branch_specs) > 1
        )

        reaction_branch_scores: dict[str, float] = {}
        winning_branch_stage_idx = current_stage_idx
        winning_branch_t_stat = 0.0
        chosen_next_stage_idx = -1

        rf_mse_ong = 0.0
        rf_mse_cmp = 0.0
        eff_t_stat = 0.0

        if self.transformer is not None:
            if has_multi_branches:
                hyp_list = [passive_void_embeds] + list(candidate_branch_hyp_pairs)
                mse_hyps, sq_err_tok, w_tok = self._score_hypotheses_rectified_flow_3d_dit(
                    z0_full_5d=z0_full,
                    n_cond=n_cond,
                    hyp_pairs=hyp_list,
                    rope_scale=rope_scale,
                    gen=gen,
                )
                err_stay = sq_err_tok[0]
                rf_mse_ong = float(mse_hyps[0].item())

                n_br = len(candidate_branch_specs)
                branch_t_vals = [
                    self._paired_t_stat(err_stay, sq_err_tok[1 + b_i], w_tok)
                    for b_i in range(n_br)
                ]

                t_tensor = torch.tensor(branch_t_vals, device=self.device, dtype=torch.float32)
                branch_probs = torch.softmax(t_tensor.clamp(-5.0, 5.0) / 1.0, dim=0)

                for b_i, b_spec in enumerate(candidate_branch_specs):
                    b_tag = str(b_spec.get("driver_tag", f"B{b_i}"))
                    reaction_branch_scores[b_tag] = round(float(branch_probs[b_i].item()) * 100.0, 1)

                best_b_idx = int(torch.argmax(t_tensor).item())
                winning_branch_stage_idx = int(candidate_branch_specs[best_b_idx].get("stage_idx", best_b_idx))
                winning_branch_t_stat = float(branch_t_vals[best_b_idx])
                chosen_next_stage_idx = winning_branch_stage_idx

                cur_b_pos = next(
                    (i for i, s in enumerate(candidate_branch_specs) if int(s.get("stage_idx", i)) == current_stage_idx),
                    0,
                )
                rf_mse_cmp = float(mse_hyps[1 + cur_b_pos].item())
                t_vs_stay = float(branch_t_vals[cur_b_pos])

                other_errs = [sq_err_tok[1 + j] for j in range(n_br) if j != cur_b_pos]
                mean_other_err = torch.stack(other_errs, dim=0).mean(dim=0)
                t_vs_others = self._paired_t_stat(mean_other_err, sq_err_tok[1 + cur_b_pos], w_tok)
                eff_t_stat = 0.50 * t_vs_stay + 0.50 * t_vs_others
            else:
                hyp_list = [ongoing_hyp_embeds, completed_hyp_embeds]
                has_failed = failed_hyp_embeds is not None
                if has_failed:
                    hyp_list.append(failed_hyp_embeds)
                mse_hyps, sq_err_tok, w_tok = self._score_hypotheses_rectified_flow_3d_dit(
                    z0_full_5d=z0_full,
                    n_cond=n_cond,
                    hyp_pairs=hyp_list,
                    rope_scale=rope_scale,
                    gen=gen,
                )
                rf_mse_ong = float(mse_hyps[0].item())
                rf_mse_cmp = float(mse_hyps[1].item())
                t_ong = self._paired_t_stat(sq_err_tok[0], sq_err_tok[1], w_tok)
                if has_failed:
                    t_fail = self._paired_t_stat(sq_err_tok[2], sq_err_tok[1], w_tok)
                    eff_t_stat = 0.50 * t_ong + 0.50 * t_fail
                else:
                    eff_t_stat = t_ong
                reaction_branch_scores[driver_tag] = 100.0
                winning_branch_t_stat = eff_t_stat

        clamped_t = float(np.clip(eff_t_stat, -5.0, 5.0))
        probs_hyp = torch.softmax(torch.tensor([0.0, clamped_t / 1.2], device=self.device), dim=0)
        p_ong_pct = float(probs_hyp[0].item()) * 100.0
        p_cmp_pct = float(probs_hyp[1].item()) * 100.0
        oracle_advantage = (p_cmp_pct - p_ong_pct) / 100.0

        x_curr = float(np.clip(init_quest_progress / 100.0, 0.0, 1.0))
        gain_scale = 0.14 * float(completion_gain)
        if oracle_advantage > 0.06:
            net_step = oracle_advantage * gain_scale
        elif oracle_advantage < -0.06:
            net_step = oracle_advantage * (gain_scale * 0.75)
        else:
            net_step = 0.0

        running_quest_prog = float(np.clip((x_curr + net_step) * 100.0, 0.0, 100.0))

        r_feigenbaum = float(
            np.clip(
                R_EDGE_OF_CHAOS + oracle_advantage * (1.2 / FEIGENBAUM_DELTA),
                2.90,
                3.92,
            )
        )
        if r_feigenbaum < 3.0:
            chaos_regime = "ORDER_ATTRACTOR"
        elif r_feigenbaum < R_EDGE_OF_CHAOS:
            chaos_regime = "PERIOD_DOUBLING"
        elif r_feigenbaum < 3.8284:
            chaos_regime = "EDGE_OF_CHAOS(4.669)"
        else:
            chaos_regime = "P3_ORDER_WINDOW"

        transitions = [100.0] * n_ent
        if 0 <= active_slot_idx < n_ent:
            transitions[active_slot_idx] = round(running_quest_prog, 1)

        labels = (
            list(entity_state_labels)
            if entity_state_labels and len(entity_state_labels) == n_ent
            else [f"e{i}" for i in range(n_ent)]
        )
        choice_dists = (
            list(entity_choice_distributions)
            if entity_choice_distributions and len(entity_choice_distributions) == n_ent
            else [{} for _ in range(n_ent)]
        )

        cur_coh = (
            init_entity_coherences[active_slot_idx]
            if (init_entity_coherences and active_slot_idx < len(init_entity_coherences))
            else 100.0
        )
        sub_coh = float(
            np.clip(cur_coh - entropy_drain + 2.5 * oracle_advantage, 25.0, 100.0)
        )
        coherences_end = [100.0] * n_ent
        if 0 <= active_slot_idx < n_ent:
            coherences_end[active_slot_idx] = round(sub_coh, 1)

        work_done_end = [round(t_val_i, 1) for t_val_i in transitions]
        cat_res_pct = round(cat_resonance * 100.0, 1)

        world_traj_t = z0_full[0, :, -t_lat:].mean(dim=(2, 3)).T.float()
        entity_traj_128d = world_traj_t.unsqueeze(1).expand(t_lat, n_ent, c_lat).contiguous()
        entity_act_128d = (
            last_velocity_5d[0, :, -t_lat:].mean(dim=(2, 3)).T.float().unsqueeze(1).expand(t_lat, n_ent, c_lat).contiguous()
            if last_velocity_5d is not None and last_velocity_5d.shape[2] >= t_lat
            else entity_traj_128d
        )

        phys_explanation = (
            f"3D-DiT MULTI-BRANCH RF-ORACLE [{driver_tag} | sigma={self.probe_sigma:.2f}]: "
            f"MSE stay={rf_mse_ong:.4f} vs cur={rf_mse_cmp:.4f} | t={eff_t_stat:+.2f} | "
            f"win_stg={winning_branch_stage_idx+1}(t={winning_branch_t_stat:+.2f}) | "
            f"P(H+)={p_cmp_pct:.1f}% | dS={running_quest_prog:.1f}%"
        )

        high_dim_ctx = HighDimBattleContextTensor(
            entity_trajectories_128d=entity_traj_128d,
            entity_action_streams_128d=entity_act_128d,
            interaction_matrix_NxN=interaction_mat,
            entity_coherence_end=coherences_end,
            entity_work_done=work_done_end,
            entity_transition_pcts=transitions,
            entity_state_labels=labels,
            entity_choice_distributions=choice_dists,
            reaction_branch_scores=reaction_branch_scores,
            chosen_next_stage_idx=chosen_next_stage_idx,
            winning_branch_stage_idx=winning_branch_stage_idx,
            winning_branch_t_stat=winning_branch_t_stat,
            oracle_advantage=oracle_advantage,
            quest_progress_end=running_quest_prog,
            prob_completed_peak=p_cmp_pct,
            prob_ongoing_mean=p_ong_pct,
            latent_dominance_ratio=dom_ratio,
            feigenbaum_r=r_feigenbaum,
            catalytic_resonance_pct=cat_res_pct,
            chaos_Window_regime=chaos_regime,
            transformer_physics_explanation=phys_explanation,
            prediction_error_mse=rf_mse_cmp,
            rf_t_stat=eff_t_stat,
        )

        out_telemetry: list[LatentIdentityFrameTelemetry] = []
        for f_i in range(total_video_frames):
            t_sec = f_i / 16.0
            out_telemetry.append(
                LatentIdentityFrameTelemetry(
                    frame_idx=f_i,
                    time_sec=round(t_sec, 2),
                    phase_label=f"{driver_tag} | t={eff_t_stat:+.2f} | P(H+)={p_cmp_pct:.0f}%",
                    primary_coherence_pct=sub_coh,
                    quest_progress_pct=round(running_quest_prog, 1),
                    quest_remaining_pct=round(max(0.0, 100.0 - running_quest_prog), 1),
                    prob_completed_pct=round(p_cmp_pct, 1),
                    prob_ongoing_pct=round(p_ong_pct, 1),
                    semantic_flux_pct=round(abs(p_cmp_pct - p_ong_pct), 1),
                    matchup_tag=matchup_tag,
                    feigenbaum_r=r_feigenbaum,
                    catalytic_resonance_pct=cat_res_pct,
                    chaos_regime=chaos_regime,
                    entity_coherences=coherences_end,
                    entity_works=work_done_end,
                    entity_transition_pcts=transitions,
                    entity_state_labels=labels,
                    entity_choice_distributions=choice_dists,
                    reaction_branch_scores=reaction_branch_scores,
                )
            )

        return out_telemetry, high_dim_ctx

```

# generate_wm_maze_dataset.py
```generate_wm_maze_dataset.py
#!/usr/bin/env python3
"""
generate_wm_maze_dataset.py (v3) — Генератор датасета 2D-физики под LTX-Video 32x32 VAE.
Исправления v3:
  1) Постоянная детерминированная скорость (ровно 1.0 клетка за 8 кадров = 1 латент),
     исключающая MSE-размытие и растворение шарика.
  2) Крупный контрастный шарик (rad = 0.40 * cell, больше 1 патча 32x32 VAE) с ярким центром.
  3) 17 кадров (3 латентных кадра: 1 якорь + 2 будущих) — идеальное совпадение с быстрым ctx=1 (910 мс!).
  4) Автоматически сохраняет test_crossroads.png (перекрёсток с открытыми 4 сторонами) для проверки LoRA.
"""

from __future__ import annotations
import argparse
import json
import math
import random
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ACTION_PROMPTS = {
    "up":    "move upward, ball glides up.",
    "down":  "move downward, ball glides down.",
    "left":  "move leftward, ball glides left.",
    "right": "move rightward, ball glides right.",
    "stay":  "hold still, ball motionless.",
}

DIR_VECS = {
    "up": (0.0, -1.0),
    "down": (0.0, 1.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
    "stay": (0.0, 0.0),
}

ALL_DIRS = ("up", "down", "left", "right")

THEMES = [
    # 0: Оригинальный бирюзовый стиль (80% клипов)
    {
        "bg": (12, 8, 6),
        "wall_fill": (150, 118, 12),
        "wall_edge": (235, 200, 35),
        "ball_outer": (255, 235, 30),
        "ball_core": (255, 255, 235),
        "exit": (105, 250, 15),
        "exit_ring": (45, 95, 20),
        "gem": (60, 245, 30),
    },
    # 1: Фиолетовый (для генерализации)
    {
        "bg": (14, 8, 14),
        "wall_fill": (150, 50, 110),
        "wall_edge": (230, 120, 200),
        "ball_outer": (70, 230, 255),
        "ball_core": (240, 255, 255),
        "exit": (80, 255, 160),
        "exit_ring": (30, 100, 60),
        "gem": (90, 255, 220),
    },
]


def generate_maze(dim: int, rng: random.Random) -> tuple[list[list[int]], tuple[int, int]]:
    dim = dim if dim % 2 == 1 else dim + 1
    best_grid = None
    best_exit = (1, 1)
    best_score = -1

    for _ in range(20):
        grid = [[1 for _ in range(dim)] for _ in range(dim)]

        def carve(x: int, y: int):
            grid[y][x] = 0
            dirs = [(0, 1), (0, -1), (1, 0), (-1, 0)]
            rng.shuffle(dirs)
            for dx, dy in dirs:
                nx, ny = x + dx * 2, y + dy * 2
                if 0 < nx < dim - 1 and 0 < ny < dim - 1 and grid[ny][nx] == 1:
                    grid[y + dy][x + dx] = 0
                    carve(nx, ny)

        carve(1, 1)

        q = deque([(1, 1, 0, 0, 0, 0)])
        vis = [[False] * dim for _ in range(dim)]
        vis[1][1] = True
        local_best = (1, 1, 0)
        while q:
            cx, cy, d, pdx, pdy, turns = q.popleft()
            sc = d + turns * 3
            if sc > local_best[2] and (cx, cy) != (1, 1):
                local_best = (cx, cy, sc)
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = cx + dx, cy + dy
                if 0 < nx < dim - 1 and 0 < ny < dim - 1 and not vis[ny][nx] and grid[ny][nx] == 0:
                    vis[ny][nx] = True
                    t_add = 1 if ((pdx != 0 or pdy != 0) and (pdx != dx or pdy != dy)) else 0
                    q.append((nx, ny, d + 1, dx, dy, turns + t_add))

        if local_best[2] > best_score:
            best_score = local_best[2]
            best_grid = grid
            best_exit = (local_best[0], local_best[1])

    best_grid[best_exit[1]][best_exit[0]] = 2
    return best_grid, best_exit


def is_wall_circle(grid: list[list[int]], x: float, y: float, r: float = 0.38) -> bool:
    dim = len(grid)
    for ox in (-r, r):
        for oy in (-r, r):
            ix, iy = int(math.floor(x + ox)), int(math.floor(y + oy))
            if ix < 0 or ix >= dim or iy < 0 or iy >= dim or grid[iy][ix] == 1:
                return True
    return False


def step_ball_physics(
    grid: list[list[int]],
    x: float,
    y: float,
    vx: float,
    vy: float,
    r: float = 0.38,
) -> tuple[float, float]:
    steps = max(1, int(math.ceil(max(abs(vx), abs(vy)) / 0.025)))
    sdx, sdy = vx / steps, vy / steps
    for _ in range(steps):
        if sdx != 0.0 and not is_wall_circle(grid, x + sdx, y, r=r):
            x += sdx
        if sdy != 0.0 and not is_wall_circle(grid, x, y + sdy, r=r):
            y += sdy
    return x, y


def render_maze_bg(
    grid: list[list[int]],
    exit_pos: tuple[int, int],
    gem_pos: tuple[int, int] | None,
    size: int,
    theme: dict,
) -> tuple[np.ndarray, float, int]:
    dim = len(grid)
    pad = max(8, int(size * 0.02))
    cell = (size - 2 * pad) / float(dim)
    img = np.full((size, size, 3), theme["bg"], dtype=np.uint8)

    for gy in range(dim):
        for gx in range(dim):
            if grid[gy][gx] == 1:
                x0 = int(round(pad + gx * cell))
                y0 = int(round(pad + gy * cell))
                x1 = int(round(pad + (gx + 1) * cell))
                y1 = int(round(pad + (gy + 1) * cell))
                cv2.rectangle(img, (x0, y0), (x1, y1), theme["wall_fill"], -1)
                cv2.rectangle(img, (x0, y0), (x1, y1), theme["wall_edge"], 1)

    ex = int(round(pad + (exit_pos[0] + 0.5) * cell))
    ey = int(round(pad + (exit_pos[1] + 0.5) * cell))
    cv2.circle(img, (ex, ey), max(5, int(cell * 0.44)), theme["exit_ring"], -1, cv2.LINE_AA)
    cv2.circle(img, (ex, ey), max(4, int(cell * 0.33)), theme["exit"], -1, cv2.LINE_AA)

    if gem_pos is not None:
        gx_px = int(round(pad + (gem_pos[0] + 0.5) * cell))
        gy_px = int(round(pad + (gem_pos[1] + 0.5) * cell))
        gr = max(4, int(cell * 0.22))
        pts = np.array(
            [[gx_px, gy_px - gr], [gx_px + gr, gy_px], [gx_px, gy_px + gr], [gx_px - gr, gy_px]],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], theme["gem"], cv2.LINE_AA)

    return img, cell, pad


def draw_ball_overlay(
    bg_img: np.ndarray,
    bx: float,
    by: float,
    cell: float,
    pad: int,
    theme: dict,
    reached_exit: bool,
) -> np.ndarray:
    frame = bg_img.copy()
    cx = int(round(pad + bx * cell))
    cy = int(round(pad + by * cell))
    rad = max(6, int(cell * 0.40))
    core_rad = max(3, int(cell * 0.20))

    outer_col = (180, 255, 210) if reached_exit else theme["ball_outer"]
    cv2.circle(frame, (cx, cy), rad, outer_col, -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), core_rad, theme["ball_core"], -1, cv2.LINE_AA)
    return frame


def save_test_crossroads_png(out_path: Path, size: int):
    # Чистый 9x9 лабиринт с открытым 4-сторонним перекрёстком в центре (4,4) для честного теста всех 4 направлений!
    grid = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 1, 2, 1],
        [1, 0, 1, 1, 0, 1, 1, 0, 1],
        [1, 0, 1, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 0, 0, 0, 1, 0, 1],
        [1, 0, 0, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
    ]
    bg, cell, pad = render_maze_bg(grid, (7, 1), (1, 7), size, THEMES[0])
    img = draw_ball_overlay(bg, 4.5, 4.5, cell, pad, THEMES[0], reached_exit=False)
    cv2.imwrite(str(out_path), img)


def main():
    parser = argparse.ArgumentParser(description="Generate Crisp Deterministic-Speed 2D Maze Dataset (v3)")
    parser.add_argument("--out-dir", type=str, default="dataset_wm_maze_v3")
    parser.add_argument("--num-clips", type=int, default=800)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--num-frames", type=int, default=17, help="17 кадров = 3 латента (идеально для ctx=1)")
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    vid_dir = out_root / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Сохраняем эталонный тестовый перекрёсток (для auto-verify после обучения И для --init-image!)
    save_test_crossroads_png(out_root / "test_crossroads.png", args.size)

    # Строгий баланс: по 22% на UP/DOWN/LEFT/RIGHT, 12% на STAY
    actions_schedule = []
    for i in range(args.num_clips):
        if i % 9 == 8:
            actions_schedule.append("stay")
        else:
            actions_schedule.append(ALL_DIRS[i % 4])
    rng.shuffle(actions_schedule)

    # СТРОГО ПОСТОЯННАЯ СКОРОСТЬ (1.0 клетка за 8 кадров = 0.125 клетки/кадр -> ноль MSE-размытия!)
    FIXED_SPEED = 0.125

    meta_rows = []
    for clip_i, action in enumerate(actions_schedule):
        dim = rng.choice([7, 9, 9, 9, 11])
        grid, exit_pos = generate_maze(dim, rng)
        open_cells = [
            (x, y) for y in range(dim) for x in range(dim)
            if grid[y][x] == 0 and (x, y) != exit_pos
        ]
        gem_pos = rng.choice(open_cells) if (open_cells and rng.random() < 0.70) else None
        theme = THEMES[0] if rng.random() < 0.80 else THEMES[1]
        bg_img, cell, pad = render_maze_bg(grid, exit_pos, gem_pos, args.size, theme)

        if action == "stay":
            sx, sy = rng.choice(open_cells)
        else:
            dx_a, dy_a = DIR_VECS[action]
            free_cands = [
                (cx, cy) for (cx, cy) in open_cells
                if grid[cy + int(dy_a)][cx + int(dx_a)] != 1
            ]
            blocked_cands = [
                (cx, cy) for (cx, cy) in open_cells
                if grid[cy + int(dy_a)][cx + int(dx_a)] == 1
            ]
            # 82% — чёткое движение по открытому коридору, 18% — упор в стену
            if rng.random() < 0.18 and blocked_cands:
                sx, sy = rng.choice(blocked_cands)
            else:
                sx, sy = rng.choice(free_cands or open_cells)

        bx, by = sx + 0.5, sy + 0.5
        adx, ady = DIR_VECS[action]

        mp4_rel = f"videos/clip_{clip_i:05d}.mp4"
        vw = cv2.VideoWriter(
            str(out_root / mp4_rel),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(args.fps),
            (args.size, args.size),
        )

        for f_i in range(args.num_frames):
            if f_i > 0 and action != "stay":
                bx, by = step_ball_physics(grid, bx, by, adx * FIXED_SPEED, ady * FIXED_SPEED)
            reached = (int(bx) == exit_pos[0] and int(by) == exit_pos[1])
            frame_bgr = draw_ball_overlay(bg_img, bx, by, cell, pad, theme, reached)
            vw.write(frame_bgr)

        vw.release()
        meta_rows.append(
            {
                "video": mp4_rel,
                "action": action,
                "prompt": ACTION_PROMPTS[action],
                "dim": dim,
                "size": args.size,
                "num_frames": args.num_frames,
            }
        )

    with open(out_root / "metadata.jsonl", "w", encoding="utf-8") as f:
        for row in meta_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✅ [v3] Сгенерировано {len(meta_rows)} клипов + {out_root / 'test_crossroads.png'}")


if __name__ == "__main__":
    main()

```

# neuro_deterministic_reproducer.py
```neuro_deterministic_reproducer.py
#!/usr/bin/env python3
"""
===================================================================================
NEUROCANVAS: 100% PURE WORKING MEMORY (STOCHASTIC = 0.0) REPRODUCER
===================================================================================
Доказывает сразу ДВА фундаментальных свойства чистого амодального движка при stochastic=0.0:
1) 100% ПОВТОРЯЕМОСТЬ ПРИ STOCHASTIC = 0.0: Прогон #1 и Прогон #2 на одном и том же ЭЭГ
   дают побитово идентичные SHA-256 для Видео и Аудио.
2) 100% УПРАВЛЕНИЕ САМОЙ РАБОЧЕЙ ПАМЯТЬЮ [5 регионов × 5 ритмов × 32 × 120]:
   При подаче другого фазового паттерна ЭЭГ (при ТОМ ЖЕ САМОМ лоре и даже при
   ПУСТОМ лоре!) генерируются совершенно другие Видео и Аудио!
===================================================================================
"""

from __future__ import annotations
import os
import wave
import hashlib
import argparse
import math
from multiprocessing.connection import Client
import numpy as np
import torch
import cv2

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from neuro_heterarchy_core import DEVICE
from neuro_genesis_engine import UniversalSemanticSpace, SelfSufficientHeterarchyRouter
from music_genesis_engine import UniversalMusicSemanticSpace
from neuro_amodal_engine import SharedAmodalCognitiveEngine, BUF_SIZE
from neuro_heterarchy_diffusion import (
    map_working_memory_to_visual_field_gpu,
    apply_color_surgery_and_blend_gpu,
)
from neuro_heterarchy_musicgen import map_working_memory_to_music_field_gpu

SAMPLE_RATE = 32000


def extract_eeg_window_256(eeg_samples: np.ndarray, step_i: int) -> torch.Tensor:
    n_total = eeg_samples.shape[0]
    start_idx = (step_i * 50) % n_total
    indices = (np.arange(BUF_SIZE) + start_idx) % n_total
    win_np = eeg_samples[indices].T  # [16, 256]
    return torch.from_numpy(win_np.copy()).to(DEVICE, dtype=torch.float32)


def run_pass_on_eeg(eeg_samples_Nx16: np.ndarray, run_label: str,
                    vision_sem: UniversalSemanticSpace,
                    music_sem: UniversalMusicSemanticSpace,
                    brain_conn, music_conn,
                    num_steps: int = 8) -> tuple[str, str]:
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    router = SelfSufficientHeterarchyRouter("User1:AFz=0")
    amodal_engine = SharedAmodalCognitiveEngine(router=router, gamma_max=100.0)

    music_conn.send({'cmd': 'flush'})
    music_conn.recv()

    video_hasher = hashlib.sha256()
    audio_hasher = hashlib.sha256()

    canvas_rgb = np.zeros((288, 384, 3), dtype=np.uint8)
    prev_gpu_frame = None
    all_pcm = []

    out_mp4 = f"stoch0_{run_label}.mp4"
    out_wav = f"stoch0_{run_label}.wav"
    vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*'mp4v'), 5.0, (384, 288))

    try:
        with torch.no_grad():
            for step_i in range(num_steps):
                win_gpu = extract_eeg_window_256(eeg_samples_Nx16, step_i)
                bus = amodal_engine.step_from_raw_eeg_gpu(win_gpu, dt=0.20, sps=250.0)

                cond_77, wm_5x5x32x120, dyn_str, _ = map_working_memory_to_visual_field_gpu(
                    bus, vision_sem, strength_low=0.50, burst_strength=0.85, need_ui_telemetry=False
                )
                brain_conn.send({
                    'cmd': 'generate',
                    'image_np': canvas_rgb,
                    'prompt_embeds': cond_77.unsqueeze(0).cpu().numpy(),
                    'wm_5x5x32x120': wm_5x5x32x120.cpu().numpy(),
                    'strength': dyn_str,
                    'num_inference_steps': 2,
                    'guidance_scale': 1.0,
                    'use_taesd': True,
                    'stochastic': 0.0
                })
                resp_img = brain_conn.recv()
                if resp_img.shape[:2] != (288, 384):
                    resp_img = cv2.resize(resp_img, (384, 288))
                canvas_rgb, prev_gpu_frame = apply_color_surgery_and_blend_gpu(resp_img, prev_gpu_frame, True, 0.18)

                video_hasher.update(canvas_rgb.tobytes())
                vw.write(cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR))

                cond_64, wm_mus, _, _, _, _, _, _ = map_working_memory_to_music_field_gpu(
                    bus, music_sem,
                    target_block=0.40, target_context=1.20,
                    base_temp=1.0, base_top_k=250, cfg_coef=1.0,
                    strength_low=0.25, strength_high=0.80, need_ui_telemetry=False
                )
                music_conn.send({
                    'cmd': 'generate_step',
                    't5_embeds': cond_64.cpu().numpy(),
                    'wm_5x5x32x120': wm_mus.cpu().numpy(),
                    'block_sec': 0.40,
                    'context_sec': 1.20,
                    'target_buffer_count': 2,
                    'temp': 1.0,
                    'top_k': 250,
                    'cfg_coef': 1.0,
                    'safety_factor': 1.0,
                    'queue_sec': 0.40,
                    'queue_chunks': 1,
                    'is_reset': (step_i == 0),
                    'stochastic': 0.0,
                })
                resp_mus = music_conn.recv()
                pcm = resp_mus['pcm']
                audio_hasher.update(pcm.tobytes())
                all_pcm.append(pcm)
    finally:
        amodal_engine.stop()
        vw.release()

    full_pcm = np.concatenate(all_pcm)
    pcm16 = (np.clip(full_pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(out_wav, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())

    return video_hasher.hexdigest(), audio_hasher.hexdigest()


def build_synthetic_eeg(phase_dir: float = 1.0) -> np.ndarray:
    t = np.linspace(0, 8.0, 2000, dtype=np.float32)[:, None]
    ch = np.arange(16, dtype=np.float32)[None, :] * phase_dir
    return (
        18.0 * np.sin(2.0 * np.pi * 1.8 * t + ch * 0.25) +
        25.0 * np.sin(2.0 * np.pi * 6.0 * t + ch * 0.35) +
        14.0 * np.cos(2.0 * np.pi * 20.0 * t - ch * 0.45) +
        12.0 * np.cos(2.0 * np.pi * 45.0 * t - ch * 0.55) +
        9.0  * np.sin(2.0 * np.pi * 89.5 * t + ch * 0.80)
    ).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="100% Pure Working Memory (Stochastic=0.0) Verifier")
    parser.add_argument("--eeg", type=str, default=None, help="Путь к eeg_raw.npz")
    parser.add_argument("--steps", type=int, default=8, help="Число шагов проверки")
    args = parser.parse_args()

    eeg_a = None
    if args.eeg and os.path.exists(args.eeg):
        try:
            raw = np.load(args.eeg)
            arr = raw["data"].astype(np.float32)
            if arr.ndim == 2 and arr.shape[0] > 0:
                eeg_a = arr if arr.shape[1] == 16 else arr.T
                print(f"📂 Загружен реальный массив ЭЭГ: {args.eeg} ({eeg_a.shape})")
        except Exception:
            pass

    if eeg_a is None or eeg_a.shape[0] == 0:
        eeg_a = build_synthetic_eeg(phase_dir=+1.0)
        print(f"🧪 Создан эталонный массив ЭЭГ A: {eeg_a.shape}")

    if eeg_a.shape[0] < BUF_SIZE:
        reps = int(math.ceil(BUF_SIZE / max(1, eeg_a.shape[0]))) + 1
        eeg_a = np.tile(eeg_a, (reps, 1))

    eeg_b = eeg_a[:, ::-1].copy() * (-1.0)

    brain_conn = Client(('localhost', 6000), authkey=b'brain')
    brain_conn.send({'cmd': 'init_mode', 'mode': 'lcm', 'use_taesd': True, 'stochastic': 0.0})
    brain_conn.recv()

    music_conn = Client(('localhost', 6005), authkey=b'music')
    music_conn.send({'cmd': 'init_lore', 'prompts': ['psytrance hypnotic bass']})
    m_resp = music_conn.recv()

    vision_sem = UniversalSemanticSpace(concepts_cli="blue glowing plasma flame")
    music_sem = UniversalMusicSemanticSpace(
        words=['psytrance hypnotic bass'],
        c_bases=m_resp['c_bases'],
        proj_120_to_768=m_resp['proj_120_to_768'],
        empty_embed=m_resp.get('empty_embed'),
        global_svd_bases=m_resp.get('global_svd_bases')
    )

    print("\n▶️ Прогон #1 (ЭЭГ A, stochastic=0.0)...")
    v_a1, m_a1 = run_pass_on_eeg(eeg_a, "eegA_run1", vision_sem, music_sem, brain_conn, music_conn, args.steps)
    print(f"   🎬 Видео SHA-256 (A1): {v_a1}")
    print(f"   🎵 Аудио SHA-256 (A1): {m_a1}")

    print("\n▶️ Прогон #2 (ТОТ ЖЕ САМЫЙ ЭЭГ A, stochastic=0.0)...")
    v_a2, m_a2 = run_pass_on_eeg(eeg_a, "eegA_run2", vision_sem, music_sem, brain_conn, music_conn, args.steps)
    print(f"   🎬 Видео SHA-256 (A2): {v_a2}")
    print(f"   🎵 Аудио SHA-256 (A2): {m_a2}")

    print("\n▶️ Прогон #3 (ДРУГАЯ ФАЗОВАЯ СТРУКТУРА ЭЭГ B при том же лоре, stochastic=0.0)...")
    v_b1, m_b1 = run_pass_on_eeg(eeg_b, "eegB_run1", vision_sem, music_sem, brain_conn, music_conn, args.steps)
    print(f"   🎬 Видео SHA-256 (B1): {v_b1}")
    print(f"   🎵 Аудио SHA-256 (B1): {m_b1}")

    print("\n" + "=" * 80)
    repro_ok = (v_a1 == v_a2) and (m_a1 == m_a2)
    wm_drive_ok = (v_a1 != v_b1) and (m_a1 != m_b1)
    if repro_ok and wm_drive_ok:
        print("✅ 1. 100% ПОВТОРЯЕМОСТЬ ПРИ STOCHASTIC=0.0: A1 == A2 (Один и тот же ЭЭГ дает побитово идентичный выход!)")
        print("✅ 2. 100% УПРАВЛЕНИЕ РАБОЧЕЙ ПАМЯТЬЮ [5x5x32x120]: A1 != B1 (Смена фаз ЭЭГ меняет и Видео, и Аудио!)")
    else:
        print(f"⚠️ Статус проверки: Reproducibility={repro_ok}, WM_Sensitivity={wm_drive_ok}")
    print("=" * 80)


if __name__ == "__main__":
    main()

```

# run_local_diffusion_docker_compose.sh
```run_local_diffusion_docker_compose.sh
#!/bin/bash
source venv/bin/activate
export all_proxy=""

docker compose -f docker-compose.diffusion.yml up

```

# neuro_build_push_diffusion.sh
```neuro_build_push_diffusion.sh
# 1. Авторизация в Docker Hub (если не логинились ранее)
docker login

# 2. Сборка с BuildKit (сборка займёт несколько минут из-за компиляции wheels)
DOCKER_BUILDKIT=1 docker build \
    -f Dockerfile.diffusion \
    -t neuroidss/neuro_heterarchy_diffusion:latest .

# 3. Пуш единого образа в реестр
docker push neuroidss/neuro_heterarchy_diffusion:latest


# ── Diffusion (Python 3.10, оригинальный) ──────────────────────
#docker push neuroidss/neuro_heterarchy_diffusion:latest

# ── MusicGen (Python 3.9) ──────────────────────────────────────
#docker push neuroidss/neuro_heterarchy_musicgen:latest

```

# static/app.js
```static/app.js
const SERVICE_UUID   = "4fafc201-1fb5-459e-8fcc-c5c9c331914b";
const DATA_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8";
const CMD_CHAR_UUID  = "c0de0001-36e1-4688-b7f5-ea07361b26a8";
const BATCH_SIZE     = 15;
const RAW_SAT_LIMIT  = 8300000;
const AUDIO_SR       = 32000;

const GAMEPAD_CHANNEL_OPTIONS = [
    "NONE",
    "LS_UP", "LS_DOWN", "LS_LEFT", "LS_RIGHT",
    "RS_UP", "RS_DOWN", "RS_LEFT", "RS_RIGHT",
    "LT", "RT", "LB", "RB",
    "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT",
    "BTN_A", "BTN_B", "BTN_X", "BTN_Y",
    "L3", "R3", "BACK", "START"
];

const AGENT_BINDING_OPTIONS = [
    { val: "eeg:FCz", label: "🧠 EEG: FCz (Действия)" },
    { val: "eeg:AFz", label: "🧠 EEG: AFz (Макро)" },
    { val: "eeg:F3",  label: "🧠 EEG: F3 (Форма)" },
    { val: "eeg:F4",  label: "🧠 EEG: F4 (Стиль)" },
    { val: "eeg:Fpz", label: "🧠 EEG: Fpz (Контекст)" },
    { val: "npc:FCz", label: "🤖 NPC/Monty: FCz" },
    { val: "npc:AFz", label: "🤖 NPC/Monty: AFz" },
    { val: "npc:F3",  label: "🤖 NPC/Monty: F3" },
    { val: "npc:F4",  label: "🤖 NPC/Monty: F4" },
    { val: "npc:Fpz", label: "🤖 NPC/Monty: Fpz" },
    { val: "gamepad", label: "🎮 Только Геймпад" },
    { val: "off",     label: "🚫 ВЫКЛ (Не шлёт концепты)" }
];

function calcUvScale(gain) {
    return (1.2 / parseFloat(gain) / 8388607.0) * 1e6;
}

let activeDevices = [];
let isAudioPlaying = false;
let audioCtx = null;
let audioAbortCtrl = null;
const myClientId = "client_" + Math.random().toString(36).substring(2, 9);
let isProbeMode = false;

let videoStreamAbortCtrl = null;
let latestJpegBytes = null;
let latestFrameSeq = 0;
let renderedFrameSeq = 0;
let isImgDecoding = false;
let currentBlobUrl = null;
let clientRenderCount = 0;
let clientScreenFps = 0.0;
let clientDroppedFrames = 0;

let cachedVideoSections = {
    FPZ: [], AFZ: [], F3: [], F4: [], FCZ: [], NEGATIVE: []
};
let cachedAgents = [];
let selectedAgentSlotId = "e0";
let isSharedFlatLore = false;
let cachedActiveConceptIdx = { Fpz: 0, AFz: 0, F3: 0, F4: 0, FCz: 0 };
let cachedActiveConceptIndices = { Fpz: [0], AFz: [0], F3: [0], F4: [0], FCz: [0] };
let cachedRegionChoiceProbs = { Fpz: [], AFz: [], F3: [], F4: [], FCz: [] };
let cachedConceptBindings = {
    FCZ: ["LS_UP", "LS_DOWN", "LS_LEFT", "LS_RIGHT", "BTN_A", "BTN_B"],
    AFZ: ["RS_UP", "RS_DOWN", "RS_LEFT", "RS_RIGHT", "BTN_X", "BTN_Y"],
    F3:  ["DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT", "LB", "RB"],
    F4:  ["BTN_A", "BTN_B", "BTN_X", "BTN_Y", "LT", "RT"],
    FPZ: ["LT", "RT", "START", "BACK"]
};

let eegWmGainVal = 1.0;
let gamepadWmMixVal = 1.0;
let learningBindTarget = null;
let keyboardVirtualChannels = {};
let lastSentGamepadJson = "";

const dom = {
    diffModel: document.getElementById('diffModel'),
    musicModel: document.getElementById('musicModel'),

    videoStreamImg: document.getElementById('videoStreamImg'),
    canvasBox: document.getElementById('canvasBox'),
    fsToggleBtn: document.getElementById('fsToggleBtn'),
    probeModeToggle: document.getElementById('probeModeToggle'),
    btnConnectBle: document.getElementById('btnConnectBle'),
    deviceList: document.getElementById('deviceList'),
    noDevicesMsg: document.getElementById('noDevicesMsg'),

    montyModeSelect: document.getElementById('montyModeSelect'),
    ladderStageSelect: document.getElementById('ladderStageSelect'),
    montyStatusBar: document.getElementById('montyStatusBar'),

    videoLagStatus: document.getElementById('videoLagStatus'),
    videoLoreSelect: document.getElementById('videoLoreSelect'),
    btnVideoResetGenesis: document.getElementById('btnVideoResetGenesis'),
    videoPreset: document.getElementById('videoPreset'),
    vHudMode: document.getElementById('vHudMode'),
    afzStageTxt: document.getElementById('afzStageTxt'),
    afzStageBar: document.getElementById('afzStageBar'),
    fpzPsiTxt: document.getElementById('fpzPsiTxt'),
    fpzPsiBar: document.getElementById('fpzPsiBar'),
    vStochastic: document.getElementById('vStochastic'),
    vStochVal: document.getElementById('vStochVal'),
    vUnassignedStochastic: document.getElementById('vUnassignedStochastic'),
    vUnassStochVal: document.getElementById('vUnassStochVal'),
    vWmRadius: document.getElementById('vWmRadius'),
    vWmRadiusVal: document.getElementById('vWmRadiusVal'),
    vBoxFpz: document.getElementById('vBoxFpz'),
    vBoxAfz: document.getElementById('vBoxAfz'),
    vBoxF3: document.getElementById('vBoxF3'),
    vBoxF4: document.getElementById('vBoxF4'),
    vBoxFcz: document.getElementById('vBoxFcz'),
    vGainFpz: document.getElementById('vGainFpz'),
    vGainAfz: document.getElementById('vGainAfz'),
    vGainF3: document.getElementById('vGainF3'),
    vGainF4: document.getElementById('vGainF4'),
    vGainFcz: document.getElementById('vGainFcz'),
    vAutoBoost: document.getElementById('vAutoBoost'),
    vActiveUserGain: document.getElementById('vActiveUserGain'),
    vInactiveBaseGain: document.getElementById('vInactiveBaseGain'),
    videoRegionSelect: document.getElementById('videoRegionSelect'),
    videoRegionConceptList: document.getElementById('videoRegionConceptList'),
    newVideoRegionInput: document.getElementById('newVideoRegionInput'),
    btnAddVideoConcept: document.getElementById('btnAddVideoConcept'),
    vStepLatents: document.getElementById('vStepLatents'),
    vContextLatents: document.getElementById('vContextLatents'),
    vNumFrames: document.getElementById('vNumFrames'),
    vContextRing: document.getElementById('vContextRing'),
    vGeodesicLock: document.getElementById('vGeodesicLock'),
    vSteps: document.getElementById('vSteps'),
    vCfgScale: document.getElementById('vCfgScale'),
    vCrossBleed: document.getElementById('vCrossBleed'),
    vCascadeRate: document.getElementById('vCascadeRate'),
    vPsiThresh: document.getElementById('vPsiThresh'),

    diffLagStatus: document.getElementById('diffLagStatus'),
    visionConceptList: document.getElementById('visionConceptList'),
    newVisionInput: document.getElementById('newVisionInput'),
    btnAddVision: document.getElementById('btnAddVision'),
    diffPreset: document.getElementById('diffPreset'),
    diffStochastic: document.getElementById('diffStochastic'),
    diffStochVal: document.getElementById('diffStochVal'),
    diffUnassignedStochastic: document.getElementById('diffUnassignedStochastic'),
    diffUnassStochVal: document.getElementById('diffUnassStochVal'),
    diffWmRadius: document.getElementById('diffWmRadius'),
    diffWmRadiusVal: document.getElementById('diffWmRadiusVal'),
    diffResolution: document.getElementById('diffResolution'),
    diffTaesd: document.getElementById('diffTaesd'),
    diffSteps: document.getElementById('diffSteps'),
    diffCfg: document.getElementById('diffCfg'),
    diffStrLow: document.getElementById('diffStrLow'),
    diffStrHigh: document.getElementById('diffStrHigh'),
    diffWorldContext: document.getElementById('diffWorldContext'),
    diffEmaSmooth: document.getElementById('diffEmaSmooth'),

    btnAudio: document.getElementById('btnAudio'),
    neuroAudio: document.getElementById('neuroAudio'),
    musicLagStatus: document.getElementById('musicLagStatus'),
    musicConceptList: document.getElementById('musicConceptList'),
    newMusicInput: document.getElementById('newMusicInput'),
    btnAddMusic: document.getElementById('btnAddMusic'),
    musicPreset: document.getElementById('musicPreset'),
    mStochastic: document.getElementById('mStochastic'),
    mStochVal: document.getElementById('mStochVal'),
    mUnassignedStochastic: document.getElementById('mUnassignedStochastic'),
    mUnassStochVal: document.getElementById('mUnassStochVal'),
    mWmRadius: document.getElementById('mWmRadius'),
    mWmRadiusVal: document.getElementById('mWmRadiusVal'),
    mStrLow: document.getElementById('mStrLow'),
    mStrHigh: document.getElementById('mStrHigh'),
    mEmaSmooth: document.getElementById('mEmaSmooth'),
    mBlock: document.getElementById('mBlock'),
    mContext: document.getElementById('mContext'),
    mBuffer: document.getElementById('mBuffer'),
    mTemp: document.getElementById('mTemp'),
    mTopK: document.getElementById('mTopK'),
    mCfg: document.getElementById('mCfg'),

    btnRecStart: document.getElementById('btnRecStart'),
    btnRecStop: document.getElementById('btnRecStop'),
    recStatusText: document.getElementById('recStatusText'),
    recBadge: document.getElementById('recBadge'),

    deviceCardTemplate: document.getElementById('deviceCardTemplate'),
    conceptChipTemplate: document.getElementById('conceptChipTemplate')
};

let domEegGainSlider = null;
let domEegGainTxt = null;
let domGpMixSlider = null;
let domGpMixTxt = null;
let domGpStatusTxt = null;

function mountGradualWmMixerUI() {
    const anchor = document.getElementById('agentManagerHeader') || dom.videoRegionSelect;
    if (!anchor || document.getElementById('gradualWmMixerBox')) return;
    const box = document.createElement('div');
    box.id = 'gradualWmMixerBox';
    box.style.cssText = 'background:#111c30; border:1px solid #38bdf8; border-radius:6px; padding:8px; margin-top:8px;';

    box.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
            <span style="font-size:11px; font-weight:bold; color:#00ffc8;">🎛️ Градуальный Микшер Рабочей Памяти (EEG × Gamepad Agent)</span>
            <span id="gpLiveBadge" style="font-size:10px; color:#fbbf24;">Геймпад: Ожидание / Клавиатура WASD</span>
        </div>
        <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:4px; margin-bottom:6px;">
            <button type="button" class="btn btn-blue" id="btnModePureEeg" style="padding:4px; font-size:10px;">🧠 100% ЭЭГ (Без Геймпада)</button>
            <button type="button" class="btn btn-green" id="btnModeSharedWm" style="padding:4px; font-size:10px;">⚡ АВТО-МИКС (ЭЭГ + Геймпад)</button>
            <button type="button" class="btn btn-gray" id="btnModePureGp" style="padding:4px; font-size:10px;">🎮 ТОЛЬКО ГЕЙМПАД (ЭЭГ=0)</button>
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px;">
            <div>
                <label style="margin:0;">🧠 Вклад ЭЭГ / Фона в WM: <b id="eegWmGainTxt" style="color:#00ffc8;">1.00</b></label>
                <input type="range" id="eegWmGainSlider" min="0" max="1" step="0.05" value="1.00">
            </div>
            <div>
                <label style="margin:0;">🎮 Вклад Геймпада в WM (0=ВЫКЛ): <b id="gpWmMixTxt" style="color:#fbbf24;">1.00</b></label>
                <input type="range" id="gpWmMixSlider" min="0" max="1" step="0.05" value="1.00">
            </div>
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center; margin-top:4px;">
            <span style="font-size:9px; color:#94a3b8;">💡 Нажмите <b>🎯</b> на концепте и отклоните стик/кнопку геймпада</span>
            <button type="button" class="btn btn-red" id="btnClearRegionConcepts" style="width:auto; padding:3px 8px; font-size:9px;">🧹 Очистить пул (Пустой промпт)</button>
        </div>
    `;
    anchor.parentNode.insertBefore(box, anchor);

    domEegGainSlider = document.getElementById('eegWmGainSlider');
    domEegGainTxt = document.getElementById('eegWmGainTxt');
    domGpMixSlider = document.getElementById('gpWmMixSlider');
    domGpMixTxt = document.getElementById('gpWmMixTxt');
    domGpStatusTxt = document.getElementById('gpLiveBadge');

    domEegGainSlider.addEventListener('input', () => {
        eegWmGainVal = parseFloat(domEegGainSlider.value) || 0.0;
        domEegGainTxt.textContent = eegWmGainVal.toFixed(2);
        sendGamepadAndMixerState(true);
    });
    domGpMixSlider.addEventListener('input', () => {
        gamepadWmMixVal = parseFloat(domGpMixSlider.value) || 0.0;
        domGpMixTxt.textContent = gamepadWmMixVal.toFixed(2);
        sendGamepadAndMixerState(true);
    });

    document.getElementById('btnModePureEeg').addEventListener('click', () => {
        eegWmGainVal = 1.0;
        gamepadWmMixVal = 0.0;
        domEegGainSlider.value = 1.0;
        domGpMixSlider.value = 0.0;
        domEegGainTxt.textContent = "1.00";
        domGpMixTxt.textContent = "0.00";
        sendGamepadAndMixerState(true);
    });
    document.getElementById('btnModeSharedWm').addEventListener('click', () => {
        eegWmGainVal = 1.0;
        gamepadWmMixVal = 1.0;
        domEegGainSlider.value = 1.0;
        domGpMixSlider.value = 1.0;
        domEegGainTxt.textContent = "1.00";
        domGpMixTxt.textContent = "1.00";
        sendGamepadAndMixerState(true);
    });
    document.getElementById('btnModePureGp').addEventListener('click', () => {
        eegWmGainVal = 0.0;
        gamepadWmMixVal = 1.0;
        domEegGainSlider.value = 0.0;
        domGpMixSlider.value = 1.0;
        domEegGainTxt.textContent = "0.00";
        domGpMixTxt.textContent = "1.00";
        sendGamepadAndMixerState(true);
    });
    document.getElementById('btnClearRegionConcepts').addEventListener('click', async () => {
        const chkAll = document.getElementById('chkApplyAllAgents');
        const applyAll = chkAll ? chkAll.checked : isSharedFlatLore;
        await fetch('/api/video/agent_concepts', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                slot_id: selectedAgentSlotId,
                action: 'clear',
                apply_all: applyAll
            })
        });
    });
}

function pollGamepadChannels24() {
    const ch = { ...keyboardVirtualChannels };
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    const gp = Array.from(pads).find(p => p && p.connected);
    if (gp) {
        const dz = 0.12;
        const ax0 = gp.axes[0] || 0;
        const ax1 = gp.axes[1] || 0;
        const ax2 = gp.axes[2] || 0;
        const ax3 = gp.axes[3] || 0;

        if (ax1 < -dz) ch.LS_UP    = Math.max(ch.LS_UP || 0, Math.min(1, (-ax1 - dz) / (1 - dz)));
        if (ax1 >  dz) ch.LS_DOWN  = Math.max(ch.LS_DOWN || 0, Math.min(1, (ax1 - dz) / (1 - dz)));
        if (ax0 < -dz) ch.LS_LEFT  = Math.max(ch.LS_LEFT || 0, Math.min(1, (-ax0 - dz) / (1 - dz)));
        if (ax0 >  dz) ch.LS_RIGHT = Math.max(ch.LS_RIGHT || 0, Math.min(1, (ax0 - dz) / (1 - dz)));

        if (ax3 < -dz) ch.RS_UP    = Math.max(ch.RS_UP || 0, Math.min(1, (-ax3 - dz) / (1 - dz)));
        if (ax3 >  dz) ch.RS_DOWN  = Math.max(ch.RS_DOWN || 0, Math.min(1, (ax3 - dz) / (1 - dz)));
        if (ax2 < -dz) ch.RS_LEFT  = Math.max(ch.RS_LEFT || 0, Math.min(1, (-ax2 - dz) / (1 - dz)));
        if (ax2 >  dz) ch.RS_RIGHT = Math.max(ch.RS_RIGHT || 0, Math.min(1, (ax2 - dz) / (1 - dz)));

        const bVal = (i) => (gp.buttons[i] ? gp.buttons[i].value : 0);
        if (bVal(0) > 0.1)  ch.BTN_A      = Math.max(ch.BTN_A || 0, bVal(0));
        if (bVal(1) > 0.1)  ch.BTN_B      = Math.max(ch.BTN_B || 0, bVal(1));
        if (bVal(2) > 0.1)  ch.BTN_X      = Math.max(ch.BTN_X || 0, bVal(2));
        if (bVal(3) > 0.1)  ch.BTN_Y      = Math.max(ch.BTN_Y || 0, bVal(3));
        if (bVal(4) > 0.1)  ch.LB         = Math.max(ch.LB || 0, bVal(4));
        if (bVal(5) > 0.1)  ch.RB         = Math.max(ch.RB || 0, bVal(5));
        if (bVal(6) > 0.08) ch.LT         = Math.max(ch.LT || 0, bVal(6));
        if (bVal(7) > 0.08) ch.RT         = Math.max(ch.RT || 0, bVal(7));
        if (bVal(8) > 0.1)  ch.BACK       = Math.max(ch.BACK || 0, bVal(8));
        if (bVal(9) > 0.1)  ch.START      = Math.max(ch.START || 0, bVal(9));
        if (bVal(10) > 0.1) ch.L3         = Math.max(ch.L3 || 0, bVal(10));
        if (bVal(11) > 0.1) ch.R3         = Math.max(ch.R3 || 0, bVal(11));
        if (bVal(12) > 0.1) ch.DPAD_UP    = Math.max(ch.DPAD_UP || 0, bVal(12));
        if (bVal(13) > 0.1) ch.DPAD_DOWN  = Math.max(ch.DPAD_DOWN || 0, bVal(13));
        if (bVal(14) > 0.1) ch.DPAD_LEFT  = Math.max(ch.DPAD_LEFT || 0, bVal(14));
        if (bVal(15) > 0.1) ch.DPAD_RIGHT = Math.max(ch.DPAD_RIGHT || 0, bVal(15));
    }

    if (learningBindTarget) {
        const pressedKeys = Object.entries(ch)
            .filter(([_, v]) => v > 0.55)
            .map(([k, _]) => k);
        if (pressedKeys.length > 0) {
            const comboBind = pressedKeys.slice(0, 2).join("+");
            const { regKey, idx } = learningBindTarget;
            if (!cachedConceptBindings[regKey]) cachedConceptBindings[regKey] = [];
            cachedConceptBindings[regKey][idx] = comboBind;
            learningBindTarget = null;
            renderSelectedVideoRegionConcepts();
            sendGamepadAndMixerState(true);
        }
    }

    if (domGpStatusTxt) {
        const activeStr = Object.entries(ch)
            .filter(([_, v]) => v > 0.08)
            .map(([k, v]) => `${k}:${Math.round(v * 100)}%`)
            .join(" + ");
        if (learningBindTarget) {
            domGpStatusTxt.textContent = `🎯 ЖДУ НАЖАТИЯ ОСИ/КНОПКИ ДЛЯ [${learningBindTarget.regKey}#${learningBindTarget.idx + 1}]...`;
            domGpStatusTxt.style.color = "#f43f5e";
        } else if (activeStr) {
            domGpStatusTxt.textContent = `🎮 Активно: ${activeStr}`;
            domGpStatusTxt.style.color = "#00ffc8";
        } else {
            domGpStatusTxt.textContent = gp ? `🎮 ${gp.id.slice(0, 18)} (Отпущен -> 100% WM)` : `⌨️ Клавиатура WASD / Стрелки (Отпущена)`;
            domGpStatusTxt.style.color = "#fbbf24";
        }
    }

    return ch;
}

function sendGamepadAndMixerState(force = false) {
    const ch = pollGamepadChannels24();
    const payload = {
        channels: ch,
        eeg_wm_gain: eegWmGainVal,
        gamepad_wm_mix: gamepadWmMixVal,
        concept_bindings: cachedConceptBindings
    };
    const jsonStr = JSON.stringify(payload);
    if (!force && jsonStr === lastSentGamepadJson) return;
    lastSentGamepadJson = jsonStr;

    fetch('/api/video/gamepad', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: jsonStr
    }).catch(() => {});
}

window.addEventListener('keydown', (e) => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
    const keyMap = {
        KeyW: 'LS_UP', KeyS: 'LS_DOWN', KeyA: 'LS_LEFT', KeyD: 'LS_RIGHT',
        ArrowUp: 'RS_UP', ArrowDown: 'RS_DOWN', ArrowLeft: 'RS_LEFT', ArrowRight: 'RS_RIGHT',
        Digit1: 'BTN_A', Digit2: 'BTN_B', Digit3: 'BTN_X', Digit4: 'BTN_Y'
    };
    if (keyMap[e.code]) {
        keyboardVirtualChannels[keyMap[e.code]] = 1.0;
        sendGamepadAndMixerState(false);
    }
});

window.addEventListener('keyup', (e) => {
    const keyMap = {
        KeyW: 'LS_UP', KeyS: 'LS_DOWN', KeyA: 'LS_LEFT', KeyD: 'LS_RIGHT',
        ArrowUp: 'RS_UP', ArrowDown: 'RS_DOWN', ArrowLeft: 'RS_LEFT', ArrowRight: 'RS_RIGHT',
        Digit1: 'BTN_A', Digit2: 'BTN_B', Digit3: 'BTN_X', Digit4: 'BTN_Y'
    };
    if (keyMap[e.code]) {
        delete keyboardVirtualChannels[keyMap[e.code]];
        sendGamepadAndMixerState(false);
    }
});

function getSavedDeviceConfig(devId) {
    try {
        const store = JSON.parse(localStorage.getItem('neuro_device_configs') || '{}');
        return store[devId] || null;
    } catch (e) {
        return null;
    }
}

function saveDeviceConfig(devId, cfg) {
    try {
        const store = JSON.parse(localStorage.getItem('neuro_device_configs') || '{}');
        store[devId] = { ...(store[devId] || {}), ...cfg };
        localStorage.setItem('neuro_device_configs', JSON.stringify(store));
    } catch (e) {}
}

async function notifyDeviceMapping(devObj) {
    saveDeviceConfig(devObj.id, { role: devObj.role, user: devObj.user, gain: devObj.gain });
    await fetch('/api/device/configure', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            device_id: devObj.id,
            user: devObj.user,
            role: devObj.role,
            gain: devObj.gain
        })
    }).catch(() => {});
}

function paintLatestFrameFromRam() {
    if (isProbeMode || isImgDecoding || latestFrameSeq === renderedFrameSeq || !latestJpegBytes) {
        return;
    }
    isImgDecoding = true;
    const skipped = (latestFrameSeq - renderedFrameSeq) - 1;
    if (skipped > 0) clientDroppedFrames += skipped;
    renderedFrameSeq = latestFrameSeq;

    const blob = new Blob([latestJpegBytes], { type: 'image/jpeg' });
    const nextUrl = URL.createObjectURL(blob);

    dom.videoStreamImg.onload = () => {
        if (currentBlobUrl) URL.revokeObjectURL(currentBlobUrl);
        currentBlobUrl = nextUrl;
        isImgDecoding = false;
        clientRenderCount++;
        if (latestFrameSeq !== renderedFrameSeq) {
            requestAnimationFrame(paintLatestFrameFromRam);
        }
    };

    dom.videoStreamImg.onerror = () => {
        URL.revokeObjectURL(nextUrl);
        isImgDecoding = false;
    };

    dom.videoStreamImg.src = nextUrl;
}

async function startPushVideoStream() {
    stopPushVideoStream();
    if (isProbeMode || !dom.videoStreamImg) return;

    videoStreamAbortCtrl = new AbortController();
    const signal = videoStreamAbortCtrl.signal;

    try {
        const response = await fetch('/stream.mjpg?t=' + Date.now(), {
            signal: signal,
            cache: 'no-store'
        });
        if (!response.body) {
            dom.videoStreamImg.src = '/stream.mjpg';
            return;
        }

        const reader = response.body.getReader();
        let buffer = new Uint8Array(0);

        while (!isProbeMode && !signal.aborted) {
            const { done, value } = await reader.read();
            if (done || signal.aborted) break;
            if (!value || value.byteLength === 0) continue;

            const merged = new Uint8Array(buffer.byteLength + value.byteLength);
            merged.set(buffer, 0);
            merged.set(value, buffer.byteLength);
            buffer = merged;

            let lastEoi = -1;
            for (let i = buffer.byteLength - 2; i >= 2; i--) {
                if (buffer[i] === 0xFF && buffer[i + 1] === 0xD9) {
                    lastEoi = i + 2;
                    break;
                }
            }

            if (lastEoi !== -1) {
                let lastSoi = -1;
                for (let i = lastEoi - 4; i >= 0; i--) {
                    if (buffer[i] === 0xFF && buffer[i + 1] === 0xD8) {
                        lastSoi = i;
                        break;
                    }
                }
                if (lastSoi !== -1) {
                    latestJpegBytes = buffer.slice(lastSoi, lastEoi);
                    latestFrameSeq++;
                    buffer = buffer.slice(lastEoi);
                    paintLatestFrameFromRam();
                } else if (buffer.byteLength > 1024 * 1024) {
                    buffer = new Uint8Array(0);
                }
            } else if (buffer.byteLength > 2 * 1024 * 1024) {
                buffer = new Uint8Array(0);
            }
        }
    } catch (err) {
        if (!signal.aborted && !isProbeMode) {
            setTimeout(startPushVideoStream, 500);
        }
    }
}

function stopPushVideoStream() {
    if (videoStreamAbortCtrl) {
        try { videoStreamAbortCtrl.abort(); } catch (e) {}
        videoStreamAbortCtrl = null;
    }
    isImgDecoding = false;
}

function toggleProbeMode(enabled) {
    isProbeMode = enabled;
    if (isProbeMode) {
        stopPushVideoStream();
        dom.videoStreamImg.src = "";
        dom.videoStreamImg.style.display = "none";
        if (isAudioPlaying) toggleAudio();
    } else {
        dom.videoStreamImg.style.display = "block";
        startPushVideoStream();
    }
}

function toggleFullScreen() {
    if (!document.fullscreenElement) {
        dom.canvasBox.requestFullscreen().catch(err => alert("Fullscreen error: " + err.message));
    } else {
        document.exitFullscreen();
    }
}

function readRegister(devObj, reg) {
    return new Promise((resolve) => {
        devObj.pendingReadReg = reg;
        devObj.pendingReadResolve = resolve;
        devObj.cmdChar.writeValue(new Uint8Array([reg])).catch(() => {
            devObj.pendingReadResolve = null;
            resolve(-1);
        });
        setTimeout(() => {
            if (devObj.pendingReadResolve) {
                devObj.pendingReadResolve = null;
                resolve(-1);
            }
        }, 350);
    });
}

function decodeGainFromRegister(rawVal) {
    if (rawVal < 0) return null;
    const b = rawVal & 0xFF;
    if (b === 0x22) return 4;
    if (b === 0x33) return 8;
    if (b === 0x44) return 16;
    if (b === 0x55) return 32;
    if (b === 0x11) return 2;
    if (b === 0x00) return 1;
    return null;
}

async function writeAndVerifyGain(devObj, targetGain, maxRetries = 8) {
    const codeMap = { 4: 0x22, 8: 0x33, 16: 0x44, 32: 0x55 };
    const hex = codeMap[targetGain] || 0x22;
    const expected = (hex << 8) | hex;

    if (devObj.domRefs) {
        devObj.domRefs.gainBadge.textContent = "⏳ Запись...";
        devObj.domRefs.gainBadge.style.color = "#f59e0b";
    }

    for (let attempt = 1; attempt <= maxRetries; attempt++) {
        await devObj.cmdChar.writeValue(new Uint8Array([0x04, hex, hex])).catch(() => {});
        await new Promise(r => setTimeout(r, 45));
        const val1 = await readRegister(devObj, 0x04);

        await devObj.cmdChar.writeValue(new Uint8Array([0x05, hex, hex])).catch(() => {});
        await new Promise(r => setTimeout(r, 45));
        const val2 = await readRegister(devObj, 0x05);

        if (val1 === expected && val2 === expected) {
            devObj.gain = targetGain;
            devObj.uvScale = calcUvScale(targetGain);
            saveDeviceConfig(devObj.id, { gain: targetGain });
            if (devObj.domRefs) {
                devObj.domRefs.gainBadge.textContent = `✓ Железо подтвердило (${targetGain}x)`;
                devObj.domRefs.gainBadge.style.color = "#10b981";
                devObj.domRefs.gainSelect.value = targetGain;
            }
            return true;
        }
        await new Promise(r => setTimeout(r, 60));
    }

    const actualRaw = await readRegister(devObj, 0x04);
    const actualGain = decodeGainFromRegister(actualRaw);
    if (actualGain) {
        devObj.gain = actualGain;
        devObj.uvScale = calcUvScale(actualGain);
        if (devObj.domRefs) devObj.domRefs.gainSelect.value = actualGain;
    }
    if (devObj.domRefs) {
        devObj.domRefs.gainBadge.textContent = `⚠️ Ошибка! В чипе: ${devObj.gain}x`;
        devObj.domRefs.gainBadge.style.color = "#ef4444";
    }
    return false;
}

function renderAgentManager() {
    const box = document.getElementById('agentManagerList');
    if (!box) return;
    if (document.activeElement && document.activeElement.classList.contains('agent-bind-select')) {
        return;
    }

    if (!cachedAgents || cachedAgents.length === 0) {
        box.innerHTML = '<span class="empty-concepts">Ожидание списка агентов от 3D-DiT...</span>';
        return;
    }

    if (!cachedAgents.some(a => a.slot_id === selectedAgentSlotId) && selectedAgentSlotId !== "NEGATIVE") {
        selectedAgentSlotId = cachedAgents[0].slot_id;
    }

    box.replaceChildren();
    cachedAgents.forEach(ag => {
        const row = document.createElement('div');
        const isSel = (ag.slot_id === selectedAgentSlotId);
        row.style.cssText = `display:flex; align-items:center; gap:4px; padding:4px 6px; border-radius:4px; cursor:pointer; background:${isSel ? '#172842' : '#0d1524'}; border:1px solid ${isSel ? '#fbbf24' : (ag.active ? '#059669' : '#334155')};`;

        const badge = document.createElement('span');
        badge.style.cssText = `font-size:10px; font-weight:bold; min-width:58px; color:${ag.active ? '#00ffc8' : '#64748b'};`;
        badge.textContent = `${ag.active ? '🟢' : '⏸️'} ${ag.slot_id} (${(ag.concepts || []).length})`;
        badge.title = `${ag.source_tag || ag.binding}`;
        row.appendChild(badge);

        const sel = document.createElement('select');
        sel.className = 'agent-bind-select';
        sel.style.cssText = 'flex:1; padding:2px 4px; font-size:10px; background:#030712; color:#e2e8f0; border:1px solid #334155;';
        let hasCur = false;
        AGENT_BINDING_OPTIONS.forEach(o => {
            const opt = document.createElement('option');
            opt.value = o.val;
            opt.textContent = o.label;
            if (o.val.toLowerCase() === (ag.binding || '').toLowerCase()) {
                opt.selected = true;
                hasCur = true;
            }
            sel.appendChild(opt);
        });
        if (!hasCur && ag.binding) {
            const opt = document.createElement('option');
            opt.value = ag.binding;
            opt.textContent = ag.binding;
            opt.selected = true;
            sel.appendChild(opt);
        }
        sel.addEventListener('click', e => e.stopPropagation());
        sel.addEventListener('change', async () => {
            await fetch('/api/video/agent_manage', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ action: 'set_binding', slot_id: ag.slot_id, binding: sel.value })
            });
        });
        row.appendChild(sel);

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.textContent = '✕';
        delBtn.title = `Удалить агента ${ag.slot_id}`;
        delBtn.style.cssText = 'background:none; border:none; color:#f43f5e; cursor:pointer; font-weight:bold; padding:0 4px;';
        delBtn.addEventListener('click', async (e) => {
            e.stopPropagation();
            await fetch('/api/video/agent_manage', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ action: 'remove_agent', slot_id: ag.slot_id })
            });
        });
        if (cachedAgents.length > 1) row.appendChild(delBtn);

        row.addEventListener('click', () => {
            selectedAgentSlotId = ag.slot_id;
            renderAgentManager();
            renderSelectedVideoRegionConcepts();
        });
        box.appendChild(row);
    });
}

function renderSelectedVideoRegionConcepts() {
    if (!dom.videoRegionConceptList) return;
    if (document.activeElement && document.activeElement.classList.contains('gp-bind-select')) {
        return;
    }

    const lbl = document.getElementById('selectedAgentLabel');
    const ag = cachedAgents.find(a => a.slot_id === selectedAgentSlotId) || cachedAgents[0];

    let list = [];
    let activeIndices = [];
    let probsList = [];
    let regKey = "FCZ";
    let tagPrefix = "FCZ";

    if (ag) {
        selectedAgentSlotId = ag.slot_id;
        list = ag.concepts || [];
        activeIndices = ag.active_indices || [];
        probsList = ag.probs || [];
        regKey = (ag.region || "FCZ").toUpperCase();
        tagPrefix = ag.slot_id;
        if (lbl) {
            lbl.textContent = `${ag.slot_id} [${ag.source_tag || ag.binding}]`;
            lbl.style.color = ag.active ? '#00ffc8' : '#94a3b8';
        }
    } else {
        list = cachedVideoSections["FCZ"] || [];
        if (lbl) lbl.textContent = "FCZ";
    }

    const regBinds = cachedConceptBindings[regKey] || [];

    dom.videoRegionConceptList.replaceChildren();
    if (list.length === 0) {
        const empty = document.createElement('span');
        empty.className = 'empty-concepts';
        empty.textContent = `У агента [${tagPrefix}] нет концептов -> при очистке всех активен свободный EOS-конус`;
        dom.videoRegionConceptList.appendChild(empty);
        return;
    }

    list.forEach((c, idx) => {
        const clone = dom.conceptChipTemplate.content.cloneNode(true);
        const chip = clone.querySelector('.concept-chip');
        const isActive = (ag ? ag.active : true) && activeIndices.includes(idx);
        if (isActive) {
            chip.classList.add('video-active');
        }
        const pct = (ag && ag.active && probsList[idx] !== undefined) ? ` | ${Math.round(probsList[idx])}%` : '';
        const txt = chip.querySelector('.concept-text');
        txt.textContent = `${isActive ? '★ ' : '○ '}[${tagPrefix}#${idx + 1}${pct}] ${c.length > 34 ? c.slice(0, 34) + '…' : c}`;
        txt.title = c;
        txt.style.cursor = 'pointer';

        const curBind = regBinds[idx] || "NONE";
        txt.addEventListener('mousedown', () => {
            if (curBind === "NONE") {
                if (!cachedConceptBindings[regKey]) cachedConceptBindings[regKey] = [];
                cachedConceptBindings[regKey][idx] = "BTN_A";
            }
            const effKey = (cachedConceptBindings[regKey][idx] || "BTN_A").split("+")[0];
            keyboardVirtualChannels[effKey] = 1.0;
            sendGamepadAndMixerState(true);
        });
        txt.addEventListener('mouseup', () => {
            keyboardVirtualChannels = {};
            sendGamepadAndMixerState(true);
        });

        const sel = document.createElement('select');
        sel.className = 'gp-bind-select';
        sel.style.cssText = 'width:auto; padding:1px 3px; font-size:9px; margin-right:3px; background:#091326; color:#38bdf8; border:1px solid #334155;';
        const opts = GAMEPAD_CHANNEL_OPTIONS.includes(curBind)
            ? GAMEPAD_CHANNEL_OPTIONS
            : [curBind, ...GAMEPAD_CHANNEL_OPTIONS];
        opts.forEach(optVal => {
            const o = document.createElement('option');
            o.value = optVal;
            o.textContent = optVal === "NONE" ? "🎮 Нет" : `🎮 ${optVal}`;
            if (optVal === curBind) o.selected = true;
            sel.appendChild(o);
        });
        sel.addEventListener('change', () => {
            if (!cachedConceptBindings[regKey]) cachedConceptBindings[regKey] = [];
            cachedConceptBindings[regKey][idx] = sel.value;
            sendGamepadAndMixerState(true);
        });

        const learnBtn = document.createElement('button');
        learnBtn.type = 'button';
        learnBtn.textContent = (learningBindTarget && learningBindTarget.regKey === regKey && learningBindTarget.idx === idx) ? '⏳' : '🎯';
        learnBtn.title = 'Кликните и отклоните любую полуось/кнопку на геймпаде';
        learnBtn.style.cssText = 'color:#fbbf24; font-size:10px; margin-right:3px; padding:0 2px;';
        learnBtn.addEventListener('click', () => {
            learningBindTarget = { regKey, idx };
            renderSelectedVideoRegionConcepts();
        });

        const rmBtn = chip.querySelector('.concept-remove-btn');
        chip.insertBefore(sel, rmBtn);
        chip.insertBefore(learnBtn, rmBtn);
        rmBtn.addEventListener('click', () => removeVideoRegionConcept(selectedAgentSlotId, c));

        dom.videoRegionConceptList.appendChild(chip);
    });
}

async function addVideoRegionConcept() {
    const val = dom.newVideoRegionInput.value.trim();
    if (!val) return;
    const chkAll = document.getElementById('chkApplyAllAgents');
    const applyAll = chkAll ? chkAll.checked : isSharedFlatLore;
    await fetch('/api/video/agent_concepts', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            slot_id: selectedAgentSlotId,
            action: 'add',
            concept: val,
            apply_all: applyAll
        })
    });
    dom.newVideoRegionInput.value = '';
}

async function removeVideoRegionConcept(slotId, conceptStr) {
    const chkAll = document.getElementById('chkApplyAllAgents');
    const applyAll = chkAll ? chkAll.checked : isSharedFlatLore;
    await fetch('/api/video/agent_concepts', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            slot_id: slotId,
            action: 'remove',
            concept: conceptStr,
            apply_all: applyAll
        })
    });
}

async function switchVideoLoreFile() {
    const loreFile = dom.videoLoreSelect.value;
    const res = await fetch('/api/video/switch_lore', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ lore_file: loreFile })
    });
    const d = await res.json();
    if (d.sections) {
        cachedVideoSections = d.sections;
        renderSelectedVideoRegionConcepts();
    }
}

async function resetVideoGenesis() {
    await fetch('/api/video/reset_genesis', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({})
    });
}

const VIDEO_PRESETS = {
    meditation: { wmRadius: 0.08, stoch: 0.00, ctxLat: 2, stepLat: 1, steps: 8, cfg: 1.0 },
    balanced:   { wmRadius: 0.35, stoch: 0.00, ctxLat: 1, stepLat: 2, steps: 8, cfg: 1.0 },
    dynamic:    { wmRadius: 0.65, stoch: 0.00, ctxLat: 1, stepLat: 2, steps: 8, cfg: 1.5 }
};

function applyVideoPreset(presetKey) {
    if (presetKey === 'custom') return;
    const p = VIDEO_PRESETS[presetKey];
    if (!p) return;
    if (dom.vWmRadius) dom.vWmRadius.value = p.wmRadius;
    if (dom.vStochastic) dom.vStochastic.value = p.stoch;
    if (dom.vContextLatents) dom.vContextLatents.value = p.ctxLat;
    if (dom.vStepLatents) dom.vStepLatents.value = p.stepLat;
    if (dom.vSteps) dom.vSteps.value = p.steps;
    if (dom.vCfgScale) dom.vCfgScale.value = p.cfg;
    updateVideoTransformerConfig(null, presetKey);
}

async function updateVideoTransformerConfig(sourceEl = null, presetOverride = 'custom') {
    if (dom.videoPreset && typeof presetOverride === 'string') {
        dom.videoPreset.value = presetOverride;
    }
    const mMode = dom.montyModeSelect ? dom.montyModeSelect.value : "off";

    const rawVStoch = parseFloat(dom.vStochastic ? dom.vStochastic.value : 0.0);
    const vStoch = Number.isNaN(rawVStoch) ? 0.0 : Math.max(0.0, Math.min(1.0, rawVStoch));
    if (dom.vStochVal) dom.vStochVal.textContent = vStoch.toFixed(2);

    const rawVUnass = parseFloat(dom.vUnassignedStochastic ? dom.vUnassignedStochastic.value : 0.0);
    const vUnassStoch = Number.isNaN(rawVUnass) ? 0.0 : Math.max(0.0, Math.min(1.0, rawVUnass));
    if (dom.vUnassStochVal) dom.vUnassStochVal.textContent = vUnassStoch.toFixed(2);

    let vRad = 0.35;
    if (sourceEl === dom.vGeodesicLock && dom.vGeodesicLock) {
        vRad = Math.max(0.02, Math.min(0.85, parseFloat(dom.vGeodesicLock.value) || 0.35));
        if (dom.vWmRadius) dom.vWmRadius.value = vRad;
    } else if (dom.vWmRadius) {
        vRad = Math.max(0.02, Math.min(0.85, parseFloat(dom.vWmRadius.value) || 0.35));
        if (dom.vGeodesicLock) dom.vGeodesicLock.value = vRad;
    } else if (dom.vGeodesicLock) {
        vRad = Math.max(0.02, Math.min(0.85, parseFloat(dom.vGeodesicLock.value) || 0.35));
    }
    if (dom.vWmRadiusVal) dom.vWmRadiusVal.textContent = vRad.toFixed(2);

    const hudMode = dom.vHudMode ? dom.vHudMode.value : "minimal";
    const stepLat = dom.vStepLatents ? (parseInt(dom.vStepLatents.value) || 2) : 2;
    const ctxLat = dom.vContextLatents ? (parseInt(dom.vContextLatents.value) || 1) : 1;
    const steps = dom.vSteps ? (parseInt(dom.vSteps.value) || 8) : 8;
    const cfgScale = dom.vCfgScale ? (parseFloat(dom.vCfgScale.value) || 1.0) : 1.0;

    const payload = {
        preset: presetOverride,
        monty_mode: mMode,
        stochastic: vStoch,
        unassigned_stochastic: vUnassStoch,
        wm_radius: vRad,
        geodesic_lock: vRad,
        eeg_wm_gain: eegWmGainVal,
        gamepad_wm_mix: gamepadWmMixVal,
        concept_bindings: cachedConceptBindings,
        hud_mode: hudMode,
        step_latents: stepLat,
        context_latents: ctxLat,
        region_gains: {
            Fpz: dom.vGainFpz ? (parseFloat(dom.vGainFpz.value) || 0.06) : 0.06,
            AFz: dom.vGainAfz ? (parseFloat(dom.vGainAfz.value) || 0.08) : 0.08,
            F3:  dom.vGainF3  ? (parseFloat(dom.vGainF3.value)  || 0.08) : 0.08,
            F4:  dom.vGainF4  ? (parseFloat(dom.vGainF4.value)  || 0.10) : 0.10,
            FCz: dom.vGainFcz ? (parseFloat(dom.vGainFcz.value) || 0.92) : 0.92,
        },
        auto_active_boost: dom.vAutoBoost ? (dom.vAutoBoost.value === "1") : true,
        active_user_gain: dom.vActiveUserGain ? (parseFloat(dom.vActiveUserGain.value) || 0.92) : 0.92,
        inactive_base_gain: dom.vInactiveBaseGain ? (parseFloat(dom.vInactiveBaseGain.value) || 0.06) : 0.06,
        cross_region_bleed: dom.vCrossBleed ? (parseFloat(dom.vCrossBleed.value) || 0.25) : 0.25,
        cascade_rate: dom.vCascadeRate ? (parseFloat(dom.vCascadeRate.value) || 1.0) : 1.0,
        psi_threshold: dom.vPsiThresh ? (parseFloat(dom.vPsiThresh.value) || 0.55) : 0.55,
        num_frames: dom.vNumFrames ? (parseInt(dom.vNumFrames.value) || (stepLat * 8 + 1)) : (stepLat * 8 + 1),
        context_ring_len: dom.vContextRing ? (parseInt(dom.vContextRing.value) || 9) : 9,
        steps: steps,
        cfg_scale: cfgScale,
    };
    await fetch('/api/video/config', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
    });
}

async function uploadVideoInitImage() {
    const fileInp = document.getElementById('videoInitImageInput');
    const stEl = document.getElementById('initImageStatus');
    if (!fileInp || !fileInp.files || fileInp.files.length === 0) {
        alert("Выберите файл картинки (PNG/JPG)!");
        return;
    }
    const file = fileInp.files[0];
    const reader = new FileReader();
    reader.onload = async () => {
        await fetch('/api/video/init_image', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ image_base64: reader.result })
        });
        if (stEl) {
            stEl.textContent = `✓ Стартовый кадр отправлен: ${file.name} (нажмите ✕ чтобы отменить и сбросить)`;
            stEl.style.color = "#00ffc8";
        }
    };
    reader.readAsDataURL(file);
}

async function clearVideoInitImage() {
    const fileInp = document.getElementById('videoInitImageInput');
    const stEl = document.getElementById('initImageStatus');
    if (fileInp) fileInp.value = "";
    await fetch('/api/video/reset_genesis', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({})
    });
    if (stEl) {
        stEl.textContent = "✕ Стартовый кадр отменён (сброс к обычному генезису)";
        stEl.style.color = "#94a3b8";
    }
}

const PRESETS = {
    meditation: { steps: 0, cfg: 1.0, strLow: 0.45, strHigh: 0.70, ctx: 0.30, ema: 0.28 },
    balanced:   { steps: 0, cfg: 1.0, strLow: 0.50, strHigh: 0.85, ctx: 0.18, ema: 0.12 },
    dynamic:    { steps: 2, cfg: 1.1, strLow: 0.60, strHigh: 0.92, ctx: 0.05, ema: 0.05 }
};

const MUSIC_PRESETS = {
    meditation: { block: 0.0, ctx: 3.6, strLow: 0.12, strHigh: 0.45, ema: 0.35, temp: 0.95 },
    balanced:   { block: 0.0, ctx: 3.6, strLow: 0.25, strHigh: 0.75, ema: 0.20, temp: 1.00 },
    dynamic:    { block: 0.0, ctx: 2.4, strLow: 0.35, strHigh: 0.92, ema: 0.10, temp: 1.05 }
};

function applyPreset(presetKey) {
    if (presetKey === 'custom') return;
    const p = PRESETS[presetKey];
    if (!p) return;
    dom.diffSteps.value = p.steps;
    dom.diffCfg.value = p.cfg;
    dom.diffStrLow.value = p.strLow;
    dom.diffStrHigh.value = p.strHigh;
    if (dom.diffWorldContext) dom.diffWorldContext.value = p.ctx;
    dom.diffEmaSmooth.value = p.ema;
    onManualParamChange(presetKey);
}

function applyMusicPreset(presetKey) {
    if (presetKey === 'custom') return;
    const p = MUSIC_PRESETS[presetKey];
    if (!p) return;
    dom.mBlock.value = p.block;
    dom.mContext.value = p.ctx;
    dom.mStrLow.value = p.strLow;
    dom.mStrHigh.value = p.strHigh;
    dom.mEmaSmooth.value = p.ema;
    dom.mTemp.value = p.temp;
    updateMusicConfig();
}

function onManualParamChange(presetOverride = 'custom') {
    if (typeof presetOverride !== 'string') presetOverride = 'custom';
    dom.diffPreset.value = presetOverride;

    const rawSteps = parseInt(dom.diffSteps.value);
    const steps = Number.isNaN(rawSteps) ? 0 : Math.max(0, Math.min(8, rawSteps));
    const cfg = Math.max(0.0, Math.min(3.0, parseFloat(dom.diffCfg.value) || 1.0));
    let sLow = Math.max(0.30, Math.min(0.80, parseFloat(dom.diffStrLow.value) || 0.50));
    let sHigh = Math.max(sLow + 0.05, Math.min(0.95, parseFloat(dom.diffStrHigh.value) || 0.85));

    const rawCtx = parseFloat(dom.diffWorldContext ? dom.diffWorldContext.value : 0.18);
    const wCtx = Number.isNaN(rawCtx) ? 0.18 : Math.max(0.0, Math.min(0.60, rawCtx));
    const ema = Math.max(0.02, Math.min(0.50, parseFloat(dom.diffEmaSmooth.value) || 0.12));

    const rawStoch = parseFloat(dom.diffStochastic ? dom.diffStochastic.value : 0.0);
    const stoch = Number.isNaN(rawStoch) ? 0.0 : Math.max(0.0, Math.min(1.0, rawStoch));
    if (dom.diffStochVal) dom.diffStochVal.textContent = stoch.toFixed(2);

    const rawUnassStoch = parseFloat(dom.diffUnassignedStochastic ? dom.diffUnassignedStochastic.value : 1.0);
    const unassStoch = Number.isNaN(rawUnassStoch) ? 1.0 : Math.max(0.0, Math.min(1.0, rawUnassStoch));
    if (dom.diffUnassStochVal) dom.diffUnassStochVal.textContent = unassStoch.toFixed(2);

    const res = dom.diffResolution ? dom.diffResolution.value : "512x384";
    const useTaesd = dom.diffTaesd ? (dom.diffTaesd.value === "1") : true;
    const mMode = dom.montyModeSelect ? dom.montyModeSelect.value : "off";

    const rawRad = parseFloat(dom.diffWmRadius ? dom.diffWmRadius.value : 0.15);
    const wmRadius = Number.isNaN(rawRad) ? 0.15 : Math.max(0.02, Math.min(0.80, rawRad));
    if (dom.diffWmRadiusVal) dom.diffWmRadiusVal.textContent = wmRadius.toFixed(2);

    dom.diffSteps.value = steps;
    dom.diffCfg.value = cfg;
    dom.diffStrLow.value = sLow;
    dom.diffStrHigh.value = sHigh;
    if (dom.diffWorldContext) dom.diffWorldContext.value = wCtx;
    dom.diffEmaSmooth.value = ema;

    fetch('/api/diffusion/config', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            mode: dom.diffModel ? dom.diffModel.value : 'lcm',
            monty_mode: mMode,
            preset: presetOverride,
            stochastic: stoch,
            unassigned_stochastic: unassStoch,
            steps: steps,
            guidance_scale: cfg,
            strength_low: sLow,
            strength_high: sHigh,
            world_context: wCtx,
            ema_smooth: ema,
            resolution: res,
            use_taesd: useTaesd,
            use_color: useTaesd,
            wm_radius: wmRadius
        })
    });
}

async function onMontyModeChange() {
    onManualParamChange('custom');
    updateMusicConfig();
    updateVideoTransformerConfig();
}

async function onLadderStageChange() {
    const stg = parseInt(dom.ladderStageSelect.value) || 1;
    await fetch('/api/preset/ladder', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ stage: stg })
    });
}

const sse = new EventSource('/api/state_stream');

sse.addEventListener('state', (e) => {
    const st = JSON.parse(e.data);

    if (st.video) {
        const v = st.video;
        if (v.sections) {
            cachedVideoSections = v.sections;
        }
        if (Array.isArray(v.agents)) {
            cachedAgents = v.agents;
        }
        if (v.is_shared_flat_lore !== undefined && v.is_shared_flat_lore !== isSharedFlatLore) {
            isSharedFlatLore = !!v.is_shared_flat_lore;
            const chkAll = document.getElementById('chkApplyAllAgents');
            if (chkAll) chkAll.checked = isSharedFlatLore;
        }
        if (v.active_concept_idx) {
            cachedActiveConceptIdx = v.active_concept_idx;
        }
        if (v.active_concept_indices) {
            cachedActiveConceptIndices = v.active_concept_indices;
        }
        if (v.region_choice_probs) {
            cachedRegionChoiceProbs = v.region_choice_probs;
        }
        if (v.concept_bindings && !learningBindTarget) {
            cachedConceptBindings = v.concept_bindings;
        }
        renderAgentManager();
        renderSelectedVideoRegionConcepts();

        if (domEegGainSlider && document.activeElement !== domEegGainSlider && v.eeg_wm_gain !== undefined) {
            eegWmGainVal = parseFloat(v.eeg_wm_gain);
            domEegGainSlider.value = eegWmGainVal;
            if (domEegGainTxt) domEegGainTxt.textContent = eegWmGainVal.toFixed(2);
        }
        if (domGpMixSlider && document.activeElement !== domGpMixSlider && v.gamepad_wm_mix !== undefined) {
            gamepadWmMixVal = parseFloat(v.gamepad_wm_mix);
            domGpMixSlider.value = gamepadWmMixVal;
            if (domGpMixTxt) domGpMixTxt.textContent = gamepadWmMixVal.toFixed(2);
        }

        if (dom.videoLoreSelect && Array.isArray(v.available_lores)) {
            const currentOpts = Array.from(dom.videoLoreSelect.options).map(o => o.value);
            if (JSON.stringify(currentOpts) !== JSON.stringify(v.available_lores)) {
                dom.videoLoreSelect.replaceChildren();
                v.available_lores.forEach(pathStr => {
                    const opt = document.createElement('option');
                    opt.value = pathStr;
                    opt.textContent = pathStr ? pathStr : '[Пусто — Свободный безусловный EOS-конус без лора]';
                    dom.videoLoreSelect.appendChild(opt);
                });
            }
            if (document.activeElement !== dom.videoLoreSelect && v.lore_file !== undefined) {
                dom.videoLoreSelect.value = v.lore_file;
            }
        }

        const stagePct = Math.round((v.afz_stage_progress || 0) * 100);
        const psiPct = Math.round((v.fpz_meta_charge || 0) * 100);
        if (dom.afzStageTxt) dom.afzStageTxt.textContent = `${stagePct}%`;
        if (dom.afzStageBar) dom.afzStageBar.style.width = `${stagePct}%`;
        if (dom.fpzPsiTxt) dom.fpzPsiTxt.textContent = `${psiPct}%`;
        if (dom.fpzPsiBar) dom.fpzPsiBar.style.width = `${psiPct}%`;

        if (dom.montyModeSelect && document.activeElement !== dom.montyModeSelect && v.monty_mode) {
            dom.montyModeSelect.value = v.monty_mode;
        }
        if (dom.vStochastic && document.activeElement !== dom.vStochastic && v.stochastic !== undefined) {
            dom.vStochastic.value = v.stochastic;
            if (dom.vStochVal) dom.vStochVal.textContent = parseFloat(v.stochastic).toFixed(2);
        }
        if (dom.vUnassignedStochastic && document.activeElement !== dom.vUnassignedStochastic && v.unassigned_stochastic !== undefined) {
            dom.vUnassignedStochastic.value = v.unassigned_stochastic;
            if (dom.vUnassStochVal) dom.vUnassStochVal.textContent = parseFloat(v.unassigned_stochastic).toFixed(2);
        }
        if (dom.vWmRadius && document.activeElement !== dom.vWmRadius && v.wm_radius !== undefined) {
            dom.vWmRadius.value = v.wm_radius;
            if (dom.vWmRadiusVal) dom.vWmRadiusVal.textContent = parseFloat(v.wm_radius).toFixed(2);
            if (dom.vGeodesicLock && document.activeElement !== dom.vGeodesicLock) {
                dom.vGeodesicLock.value = v.wm_radius;
            }
        }
        if (dom.vHudMode && document.activeElement !== dom.vHudMode && v.hud_mode) {
            dom.vHudMode.value = v.hud_mode;
        }
        if (dom.vStepLatents && document.activeElement !== dom.vStepLatents && v.step_latents) {
            dom.vStepLatents.value = v.step_latents;
        }
        if (dom.vContextLatents && document.activeElement !== dom.vContextLatents && v.context_latents) {
            dom.vContextLatents.value = v.context_latents;
        }
        if (dom.vSteps && document.activeElement !== dom.vSteps && v.steps) {
            dom.vSteps.value = v.steps;
        }
        if (dom.vCfgScale && document.activeElement !== dom.vCfgScale && v.cfg_scale) {
            dom.vCfgScale.value = v.cfg_scale;
        }

        if (dom.videoLagStatus) {
            if (v.connected) {
                const vRtf = (v.rtf || 1.0).toFixed(2);
                const vSpd = (v.play_speed || 1.0).toFixed(2);
                const vMs = (v.gen_ms || 0).toFixed(0);
                const rVal = (v.feigenbaum_r || 3.72).toFixed(3);
                dom.videoLagStatus.textContent = `RTF: ${vRtf}x (Spd:${vSpd}x | ${vMs}мс) | r=${rVal} | ${v.debug_tokens || 'ONLINE'} 🟢`;
            } else {
                dom.videoLagStatus.textContent = `3D-DiT: Ожидание подключения порта 6007...`;
            }
        }
    }

    if (st.world) {
        renderVisionConcepts(st.world.concepts || []);
        if (document.activeElement !== dom.diffSteps) dom.diffSteps.value = st.world.steps ?? 0;
        if (document.activeElement !== dom.diffCfg) dom.diffCfg.value = st.world.guidance_scale ?? 1.0;
        if (document.activeElement !== dom.diffStrLow) dom.diffStrLow.value = st.world.strength_low ?? 0.50;
        if (document.activeElement !== dom.diffStrHigh) dom.diffStrHigh.value = st.world.strength_high ?? 0.85;
        if (dom.diffWorldContext && document.activeElement !== dom.diffWorldContext) {
            dom.diffWorldContext.value = st.world.world_context ?? 0.18;
        }
        if (document.activeElement !== dom.diffEmaSmooth) dom.diffEmaSmooth.value = st.world.ema_smooth ?? 0.12;
        if (dom.diffStochastic && document.activeElement !== dom.diffStochastic && st.world.stochastic !== undefined) {
            dom.diffStochastic.value = st.world.stochastic;
            if (dom.diffStochVal) dom.diffStochVal.textContent = parseFloat(st.world.stochastic).toFixed(2);
        }
        if (dom.diffUnassignedStochastic && document.activeElement !== dom.diffUnassignedStochastic && st.world.unassigned_stochastic !== undefined) {
            dom.diffUnassignedStochastic.value = st.world.unassigned_stochastic;
            if (dom.diffUnassStochVal) dom.diffUnassStochVal.textContent = parseFloat(st.world.unassigned_stochastic).toFixed(2);
        }
        if (dom.diffWmRadius && document.activeElement !== dom.diffWmRadius && st.world.wm_radius !== undefined) {
            dom.diffWmRadius.value = st.world.wm_radius;
            if (dom.diffWmRadiusVal) dom.diffWmRadiusVal.textContent = parseFloat(st.world.wm_radius).toFixed(2);
        }
        if (dom.diffResolution && document.activeElement !== dom.diffResolution && st.world.resolution) {
            dom.diffResolution.value = st.world.resolution;
        }
        if (dom.diffTaesd && document.activeElement !== dom.diffTaesd && st.world.use_taesd !== undefined) {
            dom.diffTaesd.value = st.world.use_taesd ? "1" : "0";
        }
        if (st.world.preset && document.activeElement !== dom.diffPreset) {
            dom.diffPreset.value = st.world.preset;
        }
        if (st.world.ladder_stage && document.activeElement !== dom.ladderStageSelect) {
            dom.ladderStageSelect.value = st.world.ladder_stage;
        }

        if (dom.diffLagStatus) {
            const gpuFps = (st.world.fps || 0).toFixed(1);
            const scrFps = clientScreenFps.toFixed(1);
            const genMs = (st.world.gen_ms || 0).toFixed(0);
            const actSteps = st.world.actual_steps || st.world.steps || 2;
            const res = st.world.resolution || "512x384";
            dom.diffLagStatus.textContent = `Экран: ${scrFps} FPS | Поток: ${gpuFps} FPS (${genMs} мс) | Шаги: ${actSteps} | ${res} 🟢`;
        }

        const mLoss = (st.world.monty_loss || 0.0).toFixed(4);
        const pers = (st.world.persistence || 0.0).toFixed(2);
        const surp = (st.world.surprise || 0.0).toFixed(2);
        if (dom.montyStatusBar) {
            dom.montyStatusBar.textContent = `Loss (MSE): ${mLoss} | Persistence: ${pers} | Surprise: ${surp}`;
        }

        if (st.world.is_recording) {
            dom.recBadge.style.background = "#e11d48";
            dom.recBadge.textContent = "ЗАПИСЬ: АКТИВНА";
        } else {
            dom.recBadge.style.background = "#475569";
            dom.recBadge.textContent = "ЗАПИСЬ: ВЫКЛ";
        }
    }

    if (st.music) {
        renderMusicConcepts(st.music.concepts || []);
        if (document.activeElement !== dom.mBlock) dom.mBlock.value = st.music.target_block ?? 0;
        if (document.activeElement !== dom.mContext) dom.mContext.value = st.music.target_context ?? 3.6;
        if (document.activeElement !== dom.mBuffer) dom.mBuffer.value = st.music.target_buffer_count ?? 2;
        if (document.activeElement !== dom.mTemp) dom.mTemp.value = st.music.temp ?? 1.0;
        if (document.activeElement !== dom.mTopK) dom.mTopK.value = st.music.top_k ?? 250;
        if (document.activeElement !== dom.mCfg) dom.mCfg.value = st.music.cfg_coef ?? 1.0;
        if (document.activeElement !== dom.mStrLow) dom.mStrLow.value = st.music.strength_low ?? 0.25;
        if (document.activeElement !== dom.mStrHigh) dom.mStrHigh.value = st.music.strength_high ?? 0.75;
        if (document.activeElement !== dom.mEmaSmooth) dom.mEmaSmooth.value = st.music.ema_smooth ?? 0.20;
        if (dom.mStochastic && document.activeElement !== dom.mStochastic && st.music.stochastic !== undefined) {
            dom.mStochastic.value = st.music.stochastic;
            if (dom.mStochVal) dom.mStochVal.textContent = parseFloat(st.music.stochastic).toFixed(2);
        }
        if (dom.mUnassignedStochastic && document.activeElement !== dom.mUnassignedStochastic && st.music.unassigned_stochastic !== undefined) {
            dom.mUnassignedStochastic.value = st.music.unassigned_stochastic;
            if (dom.mUnassStochVal) dom.mUnassStochVal.textContent = parseFloat(st.music.unassigned_stochastic).toFixed(2);
        }
        if (dom.mWmRadius && document.activeElement !== dom.mWmRadius && st.music.wm_radius !== undefined) {
            dom.mWmRadius.value = st.music.wm_radius;
            if (dom.mWmRadiusVal) dom.mWmRadiusVal.textContent = parseFloat(st.music.wm_radius).toFixed(2);
        }

        const bSec = (st.music.buffer_sec || 0).toFixed(2);
        const bChunks = st.music.buffer_chunks || 0;
        const maxChunks = st.music.target_buffer_count || 2;
        const actBlk = (st.music.actual_block || 0.24).toFixed(2);
        const spd = (st.music.play_speed || 1.0).toFixed(2);
        const rtf = (st.music.rtf || 1.0).toFixed(2);
        const dStr = (st.music.dyn_strength || 0.25).toFixed(2);
        dom.musicLagStatus.textContent = `Буфер: ${bSec}с (${bChunks}/${maxChunks} бл) | Блок: ${actBlk}с | Speed: ${spd}x | RTF: ${rtf}x | WM: ${dStr} 🟢`;
    }
});

sse.addEventListener('ble_cmd', async (e) => {
    const req = JSON.parse(e.data);
    const devObj = activeDevices.find(d => d.id === req.device_id || req.device_id === "all");
    if (!devObj) return;
    if (req.cmd === 'set_gain' && devObj.cmdChar) {
        await writeAndVerifyGain(devObj, parseInt(req.val));
    } else if (req.cmd === 'set_role') {
        devObj.role = req.val;
        if (devObj.domRefs) devObj.domRefs.roleSelect.value = req.val;
    } else if (req.cmd === 'set_user') {
        devObj.user = req.val;
        if (devObj.domRefs) devObj.domRefs.userInput.value = req.val;
    }
});

async function startWebAudioStream() {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioContextClass({ sampleRate: AUDIO_SR });
    if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
    }

    audioAbortCtrl = new AbortController();
    const response = await fetch('/audio.wav?t=' + Date.now(), {
        signal: audioAbortCtrl.signal,
        cache: 'no-store'
    });
    const reader = response.body.getReader();

    let headerBytesRemaining = 44;
    let leftoverByte = null;
    let nextPlayTime = 0;

    (async () => {
        try {
            while (isAudioPlaying) {
                const { done, value } = await reader.read();
                if (done || !isAudioPlaying) break;
                let chunk = value;

                if (headerBytesRemaining > 0) {
                    if (chunk.byteLength <= headerBytesRemaining) {
                        headerBytesRemaining -= chunk.byteLength;
                        continue;
                    } else {
                        chunk = chunk.subarray(headerBytesRemaining);
                        headerBytesRemaining = 0;
                    }
                }

                if (leftoverByte !== null) {
                    const merged = new Uint8Array(chunk.byteLength + 1);
                    merged[0] = leftoverByte;
                    merged.set(chunk, 1);
                    chunk = merged;
                    leftoverByte = null;
                }

                if (chunk.byteLength % 2 !== 0) {
                    leftoverByte = chunk[chunk.byteLength - 1];
                    chunk = chunk.subarray(0, chunk.byteLength - 1);
                }

                const numSamples = chunk.byteLength >> 1;
                if (numSamples === 0) continue;

                const float32Arr = new Float32Array(numSamples);
                const view = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
                for (let i = 0; i < numSamples; i++) {
                    float32Arr[i] = view.getInt16(i * 2, true) / 32768.0;
                }

                if (!audioCtx || !isAudioPlaying) break;
                const now = audioCtx.currentTime;
                if (nextPlayTime < now) {
                    nextPlayTime = now + 0.12;
                } else if (nextPlayTime - now > 0.85) {
                    nextPlayTime = now + 0.25;
                }

                const audioBuf = audioCtx.createBuffer(1, float32Arr.length, AUDIO_SR);
                audioBuf.getChannelData(0).set(float32Arr);

                const src = audioCtx.createBufferSource();
                src.buffer = audioBuf;
                src.connect(audioCtx.destination);
                src.start(nextPlayTime);
                nextPlayTime += float32Arr.length / AUDIO_SR;
            }
        } catch (err) {
            if (isAudioPlaying) console.warn("WebAudio stream closed:", err);
        }
    })();
}

function stopWebAudioStream() {
    if (audioAbortCtrl) {
        try { audioAbortCtrl.abort(); } catch (e) {}
        audioAbortCtrl = null;
    }
    if (audioCtx) {
        try { audioCtx.close(); } catch (e) {}
        audioCtx = null;
    }
}

function toggleAudio() {
    if (!isAudioPlaying) {
        isAudioPlaying = true;
        dom.btnAudio.textContent = '⏸️ ВЫКЛЮЧИТЬ LIVE ЗВУК';
        dom.btnAudio.classList.add('playing');
        startWebAudioStream().catch(e => {
            isAudioPlaying = false;
            dom.btnAudio.textContent = '▶️ ВКЛЮЧИТЬ LIVE ЗВУК';
            dom.btnAudio.classList.remove('playing');
            alert("Аудио ошибка: " + e.message);
        });
    } else {
        isAudioPlaying = false;
        stopWebAudioStream();
        dom.btnAudio.textContent = '▶️ ВКЛЮЧИТЬ LIVE ЗВУК';
        dom.btnAudio.classList.remove('playing');
    }
}

function createDeviceCardDOM(devObj) {
    const clone = dom.deviceCardTemplate.content.cloneNode(true);
    const cardEl = clone.querySelector('.device-card');

    const titleName = cardEl.querySelector('.device-title-name');
    const statusBadge = cardEl.querySelector('.badge');
    const userInput = cardEl.querySelector('.device-user-input');
    const roleSelect = cardEl.querySelector('.device-role-select');
    const gainBadge = cardEl.querySelector('.gain-badge');
    const gainSelect = cardEl.querySelector('.device-gain-select');
    const rateText = cardEl.querySelector('.device-rate-text');
    const lossText = cardEl.querySelector('.device-loss-text');
    const satGrid = cardEl.querySelector('.sat-grid');

    if (!Array.from(roleSelect.options).some(o => o.value === "UNASSIGNED")) {
        const optOff = document.createElement('option');
        optOff.value = "UNASSIGNED";
        optOff.textContent = "⏸️ В ожидании (Только тест сигнала / Не в коре)";
        roleSelect.insertBefore(optOff, roleSelect.firstChild);
    }

    titleName.textContent = `${devObj.name} [FreeEEG_${devObj.shortId}]`;
    userInput.value = devObj.user;
    roleSelect.value = devObj.role;
    gainSelect.value = devObj.gain;

    const satBoxes = [];
    for (let ch = 0; ch < 16; ch++) {
        const box = document.createElement('div');
        box.className = 'sat-box';
        box.textContent = (ch + 1).toString();
        satGrid.appendChild(box);
        satBoxes.push(box);
    }

    userInput.addEventListener('change', () => {
        devObj.user = userInput.value;
        notifyDeviceMapping(devObj);
    });

    roleSelect.addEventListener('change', () => {
        devObj.role = roleSelect.value;
        const rUp = devObj.role.toUpperCase();
        const matchAg = cachedAgents.find(a => (a.region || '').toUpperCase() === rUp);
        if (matchAg) {
            selectedAgentSlotId = matchAg.slot_id;
            renderAgentManager();
            renderSelectedVideoRegionConcepts();
        }
        notifyDeviceMapping(devObj);
    });

    gainSelect.addEventListener('change', async () => {
        const targetGain = parseInt(gainSelect.value);
        await writeAndVerifyGain(devObj, targetGain);
        notifyDeviceMapping(devObj);
    });

    devObj.domRefs = {
        cardEl, statusBadge, userInput, roleSelect, gainBadge,
        gainSelect, rateText, lossText, satBoxes
    };

    dom.deviceList.appendChild(cardEl);
    dom.noDevicesMsg.style.display = 'none';
}

async function attachGattStream(devObj) {
    const server = await devObj.device.gatt.connect();
    const service = await server.getPrimaryService(SERVICE_UUID);
    const dataChar = await service.getCharacteristic(DATA_CHAR_UUID);
    const cmdChar = await service.getCharacteristic(CMD_CHAR_UUID);

    devObj.cmdChar = cmdChar;
    devObj.isConnected = true;

    if (devObj.domRefs && devObj.domRefs.statusBadge) {
        devObj.domRefs.statusBadge.textContent = "ONLINE";
        devObj.domRefs.statusBadge.style.background = "#059669";
    }

    await cmdChar.startNotifications();
    cmdChar.addEventListener('characteristicvaluechanged', (e) => {
        const b = new Uint8Array(e.target.value.buffer);
        if (b.length >= 3) {
            const reg = b[0];
            const val = (b[1] << 8) | b[2];
            if (devObj.pendingReadResolve && devObj.pendingReadReg === reg) {
                devObj.pendingReadResolve(val);
                devObj.pendingReadResolve = null;
            }
        }
    });

    await writeAndVerifyGain(devObj, devObj.gain);
    await notifyDeviceMapping(devObj);

    await dataChar.startNotifications();
    dataChar.addEventListener('characteristicvaluechanged', (e) => {
        const b = new Uint8Array(e.target.value.buffer);
        if (b[0] !== 0xA0) return;

        const counter = b[1];
        if (devObj.lastCounter !== -1) {
            const expected = (devObj.lastCounter + 1) & 0xFF;
            if (counter !== expected) {
                devObj.totalLost += (counter - expected) & 0xFF;
            }
        }
        devObj.lastCounter = counter;
        devObj.totalReceived++;
        devObj.packetCount++;

        const sample = [];
        const scale = devObj.uvScale;
        for (let i = 0; i < 16; i++) {
            let v = (b[2 + i * 3] << 16) | (b[3 + i * 3] << 8) | b[4 + i * 3];
            if (v & 0x800000) v -= 0x1000000;
            sample.push(v * scale);

            const absV = Math.abs(v);
            if (absV > devObj.channelPeak[i]) devObj.channelPeak[i] = absV;
        }
        devObj.sampleBuffer.push(sample);

        if (devObj.sampleBuffer.length > 400) {
            devObj.sampleBuffer.splice(0, devObj.sampleBuffer.length - BATCH_SIZE);
            devObj.droppedBatches++;
        }

        if (devObj.sampleBuffer.length >= BATCH_SIZE) {
            sendBatch(devObj);
        }
    });
}

async function connectNewBleDevice() {
    try {
        const device = await navigator.bluetooth.requestDevice({
            filters: [{ services: [SERVICE_UUID] }]
        });

        const rawId = device.id || ("dev_" + Math.random().toString(36).substring(2, 8));
        const shortId = rawId.replace(/[^a-zA-Z0-9]/g, '').slice(-6).toUpperCase() || "DEV0";
        const saved = getSavedDeviceConfig(rawId);

        const devObj = {
            id: rawId,
            shortId: shortId,
            name: device.name || "FreeEEG16",
            device: device,
            cmdChar: null,
            user: saved?.user || ("User" + (activeDevices.length + 1)),
            role: saved?.role || (activeDevices.length === 0 ? "FCz" : "AFz"),
            gain: saved?.gain || 32,
            uvScale: calcUvScale(saved?.gain || 32),
            packetCount: 0,
            sampleBuffer: [],
            sending: false,
            droppedBatches: 0,
            lastCounter: -1,
            totalReceived: 0,
            totalLost: 0,
            channelPeak: new Array(16).fill(0),
            pendingReadReg: -1,
            pendingReadResolve: null,
            isConnected: false,
            domRefs: null
        };

        activeDevices.push(devObj);
        createDeviceCardDOM(devObj);

        device.addEventListener('gattserverdisconnected', async () => {
            devObj.isConnected = false;
            if (devObj.domRefs && devObj.domRefs.statusBadge) {
                devObj.domRefs.statusBadge.textContent = "АВТО-ВОЗВРАТ...";
                devObj.domRefs.statusBadge.style.background = "#d97706";
            }
            while (!devObj.isConnected) {
                try {
                    await new Promise(r => setTimeout(r, 1200));
                    await attachGattStream(devObj);
                    break;
                } catch (err) {}
            }
        });

        await attachGattStream(devObj);

    } catch (err) {
        alert("Ошибка подключения Bluetooth: " + err.message);
    }
}

async function sendBatch(devObj) {
    if (devObj.sampleBuffer.length === 0) return;
    if ((devObj.inFlightCount || 0) >= 4) return;

    const batch = devObj.sampleBuffer.splice(0, devObj.sampleBuffer.length);
    devObj.inFlightCount = (devObj.inFlightCount || 0) + 1;

    fetch('/api/eeg_push', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            device_id: devObj.id,
            sps: 250.0,
            samples: batch
        }),
        keepalive: true
    }).catch(() => {}).finally(() => {
        devObj.inFlightCount = Math.max(0, (devObj.inFlightCount || 1) - 1);
        if (devObj.sampleBuffer.length >= BATCH_SIZE) {
            sendBatch(devObj);
        }
    });
}

setInterval(() => {
    clientScreenFps = clientRenderCount;
    clientRenderCount = 0;

    activeDevices.forEach(dev => {
        if (!dev.domRefs) return;
        const total = dev.totalReceived + dev.totalLost;
        const pct = total > 0 ? ((dev.totalLost / total) * 100).toFixed(2) : "0.00";

        dev.domRefs.rateText.textContent = `${dev.packetCount} Гц | Дропов: ${dev.droppedBatches}`;
        dev.domRefs.lossText.textContent = `Потерь: ${dev.totalLost} (${pct}%)`;
        dev.domRefs.lossText.style.color = dev.totalLost === 0 ? "#10b981" : (dev.totalLost < 10 ? "#f59e0b" : "#ef4444");

        for (let ch = 0; ch < 16; ch++) {
            const isClipped = dev.channelPeak[ch] >= RAW_SAT_LIMIT;
            const b = dev.domRefs.satBoxes[ch];
            if (b) {
                if (isClipped) b.classList.add('clip');
                else b.classList.remove('clip');
            }
            dev.channelPeak[ch] = 0;
        }
        dev.packetCount = 0;
    });
}, 1000);

setInterval(() => {
    sendGamepadAndMixerState(false);
}, 65);

function renderConceptList(containerEl, list, isMusic, onRemove) {
    containerEl.replaceChildren();
    if (list.length === 0) {
        const empty = document.createElement('span');
        empty.className = 'empty-concepts';
        empty.textContent = isMusic ? 'Пул пуст (Свободный дрейф по словарю T5)' : 'Пул пуст (Свободный латентный дрейф)';
        containerEl.appendChild(empty);
        return;
    }

    list.forEach(c => {
        const clone = dom.conceptChipTemplate.content.cloneNode(true);
        const chip = clone.querySelector('.concept-chip');
        if (isMusic) chip.classList.add('music');

        const txt = chip.querySelector('.concept-text');
        txt.textContent = c;

        const rmBtn = chip.querySelector('.concept-remove-btn');
        rmBtn.addEventListener('click', () => onRemove(c));

        containerEl.appendChild(chip);
    });
}

function renderVisionConcepts(list) {
    renderConceptList(dom.visionConceptList, list, false, removeVisionConcept);
}

function renderMusicConcepts(list) {
    renderConceptList(dom.musicConceptList, list, true, removeMusicConcept);
}

async function addVisionConcept() {
    const c = dom.newVisionInput.value.trim();
    if (!c) return;
    const res = await fetch('/api/world/concepts/add', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ concept: c })
    });
    const data = await res.json();
    dom.newVisionInput.value = '';
    renderVisionConcepts(data.concepts || []);
}

async function removeVisionConcept(c) {
    const res = await fetch('/api/world/concepts/remove', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ concept: c })
    });
    const data = await res.json();
    renderVisionConcepts(data.concepts || []);
}

async function addMusicConcept() {
    const c = dom.newMusicInput.value.trim();
    if (!c) return;
    const res = await fetch('/api/music/concepts/add', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ concept: c })
    });
    const data = await res.json();
    dom.newMusicInput.value = '';
    renderMusicConcepts(data.concepts || []);
}

async function removeMusicConcept(c) {
    const res = await fetch('/api/music/concepts/remove', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ concept: c })
    });
    const data = await res.json();
    renderMusicConcepts(data.concepts || []);
}

async function updateMusicConfig() {
    let sLow = Math.max(0.05, Math.min(0.85, parseFloat(dom.mStrLow.value) || 0.25));
    let sHigh = Math.max(sLow + 0.05, Math.min(0.98, parseFloat(dom.mStrHigh.value) || 0.75));
    const ema = Math.max(0.04, Math.min(0.60, parseFloat(dom.mEmaSmooth.value) || 0.20));

    const parsedBlock = parseFloat(dom.mBlock.value);
    const targetBlock = Number.isNaN(parsedBlock) ? 0.0 : Math.max(0.0, parsedBlock);

    const rawMStoch = parseFloat(dom.mStochastic ? dom.mStochastic.value : 0.0);
    const mStoch = Number.isNaN(rawMStoch) ? 0.0 : Math.max(0.0, Math.min(1.0, rawMStoch));
    if (dom.mStochVal) dom.mStochVal.textContent = mStoch.toFixed(2);

    const rawMUnassStoch = parseFloat(dom.mUnassignedStochastic ? dom.mUnassignedStochastic.value : 1.0);
    const mUnassStoch = Number.isNaN(rawMUnassStoch) ? 1.0 : Math.max(0.0, Math.min(1.0, rawMUnassStoch));
    if (dom.mUnassStochVal) dom.mUnassStochVal.textContent = mUnassStoch.toFixed(2);

    const mMode = dom.montyModeSelect ? dom.montyModeSelect.value : "off";

    const rawMRad = parseFloat(dom.mWmRadius ? dom.mWmRadius.value : 0.15);
    const mWmRadius = Number.isNaN(rawMRad) ? 0.15 : Math.max(0.02, Math.min(0.80, rawMRad));
    if (dom.mWmRadiusVal) dom.mWmRadiusVal.textContent = mWmRadius.toFixed(2);

    dom.mStrLow.value = sLow;
    dom.mStrHigh.value = sHigh;
    dom.mEmaSmooth.value = ema;
    dom.mBlock.value = targetBlock;

    await fetch('/api/music_config', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            model: dom.musicModel ? dom.musicModel.value : 'facebook/musicgen-small',
            monty_mode: mMode,
            stochastic: mStoch,
            unassigned_stochastic: mUnassStoch,
            target_block: targetBlock,
            target_context: parseFloat(dom.mContext.value) || 3.6,
            target_buffer_count: parseInt(dom.mBuffer.value) || 2,
            temp: parseFloat(dom.mTemp.value) || 1.0,
            top_k: parseInt(dom.mTopK.value) || 250,
            cfg_coef: parseFloat(dom.mCfg.value) || 1.0,
            strength_low: sLow,
            strength_high: sHigh,
            ema_smooth: ema,
            wm_radius: mWmRadius
        })
    });
}

async function toggleRecording(start) {
    const endpoint = start ? '/api/recording/start' : '/api/recording/stop';
    const res = await fetch(endpoint, { method: 'POST' });
    const data = await res.json();
    if (start) {
        dom.recStatusText.textContent = "🔴 Идет запись в: " + (data.session_path || "сессию");
        dom.recStatusText.style.color = "#f43f5e";
    } else {
        dom.recStatusText.textContent = "⏹️ Сохранено: " + (data.saved_path || "готово");
        dom.recStatusText.style.color = "#10b981";
    }
}

window.addEventListener('DOMContentLoaded', async () => {
    mountGradualWmMixerUI();

    dom.fsToggleBtn.addEventListener('click', toggleFullScreen);
    dom.probeModeToggle.addEventListener('change', (e) => toggleProbeMode(e.target.checked));
    dom.btnConnectBle.addEventListener('click', connectNewBleDevice);
    dom.btnAudio.addEventListener('click', toggleAudio);

    document.getElementById('btnUploadInitImage')?.addEventListener('click', uploadVideoInitImage);
    document.getElementById('btnClearInitImage')?.addEventListener('click', clearVideoInitImage);
    document.getElementById('btnAddAgent')?.addEventListener('click', async () => {
        await fetch('/api/video/agent_manage', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ action: 'add_agent', binding: 'npc:AFz' })
        });
    });

    if (dom.videoLoreSelect) {
        dom.videoLoreSelect.addEventListener('change', switchVideoLoreFile);
    }
    if (dom.btnVideoResetGenesis) {
        dom.btnVideoResetGenesis.addEventListener('click', resetVideoGenesis);
    }
    if (dom.videoPreset) {
        dom.videoPreset.addEventListener('change', (e) => applyVideoPreset(e.target.value));
    }
    if (dom.videoRegionSelect) {
        dom.videoRegionSelect.addEventListener('change', renderSelectedVideoRegionConcepts);
    }
    if (dom.btnAddVideoConcept) {
        dom.btnAddVideoConcept.addEventListener('click', addVideoRegionConcept);
    }
    [
        dom.vStochastic, dom.vUnassignedStochastic, dom.vWmRadius
    ].forEach(inp => {
        if (inp) inp.addEventListener('input', () => updateVideoTransformerConfig(inp, 'custom'));
    });
    [
        dom.vHudMode, dom.vStepLatents, dom.vContextLatents, dom.vCfgScale,
        dom.vGainFpz, dom.vGainAfz, dom.vGainF3, dom.vGainF4, dom.vGainFcz,
        dom.vAutoBoost, dom.vActiveUserGain, dom.vInactiveBaseGain,
        dom.vNumFrames, dom.vContextRing, dom.vGeodesicLock, dom.vSteps,
        dom.vCrossBleed, dom.vCascadeRate, dom.vPsiThresh
    ].forEach(inp => {
        if (inp) inp.addEventListener('change', () => updateVideoTransformerConfig(inp, 'custom'));
    });

    dom.btnAddVision.addEventListener('click', addVisionConcept);
    dom.btnAddMusic.addEventListener('click', addMusicConcept);

    if (dom.montyModeSelect) {
        dom.montyModeSelect.addEventListener('change', onMontyModeChange);
    }
    if (dom.ladderStageSelect) {
        dom.ladderStageSelect.addEventListener('change', onLadderStageChange);
    }

    dom.diffPreset.addEventListener('change', (e) => applyPreset(e.target.value));
    if (dom.diffStochastic) {
        dom.diffStochastic.addEventListener('input', () => onManualParamChange('custom'));
    }
    if (dom.diffUnassignedStochastic) {
        dom.diffUnassignedStochastic.addEventListener('input', () => onManualParamChange('custom'));
    }
    [
        dom.diffModel, dom.diffSteps, dom.diffCfg, dom.diffStrLow, dom.diffStrHigh,
        dom.diffWorldContext, dom.diffEmaSmooth, dom.diffResolution, dom.diffTaesd
    ].forEach(inp => {
        if (inp) {
            inp.addEventListener('change', () => onManualParamChange('custom'));
        }
    });

    if (dom.musicPreset) {
        dom.musicPreset.addEventListener('change', (e) => applyMusicPreset(e.target.value));
    }
    if (dom.mStochastic) {
        dom.mStochastic.addEventListener('input', () => {
            if (dom.musicPreset) dom.musicPreset.value = 'custom';
            updateMusicConfig();
        });
    }
    if (dom.mUnassignedStochastic) {
        dom.mUnassignedStochastic.addEventListener('input', () => {
            if (dom.musicPreset) dom.musicPreset.value = 'custom';
            updateMusicConfig();
        });
    }
    [
        dom.musicModel, dom.mStrLow, dom.mStrHigh, dom.mEmaSmooth, dom.mBlock,
        dom.mContext, dom.mBuffer, dom.mTemp, dom.mTopK, dom.mCfg
    ].forEach(inp => {
        if (inp) {
            inp.addEventListener('change', () => {
                if (dom.musicPreset) dom.musicPreset.value = 'custom';
                updateMusicConfig();
            });
        }
    });

    if (dom.diffWmRadius) dom.diffWmRadius.addEventListener('input', () => onManualParamChange('custom'));
    if (dom.mWmRadius) dom.mWmRadius.addEventListener('input', () => { if (dom.musicPreset) dom.musicPreset.value = 'custom'; updateMusicConfig(); });

    dom.btnRecStart.addEventListener('click', () => toggleRecording(true));
    dom.btnRecStop.addEventListener('click', () => toggleRecording(false));

    startPushVideoStream();

    try {
        const [rV, rM, rVid] = await Promise.all([
            fetch('/api/world/concepts'),
            fetch('/api/music/concepts'),
            fetch('/api/video/state')
        ]);
        const dV = await rV.json();
        const dM = await rM.json();
        const dVid = await rVid.json();
        renderVisionConcepts(dV.concepts || []);
        renderMusicConcepts(dM.concepts || []);
        if (dVid) {
            if (dVid.sections) cachedVideoSections = dVid.sections;
            if (Array.isArray(dVid.agents)) cachedAgents = dVid.agents;
            if (dVid.is_shared_flat_lore !== undefined) {
                isSharedFlatLore = !!dVid.is_shared_flat_lore;
                const chkAll = document.getElementById('chkApplyAllAgents');
                if (chkAll) chkAll.checked = isSharedFlatLore;
            }
            if (dVid.concept_bindings) cachedConceptBindings = dVid.concept_bindings;
            renderAgentManager();
            renderSelectedVideoRegionConcepts();
        }
    } catch (err) {
        console.error("Ошибка начальной загрузки:", err);
    }
});


```

# static/index.html
```static/index.html
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="utf-8">
    <title>NeuroCanvas Unified Studio & Controller</title>
    <style>
        * { box-sizing: border-box; }
        body { 
            background: #06090e; 
            color: #cbd5e1; 
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace; 
            margin: 0; 
            padding: 16px; 
        }
        .header { 
            display: flex; 
            align-items: center; 
            justify-content: space-between; 
            border-bottom: 1px solid #1e293b; 
            padding-bottom: 8px; 
            margin-bottom: 14px; 
        }
        h1 { font-size: 17px; margin: 0; color: #00ffc8; }
        .layout { display: grid; grid-template-columns: 1fr 480px; gap: 16px; }

        .canvas-toolbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
        .toolbar-label { font-size: 11px; color: #64748b; }
        .fs-action-btn { 
            background: #1e293b; 
            border: 1px solid #38bdf8; 
            color: #00ffc8; 
            padding: 6px 12px; 
            border-radius: 4px; 
            cursor: pointer; 
            font-size: 11px; 
            font-weight: bold; 
            transition: 0.2s; 
        }
        .fs-action-btn:hover { background: #00ffc8; color: #000; }

        .canvas-box { 
            position: relative; 
            background: #000; 
            min-height: 520px; 
            display: flex; 
            align-items: center; 
            justify-content: center; 
        }
        .canvas-box img { width: 100%; height: auto; max-height: 85vh; object-fit: contain; }

        :fullscreen .canvas-box { width: 100vw; height: 100vh; cursor: none; margin: 0; padding: 0; }
        :fullscreen .canvas-box img { max-height: 100vh; width: 100vw; }

        .panel { 
            background: #0f172a; 
            padding: 12px; 
            border-radius: 8px; 
            border: 1px solid #1e293b; 
            margin-bottom: 12px; 
        }
        .panel-video {
            border: 1px solid #00ffc8;
            background: #0b1526;
        }
        h3 { 
            color: #38bdf8; 
            margin-top: 0; 
            font-size: 12px; 
            border-bottom: 1px solid #1e293b; 
            padding-bottom: 4px; 
        }
        label { display: block; margin: 5px 0 2px; color: #94a3b8; font-size: 10px; }
        select, input { 
            width: 100%; 
            padding: 6px; 
            background: #030712; 
            border: 1px solid #334155; 
            color: #fff; 
            border-radius: 4px; 
            font-family: monospace; 
            font-size: 11px; 
        }
        input[type="range"] {
            padding: 0;
            height: 18px;
            accent-color: #00ffc8;
            cursor: pointer;
        }

        .btn { 
            width: 100%; 
            padding: 8px; 
            cursor: pointer; 
            font-weight: bold; 
            border: none; 
            border-radius: 4px; 
            font-size: 11px; 
            transition: 0.2s; 
        }
        .btn-green { background: #059669; color: #fff; }
        .btn-green:hover { background: #10b981; }
        .btn-blue { background: #0284c7; color: #fff; }
        .btn-blue:hover { background: #38bdf8; color: #000; }
        .btn-audio { background: #e11d48; color: #fff; margin-bottom: 8px; }
        .btn-audio.playing { background: #059669; }
        .btn-red { background: #e11d48; color: #fff; }
        .btn-red:hover { background: #f43f5e; }
        .btn-gray { background: #334155; color: #fff; }
        .btn-fixed { width: 95px; }

        .device-card { 
            background: #131d2e; 
            border: 1px solid #334155; 
            border-radius: 6px; 
            padding: 10px; 
            margin-bottom: 8px; 
        }
        .device-card h4 { 
            margin: 0 0 4px 0; 
            color: #00ffc8; 
            font-size: 12px; 
            display: flex; 
            justify-content: space-between; 
            align-items: center; 
        }

        .sat-grid { display: grid; grid-template-columns: repeat(8, 1fr); gap: 2px; margin-top: 4px; }
        .sat-box { 
            height: 14px; 
            border-radius: 2px; 
            background: #10b981; 
            display: flex; 
            align-items: center; 
            justify-content: center; 
            font-size: 8px; 
            color: #000; 
            font-weight: bold; 
        }
        .sat-box.clip { background: #ef4444; color: #fff; animation: blink 0.5s infinite; }
        @keyframes blink { 50% { opacity: 0.3; } }

        .concept-chip { 
            display: inline-flex; 
            align-items: center; 
            background: #1e293b; 
            border: 1px solid #475569; 
            border-radius: 4px; 
            padding: 2px 6px; 
            margin: 2px 3px 0 0; 
            font-size: 11px; 
        }
        .concept-chip span { color: #00ffc8; font-weight: bold; margin-right: 5px; }
        .concept-chip.music span { color: #f43f5e; }
        .concept-chip.video-active { border-color: #fbbf24; background: #2e2612; }
        .concept-chip button { background: none; border: none; color: #f43f5e; cursor: pointer; font-weight: bold; }

        .badge { display: inline-block; padding: 2px 6px; border-radius: 3px; font-size: 10px; font-weight: bold; }
        .badge-blue { background: #0284c7; color: #fff; }
        .badge-gray { background: #475569; margin-left: 6px; }
        .badge-emerald { background: #059669; }
        .gain-badge { font-size: 10px; font-weight: bold; margin-left: 6px; color: #10b981; }

        .probe-switch { 
            background: #1e293b; 
            border: 1px solid #f59e0b; 
            padding: 8px; 
            border-radius: 6px; 
            margin-bottom: 12px; 
            display: flex; 
            align-items: center; 
            justify-content: space-between; 
            font-size: 11px; 
        }
        .probe-switch input { width: 20px; height: 20px; }

        .reg-gain-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; margin-top: 4px; }
        .reg-gain-box { background: #131d2e; border: 1px solid #334155; border-radius: 4px; padding: 4px; text-align: center; }
        .reg-gain-box.user-on { border-color: #00ffc8; background: #0c2b2e; }
        .reg-gain-box b { font-size: 10px; color: #00ffc8; display: block; margin-bottom: 2px; }

        .bar-wrap { background: #1e293b; height: 8px; border-radius: 4px; overflow: hidden; margin-top: 3px; }
        .bar-fill-stage { background: #38bdf8; height: 100%; width: 0%; transition: width 0.2s; }
        .bar-fill-psi { background: #d946ef; height: 100%; width: 0%; transition: width 0.2s; }

        .empty-state { color: #64748b; font-size: 11px; text-align: center; margin-top: 6px; }
        .empty-concepts { color: #64748b; font-size: 10px; }
        .concept-container { min-height: 24px; }
        .input-row { display: flex; gap: 6px; margin: 6px 0; }
        .flex-row { display: flex; gap: 6px; }
        .row-between { display: flex; justify-content: space-between; align-items: center; }
        .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; }
        .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }
        .grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; }
        .lag-status { font-size: 11px; color: #38bdf8; font-weight: bold; margin-bottom: 6px; }
        .monty-bar { background: #131d2e; border: 1px solid #334155; padding: 6px 8px; border-radius: 4px; font-size: 11px; color: #00ffc8; margin: 6px 0; }
        .rec-status { font-size: 10px; color: #64748b; margin-top: 4px; }
        .mt-4 { margin-top: 4px; }
        .mt-5 { margin-top: 5px; }
        .mt-6 { margin-top: 6px; }
        .mt-8 { margin-top: 8px; }
        .m-0 { margin: 0; }
        .text-10 { font-size: 10px; }
    </style>
</head>
<body>
    <header class="header">
        <h1>🧠 NeuroCanvas Production Studio (3D-DiT Video World × 2D Diffusion × MusicGen)</h1>
        <div>
            <span class="badge badge-blue" id="netBadge">HTTPS SECURE</span>
            <span class="badge badge-gray" id="recBadge">ЗАПИСЬ: ВЫКЛ</span>
        </div>
    </header>
    
    <main class="layout">
        <section>
            <div class="canvas-toolbar">
                <span class="toolbar-label">Проекция (Canvas Feed):</span>
                <button type="button" class="fs-action-btn" id="fsToggleBtn">⛶ ПОЛНЫЙ ЭКРАН (ПРОЕКТОР)</button>
            </div>
            <div class="canvas-box" id="canvasBox">
                <img id="videoStreamImg" src="/stream.mjpg" alt="Ожидание генерации...">
            </div>
        </section>

        <aside>
            <div class="probe-switch">
                <span>⚡ <b>Легковесный BLE-зонд (для слабых устройств):</b></span>
                <input type="checkbox" id="probeModeToggle">
            </div>

            <div class="panel">
                <h3>📡 Bluetooth Подключение (FreeEEG16/24)</h3>
                <button type="button" class="btn btn-green" id="btnConnectBle">+ ПОДКЛЮЧИТЬ ПЛАТУ (BLE)</button>
                <div id="deviceList"></div>
                <div id="noDevicesMsg" class="empty-state">
                    Нет активных Bluetooth плат на этой вкладке.
                </div>
            </div>

            <div class="panel">
                <h3>🪜 Режим Колонки Монти & Межрегиональная Гетерархия</h3>
                <label>Участие колонок Монти / Автономных Ботов (NPC):</label>
                <select id="montyModeSelect">
                    <option value="off" selected>🚫 ВЫКЛ (--no-monty: Только активные регионы юзера)</option>
                    <option value="missing_only">⚡ Оператор пустых регионов & NPC-ботов</option>
                    <option value="full">🧠 Полный Монти & Боты на всех агентах</option>
                </select>

                <label class="mt-6">Ступень разморозки регионов (Лестница обучения):</label>
                <select id="ladderStageSelect">
                    <option value="1" selected>Ступень 1: FCz Действия (Верх стабилен, только FCz мега-быстрый)</option>
                    <option value="2">Ступень 2: +F3/F4 Структурная Форма и Стиль</option>
                    <option value="3">Ступень 3: +AFz Композиционная Матрёшка (A ⊃ B)</option>
                    <option value="4">Ступень 4: +Fpz Полная Гетерархия и Колесо Эпох</option>
                </select>
                <div id="montyStatusBar" class="monty-bar">
                    Loss (MSE): 0.0200 | Persistence: 0.00 | Surprise: 0.00
                </div>
            </div>

            <div class="panel panel-video">
                <h3 style="color:#00ffc8;">🎬 3D-DiT Видео-Мир (Менеджер Агентов & 96,000-D Рабочая Память)</h3>
                <div id="videoLagStatus" class="lag-status">
                    3D-DiT: Ожидание подключения порта 6007...
                </div>

                <label>Манифест Мира / Региональный Лор (.json / .txt):</label>
                <div class="input-row">
                    <select id="videoLoreSelect">
                        <option value="configs/mode_03_semantic_maze_gm.json">configs/mode_03_semantic_maze_gm.json</option>
                    </select>
                    <button type="button" class="btn btn-blue btn-fixed" id="btnVideoResetGenesis">🔄 СБРОС</button>
                </div>
                
                <label class="mt-4">🖼️ Стартовый кадр (только для 1-го шага, отменяется кнопкой ✕):</label>
                <div class="input-row">
                    <input type="file" id="videoInitImageInput" accept="image/*" style="padding:3px; font-size:10px;">
                    <button type="button" class="btn btn-green btn-fixed" id="btnUploadInitImage">🖼️ СТАРТ</button>
                    <button type="button" class="btn btn-gray" id="btnClearInitImage" style="width:38px;" title="Отменить картинку и сбросить генезис">✕</button>
                </div>
                <div id="initImageStatus" style="font-size:10px; color:#64748b; margin-top:-2px; margin-bottom:4px;"></div>

                <div class="grid-2 mt-4">
                    <div>
                        <label>Режим динамики 3D-DiT (Пресеты):</label>
                        <select id="videoPreset">
                            <option value="meditation">🧘 Стазис / Фиксация (Rad 0.08, Ctx 2)</option>
                            <option value="balanced" selected>⚖️ Живой Морфинг (Rad 0.35, Ctx 1)</option>
                            <option value="dynamic">⚡ Бурный Катализ (Rad 0.65, Ctx 1)</option>
                            <option value="custom">🛠️ Пользовательский</option>
                        </select>
                    </div>
                    <div>
                        <label>Дебаг-HUD поверх видео:</label>
                        <select id="vHudMode">
                            <option value="off">🚫 Чистый мир (Без HUD)</option>
                            <option value="minimal" selected>📊 Только строка RTF</option>
                            <option value="full">🔬 Полный Дебаг-HUD (4 Агента)</option>
                        </select>
                    </div>
                </div>

                <div class="grid-2 mt-4">
                    <div>
                        <label>Прогресс Реакции (dS%): <b id="afzStageTxt" style="color:#38bdf8;">0%</b></label>
                        <div class="bar-wrap"><div class="bar-fill-stage" id="afzStageBar"></div></div>
                    </div>
                    <div>
                        <label>Резонанс Катализатора: <b id="fpzPsiTxt" style="color:#d946ef;">0%</b></label>
                        <div class="bar-wrap"><div class="bar-fill-psi" id="fpzPsiBar"></div></div>
                    </div>
                </div>
                
                <div class="mt-6">
                    <label>🧭 Радиус области концепта 3D-DiT (0.05 = Фиксация | 0.35 = Морфинг | 0.75 = Ураган S³): <b id="vWmRadiusVal" style="color:#fbbf24;">0.35</b></label>
                    <input type="range" id="vWmRadius" min="0.02" max="0.85" step="0.02" value="0.35">
                </div>
                <div class="mt-4">
                    <label>🎯 Стохастика Активных Агентов 3D-DiT (0.00 = 100% Рабочая Память | 1.00 = Коробка LTX): <b id="vStochVal" style="color:#00ffc8;">0.00</b></label>
                    <input type="range" id="vStochastic" min="0" max="1" step="0.05" value="0.00">
                </div>
                <div class="mt-4">
                    <label>🌌 Стохастика Пустых Регионов / Неактивных Ботов: <b id="vUnassStochVal" style="color:#38bdf8;">0.00</b></label>
                    <input type="range" id="vUnassignedStochastic" min="0" max="1" step="0.05" value="0.00">
                </div>

                <div id="agentManagerHeader" class="row-between mt-6">
                    <label class="m-0" style="color:#00ffc8; font-weight:bold;">🤖 Менеджер Агентов Мира (Активные / Неактивные):</label>
                    <button type="button" class="btn btn-green" id="btnAddAgent" style="width:auto; padding:3px 8px; font-size:10px;">+ АГЕНТ</button>
                </div>
                <div id="agentManagerList" class="mt-4" style="display:flex; flex-direction:column; gap:4px;"></div>

                <div class="row-between mt-6">
                    <label class="m-0">Пул концептов (<b id="selectedAgentLabel" style="color:#fbbf24;">e0</b>):</label>
                    <label class="m-0" style="display:inline-flex; align-items:center; gap:4px; cursor:pointer; color:#38bdf8;">
                        <input type="checkbox" id="chkApplyAllAgents" style="width:13px; height:13px;"> Общий пул (все агенты)
                    </label>
                </div>
                <select id="videoRegionSelect" style="display:none;">
                    <option value="FCZ" selected>FCZ</option>
                </select>
                <div id="videoRegionConceptList" class="concept-container mt-4"></div>
                <div class="input-row">
                    <input type="text" id="newVideoRegionInput" placeholder="Добавить новый концепт выбранному агенту...">
                    <button type="button" class="btn btn-green btn-fixed" id="btnAddVideoConcept">+ КОНЦЕПТ</button>
                </div>

                <div class="grid-4 mt-6">
                    <div>
                        <label>Новых лат.кадров:</label>
                        <select id="vStepLatents">
                            <option value="1">1 лат (0.5с)</option>
                            <option value="2" selected>2 лат (1.0с)</option>
                            <option value="3">3 лат (1.5с)</option>
                        </select>
                    </div>
                    <div>
                        <label>Контекст (лат):</label>
                        <select id="vContextLatents">
                            <option value="1" selected>1 лат (Живой)</option>
                            <option value="2">2 лат (Плавный)</option>
                            <option value="3">3 лат (Память)</option>
                        </select>
                    </div>
                    <div>
                        <label>Шаги DiT:</label>
                        <input type="number" id="vSteps" value="8" min="3" max="18" step="1">
                    </div>
                    <div>
                        <label>CFG Контраст:</label>
                        <input type="number" id="vCfgScale" value="1.0" min="1.0" max="5.5" step="0.2">
                    </div>
                </div>

                <div style="display:none;">
                    <div id="vBoxFpz"><input type="number" id="vGainFpz" value="0.06"></div>
                    <div id="vBoxAfz"><input type="number" id="vGainAfz" value="0.08"></div>
                    <div id="vBoxF3"><input type="number" id="vGainF3" value="0.08"></div>
                    <div id="vBoxF4"><input type="number" id="vGainF4" value="0.10"></div>
                    <div id="vBoxFcz"><input type="number" id="vGainFcz" value="0.92"></div>
                    <select id="vAutoBoost"><option value="1" selected>1</option></select>
                    <input type="number" id="vActiveUserGain" value="0.92">
                    <input type="number" id="vInactiveBaseGain" value="0.06">
                    <input type="number" id="vGeodesicLock" value="0.35">
                    <select id="vNumFrames"><option value="17" selected>17</option></select>
                    <select id="vContextRing"><option value="9" selected>9</option></select>
                    <input type="number" id="vCrossBleed" value="0.25">
                    <input type="number" id="vCascadeRate" value="1.0">
                    <input type="number" id="vPsiThresh" value="0.55">
                </div>
            </div>

            <div class="panel">
                <h3>🎨 2D-Диффузия Картинок (LCM / SD-Turbo / SDXL)</h3>
                <div id="diffLagStatus" class="lag-status">
                    Буфер: 0.00с | FPS: 0.0 | Шаги: 2 | 512×384 | TAESD+Color 🟢
                </div>

                <label>Активный пул 2D-образов (Пусто = Свободный дрейф вокруг средней точки):</label>
                <div id="visionConceptList" class="concept-container"></div>
                <div class="input-row">
                    <input type="text" id="newVisionInput" placeholder="Новый 2D визуальный образ...">
                    <button type="button" class="btn btn-green btn-fixed" id="btnAddVision">+ ОБРАЗ</button>
                </div>
                
                <label class="mt-6">Архитектура 2D-модели (GPU VRAM):</label>
                <select id="diffModel">
                    <option value="lcm" selected>⚡ LCM Dreamshaper v7 (SD 1.5 | 2.2 GB VRAM)</option>
                    <option value="sd-turbo">🚀 SD-Turbo (SD 2.1 | 2.8 GB VRAM)</option>
                    <option value="sdxl-turbo">💎 SDXL-Turbo (SDXL 1.0 | 6.5 GB VRAM)</option>
                </select>

                <label class="mt-8">Режим динамики 2D-диффузии (Пресеты):</label>
                <select id="diffPreset">
                    <option value="meditation">🧘 Глубокая медитация (Steps 0, Ctx 0.30, EMA 0.28)</option>
                    <option value="balanced" selected>⚖️ Баланс / Авто-Реалтайм (Steps 0 Авто, Ctx 0.18, EMA 0.12)</option>
                    <option value="dynamic">⚡ Мгновенный отклик (Steps 2, Ctx 0.05, EMA 0.05)</option>
                    <option value="custom">🛠️ Пользовательский (Ручная настройка)</option>
                </select>

                <div class="mt-6">
                    <label>🎯 Стохастика Активных Регионов 2D (0.00 = 100% Управление мозгом | 1.00 = Полное отключение управления): <b id="diffStochVal" style="color:#00ffc8;">0.00</b></label>
                    <input type="range" id="diffStochastic" min="0" max="1" step="0.05" value="0.00">
                </div>
                <div class="mt-4">
                    <label>🌌 Стохастика Пустых Регионов (без девайса и Монти) (1.00 = Живой фон | 0.00 = Строгий режим для учёных без статистики): <b id="diffUnassStochVal" style="color:#38bdf8;">1.00</b></label>
                    <input type="range" id="diffUnassignedStochastic" min="0" max="1" step="0.05" value="1.00">
                </div>
                
                <div class="mt-4">
                    <label>🧭 Радиус области концепта 2D (0.05 = Строго внутри концепта | 0.50 = Далекий поиск): <b id="diffWmRadiusVal" style="color:#fbbf24;">0.15</b></label>
                    <input type="range" id="diffWmRadius" min="0.02" max="0.80" step="0.02" value="0.15">
                </div>

                <div class="grid-3 mt-6">
                    <div>
                        <label>Размер картинки:</label>
                        <select id="diffResolution">
                            <option value="384x288">384×288 (Турбо)</option>
                            <option value="448x336">448×336 (Быстро)</option>
                            <option value="512x384" selected>512×384 (Стандарт)</option>
                            <option value="640x480">640×480 (HD)</option>
                            <option value="768x576">768×576 (Ultra)</option>
                        </select>
                    </div>
                    <div>
                        <label>Энкодер + Цвет:</label>
                        <select id="diffTaesd">
                            <option value="1" selected>⚡ TAESD + Авто-Цвет</option>
                            <option value="0">🎨 Full VAE (Без корр.)</option>
                        </select>
                    </div>
                    <div>
                        <label>Шаги (0 = Авто):</label>
                        <input type="number" id="diffSteps" value="0" min="0" max="8" step="1">
                    </div>
                </div>

                <div class="grid-4 mt-4">
                    <div><label>CFG:</label><input type="number" id="diffCfg" value="1.0" min="0.0" max="3.0" step="0.1"></div>
                    <div><label>Min Str:</label><input type="number" id="diffStrLow" value="0.50" min="0.30" max="0.80" step="0.05"></div>
                    <div><label>Max Str:</label><input type="number" id="diffStrHigh" value="0.85" min="0.50" max="0.95" step="0.05"></div>
                    <div><label>Связность:</label><input type="number" id="diffWorldContext" value="0.18" min="0.00" max="0.60" step="0.04"></div>
                </div>
                <div class="mt-4">
                    <label>EMA Плавность мысли:</label>
                    <input type="number" id="diffEmaSmooth" value="0.12" min="0.02" max="0.50" step="0.02">
                </div>
            </div>

            <div class="panel">
                <h3>🔊 Музыкальный генератор (MusicGen 32 kHz)</h3>
                <button type="button" id="btnAudio" class="btn btn-audio">▶️ ВКЛЮЧИТЬ LIVE ЗВУК</button>
                <audio id="neuroAudio" preload="none"></audio>
                
                <div id="musicLagStatus" class="lag-status">
                    Буфер: 0.0 с (0 чанков) | RTF: 1.0x | DynStr: 0.25
                </div>

                <label>Активные музыкальные темы (Пусто = Свободный дрейф по словарю T5):</label>
                <div id="musicConceptList" class="concept-container"></div>
                <div class="input-row">
                    <input type="text" id="newMusicInput" placeholder="Новая музыкальная тема...">
                    <button type="button" class="btn btn-green btn-fixed" id="btnAddMusic">+ ТЕМА</button>
                </div>
                
                <label class="mt-6">Модель MusicGen (GPU VRAM):</label>
                <select id="musicModel">
                    <option value="facebook/musicgen-small" selected>⚡ MusicGen Small (300M | 1.5 GB VRAM)</option>
                    <option value="facebook/musicgen-medium">🎵 MusicGen Medium (1.5B | 4.2 GB VRAM)</option>
                    <option value="facebook/musicgen-melody">🎹 MusicGen Melody (1.5B | 4.5 GB VRAM)</option>
                    <option value="facebook/musicgen-large">💎 MusicGen Large (3.3B | 8.5 GB VRAM)</option>
                </select>

                <label class="mt-8">Сила влияния рабочей памяти на музыку (Пресеты):</label>
                <select id="musicPreset">
                    <option value="meditation">🧘 Удержание темы (Ctx 3.6с, Str 0.12-0.45, EMA 0.35)</option>
                    <option value="balanced" selected>⚖️ Баланс / Морфинг (Ctx 3.6с, Str 0.25-0.80, EMA 0.20)</option>
                    <option value="dynamic">⚡ Быстрый отклик на мозг (Ctx 2.4с, Str 0.40-0.95, EMA 0.08)</option>
                    <option value="custom">🛠️ Пользовательский (Ручная настройка)</option>
                </select>

                <div class="mt-6">
                    <label>🎯 Стохастика Активных Регионов Музыки (0.00 = 100% Управление мозгом | 1.00 = Полное отключение управления): <b id="mStochVal" style="color:#00ffc8;">0.00</b></label>
                    <input type="range" id="mStochastic" min="0" max="1" step="0.05" value="0.00">
                </div>
                <div class="mt-4">
                    <label>🌌 Стохастика Пустых Регионов (без девайса и Монти) (1.00 = Обычный псайтранс | 0.00 = Строгий режим для учёных без статистики): <b id="mUnassStochVal" style="color:#38bdf8;">1.00</b></label>
                    <input type="range" id="mUnassignedStochastic" min="0" max="1" step="0.05" value="1.00">
                </div>
                
                <div class="mt-4">
                    <label>🧭 Радиус области концепта Музыки (0.05 = Железный грув жанра | 0.50 = Широкая модуляция): <b id="mWmRadiusVal" style="color:#fbbf24;">0.15</b></label>
                    <input type="range" id="mWmRadius" min="0.02" max="0.80" step="0.02" value="0.15">
                </div>

                <div class="grid-3 mt-6">
                    <div><label>Min Str (Покой):</label><input type="number" id="mStrLow" value="0.25" min="0.05" max="0.80" step="0.05"></div>
                    <div><label>Max Str (Импульс):</label><input type="number" id="mStrHigh" value="0.80" min="0.20" max="0.98" step="0.05"></div>
                    <div><label>EMA Плавность:</label><input type="number" id="mEmaSmooth" value="0.20" min="0.04" max="0.60" step="0.02"></div>
                </div>

                <div class="grid-3 mt-4">
                    <div><label>Блок (0 = Авто-Мин):</label><input type="number" id="mBlock" value="0" step="0.1" min="0" max="4.0"></div>
                    <div><label>Контекст (сек):</label><input type="number" id="mContext" value="3.6" step="0.2" min="0.2" max="6.0"></div>
                    <div><label>Буфер (чанков):</label><input type="number" id="mBuffer" value="2" min="1" max="5"></div>
                </div>
                <div class="grid-3 mt-4">
                    <div><label>Temp (0.2-2.0):</label><input type="number" id="mTemp" value="1.0" step="0.1"></div>
                    <div><label>Top-K:</label><input type="number" id="mTopK" value="250" step="10"></div>
                    <div><label>CFG Coef:</label><input type="number" id="mCfg" value="1.0" step="0.1"></div>
                </div>
            </div>

            <div class="panel">
                <h3>📼 Сессионная запись (ЭЭГ + Видео + Музыка + Теги)</h3>
                <div class="flex-row">
                    <button type="button" id="btnRecStart" class="btn btn-red">🔴 СТАРТ ЗАПИСИ</button>
                    <button type="button" id="btnRecStop" class="btn btn-gray">⏹️ СТОП</button>
                </div>
                <div id="recStatusText" class="rec-status">Запись не активна</div>
            </div>
        </aside>
    </main>

    <template id="deviceCardTemplate">
        <div class="device-card">
            <h4>
                <span class="device-title-name">FreeEEG16</span>
                <span class="badge badge-emerald">ONLINE</span>
            </h4>
            
            <label>Субъект:</label>
            <input type="text" class="device-user-input">
            
            <label>Кортикальная зона (10-20 EEG):</label>
            <select class="device-role-select">
                <option value="FCz" selected>FCz — SMA (Действия, влияющие на сенсинг / Движение)</option>
                <option value="Pz">Pz — Теменной навигационный центр (Пространственный вектор)</option>
                <option value="Cz">Cz — Сенсомоторный центр</option>
                <option value="AFz">AFz — Правила форм и стилей (A ⊃ B / Макросцена)</option>
                <option value="Fpz">Fpz — BA 10 Правила правил (⚡ Ψ-Атака / Эпоха)</option>
                <option value="F3">F3  — Левый dlPFC (ON-Формы действий)</option>
                <option value="F4">F4  — Правый dlPFC (OFF-Стили действий / Контекст)</option>
                <option value="Oz">Oz  — Первичная зрительная кора (Сенсорный базис)</option>
            </select>

            <div class="row-between mt-5">
                <label class="m-0">Усиление PGA (ADS131M08):</label>
                <span class="gain-badge">✓ Проверено (4x)</span>
            </div>
            <select class="device-gain-select">
                <option value="4">4x (Дефолт прошивки)</option>
                <option value="8">8x</option>
                <option value="16">16x (Стандарт ЭЭГ)</option>
                <option value="32">32x (Высокая чувствительность)</option>
            </select>

            <div class="row-between mt-6 text-10">
                <span class="device-rate-text">0 Гц</span>
                <span class="device-loss-text">Потерь: 0 (0.00%)</span>
            </div>

            <label class="mt-4">Аппаратный клиппинг (24-bit Rail):</label>
            <div class="sat-grid"></div>
        </div>
    </template>

    <template id="conceptChipTemplate">
        <div class="concept-chip">
            <span class="concept-text"></span>
            <button type="button" class="concept-remove-btn" title="Удалить">✕</button>
        </div>
    </template>

    <script src="/static/app.js"></script>
</body>
</html>

```

# lore/video_lore_psy.txt
```lore/video_lore_psy.txt
# ===================================================================================
# LORE: 3D-DiT VIDEO TRANSFORMER PSYTRANCE FRACTALS (lore/video_lore_psy.txt)
# ===================================================================================

[FPZ]
seamless full-screen abstract 3D psychedelic fractal geometry, visionary shader art, infinite multidimensional sacred geometry tunnel, pure abstract mathematics

[AFZ]
intricate recursive Mandelbulb and Julia set 3D fractals, interlocking hyperbolic sacred geometry mandalas, symmetrical kaleidoscopic architecture

[F3]
razor-sharp crystalline fractal filigree, hyper-detailed geometric sacred lattice, glowing golden ratio spirals, crisp high-contrast neon wireframe edges

[F4]
ultraviolet blacklight fluoro neon palette, electric cyan, acid magenta, deep cosmic indigo and bioluminescent gold, glowing plasma shaders, 8k sharp focus

[FCZ]
hypnotic 145 BPM psytrance rhythm-synchronized fractal morphing, fast infinite zoom forward through the center of the glowing mandala tunnel
hypnotic 145 BPM psytrance rhythm-synchronized kaleidoscopic folding, spiraling clockwise rotation of crystalline mandala rings
hypnotic 145 BPM psytrance rhythm-synchronized geometric expansion, pulsing outward shockwaves of bioluminescent fractal Filigree
hypnotic 145 BPM psytrance rhythm-synchronized stationary resonance, breathing symmetrical sacred geometry core

[NEGATIVE]
people, person, human, crowd, audience, silhouette, face, eyes, hands, body, dancer, DJ, stage, concert, festival, trees, room, floor, walls, blurry, low resolution, washed out, text, watermark

```

# lore/elemental_shrine_lore.txt
```lore/elemental_shrine_lore.txt
# ===================================================================================
# LORE 2: ELEMENTAL SHRINE TRIAL & DOMAIN EXPANSION (SINGLE-SCREEN QUEST / DUEL)
# ===================================================================================
# Никакого лабиринта! Один фиксированный экран древнего святилища стихий:
# - Fpz (Правила правил): Переход между Физическим Святилищем и Астральным Измерением (Психическая атака).
# - AFz (Правила сцены): Стадии открытия древних каменных врат (Запечатаны -> Левый факел -> Оба факела и открытие врат).
# - F3  (Форма стихии): Геометрия манифестации (Огненные клинки / Водяные вихри / Молнии).
# - F4  (Стиль и атмосфера): Энергетическое свечение и частицы вокруг мага и жаровен.
# - FCz (Быстрые действия): Мгновенные касты, удары стихией в левую/правую жаровню и концентрация.

[FPZ]
wide stationary camera view of an ancient stone elemental temple courtyard, two large unlit bronze braziers on left and right in foreground, giant sealed carved stone gate in background, clear composition
surreal cosmic astral domain expansion, inverted gravity floating temple ruins, glowing purple psychic energy sky, reality-warping mental attack dimension, high contrast

[AFZ]
sealed ancient stone gate with dormant grey runes, two dark unlit bronze braziers on left and right sides of the altar
left bronze brazier erupting with bright roaring fire, half of the stone gate runes glowing golden, right brazier still unlit
both left and right bronze braziers blazing with elemental fire, giant stone gate glowing brightly and sliding open to reveal a blinding golden portal

[F3]
sharp crystalline pyro flame blades and geometric fire arcs, crisp structural edges, solid stone pillars
spiraling hydro water vortexes and sharp ice lances, crisp refractive geometry, solid stone pillars
jagged electro lightning bolts and plasma arcs, sharp high-contrast geometry, solid stone pillars

[F4]
warm amber firelight reflections on dark wet basalt floor, floating glowing embers, cinematic dramatic lighting, 8k sharp focus
cool bioluminescent cyan mist and glowing water droplets, mystical temple illumination, 8k sharp focus
intense violet electrical aura, glowing ozone sparks, high voltage atmospheric lighting, 8k sharp focus

[FCZ]
robes-clad elemental mage in center casting a blazing fireball strike towards the left bronze brazier
robes-clad elemental mage in center unleashing atwin elemental surge towards the right bronze brazier
robes-clad elemental mage in center raising hands to channel a massive vertical pillar of light into the stone gate
robes-clad elemental mage in center standing in calm meditative stance with orbiting elemental spheres

[NEGATIVE]
maze, labyrinth, top-down map, blurry, morphed gate, disappearing braziers, camera shake, extreme close-up, low resolution, washed out colors, text, watermark

```

# lore/video_lore_ball.txt
```lore/video_lore_ball.txt
[FPZ]
white ball in black void

[AFZ]
white ball in black void

[F3]
white ball in black void

[F4]
white ball in black void

[FCZ]
white ball in black void moving up
white ball in black void moving down
white ball in black void moving left
white ball in black void moving right

[NEGATIVE]


```

# lore/maze_lore.txt
```lore/maze_lore.txt
[FPZ]
overhead top-down view of a simple 5x5 stone maze, clear wide corridors, glowing green exit portal at the corner, simple layout visible from above

[AFZ]
spacious stone corridors, wide walkways, simple 90 degree turns, open layout

[F3]
giant dark obsidian stone blocks as walls, crisp sharp edges, high contrast between walls and floor

[F4]
cinematic overhead lighting, polished dark basalt floor, sharp focus, clean architectural detail

[FCZ]
giant bright luminous golden-cyan plasma sphere avatar taking up half the corridor, rolling smoothly forward
giant bright luminous golden-cyan plasma sphere avatar rolling along the wide stone corridor
giant bright luminous golden-cyan plasma sphere avatar turning around the stone corner
giant bright luminous golden-cyan plasma sphere avatar hovering and pulsing with bright energy

[NEGATIVE]
extreme close-up, macro photography, 13x13, tiny grid, green wireframe, green matrix, tilted camera, first person view, broken walls, blurry, low resolution

```

# lore/video_lore_plain_psy.txt
```lore/video_lore_plain_psy.txt
moving through psychedelic fractals

```

# lore/world_lore_psy.txt
```lore/world_lore_psy.txt
psychedelic fractals

```

# lore/music_lore.txt
```lore/music_lore.txt
vast cold ambient drone
reverberant icy pads
glacial slow swells
dense tribal percussion
humid jungle polyrhythms
organic wooden textures
medieval brass fanfare
stone cathedral reverb
ancient war drums
dark turbulent bass
rolling timpani waves
massive orchestral swell
deep space dark drone
zero gravity texture
cosmic sub bass hum
alien microtonal vocals
unusual strange scales
atmospheric world music
cyberpunk gritty synth
neon soaked dark techno
rain texture beats
minimal architectural techno
precise geometric beats
glass synth stabs
lofi melancholic rain
soft vinyl crackle
mellow jazz chords

```

# lore/music_lore_psy.txt
```lore/music_lore_psy.txt
psytrance

```

# lore/world_lore.txt
```lore/world_lore.txt
giant snowy mountain peak
rocky cliffs
clear blue sky
dense lush green tropical jungle
giant trees
vines
sunlight piercing through leaves
ancient medieval stone castle fortress towers
daytime
open stormy dark blue ocean
pure water surface
giant ocean waves
sea foam
no land
deep outer space
glowing colorful nebula
bright stars
galaxy
spherical alien planet with atmosphere
continents and oceans in space
futuristic cyberpunk city street
neon lights
rain
glowing signs
modern glass skyscraper buildings
downtown city
geometric architecture

```

# configs/mode_04_forest_neuro_ritual.json
```configs/mode_04_forest_neuro_ritual.json
{
  "world_name": "Mode_04_Forest_Fork_Neuro_Ritual_of_Initiation",
  "arena_context_desc": "cinematic top-down view of a mystical ancient ritual forest clearing at night with glowing moss and dark obsidian roots",
  "static_hold_desc": "still dark ancient forest clearing with motionless roots and silent moss",
  "negative_desc": "gravel, sand, dirt, brown mud, blurry, noisy, text, watermark, box, cage, wireframe, modern buildings, cars, daytime glare",
  "archetypes": {
    "e0_s0": {
      "element_tag": "FCz_LEFT_PATH",
      "role_tag": "WM_SEEKER",
      "display_name": "e0:Left-Lantern[S0]",
      "essence_desc": "a glowing cyan-blue spirit lantern floating along the left fern trail",
      "action_desc": "casts piercing sapphire light beams toward the left fork of the forest",
      "defense_desc": "sapphire lantern ward",
      "impact_effect_desc": "illuminating the left thicket"
    },
    "e0_s1": {
      "element_tag": "FCz_CENTER_PATH",
      "role_tag": "WM_SEEKER",
      "display_name": "e0:Center-Torch[S1]",
      "essence_desc": "a blazing golden ritual torch advancing straight down the central aisle",
      "action_desc": "projects radiant solar rings straight ahead through the sacred grove",
      "defense_desc": "golden fire aura",
      "impact_effect_desc": "parting the central canopy"
    },
    "e0_s2": {
      "element_tag": "FCz_RIGHT_PATH",
      "role_tag": "WM_SEEKER",
      "display_name": "e0:Right-Thurible[S2]",
      "essence_desc": "a swinging crimson-violet ritual censer drifting toward the right root path",
      "action_desc": "releases swirling magenta-gold incense waves into the right forest fork",
      "defense_desc": "ritual incense veil",
      "impact_effect_desc": "awakening the right grove"
    },
    "e1_s0": {
      "element_tag": "AFz_THICKET",
      "role_tag": "WM_FOREST",
      "display_name": "e1:Emerald-Arch[S0]",
      "essence_desc": "an overarching emerald-green canopy of giant bioluminescent ferns",
      "action_desc": "parts its glowing green fronds to open a living archway in the woods",
      "defense_desc": "interwoven fern vault",
      "impact_effect_desc": "framing the forest stage"
    },
    "e1_s1": {
      "element_tag": "AFz_SHRINE",
      "role_tag": "WM_FOREST",
      "display_name": "e1:Jade-Root-Circle[S1]",
      "essence_desc": "a sacred amphitheater of intertwining jade-green glowing tree roots",
      "action_desc": "unfurls luminous moss petals across the forest floor like a ritual mandala",
      "defense_desc": "living root sanctuary",
      "impact_effect_desc": "summoning the forest spirit"
    },
    "e1_s2": {
      "element_tag": "AFz_COLONNADE",
      "role_tag": "WM_FOREST",
      "display_name": "e1:Amber-Sequoia-Hall[S2]",
      "essence_desc": "a towering cathedral of ancient amber-gold tree trunks with glowing sap veins",
      "action_desc": "resonates with concentric golden ripples through the woodland pillars",
      "defense_desc": "ancient bark columns",
      "impact_effect_desc": "channeling canopy light"
    },
    "e2_s0": {
      "element_tag": "F3_TOTEM_STAG",
      "role_tag": "WM_SPIRIT",
      "display_name": "e2:Crystal-Stag[S0]",
      "essence_desc": "a majestic translucent white-violet crystal stag spirit with branching antlers",
      "action_desc": "steps into the clearing as its antlers refract golden-violet starlight",
      "defense_desc": "crystalline antler crown",
      "impact_effect_desc": "blessing the crossroads"
    },
    "e2_s1": {
      "element_tag": "F3_TOTEM_MOTHS",
      "role_tag": "WM_SPIRIT",
      "display_name": "e2:Mask-Swarm[S1]",
      "essence_desc": "a swirling chorus of luminescent amethyst-and-cyan ritual moth masks",
      "action_desc": "dances in a hypnotic spiral around the clearing, folding space and shadows",
      "defense_desc": "whirling mask chorus",
      "impact_effect_desc": "transmuting the forest air"
    },
    "e2_s2": {
      "element_tag": "F3_TOTEM_IDOL",
      "role_tag": "WM_SPIRIT",
      "display_name": "e2:Obsidian-Totem[S2]",
      "essence_desc": "a carved magenta-gold obsidian totem monolith with glowing rune eyes",
      "action_desc": "projects geometric forcefields of violet light across the mossy crossroads",
      "defense_desc": "runic monolith ward",
      "impact_effect_desc": "calling down the omen"
    },
    "e3_s3": {
      "element_tag": "F4_OMEN_MIST",
      "role_tag": "WM_OMEN",
      "display_name": "e3:Silver-Vortex[S3]",
      "essence_desc": "a swirling silver-cyan ritual mist vortex over a mirror-like forest pool",
      "action_desc": "ripples with liquid starlight that reflects and transforms the seeker's flame",
      "defense_desc": "mirror water eddy",
      "impact_effect_desc": "cleansing the seeker"
    },
    "e3_s4": {
      "element_tag": "F4_OMEN_STORM",
      "role_tag": "WM_OMEN",
      "display_name": "e3:Lightning-Font[S4]",
      "essence_desc": "a crackling cobalt-gold ritual lightning font suspended above the roots",
      "action_desc": "arcs with branching electric-gold tendrils that recharge the spirit lantern",
      "defense_desc": "high-voltage corona",
      "impact_effect_desc": "igniting new intent"
    },
    "e3_s5": {
      "element_tag": "F4_OMEN_NOVA",
      "role_tag": "WM_OMEN",
      "display_name": "e3:Crimson-Eclipse[S5]",
      "essence_desc": "a blazing ruby-and-gold astral eclipse ring hovering in the forest clearing",
      "action_desc": "pulsates with ceremonial solar shockwaves thatrebirth the traveler's light",
      "defense_desc": "astral eclipse halo",
      "impact_effect_desc": "completing the initiation cycle"
    }
  },
  "stages": [
    {
      "global_stage": 1,
      "stage_title": "Act_I_The_Fork_Choice_Seeker_Parts_The_Forest",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_s0", "e0_s1", "e0_s2"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s0", "e1_s1", "e1_s2"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s3", "e3_s4", "e3_s5"]}
      ],
      "quest": {
        "active_slot_idx": 1,
        "catalyst_slot_idx": 0,
        "driver_tag": "CAT(e0->e1)",
        "reaction_formula": "e0[CAT:SEEKER] + e1[SUB:FOREST] --> e0[INV] + e1[PATH_OPENED]",
        "ongoing_hypothesis": "the dark forest canopy stands closed before the floating ritual light at the crossroads",
        "completed_hypothesis": "the ritual light illuminates the chosen fork and the glowing forest trees part into a luminous archway",
        "failed_hypothesis": "the forest shadows swallow the trail",
        "completion_gain": 3.5,
        "entropy_drain": 0.2
      }
    },
    {
      "global_stage": 2,
      "stage_title": "Act_II_The_Awakening_Forest_Summons_Totem_Spirit",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_s0", "e0_s1", "e0_s2"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s1", "e1_s2", "e1_s0"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s3", "e3_s4", "e3_s5"]}
      ],
      "quest": {
        "active_slot_idx": 2,
        "catalyst_slot_idx": 1,
        "driver_tag": "CAT(e1->e2)",
        "reaction_formula": "e1[CAT:FOREST] + e2[SUB:SPIRIT] --> e1[INV] + e2[SPIRIT_MANIFEST]",
        "ongoing_hypothesis": "the glowing forest clearing is quiet as shadows gather near the roots",
        "completed_hypothesis": "bioluminescent emerald and golden tree roots awaken a radiant crystal totem spirit in the center of the grove",
        "failed_hypothesis": "the spirit dissolves into darkness",
        "completion_gain": 3.5,
        "entropy_drain": 0.2
      }
    },
    {
      "global_stage": 3,
      "stage_title": "Act_III_The_Invocation_Spirit_Calls_Elemental_Omen",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_s0", "e0_s1", "e0_s2"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s1", "e1_s2", "e1_s0"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s1", "e2_s2", "e2_s0"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s3", "e3_s4", "e3_s5"]}
      ],
      "quest": {
        "active_slot_idx": 3,
        "catalyst_slot_idx": 2,
        "driver_tag": "CAT(e2->e3)",
        "reaction_formula": "e2[CAT:SPIRIT] + e3[SUB:OMEN] --> e2[INV] + e3[OMEN_IGNITED]",
        "ongoing_hypothesis": "the crystal totem spirit stands before the calm dark forest pool",
        "completed_hypothesis": "violet-gold beams from the totem spirit ignite a swirling elemental omen of lightning and astral fire",
        "failed_hypothesis": "the elemental omen fades into mist",
        "completion_gain": 3.5,
        "entropy_drain": 0.2
      }
    },
    {
      "global_stage": 4,
      "stage_title": "Act_IV_The_Initiation_Omen_Transmutes_The_Seeker",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_s0", "e0_s1", "e0_s2"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s0", "e1_s1", "e1_s2"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s4", "e3_s5", "e3_s3"]}
      ],
      "quest": {
        "active_slot_idx": 0,
        "catalyst_slot_idx": 3,
        "driver_tag": "CAT(e3->e0)",
        "reaction_formula": "e3[CAT:OMEN] + e0[SUB:SEEKER] --> e3[INV] + e0[SEEKER_REBORN]",
        "ongoing_hypothesis": "the seeker's ritual light hovers before the surging elemental omen",
        "completed_hypothesis": "the astral omen engulfs and transmutes the seeker's flame into a new radiant form for the next forest fork",
        "failed_hypothesis": "the seeker's light is extinguished",
        "completion_gain": 3.5,
        "entropy_drain": 0.2
      }
    }
  ]
}

```

# configs/mode_06_black_smoker_ecosphere.json
```configs/mode_06_black_smoker_ecosphere.json
{
  "world_name": "Mode_06_Black_Smoker_Autocatalytic_Boundary_Ecosphere",
  "arena_context_desc": "static close-up underwater camera view of a dark volcanic hydrothermal chimney on the deep ocean floor, high contrast realistic documentary footage",
  "static_hold_desc": "dormant dark volcanic rock chimney in cold still deep blue ocean water without plumes",
  "negative_desc": "blurry, distorted, neon blob, cartoon, flat circles, text, watermark, human, diver, surface sky, camera shake",
  "archetypes": {
    "e0_plume": {
      "element_tag": "VENT_PLUME",
      "role_tag": "WM_AGENT",
      "display_name": "e0:Hot-Plume",
      "essence_desc": "a roaring jet of superheated black-and-amber mineral smoke erupting from the volcanic chimney",
      "action_desc": "pumps billowy hot mineral-rich clouds and glowing orange heat shimmer into the freezing dark water"
    },
    "e0_flare": {
      "element_tag": "VENT_FLARE",
      "role_tag": "WM_AGENT",
      "display_name": "e0:Magma-Pulse",
      "essence_desc": "blazing orange lava cracks along the volcanic chimney rim",
      "action_desc": "surge with intense golden thermal waves and rising sparkling gas bubbles"
    },
    "e0_cold": {
      "element_tag": "VENT_COLD",
      "role_tag": "WM_AGENT",
      "display_name": "e0:Cold-Dormant",
      "essence_desc": "a cold unlit dark basalt chimney with zero smoke",
      "action_desc": "stands completely still in freezing pitch-black abyssal water"
    },
    "e1_bare": {
      "element_tag": "MAT_BARE",
      "role_tag": "WM_AGENT",
      "display_name": "e1:Bare-Basalt",
      "essence_desc": "clean dark wet basalt rock around the chimney opening",
      "action_desc": "absorbs the first warm mineral wisps from the vent"
    },
    "e1_bloom": {
      "element_tag": "MAT_BLOOM",
      "role_tag": "WM_AGENT",
      "display_name": "e1:White-Mat-Bloom",
      "essence_desc": "lush glowing ivory-white and golden chemosynthetic bacterial mats and coral fans",
      "action_desc": "bloom densely along the boundary of the hot dark plume"
    },
    "e1_crust": {
      "element_tag": "MAT_CRUST",
      "role_tag": "WM_AGENT",
      "display_name": "e1:Choking-Crust",
      "essence_desc": "an overgrown thick calcified white mineral dome",
      "action_desc": "seals and chokes the chimney mouth, trapping the dark smoke beneath"
    },
    "e2_sparse": {
      "element_tag": "WORMS_SPARSE",
      "role_tag": "WM_AGENT",
      "display_name": "e2:Resting-Fauna",
      "essence_desc": "a few retracted dark-red tube worms at the base of the rock",
      "action_desc": "wait quietly in the cold water shadow"
    },
    "e2_feast": {
      "element_tag": "WORMS_FEAST",
      "role_tag": "WM_AGENT",
      "display_name": "e2:Crimson-Swarm",
      "essence_desc": "a vibrant forest of bright crimson-plumed giant tube worms and white vent crabs",
      "action_desc": "swarm over the white mineral crust, grazing and cracking the dome open"
    },
    "e2_detritus": {
      "element_tag": "WORMS_DETRITUS",
      "role_tag": "WM_AGENT",
      "display_name": "e2:Organic-Cloud",
      "essence_desc": "a dense swirling cloud of brown organic flakes and broken shells",
      "action_desc": "drifts heavily across the crowded tube worm colony, clouding the water"
    },
    "e3_still": {
      "element_tag": "ABYSS_STILL",
      "role_tag": "WM_AGENT",
      "display_name": "e3:Calm-Abyss",
      "essence_desc": "calm deep indigo ocean water surrounding the thermal boundary",
      "action_desc": "holds a sharp temperature interface around the chimney"
    },
    "e3_flush": {
      "element_tag": "ABYSS_FLUSH",
      "role_tag": "WM_AGENT",
      "display_name": "e3:Abyssal-Current",
      "essence_desc": "a sweeping cold sapphire-blue deep-ocean current",
      "action_desc": "washes away the murky brown organic cloud and clears the dark basalt rock"
    },
    "e3_freeze": {
      "element_tag": "ABYSS_FREEZE",
      "role_tag": "WM_AGENT",
      "display_name": "e3:Crystal-Clear",
      "essence_desc": "crystal-clear icy blue abyssal water with settling silver mineral dust",
      "action_desc": "exposes the clean volcanic chimney rim for a new cycle"
    }
  },
  "stages": [
    {
      "global_stage": 1,
      "stage_title": "Autocatalytic_Boundary_Heterarchy",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_plume", "e0_flare", "e0_cold"]},
        {"slot_id": "e1", "control_binding": "npc:AFz", "party_size": 1, "allowed_pool": ["e1_bloom", "e1_crust", "e1_bare"]},
        {"slot_id": "e2", "control_binding": "npc:F3",  "party_size": 1, "allowed_pool": ["e2_sparse", "e2_feast", "e2_detritus"]},
        {"slot_id": "e3", "control_binding": "npc:F4",  "party_size": 1, "allowed_pool": ["e3_still", "e3_flush", "e3_freeze"]}
      ]
    }
  ]
}

```

# configs/mode_09_realistic_wood_labyrinth.json
```configs/mode_09_realistic_wood_labyrinth.json
{
  "world_name": "Mode_09_Realistic_Wooden_Labyrinth_ZeroShot",
  "arena_context_desc": "static overhead camera filming a real polished steel marble inside a natural wooden tabletop labyrinth maze with solid oak walls, crisp realistic lighting",
  "static_hold_desc": "The steel marble rests completely motionless and still on the wooden board, locked stationary overhead camera.",
  "negative_desc": "camera movement, zoom, blur, distortion, melting walls, text, watermark, cartoon",
  "archetypes": {
    "e0_up":    {"element_tag": "UP",    "role_tag": "WM_AGENT", "display_name": "e0:UP",    "essence_desc": "The shiny steel marble rolls steadily upward toward the top edge of the wooden labyrinth.", "action_desc": ""},
    "e0_down":  {"element_tag": "DOWN",  "role_tag": "WM_AGENT", "display_name": "e0:DOWN",  "essence_desc": "The shiny steel marble rolls steadily downward toward the bottom edge of the wooden labyrinth.", "action_desc": ""},
    "e0_left":  {"element_tag": "LEFT",  "role_tag": "WM_AGENT", "display_name": "e0:LEFT",  "essence_desc": "The shiny steel marble rolls steadily leftward toward the left edge of the wooden labyrinth.", "action_desc": ""},
    "e0_right": {"element_tag": "RIGHT", "role_tag": "WM_AGENT", "display_name": "e0:RIGHT", "essence_desc": "The shiny steel marble rolls steadily rightward toward the right edge of the wooden labyrinth.", "action_desc": ""}
  },
  "stages": [{
    "global_stage": 1,
    "stage_title": "Realistic_ZeroShot_Navigation",
    "entities": [{"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_up", "e0_down", "e0_left", "e0_right"]}]
  }]
}

```

# configs/mode_07_wm_maze_arena.json
```configs/mode_07_wm_maze_arena.json
{
  "world_name": "Mode_07_Exact_V3",
  "arena_context_desc": "",
  "static_hold_desc": "hold still, ball motionless.",
  "negative_desc": "",
  "archetypes": {
    "e0_up":    {"element_tag": "UP",    "role_tag": "WM_AGENT", "display_name": "e0:UP",    "essence_desc": "move upward, ball glides up.",     "action_desc": ""},
    "e0_down":  {"element_tag": "DOWN",  "role_tag": "WM_AGENT", "display_name": "e0:DOWN",  "essence_desc": "move downward, ball glides down.", "action_desc": ""},
    "e0_left":  {"element_tag": "LEFT",  "role_tag": "WM_AGENT", "display_name": "e0:LEFT",  "essence_desc": "move leftward, ball glides left.", "action_desc": ""},
    "e0_right": {"element_tag": "RIGHT", "role_tag": "WM_AGENT", "display_name": "e0:RIGHT", "essence_desc": "move rightward, ball glides right.", "action_desc": ""}
  },
  "stages": [{
    "global_stage": 1,
    "stage_title": "WM_Maze_Control",
    "entities": [{"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_up", "e0_down", "e0_left", "e0_right"]}]
  }]
}

```

# configs/mode_03_semantic_maze_gm.json
```configs/mode_03_semantic_maze_gm.json
{
  "world_name": "Mode_03_Four_Entity_Heterarchical_RPS_Choice_Arena",
  "arena_context_desc": "sharp top-down view over a smooth pitch-black obsidian abyss",
  "static_hold_desc": "smooth pitch-black obsidian abyss without movement",
  "negative_desc": "gravel, sand, dirt, brown mud, blurry, noisy, text, watermark, box, cage, wireframe",
  "archetypes": {
    "e0_s0": {
      "element_tag": "FCz_GAMMA",
      "role_tag": "WM_AGENT",
      "display_name": "e0:Blue-Lance[S0]",
      "essence_desc": "a pulsing electric-blue crystalline spearhead core",
      "action_desc": "projects a piercing cyan kinetic laser wave across the obsidian void",
      "defense_desc": "crystalline spear lattice",
      "impact_effect_desc": "shattering vortex rings"
    },
    "e0_s1": {
      "element_tag": "FCz_RIPPLE",
      "role_tag": "WM_AGENT",
      "display_name": "e0:Cobalt-Turbine[S1]",
      "essence_desc": "a spinning cobalt-blue multi-bladed plasma turbine",
      "action_desc": "whirls at supersonic speed, generating shockwave ripples across the floor",
      "defense_desc": "centrifugal plasma shield",
      "impact_effect_desc": "cutting through barriers"
    },
    "e0_s2": {
      "element_tag": "FCz_THETA",
      "role_tag": "WM_AGENT",
      "display_name": "e0:Arc-Crown[S2]",
      "essence_desc": "a radiant sapphire lightning crown with branching arcs",
      "action_desc": "discharges forked blue lightning bolts into the adjacent structure",
      "defense_desc": "high-voltage corona",
      "impact_effect_desc": "overcharging target state"
    },
    "e1_s0": {
      "element_tag": "AFz_DELTA",
      "role_tag": "WM_AGENT",
      "display_name": "e1:Emerald-Vortex[S0]",
      "essence_desc": "a radiant emerald-green spiral vortex archway",
      "action_desc": "pulls surrounding light inward and synthesizes a glowing green nova",
      "defense_desc": "spiral event horizon",
      "impact_effect_desc": "dissolving monolith walls"
    },
    "e1_s1": {
      "element_tag": "AFz_THETA",
      "role_tag": "WM_AGENT",
      "display_name": "e1:Jade-Lotus[S1]",
      "essence_desc": "a blooming bioluminescent jade-green crystalline lotus",
      "action_desc": "unfurls glowing emerald petals that engulf and transmute the target",
      "defense_desc": "regenerative jade petals",
      "impact_effect_desc": "enveloping rigid stone"
    },
    "e1_s2": {
      "element_tag": "AFz_GAMMA",
      "role_tag": "WM_AGENT",
      "display_name": "e1:Viridian-Sun[S2]",
      "essence_desc": "a blazing viridian-green miniature plasma sun",
      "action_desc": "erupts with concentric emerald solar flares across the obsidian arena",
      "defense_desc": "radiant plasma corona",
      "impact_effect_desc": "melting dark barriers"
    },
    "e2_s0": {
      "element_tag": "F3_BETA",
      "role_tag": "WM_AGENT",
      "display_name": "e2:Violet-Monolith[S0]",
      "essence_desc": "a towering dark-violet obsidian monolith prism",
      "action_desc": "deflects incoming trajectories and refracts them into golden rays",
      "defense_desc": "impenetrable prism wall",
      "impact_effect_desc": "deflecting star limbs"
    },
    "e2_s1": {
      "element_tag": "F3_GAMMA",
      "role_tag": "WM_AGENT",
      "display_name": "e2:Amethyst-Mirror[S1]",
      "essence_desc": "a geometric array of floating amethyst crystal mirrors",
      "action_desc": "folds space and reflects golden-magenta beams onto the star creature",
      "defense_desc": "reflective crystal array",
      "impact_effect_desc": "splitting target morphology"
    },
    "e2_s2": {
      "element_tag": "F3_RIPPLE",
      "role_tag": "WM_AGENT",
      "display_name": "e2:Magenta-Fortress[S2]",
      "essence_desc": "an interlocking magenta-gold hexagonal bastion",
      "action_desc": "expands geometric forcefields that reshape the approaching star into gold",
      "defense_desc": "hexagonal bastion",
      "impact_effect_desc": "forging golden tentacles"
    },
    "e3_s3": {
      "element_tag": "F4_STAR",
      "role_tag": "WM_AGENT",
      "display_name": "e3:Blue-Star[S3]",
      "essence_desc": "a crisp articulated bioluminescent blue five-limbed starfish creature",
      "action_desc": "crawls rapidly forward across the pitch-black obsidian abyss with agile limbs",
      "defense_desc": "articulated blue star",
      "impact_effect_desc": "charging forward"
    },
    "e3_s4": {
      "element_tag": "F4_GLIDER",
      "role_tag": "WM_AGENT",
      "display_name": "e3:Golden-Glider[S4]",
      "essence_desc": "a glowing golden-cyan multi-tentacled star creature with extended feelers",
      "action_desc": "glides smoothly in a wide arc, extending radiant golden limbs",
      "defense_desc": "agile golden feelers",
      "impact_effect_desc": "wrapping around beacons"
    },
    "e3_s5": {
      "element_tag": "F4_NOVA",
      "role_tag": "WM_AGENT",
      "display_name": "e3:Crimson-Nova[S5]",
      "essence_desc": "a blazing crimson-and-gold crystalline nova star creature",
      "action_desc": "pulsates with blinding ruby-gold shockwaves that shatter blue crystals",
      "defense_desc": "supernova core",
      "impact_effect_desc": "overpowering blue lance"
    }
  },
  "stages": [
    {
      "global_stage": 1,
      "stage_title": "RPS_Branch_1_e2_Catalyzes_e3_Morph",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_s0", "e0_s1", "e0_s2"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s0", "e1_s1", "e1_s2"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s3", "e3_s4", "e3_s5"]}
      ],
      "quest": {
        "active_slot_idx": 3,
        "catalyst_slot_idx": 2,
        "driver_tag": "CAT(e2->e3)",
        "reaction_formula": "e2[CAT] + e3[SUB] --> e2[INV] + e3[MORPH]",
        "ongoing_hypothesis": "the star creature is approaching the violet-magenta crystal structure in the dark void",
        "completed_hypothesis": "the star creature ignites with golden-crimson tentacles as the crystal structure refracts light into it",
        "failed_hypothesis": "the creature vanishes into darkness",
        "completion_gain": 3.5,
        "entropy_drain": 0.2
      }
    },
    {
      "global_stage": 2,
      "stage_title": "RPS_Branch_2_e3_Catalyzes_e0_Morph",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_s0", "e0_s1", "e0_s2"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s0", "e1_s1", "e1_s2"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s4", "e3_s5", "e3_s3"]}
      ],
      "quest": {
        "active_slot_idx": 0,
        "catalyst_slot_idx": 3,
        "driver_tag": "CAT(e3->e0)",
        "reaction_formula": "e3[CAT] + e0[SUB] --> e3[INV] + e0[MORPH]",
        "ongoing_hypothesis": "the blue crystalline core is stationary before the radiant golden-crimson star",
        "completed_hypothesis": "the golden-crimson star energizes the blue core, transforming it into a whirling cobalt plasma turbine with lightning arcs",
        "failed_hypothesis": "the blue core fades away",
        "completion_gain": 3.5,
        "entropy_drain": 0.2
      }
    },
    {
      "global_stage": 3,
      "stage_title": "RPS_Branch_3_e0_Catalyzes_e1_Morph",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_s1", "e0_s2", "e0_s0"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s0", "e1_s1", "e1_s2"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s4", "e3_s5", "e3_s3"]}
      ],
      "quest": {
        "active_slot_idx": 1,
        "catalyst_slot_idx": 0,
        "driver_tag": "CAT(e0->e1)",
        "reaction_formula": "e0[CAT] + e1[SUB] --> e0[INV] + e1[MORPH]",
        "ongoing_hypothesis": "the emerald vortex is dim beside the electric-blue turbine",
        "completed_hypothesis": "piercing blue lightning from the turbine ignites the emerald structure into a blooming jade lotus and blazing green sun",
        "failed_hypothesis": "the green vortex collapses",
        "completion_gain": 3.5,
        "entropy_drain": 0.2
      }
    },
    {
      "global_stage": 4,
      "stage_title": "RPS_Branch_4_e1_Catalyzes_e2_Morph",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_s1", "e0_s2", "e0_s0"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s1", "e1_s2", "e1_s0"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s3", "e3_s4", "e3_s5"]}
      ],
      "quest": {
        "active_slot_idx": 2,
        "catalyst_slot_idx": 1,
        "driver_tag": "CAT(e1->e2)",
        "reaction_formula": "e1[CAT] + e2[SUB] --> e1[INV] + e2[MORPH]",
        "ongoing_hypothesis": "the dark violet monolith stands rigid before the blazing emerald lotus",
        "completed_hypothesis": "emerald plasma waves engulf the monolith and recrystallize it into floating amethyst mirrors and magenta-gold forcefields",
        "failed_hypothesis": "the monolith crumbles into dust",
        "completion_gain": 3.5,
        "entropy_drain": 0.2
      }
    }
  ]
}

```

# configs/mode_02_catalytic_duel.json
```configs/mode_02_catalytic_duel.json
{
  "world_name": "Mode_02_Catalytic_1v1_Duel_With_Autonomous_NPC",
  "arena_context_desc": "high speed physics simulation on a pure pitch black obsidian arena with two distinct glowing elemental spheres facing each other on left and right",
  "static_hold_desc": "two large stationary glowing elemental spheres facing each other quietly across a pitch black void without any attacks",
  "negative_desc": "text, letters, watermark, logo, human, face, white background, blurry, disappearing both spheres",
  "archetypes": {
    "p_pyro_melee": {
      "element_tag": "PYRO",
      "role_tag": "MELEE",
      "display_name": "P:Pyro-Melee",
      "essence_desc": "the left crimson-orange fire sphere",
      "action_desc": "charges rightward and sweeps a blazing fire blade into the right sphere"
    },
    "p_hydro_ranged": {
      "element_tag": "HYDR",
      "role_tag": "RANGED",
      "display_name": "P:Hydro-Ranged",
      "essence_desc": "the left deep-blue water sphere",
      "action_desc": "blasts a high-pressure stream of blue water bolts across the arena into the right sphere"
    },
    "p_electro_mage": {
      "element_tag": "ELEC",
      "role_tag": "MAGIC",
      "display_name": "P:Electro-Mage",
      "essence_desc": "the left violet-yellow electric sphere",
      "action_desc": "channels an unbroken crackling lightning beam directly onto the right sphere"
    },
    "p_cryo_melee": {
      "element_tag": "CRYO",
      "role_tag": "MELEE",
      "display_name": "P:Cryo-Melee",
      "essence_desc": "the left cyan-white frost sphere",
      "action_desc": "lunges rightward slashing a crystalline ice blade into the right sphere"
    },
    "npc_hydro_melee": {
      "element_tag": "HYDR",
      "role_tag": "MELEE",
      "display_name": "NPC:Hydro-Melee",
      "essence_desc": "the right deep-blue water sphere",
      "action_desc": "dashes leftward lashing a swirling water whip directly into the left sphere"
    },
    "npc_geo_ranged": {
      "element_tag": "GEO",
      "role_tag": "RANGED",
      "display_name": "NPC:Geo-Ranged",
      "essence_desc": "the right golden-emerald crystal sphere",
      "action_desc": "hurls a barrage of glowing emerald rock projectiles leftward into the left sphere"
    },
    "npc_pyro_mage": {
      "element_tag": "PYRO",
      "role_tag": "MAGIC",
      "display_name": "NPC:Pyro-Mage",
      "essence_desc": "the right crimson-orange fire sphere",
      "action_desc": "ignites a roaring fire pillar directly over the left sphere"
    },
    "npc_cryo_ranged": {
      "element_tag": "CRYO",
      "role_tag": "RANGED",
      "display_name": "NPC:Cryo-Ranged",
      "essence_desc": "the right cyan-white frost sphere",
      "action_desc": "fires a volley of piercing ice lances leftward into the left sphere"
    }
  },
  "stages": [
    {
      "global_stage": 1,
      "stage_title": "Branch_Player_Overwhelms_NPC",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["p_pyro_melee", "p_hydro_ranged", "p_electro_mage", "p_cryo_melee"]},
        {"slot_id": "e1", "control_binding": "npc:AFz", "party_size": 1, "allowed_pool": ["npc_hydro_melee", "npc_geo_ranged", "npc_pyro_mage", "npc_cryo_ranged"]}
      ],
      "quest": {
        "active_slot_idx": 1,
        "catalyst_slot_idx": 0,
        "driver_tag": "CAT(e0->e1)",
        "reaction_formula": "e0[PLAYER] + e1[NPC] --> e0[INV] + e1[SHATTERED]",
        "ongoing_hypothesis": "both elemental spheres clash evenly in the center of the black arena",
        "completed_hypothesis": "the left sphere's elemental attack overwhelms and shatters the right sphere in bright sparks",
        "failed_hypothesis": "the right sphere's elemental attack overwhelms and shatters the left sphere in bright sparks",
        "completion_gain": 3.5,
        "entropy_drain": 0.2
      }
    },
    {
      "global_stage": 2,
      "stage_title": "Branch_NPC_Overwhelms_Player",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["p_pyro_melee", "p_hydro_ranged", "p_electro_mage", "p_cryo_melee"]},
        {"slot_id": "e1", "control_binding": "npc:AFz", "party_size": 1, "allowed_pool": ["npc_hydro_melee", "npc_geo_ranged", "npc_pyro_mage", "npc_cryo_ranged"]}
      ],
      "quest": {
        "active_slot_idx": 0,
        "catalyst_slot_idx": 1,
        "driver_tag": "CAT(e1->e0)",
        "reaction_formula": "e1[NPC] + e0[PLAYER] --> e1[INV] + e0[SHATTERED]",
        "ongoing_hypothesis": "both elemental spheres clash evenly in the center of the black arena",
        "completed_hypothesis": "the right sphere's elemental attack overwhelms and shatters the left sphere in bright sparks",
        "failed_hypothesis": "the left sphere's elemental attack overwhelms and shatters the right sphere in bright sparks",
        "completion_gain": 3.5,
        "entropy_drain": 0.2
      }
    }
  ]
}

```

# configs/mode_05_wm_control_test_arena.json
```configs/mode_05_wm_control_test_arena.json
{
  "world_name": "Mode_05_Deprivation_White_Ball_4Way_WM_Control",
  "arena_context_desc": "fixed overhead top-down camera view of a flat matte black floor with faint dark grey grid lines and a single small bright glowing white sphere",
  "static_hold_desc": "fixed overhead top-down view of a single small bright glowing white sphere resting completely motionless on a flat matte black floor with faint dark grey grid lines",
  "negative_desc": "camera pan, camera zoom, tilted angle, table, lamp, walls, room, 3d objects, text, watermark, blurry, multiple balls, ball disappearing",
  "archetypes": {
    "e0_up": {
      "element_tag": "FCz_UP",
      "role_tag": "WM_AGENT",
      "display_name": "e0:UP",
      "essence_desc": "the single small bright white sphere",
      "action_desc": "rolls rapidly straight upward toward the top edge of the static black grid frame",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e0_down": {
      "element_tag": "FCz_DOWN",
      "role_tag": "WM_AGENT",
      "display_name": "e0:DOWN",
      "essence_desc": "the single small bright white sphere",
      "action_desc": "rolls rapidly straight downward toward the bottom edge of the static black grid frame",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e0_left": {
      "element_tag": "FCz_LEFT",
      "role_tag": "WM_AGENT",
      "display_name": "e0:LEFT",
      "essence_desc": "the single small bright white sphere",
      "action_desc": "rolls rapidly straight leftward toward the left edge of the static black grid frame",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e0_right": {
      "element_tag": "FCz_RIGHT",
      "role_tag": "WM_AGENT",
      "display_name": "e0:RIGHT",
      "essence_desc": "the single small bright white sphere",
      "action_desc": "rolls rapidly straight rightward toward the right edge of the static black grid frame",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e1_s0": {
      "element_tag": "AFz_0",
      "role_tag": "WM_AGENT",
      "display_name": "Top-Zone:Open",
      "essence_desc": "open top corridor of the dark grid",
      "action_desc": "glows faintly cyan along the top border",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e1_s1": {
      "element_tag": "AFz_1",
      "role_tag": "WM_AGENT",
      "display_name": "Top-Zone:Active",
      "essence_desc": "upper region of the dark grid",
      "action_desc": "pulses softly as the white sphere approaches the top border",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e1_s2": {
      "element_tag": "AFz_2",
      "role_tag": "WM_AGENT",
      "display_name": "Top-Zone:Reached",
      "essence_desc": "top border beacon",
      "action_desc": "lights up bright emerald as the white sphere reaches the top edge",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e2_s0": {
      "element_tag": "F3_0",
      "role_tag": "WM_AGENT",
      "display_name": "Bottom-Zone:Open",
      "essence_desc": "open bottom corridor of the dark grid",
      "action_desc": "glows faintly cyan along the bottom border",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e2_s1": {
      "element_tag": "F3_1",
      "role_tag": "WM_AGENT",
      "display_name": "Bottom-Zone:Active",
      "essence_desc": "lower region of the dark grid",
      "action_desc": "pulses softly as the white sphere approaches the bottom border",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e2_s2": {
      "element_tag": "F3_2",
      "role_tag": "WM_AGENT",
      "display_name": "Bottom-Zone:Reached",
      "essence_desc": "bottom border beacon",
      "action_desc": "lights up bright emerald as the white sphere reaches the bottom edge",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e3_s0": {
      "element_tag": "F4_0",
      "role_tag": "WM_AGENT",
      "display_name": "Left-Zone:Open",
      "essence_desc": "open left corridor of the dark grid",
      "action_desc": "glows faintly cyan along the left border",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e3_s1": {
      "element_tag": "F4_1",
      "role_tag": "WM_AGENT",
      "display_name": "Left-Zone:Active",
      "essence_desc": "left region of the dark grid",
      "action_desc": "pulses softly as the white sphere approaches the left border",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e3_s2": {
      "element_tag": "F4_2",
      "role_tag": "WM_AGENT",
      "display_name": "Left-Zone:Reached",
      "essence_desc": "left border beacon",
      "action_desc": "lights up bright emerald as the white sphere reaches the left edge",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e4_s0": {
      "element_tag": "Fpz_0",
      "role_tag": "WM_AGENT",
      "display_name": "Right-Zone:Open",
      "essence_desc": "open right corridor of the dark grid",
      "action_desc": "glows faintly cyan along the right border",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e4_s1": {
      "element_tag": "Fpz_1",
      "role_tag": "WM_AGENT",
      "display_name": "Right-Zone:Active",
      "essence_desc": "right region of the dark grid",
      "action_desc": "pulses softly as the white sphere approaches the right border",
      "defense_desc": "",
      "impact_effect_desc": ""
    },
    "e4_s2": {
      "element_tag": "Fpz_2",
      "role_tag": "WM_AGENT",
      "display_name": "Right-Zone:Reached",
      "essence_desc": "right border beacon",
      "action_desc": "lights up bright emerald as the white sphere reaches the right edge",
      "defense_desc": "",
      "impact_effect_desc": ""
    }
  },
  "stages": [
    {
      "global_stage": 1,
      "stage_title": "Branch_UP",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_up", "e0_down", "e0_left", "e0_right"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s0", "e1_s1", "e1_s2"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s0", "e3_s1", "e3_s2"]},
        {"slot_id": "e4", "control_binding": "eeg:Fpz", "party_size": 1, "allowed_pool": ["e4_s0", "e4_s1", "e4_s2"]}
      ],
      "quest": {
        "active_slot_idx": 1,
        "catalyst_slot_idx": 0,
        "driver_tag": "MOVE_UP(e0->e1)",
        "reaction_formula": "e0[FCz] --> UP",
        "ongoing_hypothesis": "white sphere motionless on the dark grid",
        "completed_hypothesis": "the single small bright white sphere rolls rapidly straight upward toward the top edge of the static black grid frame",
        "failed_hypothesis": "the single small bright white sphere rolls rapidly straight downward toward the bottom edge of the static black grid frame",
        "completion_gain": 3.5,
        "entropy_drain": 0.1
      }
    },
    {
      "global_stage": 2,
      "stage_title": "Branch_DOWN",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_up", "e0_down", "e0_left", "e0_right"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s0", "e1_s1", "e1_s2"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s0", "e3_s1", "e3_s2"]},
        {"slot_id": "e4", "control_binding": "eeg:Fpz", "party_size": 1, "allowed_pool": ["e4_s0", "e4_s1", "e4_s2"]}
      ],
      "quest": {
        "active_slot_idx": 2,
        "catalyst_slot_idx": 0,
        "driver_tag": "MOVE_DOWN(e0->e2)",
        "reaction_formula": "e0[FCz] --> DOWN",
        "ongoing_hypothesis": "white sphere motionless on the dark grid",
        "completed_hypothesis": "the single small bright white sphere rolls rapidly straight downward toward the bottom edge of the static black grid frame",
        "failed_hypothesis": "the single small bright white sphere rolls rapidly straight upward toward the top edge of the static black grid frame",
        "completion_gain": 3.5,
        "entropy_drain": 0.1
      }
    },
    {
      "global_stage": 3,
      "stage_title": "Branch_LEFT",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_up", "e0_down", "e0_left", "e0_right"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s0", "e1_s1", "e1_s2"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s0", "e3_s1", "e3_s2"]},
        {"slot_id": "e4", "control_binding": "eeg:Fpz", "party_size": 1, "allowed_pool": ["e4_s0", "e4_s1", "e4_s2"]}
      ],
      "quest": {
        "active_slot_idx": 3,
        "catalyst_slot_idx": 0,
        "driver_tag": "MOVE_LEFT(e0->e3)",
        "reaction_formula": "e0[FCz] --> LEFT",
        "ongoing_hypothesis": "white sphere motionless on the dark grid",
        "completed_hypothesis": "the single small bright white sphere rolls rapidly straight leftward toward the left edge of the static black grid frame",
        "failed_hypothesis": "the single small bright white sphere rolls rapidly straight rightward toward the right edge of the static black grid frame",
        "completion_gain": 3.5,
        "entropy_drain": 0.1
      }
    },
    {
      "global_stage": 4,
      "stage_title": "Branch_RIGHT",
      "entities": [
        {"slot_id": "e0", "control_binding": "eeg:FCz", "party_size": 1, "allowed_pool": ["e0_up", "e0_down", "e0_left", "e0_right"]},
        {"slot_id": "e1", "control_binding": "eeg:AFz", "party_size": 1, "allowed_pool": ["e1_s0", "e1_s1", "e1_s2"]},
        {"slot_id": "e2", "control_binding": "eeg:F3",  "party_size": 1, "allowed_pool": ["e2_s0", "e2_s1", "e2_s2"]},
        {"slot_id": "e3", "control_binding": "eeg:F4",  "party_size": 1, "allowed_pool": ["e3_s0", "e3_s1", "e3_s2"]},
        {"slot_id": "e4", "control_binding": "eeg:Fpz", "party_size": 1, "allowed_pool": ["e4_s0", "e4_s1", "e4_s2"]}
      ],
      "quest": {
        "active_slot_idx": 4,
        "catalyst_slot_idx": 0,
        "driver_tag": "MOVE_RIGHT(e0->e4)",
        "reaction_formula": "e0[FCz] --> RIGHT",
        "ongoing_hypothesis": "white sphere motionless on the dark grid",
        "completed_hypothesis": "the single small bright white sphere rolls rapidly straight rightward toward the right edge of the static black grid frame",
        "failed_hypothesis": "the single small bright white sphere rolls rapidly straight leftward toward the left edge of the static black grid frame",
        "completion_gain": 3.5,
        "entropy_drain": 0.1
      }
    }
  ]
}

```

# configs/mode_08_generative_maze_world.json
```configs/mode_08_generative_maze_world.json
{
  "world_name": "Mode_08_Generative_TopDown_Maze_Universal",
  "arena_context_desc": "clean flat 2D overhead top-down arcade maze game on pitch-black background, thick bright teal square block walls forming wide black corridors, a bright glowing green exit circle in the top-right corner, completely stationary fixed camera and rigid immobile walls",
  "static_hold_desc": "clean flat 2D overhead top-down arcade maze game on pitch-black background, thick bright teal square block walls forming wide black corridors, bright glowing green exit circle in top-right corner, a single bright glowing cyan-white orb resting completely motionless in the black corridor, hold still, ball motionless.",
  "negative_desc": "camera movement, zoom, tilt, 3D perspective, blurry, moving walls, extra balls, text, watermark",
  "archetypes": {
    "e0_up": {
      "element_tag": "FCz_UP",
      "role_tag": "WM_AGENT",
      "display_name": "e0:UP",
      "essence_desc": "a single bright glowing cyan-white orb in the black corridor",
      "action_desc": "move upward, ball glides up smoothly along the open vertical corridor"
    },
    "e0_down": {
      "element_tag": "FCz_DOWN",
      "role_tag": "WM_AGENT",
      "display_name": "e0:DOWN",
      "essence_desc": "a single bright glowing cyan-white orb in the black corridor",
      "action_desc": "move downward, ball glides down smoothly along the open vertical corridor"
    },
    "e0_left": {
      "element_tag": "FCz_LEFT",
      "role_tag": "WM_AGENT",
      "display_name": "e0:LEFT",
      "essence_desc": "a single bright glowing cyan-white orb in the black corridor",
      "action_desc": "move leftward, ball glides left smoothly along the open horizontal corridor"
    },
    "e0_right": {
      "element_tag": "FCz_RIGHT",
      "role_tag": "WM_AGENT",
      "display_name": "e0:RIGHT",
      "essence_desc": "a single bright glowing cyan-white orb in the black corridor",
      "action_desc": "move rightward, ball glides right smoothly along the open horizontal corridor"
    }
  },
  "stages": [
    {
      "global_stage": 1,
      "stage_title": "Generative_Maze_Free_Navigation",
      "entities": [
        {
          "slot_id": "e0",
          "control_binding": "eeg:FCz",
          "party_size": 1,
          "allowed_pool": ["e0_up", "e0_down", "e0_left", "e0_right"]
        }
      ]
    }
  ]
}

```

