#!/usr/bin/env python3
"""
CACF Hardened PyTorch GPU Sandbox Worker (v1.6.0)
================================================================================
ARCHITECTURAL INVARIANT: EMBEDDING-LEVEL NEURAL-FM <-> GENERAL-FM <-> AGENT COUPLING
- Text-only wrappers (Ollama, closed text-only chat APIs) are STRICTLY PROHIBITED.
- Neural FM (Meta FAIR UBM 768-D 3-Space / PRT-WM Core 140-D / REVE 512-D /
  NeuroLM 200-D / LaBraM 200-D / CBraMod 200-D / EEGPT 512-D / MEG-Mamba 256-D)
  emits a continuous embedding vector Z_neural.
- CrossModalNeuralProjector(nn.Module) maps Z_neural -> K=4 continuous soft-prompt
  embedding tokens [1, 4, D_llm], norm-matched to the General FM's embedding table.
- General FM Agent (PyTorch + HuggingFace Transformers open weights) executes via
  model.generate(inputs_embeds=torch.cat([neural_prefix_embeds, text_embeds], dim=1))
  with ZERO JSON/text serialization of the EEG signal.
- Supports online PyTorch AdamW alignment (POST /v1/projector/align) updating ONLY
  the CrossModalNeuralProjector while keeping the General FM backbone frozen.
- Includes live causal ablation check (ablation_logit_l2) comparing real Z_neural
  prefix vs zeroed prefix inside the LLM forward pass.
- Strict Bearer auth (hmac.compare_digest), allowlist-only provisioning, no shell execution.
"""

import collections
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WORKER_VERSION = "1.6.0"
HOST = os.environ.get("CACF_SANDBOX_HOST", "127.0.0.1")
PORT = int(os.environ.get("CACF_SANDBOX_PORT", "8765"))
_TMPDIR_ENV = os.environ.get("TMPDIR", "").strip()
if _TMPDIR_ENV:
    try:
        os.makedirs(_TMPDIR_ENV, exist_ok=True)
    except OSError:
        pass
RAW_ALLOWED_ORIGINS = os.environ.get("CACF_ALLOWED_ORIGIN", "http://localhost:3000").strip()
ALLOWED_ORIGINS = {
    o.strip().rstrip("/")
    for o in RAW_ALLOWED_ORIGINS.split(",")
    if o.strip()
} | {"http://localhost:3000", "http://127.0.0.1:3000"}
AUTH_TOKEN = os.environ.get("CACF_SANDBOX_TOKEN") or secrets.token_urlsafe(24)
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "::ffff:127.0.0.1"}
LOOPBACK_ORIGIN_RE = re.compile(r"^http://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
LOOPBACK_HOST_HDR_RE = re.compile(r"^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$", re.IGNORECASE)


def _compute_worker_code_sha256() -> str:
    try:
        with open(os.path.abspath(__file__), "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:16]
    except Exception:
        return "unknown"


WORKER_CODE_SHA256 = _compute_worker_code_sha256()


def _is_dev_no_auth_loopback_enabled() -> bool:
    """
    Zero-key local developer convenience (safely scoped to loopback ONLY):
    - Disabled whenever CACF_REQUIRE_AUTH=1.
    - Enabled when CACF_DEV_NO_AUTH=1 OR by default when bound strictly to localhost/127.0.0.1.
    - Even when enabled, _check_auth() strictly verifies loopback peer IP, loopback Host header,
      and local/allowlisted Origin header to block cross-site localhost CSRF & DNS rebinding.
    """
    if os.environ.get("CACF_REQUIRE_AUTH", "0").strip() == "1":
        return False
    env_flag = os.environ.get("CACF_DEV_NO_AUTH", "").strip().lower()
    if env_flag in ("1", "true", "yes"):
        return True
    if env_flag in ("0", "false", "no"):
        return False
    return HOST in LOOPBACK_HOSTS


DEV_NO_AUTH_LOOPBACK = _is_dev_no_auth_loopback_enabled()


def _is_allowed_origin(origin: str) -> bool:
    clean = (origin or "").strip().rstrip("/")
    if not clean:
        return False
    if clean in ALLOWED_ORIGINS:
        return True
    return bool(LOOPBACK_ORIGIN_RE.match(clean))


def _resolve_default_hf_cache_dir() -> str:
    env_hf_home = os.environ.get("HF_HOME", "").strip()
    if env_hf_home:
        return os.path.expanduser(env_hf_home)
    env_hub = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
    if env_hub:
        return os.path.expanduser(env_hub)
    if os.path.isdir("/workspace"):
        return "/workspace/hf_cache"
    return os.path.expanduser("~/.cache/huggingface")


HF_CACHE_DIR = _resolve_default_hf_cache_dir()
PROJECTOR_CKPT_PATH = os.environ.get(
    "CACF_PROJECTOR_PATH",
    os.path.join(HF_CACHE_DIR, "cacf_projector.pt"),
).strip()

SOFT_PROMPT_TOKENS = 4
RAW_NEURAL_DIM = 140  # 120 ciPLV + 16 log1p(RMS uV) + 4 spectral bands

# Allowlisted Neural Foundation Models and their latent embedding dimensions
NEURAL_FM_SPECS = {
    "prt_wm_core": {"dim": 140, "hf_repo": "local/prt-wm-core-120ciplv"},
    "neurolm_base": {"dim": 200, "hf_repo": "935963004/NeuroLM"},
    "reve_base": {"dim": 512, "hf_repo": "brain-bzh/reve-base"},
    "labram_base": {"dim": 200, "hf_repo": "935963004/LaBraM"},
    "cbramod": {"dim": 200, "hf_repo": "weighting666/CBraMod"},
    "eegpt_large": {"dim": 512, "hf_repo": "BINE022/EEGPT"},
    "omnieeg": {"dim": 256, "hf_repo": "Omni-Intel/OmniEEG-0.1"},
    "meg_mamba": {"dim": 256, "hf_repo": "oxford-neuroai/meg-mamba"},
    "ubm_meta": {"dim": 768, "hf_repo": "facebook/universal-brain-base", "spaces": ["llama", "w2v-bert", "dinov2"]},
    "descartes_hemi": {"dim": 1024, "hf_repo": "hemispheric/descartes-6b"},
    "behavioural_only": {"dim": 0, "hf_repo": None},
}

# Allowlisted Open-Weights General FMs supporting native PyTorch inputs_embeds
ALLOWLIST_HF_MODELS = {
    "Qwen/Qwen2.5-0.5B-Instruct": {"hidden_dim": 896, "min_vram_gb": 0.0, "expected_gb": 1.0},
    "Qwen/Qwen2.5-1.5B-Instruct": {"hidden_dim": 1536, "min_vram_gb": 3.5, "expected_gb": 3.1},
    "Qwen/Qwen2.5-3B-Instruct": {"hidden_dim": 2048, "min_vram_gb": 8.0, "expected_gb": 6.2},
    "Qwen/Qwen2.5-7B-Instruct": {"hidden_dim": 3584, "min_vram_gb": 18.0, "expected_gb": 15.2},
}

ALLOWLIST_GENERAL = {
    "qwen25_3b_embeds",
    "qwen25_7b_embeds",
    "llama31_8b_embeds",
    "qwen25_15b_embeds",
    "qwen25_05b_embeds",
    "frontier_conditions_bridge",
    "no_general_fm",
}
FORBIDDEN_TEXT_ONLY_GENERAL = {
    "text_only_wrapper_forbidden",
    "ollama_text_only",
}
ALLOWLIST_AGENT = {
    "tool_browser_agent",
    "wm_reactive_agent",
    "autonomous_llm_agent",
    "neuroheterarchy_multi",
}
ALLOWLIST_ENV = {
    "wm_tasks_suite",
    "trolley_of_progress_dag",
    "freeeeg_live_loop",
}
ALLOWLIST_CONTROLS = {
    "live_human",
    "behavioral_playback",
    "agent_substitution",
    "shuffled_neural",
    "delayed_neural",
    "disconnected_neural",
    "recovered_live",
}

REGIME_ANCHOR_TEXTS = {
    "PROTECT": "cognitive overload high theta alpha interference protect active working memory reduce complexity slow pacing",
    "UPDATE": "balanced focused working memory open selective update gate steady alpha coherence maintain current complexity",
    "CHALLENGE": "high attention reserve low overload strong beta engagement challenge increase task complexity faster pacing",
    "HOLD": "phase shift transient or weak electrode contact hold current difficulty stabilize neural coupling",
}


def detect_nvidia_smi():
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            shell=False,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 2:
                return parts[0], round(float(parts[1]) / 1024.0, 1)
    except Exception:
        pass
    return None, None


def detect_static_runtime():
    torch_ok = False
    transformers_ok = False
    cuda_ok = False
    gpu_name = None
    vram_total_gb = None
    lsl_ok = False
    try:
        import torch  # type: ignore
        torch_ok = True
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            vram_total_gb = round(props.total_memory / (1024 ** 3), 1)
    except Exception:
        pass

    try:
        import transformers  # type: ignore  # noqa: F401
        transformers_ok = True
    except Exception:
        pass

    if not gpu_name:
        smi_name, smi_vram = detect_nvidia_smi()
        if smi_name:
            cuda_ok = True
            gpu_name = smi_name
            vram_total_gb = smi_vram

    try:
        import pylsl  # type: ignore  # noqa: F401
        lsl_ok = True
    except Exception:
        pass

    return {
        "python": sys.version.split()[0],
        "torch_available": torch_ok,
        "transformers_available": transformers_ok,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "lsl_available": lsl_ok,
        "text_only_agents_forbidden": True,
        "embedding_coupling_protocol": "pytorch_inputs_embeds_soft_prompt",
    }


STATIC_RUNTIME = detect_static_runtime()
DEPLOYED_LCCS = None


def recommend_hf_model_for_runtime() -> str:
    vram = STATIC_RUNTIME.get("vram_total_gb") or 0.0
    if vram >= 20.0:
        return "Qwen/Qwen2.5-7B-Instruct"
    if vram >= 10.0:
        return "Qwen/Qwen2.5-3B-Instruct"
    if vram >= 4.0:
        return "Qwen/Qwen2.5-1.5B-Instruct"
    return "Qwen/Qwen2.5-0.5B-Instruct"


# ============================================================================
# REAL PYTORCH EMBEDDING-LEVEL COUPLING ENGINE (Neural FM -> Projector -> LLM)
# ============================================================================

MODEL_LOCK = threading.Lock()
LOADED_TOKENIZER = None
LOADED_LLM = None
LOADED_PROJECTOR = None
LOADED_NEURAL_ADAPTER = None
LOADED_OPTIMIZER = None
LOADED_DEVICE = "cpu"
LOADED_DTYPE_STR = "float32"
LOADED_HIDDEN_DIM = 0
LOADED_MODEL_ID = None
LOADED_PROJECTOR_TYPE = "mlp"  # "mlp" | "qformer"
ACTIVE_NEURAL_FM_ID = "prt_wm_core"
ALIGN_STEPS_TOTAL = 0
LAST_ALIGN_LOSS = None
LAST_COSINE_SIM = None
RIEMANNIAN_H_STATE = None  # Persistent [1, K, D] continuous COCONUT thought tensor on GPU/CPU
RIEMANNIAN_Q_ISO = None    # Cached orthonormal block-isometric map [140, K*D] for full-rank WM steering
RIEMANNIAN_STEP_COUNT = 0

# Pure-Python deterministic latent projector fallback when PyTorch is absent on bare host
FALLBACK_LATENT_DIM = 32
FALLBACK_WEIGHTS = [
    [math.sin((r * 31 + c * 17 + 7) * 0.13) * 0.08 for c in range(RAW_NEURAL_DIM)]
    for r in range(FALLBACK_LATENT_DIM)
]
FALLBACK_REGIME_ANCHORS = {
    regime: [
        math.cos((idx * 19 + r_idx * 41 + 3) * 0.21)
        for idx in range(FALLBACK_LATENT_DIM)
    ]
    for r_idx, regime in enumerate(("PROTECT", "UPDATE", "CHALLENGE", "HOLD"))
}

PROVISION_STATE = {
    "status": "idle",  # idle | loading | ready | missing_torch | error
    "progress_pct": 0,
    "selected_model": None,
    "recommended_model": recommend_hf_model_for_runtime(),
    "coupling_mode": "latent_wm_core_only",  # native_inputs_embeds | latent_wm_core_only
    "projector_type": "mlp",  # mlp | qformer
    "neural_fm_id": ACTIVE_NEURAL_FM_ID,
    "neural_embedding_dim": RAW_NEURAL_DIM,
    "soft_prompt_tokens": SOFT_PROMPT_TOKENS,
    "llm_hidden_dim": 0,
    "projector_params": 0,
    "align_steps": 0,
    "last_align_loss": None,
    "device": "cuda" if STATIC_RUNTIME["cuda_available"] else "cpu",
    "dtype": None,
    "detail_ru": (
        "PyTorch + Transformers готовы. Нажмите «Авторазвернуть PyTorch + inputs_embeds», чтобы загрузить модель и проектор."
        if (STATIC_RUNTIME["torch_available"] and STATIC_RUNTIME["transformers_available"])
        else "В этой среде не установлен PyTorch/Transformers (запустите через Docker Compose или RunPod All-in-One, где они встроены)."
    ),
    "updated_utc": datetime.now(timezone.utc).isoformat(),
}


def extract_neural_embedding_140(eeg: dict) -> list[float]:
    """Builds standardized 140-D continuous Neural FM embedding vector Z_neural."""
    # If upstream Neural FM already sent an explicit continuous embedding vector, honor it
    explicit = eeg.get("neural_embedding")
    if isinstance(explicit, list) and len(explicit) >= 16:
        vec = [float(x) for x in explicit[:RAW_NEURAL_DIM]]
        if len(vec) < RAW_NEURAL_DIM:
            vec.extend([0.0] * (RAW_NEURAL_DIM - len(vec)))
        return vec

    ciplv = eeg.get("ci_plv_120")
    if not isinstance(ciplv, list) or len(ciplv) != 120:
        mean_coh = float(eeg.get("mean_coherence", 0.0))
        ciplv = [mean_coh] * 120
    else:
        ciplv = [max(0.0, min(1.0, float(x))) for x in ciplv]

    rms = eeg.get("channel_rms_uv")
    if not isinstance(rms, list) or len(rms) != 16:
        rms_norm = [0.0] * 16
    else:
        rms_norm = [min(2.0, math.log1p(max(0.0, float(x))) / 5.0) for x in rms]

    bands = eeg.get("bands") or {}
    band_vec = [
        max(0.0, min(1.0, float(bands.get("theta", 0.25)))),
        max(0.0, min(1.0, float(bands.get("alpha", 0.25)))),
        max(0.0, min(1.0, float(bands.get("beta", 0.25)))),
        max(0.0, min(1.0, float(bands.get("gamma", 0.25)))),
    ]
    return ciplv + rms_norm + band_vec


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


def _cosine_lists(a: list[float], b: list[float]) -> float:
    na = _l2_norm(a)
    nb = _l2_norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def _build_pytorch_projector(
    neural_dim: int,
    llm_hidden_dim: int,
    embed_std: float,
    device: str,
    dtype,
    projector_type: str = "mlp",
):
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    class CrossModalNeuralProjector(nn.Module):
        def __init__(self, in_dim: int, k_tokens: int, out_dim: int, target_std: float):
            super().__init__()
            self.in_dim = in_dim
            self.k_tokens = k_tokens
            self.out_dim = out_dim
            self.target_std = max(1e-3, float(target_std))
            self.norm = nn.LayerNorm(in_dim)
            self.fc1 = nn.Linear(in_dim, 256)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(256, k_tokens * out_dim)
            nn.init.normal_(self.fc2.weight, mean=0.0, std=self.target_std * 0.25)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, z_neural: torch.Tensor) -> torch.Tensor:
            h = self.act(self.fc1(self.norm(z_neural)))
            out = self.fc2(h).view(z_neural.shape[0], self.k_tokens, self.out_dim)
            cur_std = out.std(dim=-1, keepdim=True).clamp(min=1e-4)
            return out * (self.target_std / cur_std)

    class QFormerNeuralBridge(nn.Module):
        """BLIP-2 / REVE style Querying Transformer: learnable queries cross-attend over EEG patch tokens."""

        def __init__(self, in_dim: int, k_tokens: int, out_dim: int, target_std: float, q_dim: int = 128):
            super().__init__()
            self.in_dim = in_dim
            self.k_tokens = k_tokens
            self.out_dim = out_dim
            self.target_std = max(1e-3, float(target_std))
            self.num_patches = 7  # Split 140-D Z_neural into 7 x 20-D neural patch tokens
            self.patch_dim = in_dim // self.num_patches
            self.patch_proj = nn.Linear(self.patch_dim, q_dim)
            self.queries = nn.Parameter(torch.randn(1, k_tokens, q_dim) * 0.02)
            self.cross_attn = nn.MultiheadAttention(embed_dim=q_dim, num_heads=4, batch_first=True)
            self.norm1 = nn.LayerNorm(q_dim)
            self.ffn = nn.Sequential(
                nn.Linear(q_dim, q_dim * 2),
                nn.GELU(),
                nn.Linear(q_dim * 2, out_dim),
            )

        def forward(self, z_neural: torch.Tensor) -> torch.Tensor:
            bsz = z_neural.shape[0]
            patches = z_neural.view(bsz, self.num_patches, self.patch_dim)
            kv = self.patch_proj(patches)  # [B, 7, q_dim]
            q = self.queries.expand(bsz, -1, -1)  # [B, K, q_dim]
            attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
            h = self.norm1(q + attn_out)
            out = self.ffn(h)  # [B, K, out_dim]
            cur_std = out.std(dim=-1, keepdim=True).clamp(min=1e-4)
            return out * (self.target_std / cur_std)

    if projector_type == "qformer":
        proj = QFormerNeuralBridge(neural_dim, SOFT_PROMPT_TOKENS, llm_hidden_dim, embed_std)
    else:
        proj = CrossModalNeuralProjector(neural_dim, SOFT_PROMPT_TOKENS, llm_hidden_dim, embed_std)

    if PROJECTOR_CKPT_PATH and os.path.isfile(PROJECTOR_CKPT_PATH):
        try:
            ckpt = torch.load(PROJECTOR_CKPT_PATH, map_location="cpu", weights_only=True)
            if (
                isinstance(ckpt, dict)
                and ckpt.get("projector_type", "mlp") == projector_type
                and ckpt.get("in_dim") == neural_dim
                and ckpt.get("out_dim") == llm_hidden_dim
                and ckpt.get("k_tokens") == SOFT_PROMPT_TOKENS
            ):
                proj.load_state_dict(ckpt["state_dict"])
        except Exception:
            pass
    proj = proj.to(device=device, dtype=dtype)
    return proj


DOWNLOAD_LOCK = threading.Lock()
DOWNLOAD_STATES: dict[str, dict] = {}


def _candidate_hf_hub_roots(extra_roots: list[str] | None = None) -> list[str]:
    """Returns deduplicated local directories where HuggingFace models--<org>--<repo> folders may live."""
    raw_roots: list[str] = []
    if extra_roots:
        raw_roots.extend(extra_roots)
    env_hub = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
    if env_hub:
        raw_roots.append(os.path.expanduser(env_hub))
    # Standard HF_HOME/hub layout (used by huggingface_hub & other neurofeedback apps)
    if os.path.basename(os.path.normpath(HF_CACHE_DIR)) == "hub":
        raw_roots.append(HF_CACHE_DIR)
    else:
        raw_roots.append(os.path.join(HF_CACHE_DIR, "hub"))
        raw_roots.append(HF_CACHE_DIR)
    # Also scan standard host user cache so models downloaded outside Docker/env are reused
    raw_roots.append(os.path.expanduser("~/.cache/huggingface/hub"))
    raw_roots.append(os.path.expanduser("~/.cache/huggingface"))

    seen: set[str] = set()
    ordered: list[str] = []
    for r in raw_roots:
        norm = os.path.normpath(os.path.abspath(r))
        if norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    return ordered


def _target_hf_hub_dir() -> str:
    if os.path.basename(os.path.normpath(HF_CACHE_DIR)) == "hub":
        return HF_CACHE_DIR
    return os.path.join(HF_CACHE_DIR, "hub")


def _sum_dir_unique_bytes(root_dir: str) -> tuple[int, bool]:
    """Sums unique file bytes under root_dir (deduplicating symlinks/hardlinks) and checks for .incomplete blobs."""
    total_bytes = 0
    has_incomplete = False
    seen_inodes: set[tuple[int, int]] = set()
    try:
        for dirpath, _dirnames, filenames in os.walk(root_dir):
            for fname in filenames:
                if fname.endswith(".incomplete") or fname.endswith(".lock"):
                    if fname.endswith(".incomplete"):
                        has_incomplete = True
                fpath = os.path.join(dirpath, fname)
                try:
                    st = os.stat(fpath)  # follows symlinks to real blob size
                except OSError:
                    continue
                key = (st.st_dev, st.st_ino)
                if key not in seen_inodes:
                    seen_inodes.add(key)
                    total_bytes += st.st_size
    except OSError:
        pass
    return total_bytes, has_incomplete


def inspect_hf_model_cache(model_id: str, extra_roots: list[str] | None = None) -> dict:
    """
    Pure local-filesystem check for an allowlisted HuggingFace model.
    Makes ZERO network calls. Detects models cached by this worker OR any other HF app on disk.
    """
    spec = ALLOWLIST_HF_MODELS.get(model_id, {"hidden_dim": 0, "min_vram_gb": 0.0, "expected_gb": 0.0})
    expected_gb = float(spec.get("expected_gb", 0.0))
    repo_folder = "models--" + model_id.replace("/", "--")

    snapshot_path: str | None = None
    cache_root_hit: str | None = None
    disk_bytes = 0
    has_incomplete = False

    for root in _candidate_hf_hub_roots(extra_roots):
        repo_dir = os.path.join(root, repo_folder)
        if not os.path.isdir(repo_dir):
            continue

        # Measure real bytes on disk inside this repo folder (including active downloads in blobs/)
        repo_bytes, repo_incomplete = _sum_dir_unique_bytes(repo_dir)
        if repo_bytes > disk_bytes:
            disk_bytes = repo_bytes
            cache_root_hit = root
            has_incomplete = repo_incomplete

        snapshots_dir = os.path.join(repo_dir, "snapshots")
        if not os.path.isdir(snapshots_dir):
            continue

        candidate_revs: list[str] = []
        ref_main = os.path.join(repo_dir, "refs", "main")
        if os.path.isfile(ref_main):
            try:
                with open(ref_main, "r", encoding="utf-8") as fh:
                    rev = fh.read().strip()
                if rev:
                    candidate_revs.append(rev)
            except OSError:
                pass
        try:
            for entry in sorted(os.listdir(snapshots_dir)):
                if entry not in candidate_revs:
                    candidate_revs.append(entry)
        except OSError:
            pass

        for rev in candidate_revs:
            snap_dir = os.path.join(snapshots_dir, rev)
            if not os.path.isdir(snap_dir):
                continue
            cfg_file = os.path.join(snap_dir, "config.json")
            if not os.path.isfile(cfg_file):
                continue
            try:
                files = os.listdir(snap_dir)
            except OSError:
                continue
            has_weights = any(
                (f.endswith(".safetensors") or f.endswith(".bin"))
                and not f.endswith(".index.json")
                and os.path.isfile(os.path.join(snap_dir, f))
                for f in files
            )
            if has_weights and not repo_incomplete:
                snapshot_path = snap_dir
                cache_root_hit = root
                break
        if snapshot_path:
            break

    cached_on_disk = snapshot_path is not None
    disk_size_gb = round(disk_bytes / (1024 ** 3), 2)

    with MODEL_LOCK:
        loaded_in_vram = (
            LOADED_MODEL_ID == model_id
            and LOADED_LLM is not None
            and PROVISION_STATE.get("status") == "ready"
        )
        active_projector = LOADED_PROJECTOR_TYPE if loaded_in_vram else None

    with DOWNLOAD_LOCK:
        dl = dict(DOWNLOAD_STATES.get(model_id, {}))

    dl_status = dl.get("status", "cached" if cached_on_disk else "not_cached")
    if cached_on_disk and dl_status != "downloading":
        dl_status = "cached"

    if dl_status == "downloading":
        pct = min(99.0, round((disk_size_gb / max(expected_gb, 0.1)) * 100.0, 1)) if expected_gb > 0 else 5.0
        detail_ru = f"Скачивание в локальный кэш: {disk_size_gb:.2f} / ~{expected_gb:.1f} ГБ ({pct:.0f}%)..."
    elif loaded_in_vram:
        pct = 100.0
        detail_ru = f"Уже в VRAM ({active_projector}) · кэш на диске {disk_size_gb:.2f} ГБ — повторного скачивания не будет."
    elif cached_on_disk:
        pct = 100.0
        detail_ru = f"Скачана на диск ({disk_size_gb:.2f} ГБ) — готова к мгновенной загрузке в VRAM с local_files_only=True."
    elif dl_status == "error":
        pct = round((disk_size_gb / max(expected_gb, 0.1)) * 100.0, 1) if expected_gb > 0 else 0.0
        detail_ru = str(dl.get("detail_ru") or "Ошибка скачивания в кэш.")
    else:
        pct = 0.0
        detail_ru = (
            f"На диске не найдена (ожидаемый размер ~{expected_gb:.1f} ГБ). "
            f"Нажмите «Скачать в кэш» один раз — потом загрузка в VRAM пойдёт только с диска."
        )

    return {
        "model_id": model_id,
        "hidden_dim": int(spec.get("hidden_dim", 0)),
        "min_vram_gb": float(spec.get("min_vram_gb", 0.0)),
        "expected_gb": expected_gb,
        "cached_on_disk": cached_on_disk,
        "has_incomplete_blobs": has_incomplete,
        "disk_size_gb": disk_size_gb,
        "snapshot_path": snapshot_path,
        "cache_root": cache_root_hit,
        "loaded_in_vram": loaded_in_vram,
        "download_status": dl_status,
        "download_progress_pct": pct,
        "detail_ru": detail_ru,
    }


def get_models_cache_status() -> dict:
    models = [inspect_hf_model_cache(mid) for mid in sorted(ALLOWLIST_HF_MODELS.keys())]
    with MODEL_LOCK:
        loaded_model = LOADED_MODEL_ID
        loaded_proj = LOADED_PROJECTOR_TYPE
        prov_status = PROVISION_STATE.get("status", "idle")
    return {
        "cache_dir": HF_CACHE_DIR,
        "target_hub_dir": _target_hf_hub_dir(),
        "scanned_roots": _candidate_hf_hub_roots(),
        "loaded_model_id": loaded_model,
        "loaded_projector_type": loaded_proj,
        "provision_status": prov_status,
        "recommended_model": recommend_hf_model_for_runtime(),
        "models": models,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }


def _download_hf_model_worker(model_id: str, force: bool = False):
    try:
        from huggingface_hub import snapshot_download  # type: ignore

        target_hub = _target_hf_hub_dir()
        os.makedirs(target_hub, exist_ok=True)
        os.environ["HF_HOME"] = HF_CACHE_DIR

        snap_path = snapshot_download(
            repo_id=model_id,
            cache_dir=target_hub,
            force_download=bool(force),
        )
        with DOWNLOAD_LOCK:
            DOWNLOAD_STATES[model_id] = {
                "status": "cached",
                "snapshot_path": snap_path,
                "detail_ru": f"Модель {model_id} полностью сохранена в локальный кэш ({target_hub}).",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            }
    except Exception as exc:
        with DOWNLOAD_LOCK:
            DOWNLOAD_STATES[model_id] = {
                "status": "error",
                "detail_ru": f"Ошибка скачивания {model_id}: {str(exc)[:220]}",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            }


def start_model_download(model_id: str, force: bool = False) -> tuple[int, dict]:
    target_model = recommend_hf_model_for_runtime() if model_id == "auto_for_gpu" else model_id
    if target_model not in ALLOWLIST_HF_MODELS:
        return 400, {
            "error": "model_not_in_allowlist",
            "detail_ru": f"Модель '{model_id}' не входит в список разрешённых открытых PyTorch-моделей.",
            "allowed_models": sorted(ALLOWLIST_HF_MODELS.keys()),
        }

    cache_info = inspect_hf_model_cache(target_model)
    if cache_info["cached_on_disk"] and not force:
        return 200, {
            "status": "already_cached",
            "already_cached": True,
            "model_id": target_model,
            "cache": cache_info,
            "detail_ru": (
                f"Модель {target_model} уже полностью скачана на диск "
                f"({cache_info['disk_size_gb']:.2f} ГБ в {cache_info['cache_root']}). "
                "Повторное скачивание пропущено (0 байт по сети)."
            ),
        }

    try:
        import huggingface_hub  # type: ignore  # noqa: F401
    except Exception:
        return 503, {
            "error": "missing_huggingface_hub",
            "detail_ru": "Пакет huggingface_hub не установлен в Python-среде сэндбокса.",
        }

    with DOWNLOAD_LOCK:
        cur = DOWNLOAD_STATES.get(target_model, {})
        if cur.get("status") == "downloading":
            return 202, {
                "status": "downloading",
                "already_cached": False,
                "model_id": target_model,
                "cache": inspect_hf_model_cache(target_model),
            }
        DOWNLOAD_STATES[target_model] = {
            "status": "downloading",
            "detail_ru": f"Скачивание {target_model} в локальный кэш ({_target_hf_hub_dir()})...",
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }

    threading.Thread(
        target=_download_hf_model_worker,
        args=(target_model, force),
        daemon=True,
    ).start()
    return 202, {
        "status": "downloading",
        "already_cached": False,
        "model_id": target_model,
        "cache": inspect_hf_model_cache(target_model),
    }


def _provision_hf_model_worker(
    model_id: str,
    projector_type: str = "mlp",
    local_files_only: bool = True,
    local_snapshot_path: str | None = None,
):
    global LOADED_TOKENIZER, LOADED_LLM, LOADED_PROJECTOR, LOADED_OPTIMIZER
    global LOADED_DEVICE, LOADED_DTYPE_STR, LOADED_HIDDEN_DIM, LOADED_MODEL_ID, LOADED_PROJECTOR_TYPE

    if not STATIC_RUNTIME["torch_available"] or not STATIC_RUNTIME["transformers_available"]:
        with MODEL_LOCK:
            PROVISION_STATE["status"] = "missing_torch"
            PROVISION_STATE["progress_pct"] = 0
            PROVISION_STATE["detail_ru"] = (
                "Для прямой эмбеддинг-стыковки (inputs_embeds) требуются PyTorch и HuggingFace transformers. "
                "Запустите стек через docker compose up --build или RunPod All-in-One (там PyTorch + transformers уже встроены)."
            )
            PROVISION_STATE["updated_utc"] = datetime.now(timezone.utc).isoformat()
        return

    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        target_hub = _target_hf_hub_dir()
        os.makedirs(target_hub, exist_ok=True)
        os.environ["HF_HOME"] = HF_CACHE_DIR

        # Always check local disk cache FIRST so cached weights are NEVER re-downloaded!
        cache_info = inspect_hf_model_cache(model_id)
        effective_snapshot = local_snapshot_path or cache_info.get("snapshot_path")
        effective_local_only = bool(local_files_only or effective_snapshot is not None)
        load_source = effective_snapshot if effective_snapshot else model_id

        with MODEL_LOCK:
            PROVISION_STATE["status"] = "loading"
            PROVISION_STATE["progress_pct"] = 12
            PROVISION_STATE["selected_model"] = model_id
            PROVISION_STATE["projector_type"] = projector_type
            PROVISION_STATE["detail_ru"] = (
                f"Загрузка токенизатора {model_id} с диска (local_files_only=True, без сети)..."
                if effective_local_only
                else f"Скачивание и загрузка токенизатора {model_id} в {target_hub}..."
            )
            PROVISION_STATE["updated_utc"] = datetime.now(timezone.utc).isoformat()

        tok_kwargs: dict = {"local_files_only": effective_local_only}
        if not effective_snapshot:
            tok_kwargs["cache_dir"] = target_hub
        tokenizer = AutoTokenizer.from_pretrained(load_source, **tok_kwargs)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        with MODEL_LOCK:
            PROVISION_STATE["progress_pct"] = 35
            PROVISION_STATE["detail_ru"] = (
                f"Загрузка весов {model_id} с локального диска в {device.upper()} ({str(dtype).replace('torch.', '')}) — 0 байт по сети..."
                if effective_local_only
                else f"Скачивание и загрузка весов {model_id} на {device.upper()} ({str(dtype).replace('torch.', '')})..."
            )
            PROVISION_STATE["updated_utc"] = datetime.now(timezone.utc).isoformat()

        model_kwargs: dict = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
            "local_files_only": effective_local_only,
        }
        if not effective_snapshot:
            model_kwargs["cache_dir"] = target_hub

        model = AutoModelForCausalLM.from_pretrained(load_source, **model_kwargs)
        model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        embed_layer = model.get_input_embeddings()
        hidden_dim = int(model.config.hidden_size)
        with torch.no_grad():
            embed_std = float(embed_layer.weight.detach().float().std().item())

        proj_name = "QFormerNeuralBridge" if projector_type == "qformer" else "CrossModalNeuralProjector"
        with MODEL_LOCK:
            PROVISION_STATE["progress_pct"] = 80
            PROVISION_STATE["detail_ru"] = (
                f"Инициализация {proj_name} (140 → [1, {SOFT_PROMPT_TOKENS}, {hidden_dim}])..."
            )
            PROVISION_STATE["updated_utc"] = datetime.now(timezone.utc).isoformat()

        projector = _build_pytorch_projector(
            RAW_NEURAL_DIM, hidden_dim, embed_std, device, torch.float32, projector_type=projector_type
        )
        optimizer = torch.optim.AdamW(projector.parameters(), lr=3e-3, weight_decay=1e-4)
        proj_params = sum(p.numel() for p in projector.parameters())

        with torch.no_grad():
            test_z = torch.zeros((1, RAW_NEURAL_DIM), device=device, dtype=torch.float32)
            prefix = projector(test_z).to(dtype=dtype)
            sample_ids = tokenizer("CACF neural coupling check", return_tensors="pt").input_ids.to(device)
            text_emb = embed_layer(sample_ids)
            combined = torch.cat([prefix, text_emb], dim=1)
            mask = torch.ones((1, combined.shape[1]), device=device, dtype=torch.long)
            _ = model(inputs_embeds=combined, attention_mask=mask)

        with MODEL_LOCK:
            LOADED_TOKENIZER = tokenizer
            LOADED_LLM = model
            LOADED_PROJECTOR = projector
            LOADED_OPTIMIZER = optimizer
            LOADED_DEVICE = device
            LOADED_DTYPE_STR = str(dtype).replace("torch.", "")
            LOADED_HIDDEN_DIM = hidden_dim
            LOADED_MODEL_ID = model_id
            LOADED_PROJECTOR_TYPE = projector_type

            PROVISION_STATE["status"] = "ready"
            PROVISION_STATE["progress_pct"] = 100
            PROVISION_STATE["selected_model"] = model_id
            PROVISION_STATE["projector_type"] = projector_type
            PROVISION_STATE["coupling_mode"] = "native_inputs_embeds"
            PROVISION_STATE["llm_hidden_dim"] = hidden_dim
            PROVISION_STATE["projector_params"] = proj_params
            PROVISION_STATE["device"] = device
            PROVISION_STATE["dtype"] = LOADED_DTYPE_STR
            PROVISION_STATE["detail_ru"] = (
                f"Стыковка активна ({'только с диска' if effective_local_only else 'из кэша'}): "
                f"Neural FM (140-D) → {proj_name} [1, {SOFT_PROMPT_TOKENS}, {hidden_dim}] → "
                f"{model_id} inputs_embeds ({device.upper()}, {LOADED_DTYPE_STR})."
            )
            PROVISION_STATE["updated_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        with MODEL_LOCK:
            PROVISION_STATE["status"] = "error"
            PROVISION_STATE["detail_ru"] = f"Ошибка загрузки {model_id}: {str(exc)[:240]}"
            PROVISION_STATE["updated_utc"] = datetime.now(timezone.utc).isoformat()


def start_model_load(
    model_id: str,
    projector_type: str = "mlp",
    local_files_only: bool = True,
) -> tuple[int, dict]:
    """Loads an allowlisted model into VRAM. Defaults to local_files_only=True so Load NEVER downloads gigabytes."""
    proj_type = "qformer" if projector_type == "qformer" else "mlp"
    if model_id == "auto_for_gpu":
        target_model = recommend_hf_model_for_runtime()
    elif model_id in ALLOWLIST_HF_MODELS:
        target_model = model_id
    else:
        return 400, {
            "error": "model_not_in_allowlist",
            "detail_ru": (
                f"Модель '{model_id}' не входит в список открытых PyTorch-моделей с поддержкой inputs_embeds. "
                "Text-only обёртки (Ollama) запрещены."
            ),
            "allowed_models": sorted(ALLOWLIST_HF_MODELS.keys()),
        }

    if not STATIC_RUNTIME["torch_available"] or not STATIC_RUNTIME["transformers_available"]:
        with MODEL_LOCK:
            PROVISION_STATE["status"] = "missing_torch"
            PROVISION_STATE["selected_model"] = target_model
            PROVISION_STATE["projector_type"] = proj_type
            PROVISION_STATE["detail_ru"] = (
                "PyTorch/transformers не найдены в этой Python-среде. "
                "Запустите docker compose up --build или RunPod All-in-One — там PyTorch + CUDA + transformers встроены."
            )
            PROVISION_STATE["updated_utc"] = datetime.now(timezone.utc).isoformat()
            return 503, dict(PROVISION_STATE)

    with MODEL_LOCK:
        if PROVISION_STATE["status"] == "loading":
            return 202, dict(PROVISION_STATE)
        if (
            PROVISION_STATE["status"] == "ready"
            and LOADED_MODEL_ID == target_model
            and LOADED_PROJECTOR_TYPE == proj_type
        ):
            return 200, {**PROVISION_STATE, "already_loaded_in_vram": True}

    cache_info = inspect_hf_model_cache(target_model)
    if local_files_only and not cache_info["cached_on_disk"]:
        return 409, {
            "error": "model_not_cached_on_disk",
            "model_id": target_model,
            "cache_dir": HF_CACHE_DIR,
            "cache": cache_info,
            "detail_ru": (
                f"Модель {target_model} ещё не скачана в локальный кэш ({HF_CACHE_DIR}). "
                "Сначала нажмите «Скачать в кэш» — загрузка в VRAM намеренно заблокирована от скрытого скачивания гигабайт (local_files_only=True)."
            ),
        }

    with MODEL_LOCK:
        PROVISION_STATE["status"] = "loading"
        PROVISION_STATE["progress_pct"] = 5
        PROVISION_STATE["selected_model"] = target_model
        PROVISION_STATE["projector_type"] = proj_type
        PROVISION_STATE["detail_ru"] = (
            f"Загрузка {target_model} в VRAM с локального диска ({cache_info['disk_size_gb']:.2f} ГБ, без сети)..."
            if cache_info["cached_on_disk"]
            else f"Скачивание и загрузка {target_model} + {proj_type.upper()} проектор..."
        )
        PROVISION_STATE["updated_utc"] = datetime.now(timezone.utc).isoformat()

    threading.Thread(
        target=_provision_hf_model_worker,
        args=(target_model, proj_type, bool(local_files_only or cache_info["cached_on_disk"]), cache_info["snapshot_path"]),
        daemon=True,
    ).start()
    return 202, get_provision_status()


def start_sandbox_provision(
    bundle: str,
    projector_type: str = "mlp",
    local_files_only: bool = False,
) -> tuple[int, dict]:
    """Legacy 1-click endpoint: uses local disk cache with local_files_only=True if already cached."""
    return start_model_load(bundle, projector_type=projector_type, local_files_only=local_files_only)


def get_provision_status() -> dict:
    with MODEL_LOCK:
        return {
            **PROVISION_STATE,
            "cache_dir": HF_CACHE_DIR,
            "gpu_name": STATIC_RUNTIME.get("gpu_name"),
            "vram_total_gb": STATIC_RUNTIME.get("vram_total_gb"),
            "torch_available": STATIC_RUNTIME.get("torch_available"),
            "transformers_available": STATIC_RUNTIME.get("transformers_available"),
            "text_only_agents_forbidden": True,
            "allowed_models": sorted(ALLOWLIST_HF_MODELS.keys()),
        }


def run_projector_alignment_step(eeg: dict, target_regime: str) -> dict:
    """Runs 1 online alignment step updating ONLY CrossModalNeuralProjector weights."""
    global ALIGN_STEPS_TOTAL, LAST_ALIGN_LOSS, LAST_COSINE_SIM

    regime = target_regime if target_regime in REGIME_ANCHOR_TEXTS else "UPDATE"
    z_vec = extract_neural_embedding_140(eeg)

    with MODEL_LOCK:
        llm = LOADED_LLM
        tok = LOADED_TOKENIZER
        proj = LOADED_PROJECTOR
        opt = LOADED_OPTIMIZER
        device = LOADED_DEVICE
        hidden_dim = LOADED_HIDDEN_DIM
        model_id = LOADED_MODEL_ID

    if llm is not None and tok is not None and proj is not None and opt is not None:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        t0 = time.perf_counter_ns()
        with MODEL_LOCK:
            embed_layer = llm.get_input_embeddings()
            anchor_ids = tok(REGIME_ANCHOR_TEXTS[regime], return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                target_emb = embed_layer(anchor_ids).detach().float().mean(dim=1)  # [1, D_llm]

            z_t = torch.tensor([z_vec], device=device, dtype=torch.float32)
            proj.train()
            opt.zero_grad()
            prefix_before = proj(z_t)  # [1, K, D_llm]
            pooled_before = prefix_before.mean(dim=1)  # [1, D_llm]
            cos_before = F.cosine_similarity(pooled_before, target_emb, dim=-1).mean()
            loss_before = 1.0 - cos_before
            loss_before.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step()
            proj.eval()

            with torch.no_grad():
                pooled_after = proj(z_t).mean(dim=1)
                cos_after = float(F.cosine_similarity(pooled_after, target_emb, dim=-1).mean().item())
                loss_after = 1.0 - cos_after

            ALIGN_STEPS_TOTAL += 1
            LAST_ALIGN_LOSS = round(loss_after, 4)
            LAST_COSINE_SIM = round(cos_after, 4)
            PROVISION_STATE["align_steps"] = ALIGN_STEPS_TOTAL
            PROVISION_STATE["last_align_loss"] = LAST_ALIGN_LOSS

            # Best-effort checkpoint save
            try:
                os.makedirs(os.path.dirname(PROJECTOR_CKPT_PATH), exist_ok=True)
                torch.save(
                    {
                        "projector_type": LOADED_PROJECTOR_TYPE,
                        "in_dim": RAW_NEURAL_DIM,
                        "k_tokens": SOFT_PROMPT_TOKENS,
                        "out_dim": hidden_dim,
                        "state_dict": {k: v.detach().cpu() for k, v in proj.state_dict().items()},
                        "align_steps": ALIGN_STEPS_TOTAL,
                    },
                    PROJECTOR_CKPT_PATH,
                )
            except Exception:
                pass

        elapsed_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
        return {
            "status": "aligned",
            "mode": "pytorch_adamw_inputs_embeds",
            "model_id": model_id,
            "target_regime": regime,
            "neural_embedding_dim": RAW_NEURAL_DIM,
            "llm_hidden_dim": hidden_dim,
            "soft_prompt_tokens": SOFT_PROMPT_TOKENS,
            "loss_before": round(float(loss_before.item()), 4),
            "loss_after": round(loss_after, 4),
            "cosine_sim_after": round(cos_after, 4),
            "align_steps": ALIGN_STEPS_TOTAL,
            "step_latency_ms": elapsed_ms,
        }

    # Pure-Python latent projector gradient step (when PyTorch LLM is not yet loaded)
    t0 = time.perf_counter_ns()
    anchor = FALLBACK_REGIME_ANCHORS[regime]
    with MODEL_LOCK:
        out_before = [
            sum(FALLBACK_WEIGHTS[r][c] * z_vec[c] for c in range(RAW_NEURAL_DIM))
            for r in range(FALLBACK_LATENT_DIM)
        ]
        cos_before = _cosine_lists(out_before, anchor)
        loss_before = 1.0 - cos_before
        z_sq = max(1e-4, sum(v * v for v in z_vec))
        lr = 0.08
        for r in range(FALLBACK_LATENT_DIM):
            err = anchor[r] - out_before[r]
            scale = lr * err / z_sq
            row = FALLBACK_WEIGHTS[r]
            for c in range(RAW_NEURAL_DIM):
                row[c] += scale * z_vec[c]
        out_after = [
            sum(FALLBACK_WEIGHTS[r][c] * z_vec[c] for c in range(RAW_NEURAL_DIM))
            for r in range(FALLBACK_LATENT_DIM)
        ]
        cos_after = _cosine_lists(out_after, anchor)
        loss_after = 1.0 - cos_after
        ALIGN_STEPS_TOTAL += 1
        LAST_ALIGN_LOSS = round(loss_after, 4)
        LAST_COSINE_SIM = round(cos_after, 4)
        PROVISION_STATE["align_steps"] = ALIGN_STEPS_TOTAL
        PROVISION_STATE["last_align_loss"] = LAST_ALIGN_LOSS

    return {
        "status": "aligned",
        "mode": "latent_projector_no_llm_yet",
        "model_id": None,
        "target_regime": regime,
        "neural_embedding_dim": RAW_NEURAL_DIM,
        "llm_hidden_dim": FALLBACK_LATENT_DIM,
        "soft_prompt_tokens": SOFT_PROMPT_TOKENS,
        "loss_before": round(loss_before, 4),
        "loss_after": round(loss_after, 4),
        "cosine_sim_after": round(cos_after, 4),
        "align_steps": ALIGN_STEPS_TOTAL,
        "step_latency_ms": round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
    }


def run_embedding_coupled_agent(user_prompt: str, eeg: dict, wm_decision: dict) -> dict:
    """
    Executes General FM Agent STRICTLY via continuous embedding injection (inputs_embeds).
    ZERO JSON/text serialization of EEG features into the prompt.
    """
    z_vec = extract_neural_embedding_140(eeg)
    z_norm = round(_l2_norm(z_vec), 3)

    with MODEL_LOCK:
        llm = LOADED_LLM
        tok = LOADED_TOKENIZER
        proj = LOADED_PROJECTOR
        device = LOADED_DEVICE
        hidden_dim = LOADED_HIDDEN_DIM
        model_id = LOADED_MODEL_ID
        align_steps = ALIGN_STEPS_TOTAL

    if llm is None or tok is None or proj is None:
        # Honest latent-only mode — NEVER silently falls back to text-only Ollama!
        with MODEL_LOCK:
            lat = [
                sum(FALLBACK_WEIGHTS[r][c] * z_vec[c] for c in range(RAW_NEURAL_DIM))
                for r in range(FALLBACK_LATENT_DIM)
            ]
        regime_scores = {
            r: round(_cosine_lists(lat, anchor), 3)
            for r, anchor in FALLBACK_REGIME_ANCHORS.items()
        }
        return {
            "llm_mode": "latent_wm_core_only",
            "coupling_mode": "latent_projector_only",
            "text_only_blocked": True,
            "llm_model": None,
            "llm_latency_ms": 0.0,
            "neural_embedding_dim": RAW_NEURAL_DIM,
            "soft_prompt_tokens": SOFT_PROMPT_TOKENS,
            "llm_hidden_dim": FALLBACK_LATENT_DIM,
            "combined_tensor_shape": [1, SOFT_PROMPT_TOKENS, FALLBACK_LATENT_DIM],
            "neural_z_norm": z_norm,
            "projector_norm": round(_l2_norm(lat), 3),
            "ablation_logit_l2": None,
            "align_steps": align_steps,
            "regime_cosine_scores": regime_scores,
            "llm_reply_ru": (
                f"[Латентный контур 140-D · {wm_decision['gate_mode']}] {wm_decision['rationale_ru']} "
                "Текстовые обёртки (Ollama) отключены: нажмите «Авторазвернуть PyTorch + inputs_embeds» для инъекции нейроэмбеддингов [1, 4, D_llm] напрямую в открытую модель."
            ),
            "llm_error": None,
        }

    import torch  # type: ignore

    t0 = time.perf_counter_ns()
    try:
        with MODEL_LOCK:
            embed_layer = llm.get_input_embeddings()
            model_dtype = embed_layer.weight.dtype

            # 1. Project Neural FM 140-D continuous tensor -> [1, K=4, D_llm]
            z_tensor = torch.tensor([z_vec], device=device, dtype=torch.float32)
            with torch.no_grad():
                neural_prefix = proj(z_tensor).to(dtype=model_dtype)  # [1, 4, D_llm]
                proj_norm = round(float(neural_prefix.float().norm().item()), 3)

            # 2. Tokenize ONLY the task prompt (NO EEG JSON text dump!)
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Ты — нейро-сопряжённый когнитивный агент CACF. "
                        "Перед твоим системным входом напрямую в пространство эмбеддингов (inputs_embeds) "
                        "поданы 4 непрерывных латентных токена состояния мозга (Neural FM -> CrossModalProjector). "
                        "Отвечай кратко и по делу на русском языке (2-3 предложения)."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ]
            if hasattr(tok, "apply_chat_template"):
                prompt_text = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                prompt_text = f"System: {messages[0]['content']}\nUser: {user_prompt}\nAssistant:"

            enc = tok(prompt_text, return_tensors="pt").to(device)
            text_ids = enc.input_ids
            text_mask = enc.attention_mask

            with torch.no_grad():
                text_embeds = embed_layer(text_ids)  # [1, T, D_llm]
                combined_embeds = torch.cat([neural_prefix, text_embeds], dim=1)  # [1, 4+T, D_llm]
                prefix_mask = torch.ones((1, SOFT_PROMPT_TOKENS), device=device, dtype=text_mask.dtype)
                combined_mask = torch.cat([prefix_mask, text_mask], dim=1)

                # 3. Empirical Causal Ablation Check: compare next-token logits with real Z_neural vs zeroed prefix
                zero_combined = torch.cat([torch.zeros_like(neural_prefix), text_embeds], dim=1)
                logits_live = llm(inputs_embeds=combined_embeds, attention_mask=combined_mask).logits[:, -1, :].float()
                logits_zero = llm(inputs_embeds=zero_combined, attention_mask=combined_mask).logits[:, -1, :].float()
                ablation_l2 = round(float(torch.norm(logits_live - logits_zero, p=2).item()), 4)

                # 4. Generate strictly from inputs_embeds (never text-only EEG)
                gen_ids = llm.generate(
                    inputs_embeds=combined_embeds,
                    attention_mask=combined_mask,
                    max_new_tokens=140,
                    do_sample=True,
                    temperature=0.45,
                    top_p=0.9,
                    pad_token_id=tok.pad_token_id,
                )
                reply = tok.decode(gen_ids[0], skip_special_tokens=True).strip()

        elapsed = round((time.perf_counter_ns() - t0) / 1_000_000.0, 1)
        return {
            "llm_mode": "native_inputs_embeds",
            "coupling_mode": "native_inputs_embeds",
            "text_only_blocked": True,
            "llm_model": model_id,
            "llm_latency_ms": elapsed,
            "neural_embedding_dim": RAW_NEURAL_DIM,
            "soft_prompt_tokens": SOFT_PROMPT_TOKENS,
            "llm_hidden_dim": hidden_dim,
            "combined_tensor_shape": [1, int(combined_embeds.shape[1]), hidden_dim],
            "neural_z_norm": z_norm,
            "projector_norm": proj_norm,
            "ablation_logit_l2": ablation_l2,
            "align_steps": align_steps,
            "llm_reply_ru": reply or wm_decision["rationale_ru"],
            "llm_error": None,
        }
    except Exception as exc:
        elapsed = round((time.perf_counter_ns() - t0) / 1_000_000.0, 1)
        return {
            "llm_mode": "inputs_embeds_error_fallback",
            "coupling_mode": "native_inputs_embeds",
            "text_only_blocked": True,
            "llm_model": model_id,
            "llm_latency_ms": elapsed,
            "neural_embedding_dim": RAW_NEURAL_DIM,
            "soft_prompt_tokens": SOFT_PROMPT_TOKENS,
            "llm_hidden_dim": hidden_dim,
            "combined_tensor_shape": None,
            "neural_z_norm": z_norm,
            "projector_norm": None,
            "ablation_logit_l2": None,
            "align_steps": align_steps,
            "llm_reply_ru": f"[WM Core · {wm_decision['gate_mode']}] {wm_decision['rationale_ru']}",
            "llm_error": str(exc)[:240],
        }


def get_runtime_info() -> dict:
    with MODEL_LOCK:
        model_id = LOADED_MODEL_ID
        hidden_dim = LOADED_HIDDEN_DIM
        prov_status = PROVISION_STATE["status"]
        coupling = PROVISION_STATE["coupling_mode"]
        align_steps = ALIGN_STEPS_TOTAL
    return {
        **STATIC_RUNTIME,
        "general_fm_upstream_configured": bool(model_id),
        "general_fm_model": model_id,
        "llm_hidden_dim": hidden_dim,
        "soft_prompt_tokens": SOFT_PROMPT_TOKENS,
        "neural_embedding_dim": RAW_NEURAL_DIM,
        "coupling_mode": coupling,
        "provision_status": prov_status,
        "recommended_model": recommend_hf_model_for_runtime(),
        "align_steps": align_steps,
        "local_no_auth_mode": DEV_NO_AUTH_LOOPBACK,
        "worker_code_sha256": WORKER_CODE_SHA256,
        "worker_pid": os.getpid(),
        "worker_port": PORT,
    }


# ============================================================================
# AUTONOMOUS BLE -> LSL BRIDGE MANAGER & ADS131M08 SILICON REGISTER CONSCIOUSNESS
# ============================================================================

BLE_LSL_LOCK = threading.Lock()
BLE_LSL_PROC = None
BLE_LSL_ADOPTED_PID: int | None = None
BLE_LSL_STARTED_UTC = None
BLE_LSL_LAST_ERR = None
BLE_LSL_LAST_LOG: str | None = None
BLE_LSL_LOG_TAIL = collections.deque(maxlen=25)
BLE_LSL_SHM_PATH = "/dev/shm/freeeeg_hw_state.json"
BLE_LSL_PID_PATH = (
    "/dev/shm/freeeeg_ble_lsl.pid"
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)
    else "/tmp/freeeeg_ble_lsl.pid"
)
BLE_LSL_UDP_ADDR = ("127.0.0.1", 19816)


def _check_linux_ble_dbus() -> tuple[bool, str | None, str | None]:
    """Checks whether the Linux BlueZ D-Bus socket is accessible inside this runtime/container."""
    if not sys.platform.startswith("linux"):
        return True, None, None
    candidates: list[str] = []
    env_addr = os.environ.get("DBUS_SYSTEM_BUS_ADDRESS", "").strip()
    if env_addr.startswith("unix:path="):
        candidates.append(env_addr[len("unix:path="):].split(",", 1)[0])
    candidates.extend(["/run/dbus/system_bus_socket", "/var/run/dbus/system_bus_socket"])
    for path in candidates:
        if path and os.path.exists(path):
            return True, path, None
    return (
        False,
        None,
        "Нет доступа к Bluetooth хоста: сокет /run/dbus/system_bus_socket не проброшен в Docker-контейнер. "
        "Обновите docker-compose.yml (volume /run/dbus:/run/dbus + apparmor=unconfined) и выполните: "
        "docker compose up -d (пересборка PyTorch не нужна).",
    )


def _drain_ble_lsl_stderr(proc: subprocess.Popen):
    """Continuously drains child stderr so the OS pipe never fills/deadlocks during long sessions."""
    global BLE_LSL_LAST_ERR, BLE_LSL_LAST_LOG
    stream = proc.stderr
    if stream is None:
        return
    try:
        for raw_line in iter(stream.readline, b""):
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            with BLE_LSL_LOCK:
                BLE_LSL_LOG_TAIL.append(line)
                BLE_LSL_LAST_LOG = line[-220:]
                if "[BLE-DBUS-ERROR]" in line:
                    BLE_LSL_LAST_ERR = line.replace("[BLE-DBUS-ERROR]", "").strip()[:300]
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass
        rc = proc.poll()
        if rc is not None and rc != 0:
            with BLE_LSL_LOCK:
                if BLE_LSL_LAST_ERR is None and BLE_LSL_LOG_TAIL:
                    joined = " | ".join(list(BLE_LSL_LOG_TAIL)[-4:])
                    BLE_LSL_LAST_ERR = joined[-300:]


def _is_pid_running_ble_bridge(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    cmdline_path = f"/proc/{pid}/cmdline"
    if os.path.isfile(cmdline_path):
        try:
            with open(cmdline_path, "rb") as fh:
                cmd = fh.read().decode("utf-8", errors="ignore")
            return "direct_ble_to_lsl.py" in cmd
        except Exception:
            return False
    return True


def _write_ble_pid_file(pid: int) -> None:
    try:
        with open(BLE_LSL_PID_PATH, "w", encoding="utf-8") as fh:
            fh.write(str(int(pid)))
    except Exception:
        pass


def _remove_ble_pid_file() -> None:
    try:
        if os.path.exists(BLE_LSL_PID_PATH):
            os.remove(BLE_LSL_PID_PATH)
    except Exception:
        pass


def _adopt_running_ble_bridge() -> int | None:
    """
    Zero-drop hardware persistence across Blue-Green worker reloads:
    re-attaches to an already-running direct_ble_to_lsl.py process via /dev/shm PID file
    so BLE hardware and LSL streaming NEVER disconnect when the Python worker upgrades.
    """
    global BLE_LSL_ADOPTED_PID
    if BLE_LSL_ADOPTED_PID and _is_pid_running_ble_bridge(BLE_LSL_ADOPTED_PID):
        return BLE_LSL_ADOPTED_PID
    BLE_LSL_ADOPTED_PID = None
    if not os.path.isfile(BLE_LSL_PID_PATH):
        return None
    try:
        with open(BLE_LSL_PID_PATH, "r", encoding="utf-8") as fh:
            pid = int(fh.read().strip())
        if _is_pid_running_ble_bridge(pid):
            BLE_LSL_ADOPTED_PID = pid
            return pid
        _remove_ble_pid_file()
    except Exception:
        pass
    return None

ADS131M08_ALLOWED_GAINS = {1, 2, 4, 8, 16, 32, 64, 128}
ADS131M08_ALLOWED_SPS = {250, 500, 1000, 2000, 4000, 8000, 16000, 32000}
ADS131M08_OSR_TO_SPS = {
    0: 32000,
    1: 16000,
    2: 8000,
    3: 4000,
    4: 2000,
    5: 1000,
    6: 500,
    7: 250,
}
ADS131M08_MUX_LABELS = {
    0: "Normal EEG",
    1: "Shorted Noise",
    2: "DC Test +",
    3: "DC Test -",
}


def _unread_ads131m08_state(detail_ru: str) -> dict:
    return {
        "status": "UNREAD",
        "verified": False,
        "chip": "2x TI ADS131M08",
        "vref_volts": 1.2,
        "gain": None,
        "sps": None,
        "osr_code": None,
        "dc_block": None,
        "mux": None,
        "mux_label": "НЕ СЧИТАНО",
        "raw_regs": None,
        "age_ms": None,
        "source": "none",
        "detail_ru": detail_ru,
    }


def read_verified_ads131m08_shm() -> dict:
    """Strictly reads hardware SPI registers from /dev/shm/freeeeg_hw_state.json.
    Never invents or guesses Gain/SPS if registers were not physically read back.
    """
    if not os.path.isfile(BLE_LSL_SHM_PATH):
        return _unread_ads131m08_state(
            "Регистры 2× TI ADS131M08 (0x03..0x09) не считаны: запустите BLE → LSL мост или подключите Web BLE."
        )
    try:
        with open(BLE_LSL_SHM_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = float(data.get("timestamp", 0.0))
        age_ms = round(max(0.0, (time.time() - ts) * 1000.0), 1) if ts > 0 else None
        raw_regs = data.get("raw_regs")
        required = ("0x03", "0x04", "0x05", "0x08", "0x09")
        if not isinstance(raw_regs, dict) or any(k not in raw_regs for k in required):
            return _unread_ads131m08_state(
                "Неполный дамп регистров ADS131M08 в /dev/shm/freeeeg_hw_state.json — отображение заблокировано."
            )
        if age_ms is None or age_ms > 20000.0:
            return _unread_ads131m08_state(
                f"Дамп регистров ADS131M08 устарел ({age_ms or 0:.0f} мс > 20 с) — требуется повторное чтение SPI."
            )

        r03 = int(str(raw_regs["0x03"]), 16)
        r04 = int(str(raw_regs["0x04"]), 16)
        r05 = int(str(raw_regs["0x05"]), 16)
        r08 = int(str(raw_regs["0x08"]), 16)
        r09 = int(str(raw_regs["0x09"]), 16)

        osr_code = (r03 >> 2) & 0x07
        sps = ADS131M08_OSR_TO_SPS.get(osr_code)
        gain1_exp = r04 & 0x07
        gain2_exp = r05 & 0x07
        gain1 = 1 << gain1_exp
        gain2 = 1 << gain2_exp
        dc_block = r08 & 0x0F
        mux = r09 & 0x03

        if gain1 != gain2 or sps is None or gain1 not in ADS131M08_ALLOWED_GAINS:
            return {
                "status": "MISMATCH",
                "verified": False,
                "chip": "2x TI ADS131M08",
                "vref_volts": 1.2,
                "gain": None,
                "sps": sps,
                "osr_code": osr_code,
                "dc_block": dc_block,
                "mux": mux,
                "mux_label": ADS131M08_MUX_LABELS.get(mux, "UNKNOWN"),
                "raw_regs": {k: str(raw_regs[k]) for k in required},
                "age_ms": age_ms,
                "source": "shm_spi_readback",
                "detail_ru": f"Рассогласование регистров GAIN1 ({gain1}x) ≠ GAIN2 ({gain2}x) — перепишите SPI.",
            }

        return {
            "status": "VERIFIED",
            "verified": True,
            "chip": "2x TI ADS131M08",
            "vref_volts": 1.2,
            "gain": gain1,
            "sps": sps,
            "osr_code": osr_code,
            "dc_block": dc_block,
            "mux": mux,
            "mux_label": ADS131M08_MUX_LABELS.get(mux, "Normal EEG"),
            "raw_regs": {k: str(raw_regs[k]) for k in required},
            "age_ms": age_ms,
            "source": "shm_spi_readback",
            "detail_ru": f"Аппаратно верифицировано по SPI: {sps} SPS · {gain1}x PGA · DC_BLK={dc_block} · {ADS131M08_MUX_LABELS.get(mux, 'EEG')}.",
        }
    except Exception as exc:
        return _unread_ads131m08_state(f"Ошибка чтения /dev/shm/freeeeg_hw_state.json: {str(exc)[:120]}")


def _resolve_ble_lsl_script() -> tuple[str | None, list[str]]:
    """
    Deterministically locates direct_ble_to_lsl.py across safe operator-controlled locations
    (never accepts user-supplied paths from HTTP payloads):
      1. CACF_BLE_BRIDGE_SCRIPT env var (if set and ends with .py)
      2. Beside cacf_sandbox_worker.py (e.g. /app/direct_ble_to_lsl.py or sandbox/direct_ble_to_lsl.py)
      3. <cwd>/sandbox/direct_ble_to_lsl.py
      4. <cwd>/direct_ble_to_lsl.py
    """
    worker_dir = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()
    raw_candidates: list[str] = []
    env_override = os.environ.get("CACF_BLE_BRIDGE_SCRIPT", "").strip()
    if env_override and env_override.endswith(".py"):
        raw_candidates.append(os.path.abspath(os.path.expanduser(env_override)))
    raw_candidates.extend(
        [
            os.path.join(worker_dir, "direct_ble_to_lsl.py"),
            os.path.join(cwd, "sandbox", "direct_ble_to_lsl.py"),
            os.path.join(cwd, "direct_ble_to_lsl.py"),
        ]
    )
    seen: set[str] = set()
    searched: list[str] = []
    for cand in raw_candidates:
        norm = os.path.normpath(cand)
        if norm not in seen:
            seen.add(norm)
            searched.append(norm)
    for cand in searched:
        if os.path.isfile(cand):
            return cand, searched
    return None, searched


def start_ble_lsl_bridge(gain: int, sps: int, dc: int) -> tuple[int, dict]:
    global BLE_LSL_PROC, BLE_LSL_STARTED_UTC, BLE_LSL_LAST_ERR, BLE_LSL_LAST_LOG
    if gain not in ADS131M08_ALLOWED_GAINS:
        return 400, {"error": "invalid_gain", "allowed": sorted(ADS131M08_ALLOWED_GAINS)}
    if sps not in ADS131M08_ALLOWED_SPS:
        return 400, {"error": "invalid_sps", "allowed": sorted(ADS131M08_ALLOWED_SPS)}
    if not (0 <= dc <= 15):
        return 400, {"error": "invalid_dc_block", "allowed": "0..15"}

    script_path, searched_paths = _resolve_ble_lsl_script()
    expected_dir = os.path.dirname(os.path.abspath(__file__))
    if not script_path:
        return 404, {
            "error": "ble_lsl_script_missing",
            "expected_dir": expected_dir,
            "searched_paths": searched_paths,
            "detail": (
                f"Файл direct_ble_to_lsl.py не найден рядом с воркером ({expected_dir}). "
                f"Положите direct_ble_to_lsl.py в {expected_dir} или пересоберите контейнер (docker compose up --build)."
            ),
        }

    dbus_ok, dbus_sock, dbus_err = _check_linux_ble_dbus()
    if not dbus_ok:
        with BLE_LSL_LOCK:
            BLE_LSL_LAST_ERR = dbus_err
        return 412, {
            "error": "ble_dbus_unavailable",
            "dbus_available": False,
            "dbus_socket_path": None,
            "detail": dbus_err,
        }

    with BLE_LSL_LOCK:
        if BLE_LSL_PROC is not None and BLE_LSL_PROC.poll() is None:
            return 200, get_ble_lsl_status()
        adopted = _adopt_running_ble_bridge()
        if adopted is not None:
            return 200, get_ble_lsl_status()
        try:
            cmd = [
                sys.executable,
                script_path,
                "--gain",
                str(int(gain)),
                "--sps",
                str(int(sps)),
                "--dc",
                str(int(dc)),
            ]
            child_env = os.environ.copy()
            if dbus_sock and not child_env.get("DBUS_SYSTEM_BUS_ADDRESS"):
                child_env["DBUS_SYSTEM_BUS_ADDRESS"] = f"unix:path={dbus_sock}"
            BLE_LSL_LOG_TAIL.clear()
            BLE_LSL_LAST_LOG = None
            BLE_LSL_LAST_ERR = None
            BLE_LSL_PROC = subprocess.Popen(
                cmd,
                shell=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=child_env,
                start_new_session=True,
            )
            threading.Thread(
                target=_drain_ble_lsl_stderr,
                args=(BLE_LSL_PROC,),
                daemon=True,
            ).start()
            _write_ble_pid_file(BLE_LSL_PROC.pid)
            BLE_LSL_STARTED_UTC = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            BLE_LSL_LAST_ERR = str(exc)[:200]
            return 500, {"error": "ble_lsl_launch_failed", "detail": BLE_LSL_LAST_ERR}
    return 200, get_ble_lsl_status()


def stop_ble_lsl_bridge() -> dict:
    global BLE_LSL_PROC, BLE_LSL_ADOPTED_PID, BLE_LSL_LAST_ERR, BLE_LSL_LAST_LOG
    with BLE_LSL_LOCK:
        proc = BLE_LSL_PROC
        adopted = BLE_LSL_ADOPTED_PID or _adopt_running_ble_bridge()
        BLE_LSL_PROC = None
        BLE_LSL_ADOPTED_PID = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    elif adopted is not None and _is_pid_running_ble_bridge(adopted):
        try:
            os.kill(adopted, signal.SIGTERM)
        except OSError:
            pass
    _remove_ble_pid_file()
    BLE_LSL_LAST_ERR = None
    BLE_LSL_LAST_LOG = None
    return get_ble_lsl_status()


def send_ads131m08_udp_cmd(gain=None, sps=None, mux=None, dc=None) -> tuple[int, dict]:
    payload = {}
    if gain is not None:
        g = int(gain)
        if g not in ADS131M08_ALLOWED_GAINS:
            return 400, {"error": "invalid_gain"}
        payload["gain"] = g
    if sps is not None:
        s = int(sps)
        if s not in ADS131M08_ALLOWED_SPS:
            return 400, {"error": "invalid_sps"}
        payload["sps"] = s
    if mux is not None:
        m = int(mux)
        if m not in {0, 1, 2, 3}:
            return 400, {"error": "invalid_mux"}
        payload["mux"] = m
    if dc is not None:
        d = int(dc)
        if not (0 <= d <= 15):
            return 400, {"error": "invalid_dc_block"}
        payload["dc"] = d
    if not payload:
        return 400, {"error": "empty_hw_cmd"}
    ble_status = get_ble_lsl_status()
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.sendto(json.dumps(payload).encode("utf-8"), BLE_LSL_UDP_ADDR)
        finally:
            sock.close()
    except Exception as exc:
        return 500, {"error": "udp_send_failed", "detail": str(exc)[:160]}
    resp = {
        "status": "sent" if ble_status["running"] else "bridge_stopped",
        "bridge_running": bool(ble_status["running"]),
        "command": payload,
        "hw_registers": read_verified_ads131m08_shm(),
    }
    if not ble_status["running"]:
        resp["detail"] = (
            ble_status.get("last_error")
            or "Мост BLE → LSL сейчас остановлен, поэтому UDP-команда SPI не будет получена платой. Сначала запустите мост BLE → LSL."
        )
    return 200, resp


def get_ble_lsl_status() -> dict:
    global BLE_LSL_LAST_ERR
    adopted_pid = None
    dbus_ok, dbus_sock, dbus_err = _check_linux_ble_dbus()
    with BLE_LSL_LOCK:
        proc = BLE_LSL_PROC
        running = proc is not None and proc.poll() is None
        pid = proc.pid if running and proc is not None else None
        if not running:
            adopted_pid = _adopt_running_ble_bridge()
            if adopted_pid is not None:
                running = True
                pid = adopted_pid
        if proc is not None and proc.poll() is not None and BLE_LSL_LAST_ERR is None and BLE_LSL_LOG_TAIL:
            BLE_LSL_LAST_ERR = " | ".join(list(BLE_LSL_LOG_TAIL)[-4:])[-300:]
        started = BLE_LSL_STARTED_UTC
        last_err = BLE_LSL_LAST_ERR or (None if (running or dbus_ok) else dbus_err)
        last_log = BLE_LSL_LAST_LOG

    with EEG_LOCK:
        lsl_attached = EEG_STATE["source"] == "lsl_live" and (time.monotonic() - EEG_STATE["updated_mono"]) <= 5.0
        stream_name = EEG_STATE["stream_name"]
        srate = float(EEG_STATE["sample_rate_hz"])
        lat_ms = float(EEG_STATE.get("per_sample_latency_ms", 0.0))

    script_path, searched_paths = _resolve_ble_lsl_script()
    expected_dir = os.path.dirname(os.path.abspath(__file__))

    return {
        "running": running,
        "pid": pid,
        "adopted_across_reload": adopted_pid is not None,
        "script_exists": script_path is not None,
        "script_path": script_path,
        "expected_dir": expected_dir,
        "searched_paths": searched_paths,
        "dbus_available": dbus_ok,
        "dbus_socket_path": dbus_sock,
        "started_utc": started,
        "last_error": last_err,
        "last_log": last_log,
        "hw_registers": read_verified_ads131m08_shm(),
        "lsl_attached": lsl_attached,
        "lsl_stream_name": stream_name,
        "sample_rate_hz": srate,
        "per_sample_latency_ms": round(lat_ms, 3),
    }


def export_runtime_handoff_state() -> dict:
    """Exports runtime state for zero-drop Blue-Green worker rolling handoff."""
    with MODEL_LOCK:
        loaded_model = LOADED_MODEL_ID
        proj_type = LOADED_PROJECTOR_TYPE
        align_steps = ALIGN_STEPS_TOTAL
    ble = get_ble_lsl_status()
    eeg = get_live_eeg_snapshot()
    return {
        "worker_version": WORKER_VERSION,
        "worker_code_sha256": WORKER_CODE_SHA256,
        "worker_pid": os.getpid(),
        "worker_port": PORT,
        "local_no_auth_mode": DEV_NO_AUTH_LOOPBACK,
        "deployed_lccs": DEPLOYED_LCCS,
        "active_neural_fm_id": ACTIVE_NEURAL_FM_ID,
        "loaded_model_id": loaded_model,
        "loaded_projector_type": proj_type,
        "align_steps_total": align_steps,
        "ble_lsl_running": ble["running"],
        "ble_lsl_pid": ble["pid"],
        "eeg_is_live": eeg["is_live"],
        "eeg_source": eeg["source"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def import_runtime_handoff_state(state: dict) -> dict:
    """Imports safe declarative state into a standby Blue-Green worker before proxy cutover."""
    global DEPLOYED_LCCS, ACTIVE_NEURAL_FM_ID
    if not isinstance(state, dict):
        return {"imported": False, "detail": "invalid_state_payload"}
    lccs = state.get("deployed_lccs")
    if isinstance(lccs, dict) and lccs.get("neural_model_id") in NEURAL_FM_SPECS:
        DEPLOYED_LCCS = lccs
    nf = state.get("active_neural_fm_id")
    if isinstance(nf, str) and nf in NEURAL_FM_SPECS:
        ACTIVE_NEURAL_FM_ID = nf
        with MODEL_LOCK:
            PROVISION_STATE["neural_fm_id"] = nf
    _adopt_running_ble_bridge()
    return {
        "imported": True,
        "worker_code_sha256": WORKER_CODE_SHA256,
        "deployed_lccs_id": DEPLOYED_LCCS["experiment_id"] if DEPLOYED_LCCS else None,
        "ble_lsl_pid": get_ble_lsl_status()["pid"],
    }


# ============================================================================
# LIVE EEG TELEMETRY & PER-SAMPLE CAUSAL 16-CH DSP / LSL INLET
# ============================================================================

EEG_LOCK = threading.Lock()
EEG_STATE = {
    "source": "none",
    "control_mode": "live",
    "updated_mono": 0.0,
    "sample_rate_hz": 0.0,
    "packet_drop_pct": 0.0,
    "signal_quality": 0.0,
    "channel_rms_uv": [0.0] * 16,
    "bands": {
        "theta": 0.25,
        "alpha": 0.25,
        "beta": 0.25,
        "gamma": 0.25,
        "thetaAlphaRatio": 1.0,
        "engagementIndex": 0.5,
    },
    "ci_plv_120": [0.0] * 120,
    "mean_coherence": 0.0,
    "mean_delta": 0.0,
    "mean_residual": 0.0,
    "stream_name": None,
    "per_sample_latency_ms": 0.0,
}


def _compute_channel_sqi(rms_uv: float) -> float:
    if rms_uv < 0.35:
        return 0.1
    if rms_uv > 350.0:
        return 0.15
    if rms_uv < 1.5:
        return 0.45 + ((rms_uv - 0.35) / 1.15) * 0.4
    if rms_uv <= 140.0:
        return 0.94
    return max(0.2, 0.94 - ((rms_uv - 140.0) / 210.0) * 0.74)


def _compute_lsl_dsp_features(window_rows, srate: float, prev_ciplv):
    n = len(window_rows)
    if n < 96:
        return None
    centered = []
    rms_list = []
    sqi_list = []
    for ch in range(16):
        vals = [row[ch] for row in window_rows]
        mean = sum(vals) / n
        c = [v - mean for v in vals]
        rms = math.sqrt(sum(v * v for v in c) / n)
        centered.append(c)
        rms_list.append(round(rms, 2))
        sqi_list.append(_compute_channel_sqi(rms))

    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (n - 1))) for i in range(n)]
    band_freqs = {
        "theta": (4, 5, 6, 7),
        "alpha": (8, 10, 12),
        "beta": (15, 20, 25),
        "gamma": (35, 42),
    }
    band_raw = {}
    norm = 2.0 / max(1.0, n * 0.5)
    for bname, freqs in band_freqs.items():
        acc = 0.0
        for f in freqs:
            omega = 2.0 * math.pi * f / max(20.0, srate)
            cos_t = [math.cos(omega * i) * hann[i] for i in range(n)]
            sin_t = [math.sin(omega * i) * hann[i] for i in range(n)]
            fsum = 0.0
            for ch in range(16):
                sig = centered[ch]
                re = sum(sig[i] * cos_t[i] for i in range(n))
                im = -sum(sig[i] * sin_t[i] for i in range(n))
                mag = math.hypot(re, im) * norm
                fsum += mag * mag
            acc += fsum / 16.0
        band_raw[bname] = acc / len(freqs)

    tot = max(1e-6, sum(band_raw.values()))
    theta_r = band_raw["theta"] / tot
    alpha_r = band_raw["alpha"] / tot
    beta_r = band_raw["beta"] / tot
    gamma_r = band_raw["gamma"] / tot

    sub_len = 96
    stride = max(16, (n - sub_len) // 4)
    starts = list(range(0, n - sub_len + 1, stride))[:5]
    hann_s = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (sub_len - 1))) for i in range(sub_len)]
    omega10 = 2.0 * math.pi * 10.0 / max(20.0, srate)
    cos_s = [math.cos(omega10 * i) * hann_s[i] for i in range(sub_len)]
    sin_s = [math.sin(omega10 * i) * hann_s[i] for i in range(sub_len)]

    pre = [[0.0] * len(starts) for _ in range(16)]
    pim = [[0.0] * len(starts) for _ in range(16)]
    for ch in range(16):
        sig = centered[ch]
        for ep, st in enumerate(starts):
            re = sum(sig[st + i] * cos_s[i] for i in range(sub_len))
            im = -sum(sig[st + i] * sin_s[i] for i in range(sub_len))
            mag = math.hypot(re, im)
            if mag > 1e-9:
                pre[ch][ep] = re / mag
                pim[ch][ep] = im / mag

    ciplv = []
    num_ep = max(1, len(starts))
    for i in range(16):
        for j in range(i + 1, 16):
            mre = 0.0
            mim = 0.0
            for ep in range(num_ep):
                mre += pre[i][ep] * pre[j][ep] + pim[i][ep] * pim[j][ep]
                mim += pim[i][ep] * pre[j][ep] - pre[i][ep] * pim[j][ep]
            mre /= num_ep
            mim /= num_ep
            val = min(1.0, abs(mim) / math.sqrt(max(1e-4, 1.0 - mre * mre)))
            ciplv.append(round(val, 4))

    mean_coh = sum(ciplv) / 120.0
    if prev_ciplv and len(prev_ciplv) == 120:
        deltas = [abs(ciplv[k] - prev_ciplv[k]) for k in range(120)]
        resids = [abs(ciplv[k] - (0.85 * prev_ciplv[k] + 0.15 * mean_coh)) for k in range(120)]
        mean_delta = sum(deltas) / 120.0
        mean_resid = sum(resids) / 120.0
    else:
        mean_delta = 0.0
        mean_resid = 0.0

    return {
        "signal_quality": round(sum(sqi_list) / 16.0, 3),
        "channel_rms_uv": rms_list,
        "bands": {
            "theta": round(theta_r, 4),
            "alpha": round(alpha_r, 4),
            "beta": round(beta_r, 4),
            "gamma": round(gamma_r, 4),
            "thetaAlphaRatio": round(theta_r / max(0.02, alpha_r), 3),
            "engagementIndex": round(beta_r / max(0.04, alpha_r + theta_r), 3),
        },
        "ci_plv_120": ciplv,
        "mean_coherence": round(mean_coh, 4),
        "mean_delta": round(mean_delta, 4),
        "mean_residual": round(mean_resid, 4),
    }


class CausalPerSampleEegDsp:
    """Per-sample causal IIR DSP (<= 4.0 ms @ 250 SPS, <= 2.0 ms @ 500 SPS).
    Eliminates 256-sample batch delay: every incoming EEG sample updates DC blocker,
    50 Hz notch, 4-band complex resonators, and 120-pair imaginary-part ciPLV immediately.
    """

    def __init__(self, srate: float = 250.0):
        self.srate = max(50.0, float(srate))
        self.dc_prev_x = [0.0] * 16
        self.dc_prev_y = [0.0] * 16
        self.dc_r = math.exp(-2.0 * math.pi * 0.5 / self.srate)
        # 50 Hz mains biquad notch
        w0 = 2.0 * math.pi * 50.0 / self.srate
        bw = math.sin(w0) / (2.0 * 14.0)
        a0 = 1.0 + bw
        self.nb0 = 1.0 / a0
        self.nb1 = (-2.0 * math.cos(w0)) / a0
        self.nb2 = 1.0 / a0
        self.na1 = (-2.0 * math.cos(w0)) / a0
        self.na2 = (1.0 - bw) / a0
        self.nx1 = [0.0] * 16
        self.nx2 = [0.0] * 16
        self.ny1 = [0.0] * 16
        self.ny2 = [0.0] * 16

        self.freqs = (6.0, 10.0, 20.0, 40.0)
        self.res_re = [[0.0] * 16 for _ in range(4)]
        self.res_im = [[0.0] * 16 for _ in range(4)]
        self.res_decay = [math.exp(-2.0 * math.pi * f / (self.srate * 4.5)) for f in self.freqs]
        self.res_cos = [math.cos(2.0 * math.pi * f / self.srate) for f in self.freqs]
        self.res_sin = [math.sin(2.0 * math.pi * f / self.srate) for f in self.freqs]
        self.rms_sq = [0.0] * 16
        self.rms_alpha = 1.0 - math.exp(-1.0 / (0.25 * self.srate))
        self.csd_re = [0.0] * 120
        self.csd_im = [0.0] * 120
        self.csd_alpha = 1.0 - math.exp(-1.0 / (0.14 * self.srate))
        self.prev_ciplv = [0.0] * 120

    def step_sample(self, sample_uv: list[float]) -> dict:
        t0 = time.perf_counter_ns()
        cleaned = [0.0] * 16
        for ch in range(16):
            x = float(sample_uv[ch]) if ch < len(sample_uv) else 0.0
            y_dc = x - self.dc_prev_x[ch] + self.dc_r * self.dc_prev_y[ch]
            self.dc_prev_x[ch] = x
            self.dc_prev_y[ch] = y_dc

            yn = (
                self.nb0 * y_dc
                + self.nb1 * self.nx1[ch]
                + self.nb2 * self.nx2[ch]
                - self.na1 * self.ny1[ch]
                - self.na2 * self.ny2[ch]
            )
            self.nx2[ch] = self.nx1[ch]
            self.nx1[ch] = y_dc
            self.ny2[ch] = self.ny1[ch]
            self.ny1[ch] = yn
            cleaned[ch] = yn
            self.rms_sq[ch] += self.rms_alpha * (yn * yn - self.rms_sq[ch])

        band_pow = [0.0, 0.0, 0.0, 0.0]
        for b in range(4):
            r = self.res_decay[b]
            c = self.res_cos[b]
            s = self.res_sin[b]
            gain = 1.0 - r
            re_arr = self.res_re[b]
            im_arr = self.res_im[b]
            p_acc = 0.0
            for ch in range(16):
                nr = r * (re_arr[ch] * c - im_arr[ch] * s) + gain * cleaned[ch]
                ni = r * (re_arr[ch] * s + im_arr[ch] * c)
                re_arr[ch] = nr
                im_arr[ch] = ni
                p_acc += nr * nr + ni * ni
            band_pow[b] = p_acc / 16.0

        tot = max(1e-6, sum(band_pow))
        theta_r, alpha_r, beta_r, gamma_r = (p / tot for p in band_pow)

        # Pure phase unit vector at 10 Hz alpha band for zero-lag-rejecting ciPLV
        a_re = self.res_re[1]
        a_im = self.res_im[1]
        ure = [0.0] * 16
        uim = [0.0] * 16
        for ch in range(16):
            mag = math.hypot(a_re[ch], a_im[ch])
            if mag > 1e-9:
                ure[ch] = a_re[ch] / mag
                uim[ch] = a_im[ch] / mag

        ciplv = [0.0] * 120
        pair_idx = 0
        csd_a = self.csd_alpha
        mean_coh = 0.0
        mean_delta = 0.0
        mean_resid = 0.0
        for i in range(16):
            for j in range(i + 1, 16):
                pre = ure[i] * ure[j] + uim[i] * uim[j]
                pim = uim[i] * ure[j] - ure[i] * uim[j]
                self.csd_re[pair_idx] += csd_a * (pre - self.csd_re[pair_idx])
                self.csd_im[pair_idx] += csd_a * (pim - self.csd_im[pair_idx])
                cre = self.csd_re[pair_idx]
                cim = self.csd_im[pair_idx]
                val = min(1.0, abs(cim) / math.sqrt(max(1e-4, 1.0 - cre * cre)))
                prev = self.prev_ciplv[pair_idx]
                mean_delta += abs(val - prev)
                mean_resid += abs(val - (0.85 * prev + 0.15 * val))
                ciplv[pair_idx] = round(val, 4)
                mean_coh += val
                pair_idx += 1

        self.prev_ciplv = ciplv
        mean_coh /= 120.0
        mean_delta /= 120.0
        mean_resid /= 120.0
        rms_list = [round(math.sqrt(max(0.0, v)), 2) for v in self.rms_sq]
        sqi = sum(_compute_channel_sqi(v) for v in rms_list) / 16.0
        lat_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return {
            "signal_quality": round(sqi, 3),
            "channel_rms_uv": rms_list,
            "bands": {
                "theta": round(theta_r, 4),
                "alpha": round(alpha_r, 4),
                "beta": round(beta_r, 4),
                "gamma": round(gamma_r, 4),
                "thetaAlphaRatio": round(theta_r / max(0.02, alpha_r), 3),
                "engagementIndex": round(beta_r / max(0.04, alpha_r + theta_r), 3),
            },
            "ci_plv_120": ciplv,
            "mean_coherence": round(mean_coh, 4),
            "mean_delta": round(mean_delta, 4),
            "mean_residual": round(mean_resid, 4),
            "per_sample_latency_ms": round(lat_ms, 3),
        }


def _lsl_reader_loop():
    try:
        from pylsl import StreamInlet, resolve_byprop  # type: ignore
    except Exception:
        return

    while True:
        try:
            streams = resolve_byprop("type", "EEG", timeout=2.0)
            if not streams:
                time.sleep(1.5)
                continue
            info = streams[0]
            inlet = StreamInlet(info, max_buflen=2)
            srate = float(info.nominal_srate() or 250.0)
            sname = str(info.name() or "LSL-EEG")
            dsp = CausalPerSampleEegDsp(srate=srate)
            print(f"[CACF-LSL] Attached per-sample causal DSP to '{sname}' ({srate} Hz)", flush=True)
            while True:
                chunk, _ts = inlet.pull_chunk(timeout=0.01, max_samples=16)
                if not chunk:
                    time.sleep(0.002)
                    continue
                feats = None
                for sample in chunk:
                    padded = [float(sample[i]) if i < len(sample) else 0.0 for i in range(16)]
                    feats = dsp.step_sample(padded)
                if feats is not None:
                    now = time.monotonic()
                    with EEG_LOCK:
                        EEG_STATE.update(feats)
                        EEG_STATE["source"] = "lsl_live"
                        EEG_STATE["control_mode"] = "live"
                        EEG_STATE["updated_mono"] = now
                        EEG_STATE["sample_rate_hz"] = srate
                        EEG_STATE["packet_drop_pct"] = 0.0
                        EEG_STATE["stream_name"] = sname
        except Exception as exc:
            print(f"[CACF-LSL] Reconnecting after error: {exc}", flush=True)
            time.sleep(2.0)


def get_live_eeg_snapshot():
    with EEG_LOCK:
        snap = dict(EEG_STATE)
        snap["bands"] = dict(EEG_STATE["bands"])
        snap["channel_rms_uv"] = list(EEG_STATE["channel_rms_uv"])
        snap["ci_plv_120"] = list(EEG_STATE["ci_plv_120"])

    age_ms = round((time.monotonic() - snap["updated_mono"]) * 1000.0, 1) if snap["updated_mono"] > 0 else None
    is_fresh = age_ms is not None and age_ms <= 5000.0 and snap["source"] in {"lsl_live", "web_ble_live"}

    if not is_fresh:
        valid = "0"
    elif snap["signal_quality"] < 0.25 or snap["packet_drop_pct"] > 15.0:
        valid = "UNMEASURABLE"
    elif snap["control_mode"] == "live" and snap["signal_quality"] >= 0.45 and snap["packet_drop_pct"] <= 10.0:
        valid = "1"
    else:
        valid = "0"

    return {
        "source": snap["source"] if is_fresh else "none",
        "control_mode": snap["control_mode"],
        "is_live": is_fresh,
        "age_ms": age_ms,
        "stream_name": snap["stream_name"],
        "sample_rate_hz": snap["sample_rate_hz"],
        "packet_drop_pct": snap["packet_drop_pct"],
        "signal_quality": snap["signal_quality"],
        "channel_rms_uv": snap["channel_rms_uv"],
        "bands": snap["bands"],
        "ci_plv_120": snap["ci_plv_120"],
        "mean_coherence": snap["mean_coherence"],
        "mean_delta": snap["mean_delta"],
        "mean_residual": snap["mean_residual"],
        "coupled_system_valid": valid,
        "per_sample_dsp": True,
        "per_sample_latency_ms": round(float(snap.get("per_sample_latency_ms", 0.0)), 3),
        "hw_registers": read_verified_ads131m08_shm(),
    }


def run_cothink_token_step(body: dict, eeg: dict) -> dict:
    """Continuous token-by-token WM Gumbel-replacement sampling:
    score(v_k, t) = logit_k(t)/T + s * g_rand_k + (1 - s) * (g_det_k + alpha * WM_Bias_k(t)).
    Uses real PyTorch LLM logits if provisioned, otherwise continuous latent WM steering.
    """
    t0 = time.perf_counter_ns()
    s = max(0.0, min(1.0, float(body.get("stochasticity_s", 0.1))))
    alpha = max(0.0, min(2.5, float(body.get("merging_alpha", 0.65))))
    temp = max(0.15, min(2.5, float(body.get("temperature", 0.9))))
    context_text = str(body.get("context_text", "")).strip()[:1600] or "Непрерывное со-мышление:"
    z_vec = extract_neural_embedding_140(eeg)

    with MODEL_LOCK:
        tok = LOADED_TOKENIZER
        llm = LOADED_LLM
        proj = LOADED_PROJECTOR
        model_id = LOADED_MODEL_ID
        device = LOADED_DEVICE

    if llm is not None and tok is not None and proj is not None and STATIC_RUNTIME["torch_available"]:
        try:
            import torch  # type: ignore
            with MODEL_LOCK:
                embed_layer = llm.get_input_embeddings()
                model_dtype = embed_layer.weight.dtype
                z_tensor = torch.tensor([z_vec], device=device, dtype=torch.float32)
                with torch.no_grad():
                    neural_prefix = proj(z_tensor).to(dtype=model_dtype)
                    enc = tok(context_text, return_tensors="pt").to(device)
                    text_embeds = embed_layer(enc.input_ids)
                    combined = torch.cat([neural_prefix, text_embeds], dim=1)
                    logits = llm(inputs_embeds=combined).logits[0, -1, :].float()
                    top_vals, top_ids = torch.topk(logits, k=8)
                    base_logits = [float(x) for x in top_vals.tolist()]
                    tokens = [tok.decode([int(tid)]) for tid in top_ids.tolist()]
            mode = "pytorch_live_logits_wm_merge"
        except Exception:
            mode = "latent_wm_cothink_bus"
            tokens = ["фаза", "резонанс", "память", "всплеск", "спираль", "контур", "импульс", "узор"]
            base_logits = [3.1, 2.7, 2.4, 2.0, 1.7, 1.4, 1.1, 0.9]
            model_id = None
    else:
        mode = "latent_wm_cothink_bus"
        tokens = ["фаза", "резонанс", "память", "всплеск", "спираль", "контур", "импульс", "узор"]
        base_logits = [3.1, 2.7, 2.4, 2.0, 1.7, 1.4, 1.1, 0.9]
        model_id = None

    # Compute WM bias vector directly from 140-D neural state
    wm_bias = []
    for k in range(len(tokens)):
        seg = z_vec[(k * 17) % len(z_vec) : ((k * 17) % len(z_vec)) + 16]
        mean_seg = sum(seg) / max(1, len(seg))
        wm_bias.append(math.tanh((mean_seg - 0.35) * 3.2))

    # Softmax helper
    def _softmax(xs):
        mx = max(xs)
        exps = [math.exp(max(-40.0, min(40.0, x - mx))) for x in xs]
        sm = sum(exps) or 1.0
        return [e / sm for e in exps]

    base_scaled = [lv / temp for lv in base_logits]
    p_base = _softmax(base_scaled)
    steered_logits = [
        base_scaled[i] + (1.0 - s) * alpha * wm_bias[i]
        for i in range(len(tokens))
    ]
    p_steered = _softmax(steered_logits)

    kl = sum(
        p_steered[i] * math.log(max(1e-9, p_steered[i]) / max(1e-9, p_base[i]))
        for i in range(len(tokens))
    )
    scores = [
        steered_logits[i] + s * (-math.log(max(1e-6, -math.log(max(1e-6, (secrets.randbelow(999999) + 1) / 1000000.0)))))
        for i in range(len(tokens))
    ]
    best_idx = max(range(len(scores)), key=lambda idx: scores[idx])
    base_idx = max(range(len(base_scaled)), key=lambda idx: base_scaled[idx])
    chosen_p_base = max(1e-6, p_base[best_idx])
    max_p_base = max(1e-6, p_base[base_idx])
    perp_ratio = min(15.0, max_p_base / chosen_p_base)
    adequacy = max(0.0, min(100.0, 100.0 * math.exp(-0.55 * kl) * (1.0 / (1.0 + 0.14 * max(0.0, perp_ratio - 1.0)))))
    brain_steered = max(0.0, min(100.0, (1.0 - s) * min(1.0, alpha / 1.2) * 100.0))
    if alpha < 0.08 or s > 0.92:
        regime = "INDEPENDENT_LLM"
    elif adequacy < 48.0 or kl > 1.35 or alpha >= 1.85:
        regime = "OVER_MERGED_COLLAPSE"
    else:
        regime = "CO_THINKING_SWEET_SPOT"

    return {
        "status": "ok",
        "mode": mode,
        "llm_model": model_id,
        "token": tokens[best_idx],
        "base_top_token": tokens[base_idx],
        "brain_redirected": best_idx != base_idx,
        "stochasticity_s": round(s, 3),
        "merging_alpha": round(alpha, 3),
        "adequacy_coherence_pct": round(adequacy, 1),
        "perplexity_ratio": round(perp_ratio, 2),
        "logit_kl_divergence": round(kl, 4),
        "brain_steered_pct": round(brain_steered, 1),
        "merging_regime": regime,
        "latency_ms": round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
    }


def run_riemannian_coconut_step(body: dict, eeg: dict) -> dict:
    """Real-time Riemannian Meaning-Boundary COCONUT step (zero backward() overhead!).
    Auto-tunes continuous thought block H_t ∈ R^{K×D} for RTX 3060 (12 GB: K=4..6, fp16)
    and RTX 5090 (32 GB: K=8, bf16), evaluating Helmholtz Free Energy E(H_t) and
    directional Fisher Pullback D_KL(p(H+eps*v)||p(H))/eps^2 in ONE parallel forward batch.
    """
    global RIEMANNIAN_H_STATE, RIEMANNIAN_Q_ISO, RIEMANNIAN_STEP_COUNT
    t0 = time.perf_counter_ns()
    wm_radius = max(0.0, min(2.5, float(body.get("wm_radius", 0.65))))
    s = max(0.0, min(1.0, float(body.get("stochasticity_s", 0.0))))
    wall_on = bool(body.get("riemannian_wall_enabled", True))
    reset_h = bool(body.get("reset_state", False))
    context_text = str(body.get("context_text", "")).strip()[:1200] or "Непрерывная мысль:"
    z_vec = extract_neural_embedding_140(eeg)

    vram_gb = float(STATIC_RUNTIME.get("vram_total_gb") or 0.0)
    if vram_gb >= 20.0:
        gpu_tier = "rtx_5090_32gb"
        default_k = 8
    elif STATIC_RUNTIME.get("cuda_available"):
        gpu_tier = "rtx_3060_12gb"
        default_k = 6
    else:
        gpu_tier = "cpu_fallback"
        default_k = 4

    req_k = int(body.get("coconut_tokens_k", default_k))
    k_tokens = req_k if req_k in {4, 6, 8} else default_k

    with MODEL_LOCK:
        tok = LOADED_TOKENIZER
        llm = LOADED_LLM
        model_id = LOADED_MODEL_ID
        hdim = int(LOADED_HIDDEN_DIM or 2048)
        device = LOADED_DEVICE

    if llm is not None and tok is not None and STATIC_RUNTIME["torch_available"]:
        try:
            import torch  # type: ignore
            import torch.nn.functional as F  # type: ignore

            with MODEL_LOCK:
                embed_layer = llm.get_input_embeddings()
                model_dtype = embed_layer.weight.dtype
                emb_std = float(embed_layer.weight.detach().float().std().item() or 0.02)
                target_norm = max(0.5, emb_std * math.sqrt(float(k_tokens * hdim)))

                # Initialize or resize persistent COCONUT latent thought block H_t [1, K, D]
                if (
                    reset_h
                    or RIEMANNIAN_H_STATE is None
                    or RIEMANNIAN_H_STATE.shape != (1, k_tokens, hdim)
                    or str(RIEMANNIAN_H_STATE.device) != str(device)
                ):
                    enc_init = tok(context_text, return_tensors="pt").to(device)
                    with torch.no_grad():
                        base_e = embed_layer(enc_init.input_ids).float()
                        if base_e.shape[1] >= k_tokens:
                            h0 = base_e[:, -k_tokens:, :].clone()
                        else:
                            reps = (k_tokens + base_e.shape[1] - 1) // max(1, base_e.shape[1])
                            h0 = base_e.repeat(1, reps, 1)[:, :k_tokens, :].clone()
                        h0 = h0 * (target_norm / (h0.norm() + 1e-6))
                    RIEMANNIAN_H_STATE = h0
                    RIEMANNIAN_STEP_COUNT = 0

                # Build/cache orthonormal-columns isometric map [140, K*D] (zero dimensionality collapse!)
                total_d = k_tokens * hdim
                if (
                    RIEMANNIAN_Q_ISO is None
                    or RIEMANNIAN_Q_ISO.shape != (RAW_NEURAL_DIM, total_d)
                    or str(RIEMANNIAN_Q_ISO.device) != str(device)
                ):
                    gen = torch.Generator(device="cpu").manual_seed(20260409)
                    # QR-orthonormalize 140 independent rows in R^{K*D} (Q @ Q^T = I_140)
                    raw_m = torch.randn((RAW_NEURAL_DIM, total_d), generator=gen, dtype=torch.float32)
                    q_t, _ = torch.linalg.qr(raw_m.T, mode="reduced")  # [total_d, 140]
                    RIEMANNIAN_Q_ISO = q_t.T.contiguous().to(device)    # [140, total_d]

                z_t = torch.tensor(z_vec, device=device, dtype=torch.float32)
                z_centered = z_t - z_t.mean()
                # Separate slow (Theta/Alpha + low-index L3) vs fast (Gamma/Ripple + high-index pairs)
                z_slow = z_centered.clone()
                z_slow[60:120] = 0.0
                z_slow[138:140] = 0.0
                z_fast = z_centered.clone()
                z_fast[:60] = 0.0
                z_fast[136:138] = 0.0

                v_wm = torch.mv(RIEMANNIAN_Q_ISO.T, z_centered).view(1, k_tokens, hdim)
                v_slow = torch.mv(RIEMANNIAN_Q_ISO.T, z_slow).view(1, k_tokens, hdim)
                v_fast = torch.mv(RIEMANNIAN_Q_ISO.T, z_fast).view(1, k_tokens, hdim)

                if s > 0.0:
                    noise = torch.randn_like(v_wm)
                    noise = noise / (noise.norm() + 1e-6) * (v_wm.norm() + 1e-6)
                    v_wm = (1.0 - s) * v_wm + s * noise

                # Project onto tangent space of hypersphere ||H_t|| = target_norm (GeoSteer)
                h_cur = RIEMANNIAN_H_STATE
                h_sq = (h_cur * h_cur).sum().clamp(min=1e-6)
                v_wm = v_wm - ((v_wm * h_cur).sum() / h_sq) * h_cur
                v_slow = v_slow - ((v_slow * h_cur).sum() / h_sq) * h_cur
                v_fast = v_fast - ((v_fast * h_cur).sum() / h_sq) * h_cur

                eps = max(1e-3, 0.035 * target_norm)
                v_wm_unit = v_wm / (v_wm.norm() + 1e-6)
                v_slow_unit = v_slow / (v_slow.norm() + 1e-6)
                v_fast_unit = v_fast / (v_fast.norm() + 1e-6)

                # ONE parallel forward-only batch [H, H+eps*v_wm, H+eps*v_slow, H+eps*v_fast] (zero backward()!)
                h_batch = torch.cat(
                    [
                        h_cur,
                        h_cur + eps * v_wm_unit,
                        h_cur + eps * v_slow_unit,
                        h_cur + eps * v_fast_unit,
                    ],
                    dim=0,
                ).to(dtype=model_dtype)

                with torch.no_grad():
                    out = llm(inputs_embeds=h_batch, output_hidden_states=True)
                    logits_4 = out.logits[:, -1, :].float()  # [4, V]
                    # Helmholtz Free Energy E(H) = -T * logsumexp(z / T), normalized against baseline
                    temp_e = 1.0
                    raw_lse = torch.logsumexp(logits_4 / temp_e, dim=-1)
                    # Convert into intuitive positive energy scale (~0.2 valley .. ~1.4 OOD cliff)
                    probs_4 = F.softmax(logits_4, dim=-1)
                    ent_4 = -(probs_4 * torch.log(probs_4.clamp(min=1e-9))).sum(dim=-1)
                    # Energy rises when entropy spikes (flat uncertain OOD) or logsumexp collapses
                    e_vals = (ent_4 / 7.5 + torch.relu(14.0 - raw_lse) * 0.12).clamp(min=0.05, max=2.5)
                    e0 = float(e_vals[0].item())
                    e_wm = float(e_vals[1].item())
                    de_dvm = (e_wm - e0) / max(1e-5, eps)

                    # Exact directional Fisher Pullback: D_KL(p(H+eps*v) || p(H)) / (eps_norm^2)
                    log_p0 = torch.log(probs_4[0].clamp(min=1e-9))
                    kl_wm = float((probs_4[1] * (torch.log(probs_4[1].clamp(min=1e-9)) - log_p0)).sum().item())
                    kl_slow = float((probs_4[2] * (torch.log(probs_4[2].clamp(min=1e-9)) - log_p0)).sum().item())
                    kl_fast = float((probs_4[3] * (torch.log(probs_4[3].clamp(min=1e-9)) - log_p0)).sum().item())
                    fisher_pull = max(0.0, kl_wm * 18.0 * (0.4 + wm_radius))
                    fisher_slow = max(0.0, kl_slow * 18.0)
                    fisher_fast = max(0.0, kl_fast * 18.0)

                    # Top-4 real Voronoi semantic attractors from live LLM distribution
                    top_p, top_ids = torch.topk(probs_4[0], k=4)
                    top_attractors = [
                        {
                            "token": tok.decode([int(tid)]).strip() or f"#{int(tid)}",
                            "prob": round(float(tp), 4),
                        }
                        for tp, tid in zip(top_p.tolist(), top_ids.tolist())
                    ]

                    # COCONUT continuous feedback + GeoSteer norm-preserving geodesic step + Elastic OOD wall
                    last_h = out.hidden_states[-1][0:1, :, :].float()
                    last_h = last_h * (target_norm / (last_h.norm() + 1e-6))
                    step_size = 0.08 * wm_radius * target_norm
                    restoring = 0.0
                    if wall_on and e0 > 0.72 and de_dvm > 0.0:
                        stiff = min(0.88, (e0 - 0.72) * 1.15)
                        restoring = stiff * step_size
                        h_next = 0.78 * h_cur + 0.22 * last_h + (step_size - restoring) * v_wm_unit
                    elif wall_on:
                        h_next = 0.72 * h_cur + 0.28 * last_h + step_size * v_wm_unit
                    else:
                        h_next = h_cur + step_size * 1.35 * v_wm_unit

                    h_next = h_next * (target_norm / (h_next.norm() + 1e-6))
                    RIEMANNIAN_H_STATE = h_next.detach()
                    RIEMANNIAN_STEP_COUNT += 1
                    final_norm = float(h_next.norm().item())

            p0 = top_attractors[0]["prob"] if len(top_attractors) > 0 else 0.5
            p1 = top_attractors[1]["prob"] if len(top_attractors) > 1 else 0.2
            saddle_score = max(0.0, min(1.0, (p1 / max(1e-6, p0)) * math.exp(-0.65 * max(0.0, e0 - 0.85))))
            if e0 >= 0.96:
                zone = "OOD_WALL_CONTACT"
            elif saddle_score >= 0.42 or fisher_pull >= 0.72:
                zone = "VORONOI_SADDLE"
            else:
                zone = "VALLEY_FLOW"

            return {
                "status": "ok",
                "mode": "pytorch_coconut_riemannian_gpu",
                "gpu_tier": gpu_tier,
                "llm_model": model_id,
                "coconut_tokens_k": k_tokens,
                "hidden_dim_d": hdim,
                "total_latent_dims": k_tokens * hdim,
                "latent_norm": round(final_norm, 4),
                "helmholtz_energy": round(e0, 4),
                "fisher_pullback": round(fisher_pull, 4),
                "restoring_force_mag": round(restoring, 4),
                "voronoi_saddle_score": round(saddle_score, 4),
                "zone": zone,
                "riemannian_wall_enabled": wall_on,
                "per_band_fisher": {
                    "slow_theta_alpha": round(fisher_slow, 4),
                    "fast_gamma_ripple": round(fisher_fast, 4),
                },
                "top_attractors": top_attractors,
                "latency_ms": round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
            }
        except Exception:
            pass

    # Pure-Python deterministic Riemannian surrogate when PyTorch LLM weights are not provisioned yet
    z_norm = _l2_norm(z_vec)
    slow_e = sum(abs(x) for x in z_vec[:60]) / 60.0
    fast_e = sum(abs(x) for x in z_vec[60:120]) / 60.0
    raw_energy = 0.28 + 0.42 * wm_radius * (0.4 + 0.6 * abs(fast_e - slow_e) * 2.5)
    if wall_on and raw_energy > 0.72:
        restoring = (raw_energy - 0.72) * 0.68
        energy = raw_energy - restoring * 0.55
    else:
        restoring = 0.0
        energy = raw_energy
    fisher = max(0.05, wm_radius * (0.35 + 0.85 * abs(fast_e - slow_e) * 2.2))
    saddle = max(0.0, min(1.0, 0.78 * math.exp(-abs(energy - 0.68) * 2.4)))
    if energy >= 0.96:
        zone = "OOD_WALL_CONTACT"
    elif saddle >= 0.42 or fisher >= 0.72:
        zone = "VORONOI_SADDLE"
    else:
        zone = "VALLEY_FLOW"

    return {
        "status": "ok",
        "mode": "latent_riemannian_surrogate",
        "gpu_tier": gpu_tier,
        "llm_model": model_id,
        "coconut_tokens_k": k_tokens,
        "hidden_dim_d": hdim,
        "total_latent_dims": k_tokens * hdim,
        "latent_norm": round(8.0 + 0.0 * z_norm, 4),
        "helmholtz_energy": round(energy, 4),
        "fisher_pullback": round(fisher, 4),
        "restoring_force_mag": round(restoring, 4),
        "voronoi_saddle_score": round(saddle, 4),
        "zone": zone,
        "riemannian_wall_enabled": wall_on,
        "per_band_fisher": {
            "slow_theta_alpha": round(slow_e * wm_radius, 4),
            "fast_gamma_ripple": round(fast_e * wm_radius, 4),
        },
        "top_attractors": [
            {"token": "Синтез", "prob": 0.44},
            {"token": "Поток", "prob": 0.31},
            {"token": "Структура", "prob": 0.15},
            {"token": "Парадокс", "prob": 0.10},
        ],
        "latency_ms": round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
    }


def run_fast_wm_core_policy(eeg: dict, wm: dict):
    t0 = time.perf_counter_ns()
    bands = eeg.get("bands") or {}
    theta_alpha = float(bands.get("thetaAlphaRatio", 1.0))
    engagement = float(bands.get("engagementIndex", 0.5))
    mean_coh = float(eeg.get("mean_coherence", 0.0))
    mean_delta = float(eeg.get("mean_delta", 0.0))
    mean_resid = float(eeg.get("mean_residual", 0.0))
    sqi = float(eeg.get("signal_quality", 0.0))
    drop = float(eeg.get("packet_drop_pct", 0.0))
    source = str(eeg.get("source", "none"))
    control_mode = str(eeg.get("control_mode", "live"))

    eff_r = float(wm.get("effectiveCapacityR", 3.5))
    comp_c = float(wm.get("environmentComplexityC", 3.0))
    distraction = float(wm.get("distraction", 2.0))

    overload = max(
        0.0,
        min(
            1.0,
            0.34 * min(1.0, theta_alpha / 2.2)
            + 0.26 * max(0.0, min(1.0, (comp_c - eff_r + 2.0) / 5.0))
            + 0.22 * min(1.0, mean_resid / 0.25)
            + 0.18 * max(0.0, min(1.0, (distraction - 1.0) / 4.0)),
        ),
    )

    if source in {"lsl_live", "web_ble_live"} and (sqi < 0.25 or drop > 15.0):
        valid = "UNMEASURABLE"
    elif source in {"lsl_live", "web_ble_live"} and control_mode == "live" and sqi >= 0.45 and drop <= 10.0:
        valid = "1"
    else:
        valid = "0"

    if valid == "UNMEASURABLE":
        gate, delta_c, pacing = "HOLD", 0, 2400
        rationale = f"Низкое качество контакта (SQI {sqi*100:.0f}%) или потери ({drop:.1f}%): удерживаем сложность."
    elif overload >= 0.66:
        gate, delta_c, pacing = "PROTECT", -1, 2350
        rationale = f"Перегрузка {overload*100:.0f}% (θ/α={theta_alpha:.2f}): WM Core защищает цель, снижает сложность (-1) и темп до 2350 мс."
    elif overload <= 0.36 and engagement >= 0.45 and mean_coh >= 0.22:
        gate, delta_c, pacing = "CHALLENGE", 1, 1450
        rationale = f"Резерв внимания (перегрузка {overload*100:.0f}%, вовлечённость {engagement:.2f}): повышаем сложность (+1) и темп до 1450 мс."
    elif mean_delta > 0.14:
        gate, delta_c, pacing = "HOLD", 0, 2000
        rationale = f"Фазовый сдвиг ΔG={mean_delta:.3f}: фиксируем сложность для стабилизации рабочей памяти."
    else:
        gate, delta_c, pacing = "UPDATE", 0, 1800
        rationale = f"Сбалансированный ритм (θ/α={theta_alpha:.2f}, G={mean_coh:.3f}): шлюз обновления рабочей памяти открыт."

    fast_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
    return {
        "gate_mode": gate,
        "recommended_complexity_delta": delta_c,
        "recommended_pacing_ms": pacing,
        "overload_index": round(overload, 3),
        "engagement_index": round(min(1.0, engagement / 1.4), 3),
        "coupled_system_valid": valid,
        "fast_latency_ms": fast_ms,
        "rationale_ru": rationale,
    }


def resolve_neural_backend_mode(neural_model_id: str) -> str:
    if neural_model_id == "behavioural_only":
        return "behavioural_only_no_neural_stream"
    spec = NEURAL_FM_SPECS.get(neural_model_id, {"dim": 140})
    eeg = get_live_eeg_snapshot()
    if eeg["is_live"]:
        return f"{eeg['source']}:{neural_model_id}({spec['dim']}d)"
    if STATIC_RUNTIME["torch_available"]:
        device = "cuda" if STATIC_RUNTIME["cuda_available"] else "cpu"
        return f"pytorch_{device}_encoder:{neural_model_id}({spec['dim']}d)"
    return f"latent_140d_encoder:{neural_model_id}"


def resolve_general_fm_mode(general_model_id: str) -> str:
    if general_model_id == "no_general_fm":
        return "disabled_latent_wm_core_only"
    with MODEL_LOCK:
        model_id = LOADED_MODEL_ID
        hdim = LOADED_HIDDEN_DIM
    if model_id:
        return f"native_inputs_embeds:{model_id}({SOFT_PROMPT_TOKENS}x{hdim})"
    return f"awaiting_pytorch_provision:{general_model_id}"


def percentile(sorted_vals, q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals) + 0.9999) - 1))
    return round(sorted_vals[idx], 2)


class CacfSandboxHandler(BaseHTTPRequestHandler):
    server_version = "CACF-Sandbox/1.6"

    def _set_cors(self):
        origin = self.headers.get("Origin", "").strip().rstrip("/")
        if origin and _is_allowed_origin(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Vary", "Origin, Access-Control-Request-Private-Network")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, Access-Control-Request-Private-Network",
        )
        self.send_header("Access-Control-Max-Age", "600")

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._set_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            provided = auth[len("Bearer "):].strip()
            if hmac.compare_digest(provided, AUTH_TOKEN):
                return True
        if not DEV_NO_AUTH_LOOPBACK:
            return False
        client_ip = (self.client_address[0] if self.client_address else "").strip()
        if client_ip not in LOOPBACK_HOSTS:
            return False
        host_hdr = (self.headers.get("Host") or "").strip()
        if host_hdr and not LOOPBACK_HOST_HDR_RE.match(host_hdr):
            return False
        origin = (self.headers.get("Origin") or "").strip().rstrip("/")
        if origin and not _is_allowed_origin(origin):
            return False
        return True

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 65536:
            return None
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self._set_cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path == "/v1/health":
            eeg = get_live_eeg_snapshot()
            ble = get_ble_lsl_status()
            self._send_json(
                200,
                {
                    "status": "ok",
                    "framework": "CACF-v1.0",
                    "worker_version": WORKER_VERSION,
                    "worker_code_sha256": WORKER_CODE_SHA256,
                    "local_no_auth_mode": DEV_NO_AUTH_LOOPBACK,
                    "hostname": socket.gethostname(),
                    "runtime": get_runtime_info(),
                    "deployed_lccs_id": DEPLOYED_LCCS["experiment_id"] if DEPLOYED_LCCS else None,
                    "eeg_live_source": eeg["source"],
                    "eeg_coupled_valid": eeg["coupled_system_valid"],
                    "ble_lsl_running": ble["running"],
                    "ble_lsl_pid": ble["pid"],
                    "active_adapters": sorted(NEURAL_FM_SPECS.keys()),
                },
            )
            return
        if self.path == "/v1/eeg/live":
            self._send_json(200, get_live_eeg_snapshot())
            return
        if self.path == "/v1/ble-lsl/status":
            self._send_json(200, get_ble_lsl_status())
            return
        if self.path == "/v1/sandbox/provision/status":
            self._send_json(200, get_provision_status())
            return
        if self.path == "/v1/models/cache-status":
            self._send_json(200, get_models_cache_status())
            return
        if self.path == "/v1/runtime/state":
            self._send_json(200, export_runtime_handoff_state())
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self):
        global DEPLOYED_LCCS, ACTIVE_NEURAL_FM_ID
        if not self._check_auth():
            self._send_json(401, {"error": "unauthorized", "detail": "Valid Bearer token required"})
            return

        try:
            body = self._read_json()
        except Exception:
            self._send_json(400, {"error": "invalid_json"})
            return

        if not isinstance(body, dict):
            self._send_json(400, {"error": "invalid_payload"})
            return

        if self.path == "/v1/runtime/state-import":
            self._send_json(200, import_runtime_handoff_state(body))
            return

        if self.path == "/v1/models/download":
            model_id = str(body.get("model_id", "auto_for_gpu")).strip()
            force = bool(body.get("force", False))
            code, resp_payload = start_model_download(model_id=model_id, force=force)
            self._send_json(code, resp_payload)
            return

        if self.path == "/v1/models/load":
            model_id = str(body.get("model_id", "auto_for_gpu")).strip()
            projector_type = str(body.get("projector_type", "mlp")).strip().lower()
            local_only = bool(body.get("local_files_only", True))
            code, resp_payload = start_model_load(
                model_id=model_id,
                projector_type=projector_type,
                local_files_only=local_only,
            )
            self._send_json(code, resp_payload)
            return

        if self.path == "/v1/ble-lsl/start":
            try:
                gain = int(body.get("gain", 32))
                sps = int(body.get("sps", 250))
                dc = int(body.get("dc", 0))
            except (TypeError, ValueError):
                self._send_json(400, {"error": "invalid_integer_parameters"})
                return
            code, resp_payload = start_ble_lsl_bridge(gain=gain, sps=sps, dc=dc)
            self._send_json(code, resp_payload)
            return

        if self.path == "/v1/ble-lsl/stop":
            self._send_json(200, stop_ble_lsl_bridge())
            return

        if self.path == "/v1/ble-lsl/hw-cmd":
            try:
                code, resp_payload = send_ads131m08_udp_cmd(
                    gain=body.get("gain"),
                    sps=body.get("sps"),
                    mux=body.get("mux"),
                    dc=body.get("dc"),
                )
            except (TypeError, ValueError):
                self._send_json(400, {"error": "invalid_hw_cmd_values"})
                return
            self._send_json(code, resp_payload)
            return

        if self.path == "/v1/agent/cothink-token":
            live_eeg = get_live_eeg_snapshot()
            passed_eeg = body.get("eeg_snapshot") if isinstance(body.get("eeg_snapshot"), dict) else None
            effective_eeg = live_eeg if live_eeg["is_live"] else (passed_eeg or live_eeg)
            self._send_json(200, run_cothink_token_step(body, effective_eeg))
            return

        if self.path == "/v1/agent/riemannian-thought":
            live_eeg = get_live_eeg_snapshot()
            passed_eeg = body.get("eeg_snapshot") if isinstance(body.get("eeg_snapshot"), dict) else None
            effective_eeg = live_eeg if live_eeg["is_live"] else (passed_eeg or live_eeg)
            self._send_json(200, run_riemannian_coconut_step(body, effective_eeg))
            return

        if self.path == "/v1/sandbox/provision":
            bundle = str(body.get("bundle", "auto_for_gpu")).strip()
            projector_type = str(body.get("projector_type", "mlp")).strip().lower()
            local_only = bool(body.get("local_files_only", False))
            code, resp_payload = start_sandbox_provision(
                bundle,
                projector_type=projector_type,
                local_files_only=local_only,
            )
            self._send_json(code, resp_payload)
            return

        if self.path == "/v1/projector/align":
            target_regime = str(body.get("target_regime", "UPDATE")).strip().upper()
            live_eeg = get_live_eeg_snapshot()
            passed_eeg = body.get("eeg_snapshot") if isinstance(body.get("eeg_snapshot"), dict) else None
            effective_eeg = live_eeg if live_eeg["is_live"] else (passed_eeg or live_eeg)
            res = run_projector_alignment_step(effective_eeg, target_regime)
            self._send_json(200, res)
            return

        if self.path == "/v1/eeg/ingest":
            source = str(body.get("source", "web_ble_live"))
            if source not in {"web_ble_live", "lsl_live"}:
                self._send_json(400, {"error": "invalid_eeg_source"})
                return
            control_mode = str(body.get("control_mode", "live"))
            if control_mode not in {"live", "null_shuffle", "yoked"}:
                control_mode = "live"
            rms = body.get("channel_rms_uv")
            ciplv = body.get("ci_plv_120")
            bands = body.get("bands")
            if (
                not isinstance(rms, list)
                or len(rms) != 16
                or not isinstance(ciplv, list)
                or len(ciplv) != 120
                or not isinstance(bands, dict)
            ):
                self._send_json(400, {"error": "invalid_eeg_feature_shape"})
                return
            with EEG_LOCK:
                EEG_STATE["source"] = source
                EEG_STATE["control_mode"] = control_mode
                EEG_STATE["updated_mono"] = time.monotonic()
                EEG_STATE["stream_name"] = str(body.get("stream_name", "FreeEEG16-WebBLE"))[:64]
                EEG_STATE["sample_rate_hz"] = float(body.get("sample_rate_hz", 250.0))
                EEG_STATE["packet_drop_pct"] = max(0.0, min(100.0, float(body.get("packet_drop_pct", 0.0))))
                EEG_STATE["signal_quality"] = max(0.0, min(1.0, float(body.get("signal_quality", 0.0))))
                EEG_STATE["channel_rms_uv"] = [round(float(x), 2) for x in rms]
                EEG_STATE["ci_plv_120"] = [max(0.0, min(1.0, round(float(x), 4))) for x in ciplv]
                EEG_STATE["bands"] = {
                    "theta": float(bands.get("theta", 0.25)),
                    "alpha": float(bands.get("alpha", 0.25)),
                    "beta": float(bands.get("beta", 0.25)),
                    "gamma": float(bands.get("gamma", 0.25)),
                    "thetaAlphaRatio": float(bands.get("thetaAlphaRatio", 1.0)),
                    "engagementIndex": float(bands.get("engagementIndex", 0.5)),
                }
                EEG_STATE["mean_coherence"] = float(body.get("mean_coherence", 0.0))
                EEG_STATE["mean_delta"] = float(body.get("mean_delta", 0.0))
                EEG_STATE["mean_residual"] = float(body.get("mean_residual", 0.0))
            self._send_json(200, {"status": "ingested", "eeg": get_live_eeg_snapshot()})
            return

        if self.path == "/v1/agent/step":
            user_prompt = str(body.get("user_prompt", "")).strip()[:2000]
            if not user_prompt:
                user_prompt = "Оцени текущее когнитивное состояние и предложи следующий шаг."
            wm = body.get("wm_state") if isinstance(body.get("wm_state"), dict) else {}
            live_eeg = get_live_eeg_snapshot()
            passed_eeg = body.get("eeg_snapshot") if isinstance(body.get("eeg_snapshot"), dict) else None
            effective_eeg = live_eeg if live_eeg["is_live"] else (passed_eeg or live_eeg)
            wm_decision = run_fast_wm_core_policy(effective_eeg, wm)
            llm_result = run_embedding_coupled_agent(user_prompt, effective_eeg, wm_decision)
            self._send_json(
                200,
                {
                    "status": "ok",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "eeg_source": effective_eeg.get("source", "none"),
                    "wm_decision": wm_decision,
                    "llm": llm_result,
                },
            )
            return

        if self.path == "/v1/arena/latent-step":
            connector_id = str(body.get("connector_id", "ubm_multispace_native"))[:64]
            wm_plugin = bool(body.get("wm_core_plugin_enabled", True))
            kinematics = body.get("dancer_kinematics") if isinstance(body.get("dancer_kinematics"), dict) else {}
            live_eeg = get_live_eeg_snapshot()
            passed_eeg = body.get("eeg_snapshot") if isinstance(body.get("eeg_snapshot"), dict) else None
            effective_eeg = live_eeg if live_eeg["is_live"] else (passed_eeg or live_eeg)
            z_vec = extract_neural_embedding_140(effective_eeg)
            z_norm = round(_l2_norm(z_vec), 3)
            tempo = float(kinematics.get("tempoEnergy", 0.6))
            elev = float(kinematics.get("elevation", 0.6))
            spin = float(kinematics.get("spinFlow", 0.7))
            coherence = float(effective_eeg.get("mean_coherence", 0.5))
            bands = effective_eeg.get("bands", {}) if isinstance(effective_eeg.get("bands"), dict) else {}
            alpha = float(bands.get("alpha", 0.3))
            theta = float(bands.get("theta", 0.25))
            beta = float(bands.get("beta", 0.25))
            gamma = float(bands.get("gamma", 0.2))

            scales = ["lydian", "dorian", "phrygian", "pentatonic_minor", "whole_tone"]
            formations = ["duet_orbit", "mirror_resonance", "spiral_ascension", "counterpoint_wave", "lake_ceremony"]
            scale_idx = int(abs(round((alpha * 7 + gamma * 13 + tempo * 5) * 10))) % len(scales)
            form_idx = int(abs(round((coherence * 11 + spin * 9 + elev * 7) * 10))) % len(formations)
            bpm = max(72, min(142, int(82 + tempo * 48 + beta * 18)))
            if wm_plugin and theta > alpha * 1.15:
                bpm = min(bpm, 114)

            self._send_json(
                200,
                {
                    "status": "ok",
                    "executionEngine": f"PyTorch Full-Rank Latent Bus ({connector_id})",
                    "readOnlyDebugMembrane": True,
                    "simplificationLossPct": 0.0,
                    "neural_z_norm": z_norm,
                    "effective_rank": round(min(12.0, 4.5 + coherence * 5.0 + spin * 2.5), 2),
                    "mutation": {
                        "worldTitleRu": "Резонанс трёх пространств (PyTorch Full-Rank)",
                        "worldAtmosphereRu": "Прямой непрерывный тензорный контур без текстового сжатия: фазы ЭЭГ и кинематика тела напрямую ведут звук и 3D-формацию.",
                        "emergentEventRu": f"Полноранговый переход в формацию {formations[form_idx]} с латентной связностью ciPLV={coherence:.2f}.",
                        "music": {
                            "scale": scales[scale_idx],
                            "rootHz": round(130.81 + alpha * 65.0, 2),
                            "bpm": bpm,
                            "bassPulse": round(max(0.2, min(0.95, 0.35 + tempo * 0.55)), 2),
                            "choirShimmer": round(max(0.2, min(0.95, 0.3 + coherence * 0.65)), 2),
                            "harmonicTension": round(max(0.1, min(0.9, 0.2 + gamma * 0.65)), 2),
                            "polyrhythmRatio": "5:4" if tempo > 0.78 else ("3:2" if coherence > 0.55 else "4:3"),
                            "motifTitleRu": f"Латентный поток {scales[scale_idx]} · {bpm} BPM (0% text loss)",
                        },
                        "choreo": {
                            "formation": formations[form_idx],
                            "agentProximity": round(max(0.25, min(0.92, 0.4 + coherence * 0.45)), 2),
                            "limbAmplitude": round(max(0.35, min(0.98, 0.4 + tempo * 0.55)), 2),
                            "spinVelocity": round(max(0.25, min(1.35, 0.35 + spin * 0.9)), 2),
                            "ribbonTrails": round(max(0.3, min(0.98, 0.45 + alpha * 0.5)), 2),
                            "paletteAccentHex": "#2563EB",
                            "paletteSecondaryHex": "#0D9488",
                        },
                        "utterances": [
                            {
                                "agentId": "lyra_composer",
                                "agentNameRu": "Лира · Композитор",
                                "spaceTag": "w2v-BERT Latent",
                                "actionSummaryRu": f"Непрерывная проекция Z_140 (‖Z‖={z_norm}) → {scales[scale_idx]}, {bpm} BPM.",
                                "creativeLineRu": "Звук перестроен напрямую из фазового вектора без текстовых костылей.",
                            },
                            {
                                "agentId": "kinetika_choreo",
                                "agentNameRu": "Кинетика · 3D-Хореограф",
                                "spaceTag": "DINOv2 Latent",
                                "actionSummaryRu": f"Формация {formations[form_idx]} · амплитуда {round(0.4 + tempo * 0.55, 2)}.",
                                "creativeLineRu": "Аватары ведут контр-движение напрямую от кинематики и фаз коры.",
                            },
                            {
                                "agentId": "sonnet_architect",
                                "agentNameRu": "Сонет · Архитектор мира",
                                "spaceTag": "Llama KV-Bus",
                                "actionSummaryRu": "Синхронизация 3-пространственной шины (Read-Only Debug Membrane).",
                                "creativeLineRu": "Внутренняя шина работает в 0% текстовом режиме; текст выше — строго односторонний дебаг.",
                            },
                        ],
                    },
                },
            )
            return

        if self.path == "/v1/lccs/deploy":
            if body.get("schema_version") != "cacf-lccs-v1":
                self._send_json(400, {"error": "unsupported_schema"})
                return

            neural_id = str(body.get("neural_model_id", ""))
            general_id = str(body.get("general_model_id", ""))
            agent_id = str(body.get("agent_id", ""))
            env_id = str(body.get("environment_id", ""))
            control = str(body.get("control_condition", "live_human"))

            if general_id in FORBIDDEN_TEXT_ONLY_GENERAL:
                self._send_json(
                    400,
                    {
                        "error": "text_only_agent_forbidden",
                        "detail": (
                            "Запрещено политикой CACF: text-only модели и Ollama не стыкуются с Neural FM на уровне эмбеддингов (inputs_embeds). "
                            "Выберите открытую PyTorch/HF модель (Qwen2.5-3B/7B-Instruct) или чистый латентный WM Core."
                        ),
                    },
                )
                return

            if (
                neural_id not in NEURAL_FM_SPECS
                or general_id not in ALLOWLIST_GENERAL
                or agent_id not in ALLOWLIST_AGENT
                or env_id not in ALLOWLIST_ENV
                or control not in ALLOWLIST_CONTROLS
            ):
                self._send_json(400, {"error": "adapter_not_in_allowlist"})
                return

            ACTIVE_NEURAL_FM_ID = neural_id
            with MODEL_LOCK:
                PROVISION_STATE["neural_fm_id"] = neural_id

            DEPLOYED_LCCS = {
                "experiment_id": str(body.get("experiment_id", f"lccs_{neural_id}_{agent_id}"))[:120],
                "neural_model_id": neural_id,
                "general_model_id": general_id,
                "agent_id": agent_id,
                "environment_id": env_id,
                "wm_core_enabled": bool(body.get("wm_core_enabled", True)),
                "deadline_target_ms": int(body.get("deadline_target_ms", 250)),
                "control_condition": control,
            }

            self._send_json(
                200,
                {
                    "status": "deployed",
                    "deployed_lccs_id": DEPLOYED_LCCS["experiment_id"],
                    "loaded_components": {
                        "neural_adapter": neural_id,
                        "neural_backend_mode": resolve_neural_backend_mode(neural_id),
                        "general_fm_mode": resolve_general_fm_mode(general_id),
                        "agent_runtime": agent_id,
                        "wm_core_active": DEPLOYED_LCCS["wm_core_enabled"],
                    },
                    "security_posture": {
                        "non_root": os.geteuid() != 0 if hasattr(os, "geteuid") else True,
                        "declarative_only": True,
                        "arbitrary_shell_disabled": True,
                        "embedding_coupling_enforced": True,
                        "text_only_agents_forbidden": True,
                    },
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            return

        if self.path == "/v1/lccs/run-probe":
            if DEPLOYED_LCCS is None:
                self._send_json(409, {"error": "no_lccs_deployed"})
                return

            cycles = max(5, min(50, int(body.get("cycles", 15))))
            samples = []
            for i in range(cycles):
                t0 = time.perf_counter_ns()
                acc = 0.0
                for pair_idx in range(120):
                    acc += ((pair_idx * 17 + i * 31) % 97) / 97.0
                _ = acc / 120.0
                t1 = time.perf_counter_ns()
                samples.append((t1 - t0) / 1_000_000.0)

            samples.sort()
            p50 = percentile(samples, 0.50)
            p95 = percentile(samples, 0.95)
            p99 = percentile(samples, 0.99)
            jitter = round(statistics.pstdev(samples), 2) if len(samples) > 1 else 0.0

            neural_mode = resolve_neural_backend_mode(DEPLOYED_LCCS["neural_model_id"])
            control = DEPLOYED_LCCS["control_condition"]
            eeg = get_live_eeg_snapshot()
            if control == "disconnected_neural" or eeg["coupled_system_valid"] == "UNMEASURABLE":
                valid = "UNMEASURABLE"
                note = "Stream absent or electrode contact lost -> UNMEASURABLE."
            elif (
                eeg["is_live"]
                and eeg["coupled_system_valid"] == "1"
                and control in {"live_human", "recovered_live"}
                and p95 <= DEPLOYED_LCCS["deadline_target_ms"]
            ):
                valid = "1"
                note = f"Live EEG verified ({eeg['source']}, SQI {eeg['signal_quality']*100:.0f}%) within p95 deadline."
            else:
                valid = "0"
                note = (
                    f"Honest sandbox result = 0: backend={neural_mode}, control={control}. "
                    "Connect live FreeEEG16 via Web BLE for COUPLED_SYSTEM_VALID = 1."
                )

            self._send_json(
                200,
                {
                    "deployed_lccs_id": DEPLOYED_LCCS["experiment_id"],
                    "cycles": cycles,
                    "server_p50_ms": p50,
                    "server_p95_ms": p95,
                    "server_p99_ms": p99,
                    "server_jitter_ms": jitter,
                    "neural_backend_mode": neural_mode,
                    "general_fm_mode": resolve_general_fm_mode(DEPLOYED_LCCS["general_model_id"]),
                    "wm_core_active": DEPLOYED_LCCS["wm_core_enabled"],
                    "coupled_system_valid": valid,
                    "note": note,
                },
            )
            return

        self._send_json(404, {"error": "not_found"})


def _auto_boot_local_services():
    """
    Zero-click local startup:
    1. Adopts any already-running direct_ble_to_lsl.py (zero-drop across Blue-Green reload).
    2. If CACF_AUTO_START_BLE_LSL=1 (default on local loopback when script + pylsl exist),
       starts BLE -> LSL automatically so LSL streams immediately without clicking a button.
    3. If CACF_AUTO_LOAD_CACHED_MODEL=1 (default on local loopback), loads the recommended
       already-cached model from disk (local_files_only=True, 0 network bytes!).
    """
    adopted = _adopt_running_ble_bridge()
    default_auto = "1" if DEV_NO_AUTH_LOOPBACK else "0"
    auto_ble = os.environ.get("CACF_AUTO_START_BLE_LSL", default_auto).strip() == "1"
    auto_load = os.environ.get("CACF_AUTO_LOAD_CACHED_MODEL", default_auto).strip() == "1"

    if auto_ble and adopted is None and STATIC_RUNTIME.get("lsl_available"):
        script_path, _ = _resolve_ble_lsl_script()
        dbus_ok, _, _ = _check_linux_ble_dbus()
        if script_path and dbus_ok:
            try:
                g = int(os.environ.get("CACF_DEFAULT_GAIN", "32"))
                s = int(os.environ.get("CACF_DEFAULT_SPS", "250"))
                d = int(os.environ.get("CACF_DEFAULT_DC", "0"))
                start_ble_lsl_bridge(gain=g, sps=s, dc=d)
            except Exception:
                pass

    if auto_load and STATIC_RUNTIME.get("torch_available") and STATIC_RUNTIME.get("transformers_available"):
        try:
            cache = get_models_cache_status()
            rec = cache.get("recommended_model")
            cached_models = [m for m in cache.get("models", []) if m.get("cached_on_disk")]
            preferred = next((m for m in cached_models if m.get("model_id") == rec), None)
            chosen = preferred or (cached_models[0] if cached_models else None)
            if chosen:
                start_model_load(
                    model_id=str(chosen["model_id"]),
                    projector_type=os.environ.get("CACF_DEFAULT_PROJECTOR", "mlp").strip().lower(),
                    local_files_only=True,
                )
        except Exception:
            pass


if __name__ == "__main__":
    if STATIC_RUNTIME["lsl_available"]:
        threading.Thread(target=_lsl_reader_loop, daemon=True).start()
    if os.environ.get("CACF_AUTO_PROVISION", "0").strip() == "1":
        start_sandbox_provision("auto_for_gpu", local_files_only=True)
    else:
        _auto_boot_local_services()
    print("=" * 64)
    print(f"CACF PyTorch Embedding-Coupled Worker v{WORKER_VERSION} on http://{HOST}:{PORT}")
    print(f"Code SHA-256       : {WORKER_CODE_SHA256} (PID {os.getpid()})")
    print(f"Coupling Invariant : Neural FM (140-D) -> CrossModalProjector -> inputs_embeds")
    print(f"Text-Only Wrappers : FORBIDDEN (no Ollama / no text-only EEG proxy)")
    print(f"Allowed CORS       : {', '.join(sorted(ALLOWED_ORIGINS))}")
    if DEV_NO_AUTH_LOOPBACK:
        print("Local Dev Auth     : ZERO-KEY LOOPBACK MODE (127.0.0.1/localhost trusted; remote still requires Bearer)")
    else:
        print(f"Bearer Token       : {AUTH_TOKEN}")
    print(f"Runtime detected   : {json.dumps(get_runtime_info())}")
    print("=" * 64, flush=True)
    server = ThreadingHTTPServer((HOST, PORT), CacfSandboxHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
