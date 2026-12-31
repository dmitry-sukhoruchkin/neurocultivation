# neuro_talker_trainer.py
```neuro_talker_trainer.py
#!/usr/bin/env python3
"""
neuro_talker_trainer.py — Asynchronous BF16 Trainer Step + VSA Associative Item Memory Updater
- Updates the 64-slot VSA Associative Item Memory analytically on every batch (1-shot binding)
  AND trains the ThousandBrainsWMNet parameters with VSA Mixup strictly on active examples.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def train_talker_batch_gpu(
    net_train: nn.Module,
    f_train,
    aud_enc: nn.Module,
    aud_proj: nn.Module,
    B_64xBINS: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    train_params: list[torch.nn.Parameter],
    batch_tuple: tuple,
) -> torch.Tensor:
    (
        bd, bdd, bdmid, bdslow, bref, blam, bclk,
        bmag, bdpre, bdpim, is_act,
    ) = batch_tuple

    device = bd.device
    B = bd.shape[0]
    net_train.train()
    aud_enc.train()
    optimizer.zero_grad(set_to_none=True)

    # 1. Update analytical VSA Item Memory on un-augmented batch before Mixup
    with torch.no_grad():
        a_ref_clean = aud_enc(bmag) * is_act.unsqueeze(1)
        h_fastg = F.linear(bd[:, 4, :], net_train.U_120x120)
        h_rip = F.linear(bd[:, 5, :], net_train.U_120x120)
        h_l3 = F.linear(blam[:, 0, :], net_train.U_120x120)
        u_b = F.normalize(bd.float(), p=2, dim=-1)
        g_7 = torch.bmm(u_b, u_b.transpose(1, 2)).reshape(B, 49)
        feat_clean = torch.cat([
            bd.reshape(B, 840), bdd.reshape(B, 840), bdmid[:, :4, :].reshape(B, 480),
            bdslow.reshape(B, 840), h_l3, h_fastg, h_rip, bref.reshape(B, 112), g_7, bclk,
        ], dim=-1)
        h_col_clean = net_train.col_encoder(feat_clean)
        net_train.update_vsa_item_memory(h_col_clean, a_ref_clean)

    # 2. Scale invariance augmentation on active examples
    sc_a = torch.empty((B, 1, 1), device=device).uniform_(0.45, 1.15)
    sc_eff = torch.where(is_act.view(-1, 1, 1) > 0.5, sc_a, torch.ones_like(sc_a))
    bd = bd * sc_eff
    bdd = bdd * sc_eff
    bdmid = bdmid * sc_eff
    bdslow = bdslow * sc_eff
    bref = bref * sc_eff
    blam = blam * sc_eff

    # 3. VSA Superposition Mixup (A + B) STRICTLY among active examples
    n_act = int((is_act > 0.5).sum().item())
    n_mix = min(n_act // 2, B // 3)
    if n_mix >= 2 and n_act >= 4:
        perm = torch.randint(0, n_act, (n_mix,), device=device)
        w = torch.empty((n_mix, 1, 1), device=device).uniform_(0.35, 0.65)
        inv_s = torch.rsqrt(w * w + (1.0 - w) ** 2 + 1e-6)
        w1 = w.view(n_mix, 1)

        bd_m = (w * bd[:n_mix] + (1.0 - w) * bd.index_select(0, perm)) * inv_s
        bdd_m = (w * bdd[:n_mix] + (1.0 - w) * bdd.index_select(0, perm)) * inv_s
        bdmid_m = (w * bdmid[:n_mix] + (1.0 - w) * bdmid.index_select(0, perm)) * inv_s
        bdslow_m = (w * bdslow[:n_mix] + (1.0 - w) * bdslow.index_select(0, perm)) * inv_s
        bref_m = (w * bref[:n_mix] + (1.0 - w) * bref.index_select(0, perm)) * inv_s
        blam_m = (w * blam[:n_mix] + (1.0 - w) * blam.index_select(0, perm)) * inv_s
        bclk_m = w1 * bclk[:n_mix] + (1.0 - w1) * bclk.index_select(0, perm)

        ma, mb = bmag[:n_mix], bmag.index_select(0, perm)
        bmag_m = torch.sqrt((w1 * ma) ** 2 + ((1.0 - w1) * mb) ** 2 + 1e-12)
        pick = (w1 * ma) >= ((1.0 - w1) * mb)
        bdpre_m = torch.where(pick, bdpre[:n_mix], bdpre.index_select(0, perm))
        bdpim_m = torch.where(pick, bdpim[:n_mix], bdpim.index_select(0, perm))

        bd = torch.cat([bd_m, bd[n_mix:]], dim=0)
        bdd = torch.cat([bdd_m, bdd[n_mix:]], dim=0)
        bdmid = torch.cat([bdmid_m, bdmid[n_mix:]], dim=0)
        bdslow = torch.cat([bdslow_m, bdslow[n_mix:]], dim=0)
        bref = torch.cat([bref_m, bref[n_mix:]], dim=0)
        blam = torch.cat([blam_m, blam[n_mix:]], dim=0)
        bclk = torch.cat([bclk_m, bclk[n_mix:]], dim=0)
        bmag = torch.cat([bmag_m, bmag[n_mix:]], dim=0)
        bdpre = torch.cat([bdpre_m, bdpre[n_mix:]], dim=0)
        bdpim = torch.cat([bdpim_m, bdpim[n_mix:]], dim=0)

    # 4. Audio-Only Auto-Encoder partner
    a_ref = aud_enc(bmag)
    ae_mag, ae_dpre, ae_dpim = net_train.decode_atoms_to_stft(a_ref, h_col_Bx128=None, detach_dict=False)
    log_ae = torch.log1p(ae_mag * 16.0)
    log_t = torch.log1p(bmag * 16.0)
    ae_rms = torch.sqrt((ae_mag * ae_mag).sum(dim=-1) + 1e-8)
    t_rms = torch.sqrt((bmag * bmag).sum(dim=-1) + 1e-8)
    w_ph = (bmag / (bmag.mean(dim=-1, keepdim=True) + 1e-4)).clamp(0.0, 4.0)
    ae_ph_loss = (w_ph * (1.0 - (ae_dpre * bdpre + ae_dpim * bdpim))).mean()
    ae_loss = (
        F.l1_loss(log_ae, log_t) * 2.0 + F.mse_loss(log_ae, log_t) * 3.0
        + F.l1_loss(ae_mag, bmag) * 2.0 + F.l1_loss(ae_rms, t_rms) * 3.0
        + 0.50 * ae_ph_loss
    )

    # 5. Cortical Column Readout
    pmag, pdpre, pdpim, pred_loss, z_wm, _, atoms_brain = f_train(bd, bdd, bdmid, bdslow, bref, blam, bclk)

    idle_mask = (1.0 - is_act).clamp(0.0, 1.0)
    w_sample = 1.0 + 2.5 * idle_mask

    a_targ = a_ref.detach() * is_act.unsqueeze(1)
    ref_atom_loss = (
        F.l1_loss(atoms_brain, a_targ) * 0.9
        + F.mse_loss(torch.log1p(atoms_brain * 8.0), torch.log1p(a_targ * 8.0)) * 1.3
    )
    idle_atom_loss = (atoms_brain * idle_mask.unsqueeze(1)).mean() * 2.5

    log_p = torch.log1p(pmag * 16.0)
    mag_loss = (
        (w_sample.unsqueeze(1) * (log_p - log_t).abs()).mean() * 2.2
        + F.mse_loss(log_p, log_t) * 3.0
        + (w_sample.unsqueeze(1) * (pmag - bmag).abs()).mean() * 2.5
        + F.mse_loss(pmag, bmag) * 4.0
    )
    p_rms = torch.sqrt((pmag * pmag).sum(dim=-1) + 1e-8)
    rms_loss = (w_sample * (p_rms - t_rms).abs()).mean() * 4.5 + F.mse_loss(p_rms, t_rms) * 9.0

    ph_loss = (w_ph * (1.0 - (pdpre * bdpre + pdpim * bdpim))).mean()

    p_b64 = torch.matmul(pmag, B_64xBINS.T)
    t_b64 = torch.matmul(bmag, B_64xBINS.T)
    vp = p_b64 - p_b64.mean(dim=0, keepdim=True)
    vt = t_b64 - t_b64.mean(dim=0, keepdim=True)
    act_b = (vt.pow(2).sum(dim=0) > 1e-7).to(torch.float32)
    r_64 = (vp * vt).sum(dim=0) * torch.rsqrt(vp.pow(2).sum(dim=0) * vt.pow(2).sum(dim=0) + 1e-6)
    corr_band_loss = 1.0 - (r_64 * act_b).sum() / (act_b.sum() + 1e-4)

    log_pb64 = torch.log1p(p_b64 * 16.0)
    log_tb64 = torch.log1p(t_b64 * 16.0)
    sp = log_pb64 - log_pb64.mean(dim=1, keepdim=True)
    st = log_tb64 - log_tb64.mean(dim=1, keepdim=True)
    act_s = (st.pow(2).sum(dim=1) > 1e-5).to(torch.float32)
    r_spec = (sp * st).sum(dim=1) * torch.rsqrt(sp.pow(2).sum(dim=1) * st.pow(2).sum(dim=1) + 1e-6)
    corr_spec_loss = 1.0 - (r_spec * act_s).sum() / (act_s.sum() + 1e-4)

    z_aud = F.normalize(aud_proj(log_tb64), p=2, dim=-1)
    t_desc = F.normalize(st + 1e-4, p=2, dim=-1)
    S_target = torch.matmul(t_desc, t_desc.T)
    P_target = F.softmax(S_target * 6.0, dim=-1)
    logits_wa = torch.matmul(z_wm, z_aud.T) * 8.0
    nce_loss = F.kl_div(F.log_softmax(logits_wa, dim=-1), P_target, reduction="batchmean")
    rsa_loss = F.mse_loss(torch.matmul(z_wm, z_wm.T), S_target)

    brain_loss = (
        mag_loss + rms_loss + ref_atom_loss + idle_atom_loss + 0.25 * ph_loss
        + 0.65 * corr_band_loss + 0.45 * corr_spec_loss
        + 0.35 * nce_loss + 0.35 * rsa_loss + 0.15 * pred_loss
    )
    (brain_loss + ae_loss).backward()
    torch.nn.utils.clip_grad_norm_(train_params, 0.5)
    optimizer.step()
    return brain_loss.detach()

```

# neuro_wave_thalamus.py
```neuro_wave_thalamus.py
#!/usr/bin/env python3
"""
neuro_wave_thalamus.py — Biophysical 4,096-Column Lead-Field EEG + Crisp Peak-Lag 144-D Leaky-RLS Thalamus
FIX:
- Scale-invariant Z-scored lag selection + crisp 3-tap (+/-10 ms) peak-lag indexing for 144->24 RLS
  (fixes the 437 ms uniform boxcar smearing that collapsed 03_eeg_decoded.wav to silence!).
- Mean-centered RLS target (aud_mid - aud_mu_D) so frequent silence never hijacks the decoder.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_wm_geometry import (
    FREEEEG16_COORDS_X,
    FREEEEG16_COORDS_Y,
    NUM_CHANNELS,
    REF_16_X,
    REF_16_Y,
)
from neuro_wave_cortex import SCALP_FEAT_DIM, WAVE_DIM, polar_ns5_real

TWO_PI = 2.0 * math.pi


class Patch4096LeadFieldEEG(nn.Module):
    """64x64 = 4,096-macrocolumn cortical patch -> exact 26-mm FreeEEG16 Lead Field -> 16-ch uV EEG."""

    def __init__(
        self,
        eeg_fs: float = 250.0,
        grid_n: int = 64,
        skull_depth_mm: float = 12.0,
        lag_ms: float = 55.0,
        snr: float = 1.2,
        hum_uv: float = 18.0,
        mains_hz: float = 50.0,
        device=None,
    ):
        super().__init__()
        self.device = torch.device(device) if device is not None else torch.device("cuda:0")
        self.eeg_fs = float(eeg_fs)
        self.dt_eeg = 1.0 / self.eeg_fs
        self.grid_n = int(grid_n)
        self.n_cols = self.grid_n * self.grid_n
        self.snr = float(snr)
        self.hum_uv = float(hum_uv)
        self.mains_hz = float(mains_hz)

        lin = torch.linspace(-14.5, 14.5, self.grid_n, dtype=torch.float64)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        cx, cy = gx.reshape(-1), gy.reshape(-1)
        ex = torch.tensor(FREEEEG16_COORDS_X, dtype=torch.float64)
        ey = torch.tensor(FREEEEG16_COORDS_Y, dtype=torch.float64)
        z = float(skull_depth_mm)
        L_el = z * torch.pow((ex[:, None] - cx[None, :]) ** 2 + (ey[:, None] - cy[None, :]) ** 2 + z * z, -1.5)
        L_rf = z * torch.pow((REF_16_X - cx) ** 2 + (REF_16_Y - cy) ** 2 + z * z, -1.5)
        L_16xN = (L_el - L_rf[None, :]).float()
        L_16xN = L_16xN * (52.0 / (L_16xN.abs().sum(dim=1).mean() + 1e-8))
        self.register_buffer("L_16xN", L_16xN.contiguous())

        gen = torch.Generator().manual_seed(202699)
        L_n = 16384
        self.noise_len = L_n
        raw_p = torch.randn(NUM_CHANNELS + 1, L_n, generator=gen)
        Xp = torch.fft.rfft(raw_p, dim=-1)
        fr = torch.fft.rfftfreq(L_n, d=1.0 / self.eeg_fs)
        pw = torch.where(fr >= 0.5, 1.0 / (fr.clamp(min=0.5) ** 0.78), torch.zeros_like(fr))
        pink = torch.fft.irfft(Xp * pw[None, :], n=L_n, dim=-1)
        pink = pink / (pink.std(dim=-1, keepdim=True) + 1e-6) * 11.0

        raw_e = torch.randn(1, L_n, generator=gen)
        Xe = torch.fft.rfft(raw_e, dim=-1)
        ew = ((fr >= 55.0) & (fr <= 200.0)).to(torch.float32)
        emg = torch.fft.irfft(Xe * ew[None, :], n=L_n, dim=-1)
        emg = emg / (emg.std() + 1e-6) * 2.5
        emg_sp = 0.85 + 0.15 * torch.randn(NUM_CHANNELS + 1, 1, generator=gen)

        cx17 = torch.tensor(list(FREEEEG16_COORDS_X) + [REF_16_X], dtype=torch.float32)
        cy17 = torch.tensor(list(FREEEEG16_COORDS_Y) + [REF_16_Y], dtype=torch.float32)
        K17 = torch.exp(-((cx17[:, None] - cx17[None, :]) ** 2 + (cy17[:, None] - cy17[None, :]) ** 2) / (2.0 * 7.5 ** 2))
        K17 = K17 / K17.sum(dim=1, keepdim=True)
        bg17 = torch.mm(0.65 * K17 + 0.35 / 17.0, pink) + emg_sp * emg
        bg16 = (bg17[:NUM_CHANNELS] - bg17[NUM_CHANNELS : NUM_CHANNELS + 1]).T.contiguous()
        self.register_buffer("bg_noise_Lx16", bg16)
        self.register_buffer("hum_gain_16", 1.0 + torch.randn(NUM_CHANNELS, generator=gen) * 0.14)

        self.delay_steps = max(1, int(round((lag_ms / 1000.0) * self.eeg_fs)))
        self.register_buffer("eeg_delay_ring", torch.zeros(self.delay_steps + 1, NUM_CHANNELS))
        self.register_buffer("eeg_t", torch.tensor(0.0))
        self.register_buffer("noise_ptr", torch.tensor(0, dtype=torch.long))
        self.register_buffer("f_th_re", torch.zeros(self.n_cols))
        self.register_buffer("f_th_im", torch.zeros(self.n_cols))
        self.register_buffer("f_bt_re", torch.zeros(self.n_cols))
        self.register_buffer("f_bt_im", torch.zeros(self.n_cols))
        self.register_buffer("f_gm_re", torch.zeros(self.n_cols))
        self.register_buffer("f_gm_im", torch.zeros(self.n_cols))
        self.to(self.device)

    @torch.no_grad()
    def latch_cortex_sheets_gpu(self, cortex):
        G = cortex.G

        def _up_norm(re_N, im_N):
            r = F.interpolate(re_N.view(1, 1, G, G), size=(self.grid_n, self.grid_n), mode="bilinear", align_corners=False).reshape(self.n_cols)
            i = F.interpolate(im_N.view(1, 1, G, G), size=(self.grid_n, self.grid_n), mode="bilinear", align_corners=False).reshape(self.n_cols)
            inv = torch.rsqrt((r * r + i * i).mean() + 1e-4)
            return r * inv, i * inv

        tr, ti = _up_norm(cortex.levels[0].ca_re, cortex.levels[0].ca_im)
        br, bi = _up_norm(cortex.levels[1].ca_re, cortex.levels[1].ca_im)
        gr, gi = _up_norm(0.6 * cortex.levels[0].sup_re + 0.4 * cortex.levels[2].deep_re,
                          0.6 * cortex.levels[0].sup_im + 0.4 * cortex.levels[2].deep_im)

        self.f_th_re.lerp_(tr, 0.65); self.f_th_im.lerp_(ti, 0.65)
        self.f_bt_re.lerp_(br, 0.65); self.f_bt_im.lerp_(bi, 0.65)
        self.f_gm_re.lerp_(gr, 0.65); self.f_gm_im.lerp_(gi, 0.65)

    @torch.no_grad()
    def step_eeg_sample_gpu(self, out_x_16: torch.Tensor):
        self.eeg_t.add_(self.dt_eeg).remainder_(100.0)
        t = self.eeg_t

        cth, sth = torch.cos(TWO_PI * 5.8 * t), torch.sin(TWO_PI * 5.8 * t)
        cbt, sbt = torch.cos(TWO_PI * 21.5 * t), torch.sin(TWO_PI * 21.5 * t)
        csg, ssg = torch.cos(TWO_PI * 42.0 * t), torch.sin(TWO_PI * 42.0 * t)
        cfg, sfg = torch.cos(TWO_PI * 72.0 * t), torch.sin(TWO_PI * 72.0 * t)

        w_th = self.f_th_re * cth - self.f_th_im * sth
        w_bt = self.f_bt_re * cbt - self.f_bt_im * sbt
        w_sg = self.f_th_re * csg - self.f_th_im * ssg
        w_fg = self.f_gm_re * cfg - self.f_gm_im * sfg

        dipole_4096 = self.snr * (1.05 * w_th - 1.15 * w_bt + 0.95 * w_sg + 0.95 * w_fg)
        cort_16 = torch.mv(self.L_16xN, dipole_4096)

        self.eeg_delay_ring.copy_(torch.roll(self.eeg_delay_ring, shifts=-1, dims=0))
        self.eeg_delay_ring[-1].copy_(cort_16)

        self.noise_ptr.copy_((self.noise_ptr + 1).remainder(self.noise_len))
        bg_16 = self.bg_noise_Lx16.index_select(0, self.noise_ptr.view(1)).squeeze(0)
        hum = self.hum_uv * (
            torch.sin(TWO_PI * self.mains_hz * t)
            + 0.25 * torch.sin(TWO_PI * (2.0 * self.mains_hz) * t + 0.6)
            + 0.35 * torch.sin(TWO_PI * (3.0 * self.mains_hz) * t + 1.2)
        )
        out_x_16.copy_(self.eeg_delay_ring[0] + bg_16 + hum * self.hum_gain_16)


class VirtualThalamusCoAdapter(nn.Module):
    """
    Single-Stage Continuous Virtual Thalamus (Crisp Peak-Lag 144->24 Leaky RLS + Orthogonal Q_bio[0..4]).
    """

    def __init__(self, num_levels: int = 5, feat_dim: int = SCALP_FEAT_DIM, wave_dim: int = WAVE_DIM, n_lags: int = 41, echo_lag_hops: int = 13, device=None):
        super().__init__()
        self.device = torch.device(device) if device is not None else torch.device("cuda:0")
        self.L = int(num_levels)
        self.F = int(feat_dim)
        self.D = int(wave_dim)
        self.n_lags = int(n_lags)
        self.half_lag = self.n_lags // 2
        self.echo_lag = int(echo_lag_hops)

        eye_D = torch.eye(self.D)
        eye_F = torch.eye(self.F)
        self.register_buffer("eye_D", eye_D)
        self.register_buffer("eye_F", eye_F)
        self.register_buffer("lag_grid", torch.arange(self.n_lags, dtype=torch.float32) - float(self.half_lag))

        self.register_buffer("Q_bio_LxDxD", eye_D.unsqueeze(0).repeat(self.L, 1, 1))
        self.register_buffer("C_lags_LxTxDxD", torch.zeros(self.L, self.n_lags, self.D, self.D))
        self.register_buffer("dock_probs_5", torch.full((self.L,), 1.0 / self.L))
        self.register_buffer("best_lag_hops", torch.tensor(0.0))
        self.register_buffer("align_strength", torch.tensor(0.0))

        # Crisp 144 -> 24 Leaky Online RLS with mean-centered audio wave target
        self.rls_lam = 15.0
        self.rls_gamma = 0.9965
        self.register_buffer("P_rls_FxF", eye_F / self.rls_lam)
        self.register_buffer("W_rls_DxF", torch.zeros(self.D, self.F))
        self.register_buffer("aud_mu_D", torch.zeros(self.D))

        self.register_buffer("x144_ring_TxF", torch.zeros(self.n_lags, self.F))
        self.register_buffer("bio_ring_TxD", torch.zeros(self.n_lags, self.D))
        self.register_buffer("ctx_ring_TxLxD", torch.zeros(self.n_lags, self.L, self.D))
        self.register_buffer("aud_ring_TxD", torch.zeros(self.n_lags, self.D))

        self.register_buffer("out_wave_ring", torch.zeros(self.echo_lag + 1, self.D))
        self.register_buffer("F_cd_FxD", torch.zeros(self.F, self.D))
        self.register_buffer("cd_err_norm", torch.tensor(0.0))

        self.register_buffer("z_readout_L0", F.normalize(torch.ones(self.D), p=2, dim=0))
        self.register_buffer("w_bio_live", torch.tensor(0.0))
        self.register_buffer("bio_auth_scale", torch.tensor(0.45))
        self.register_buffer("freeze_q_gpu", torch.tensor(0.0))
        self.to(self.device)

    @torch.no_grad()
    def cancel_echo_and_project_votes_gpu(
        self,
        x_bio_raw_144: torch.Tensor,
        z_bio_raw_24: torch.Tensor,
        phase_consistency: torch.Tensor,
        bio_persistence: torch.Tensor,
        learn_cd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out_delayed = self.out_wave_ring[0]
        pred_echo_144 = torch.mv(self.F_cd_FxD, out_delayed)
        x_bio_clean_144 = x_bio_raw_144 - 0.25 * pred_echo_144
        self.cd_err_norm.lerp_(x_bio_clean_144.norm(), 0.15)

        err_cd = x_bio_raw_144 - pred_echo_144
        eta_cd = (0.010 * learn_cd) / ((out_delayed * out_delayed).sum() + 0.40)
        self.F_cd_FxD.add_(eta_cd * torch.outer(err_cd, out_delayed))
        self.F_cd_FxD.mul_(0.9996)

        bio_votes_5xD = torch.bmm(self.Q_bio_LxDxD, z_bio_raw_24.view(1, self.D, 1).expand(self.L, self.D, 1)).squeeze(-1)

        coh_gate = torch.sigmoid((self.align_strength - 0.10) * 18.0)
        agency_raw = (0.55 * phase_consistency + 0.45 * bio_persistence).clamp(0.0, 1.0) * coh_gate
        self.w_bio_live.lerp_(agency_raw * self.bio_auth_scale, 0.10)
        bio_weights_5 = self.dock_probs_5 * self.w_bio_live

        # Crisp 144 -> 24 Leaky-RLS readout + mean restore (no collapse to silence!)
        x_inf_3tap = 0.25 * self.x144_ring_TxF[-2] + 0.50 * self.x144_ring_TxF[-1] + 0.25 * x_bio_clean_144
        z_rls = self.aud_mu_D + torch.mv(self.W_rls_DxF, x_inf_3tap)
        z_blend = F.normalize(z_rls + 0.12 * bio_votes_5xD[0], p=2, dim=0)
        self.z_readout_L0.copy_(F.normalize(self.z_readout_L0.lerp(z_blend, 0.60), p=2, dim=0))
        return x_bio_clean_144, z_bio_raw_24, bio_votes_5xD, bio_weights_5, self.z_readout_L0

    @torch.no_grad()
    def update_thalamus_alignment_gpu(
        self,
        x_bio_clean_144: torch.Tensor,
        z_bio_24: torch.Tensor,
        teacher_l3_5xD: torch.Tensor,
        z_aud_target_D: torch.Tensor,
        emitted_out_wave_D: torch.Tensor,
        learn_align: torch.Tensor,
    ):
        self.out_wave_ring.copy_(torch.roll(self.out_wave_ring, shifts=-1, dims=0))
        self.out_wave_ring[-1].copy_(emitted_out_wave_D)

        teacher_u = F.normalize(teacher_l3_5xD, p=2, dim=-1)
        self.x144_ring_TxF.copy_(torch.roll(self.x144_ring_TxF, shifts=-1, dims=0))
        self.x144_ring_TxF[-1].copy_(x_bio_clean_144)
        self.bio_ring_TxD.copy_(torch.roll(self.bio_ring_TxD, shifts=-1, dims=0))
        self.bio_ring_TxD[-1].copy_(z_bio_24)
        self.ctx_ring_TxLxD.copy_(torch.roll(self.ctx_ring_TxLxD, shifts=-1, dims=0))
        self.ctx_ring_TxLxD[-1].copy_(teacher_u)
        self.aud_ring_TxD.copy_(torch.roll(self.aud_ring_TxD, shifts=-1, dims=0))
        self.aud_ring_TxD[-1].copy_(z_aud_target_D)

        eff_lr = learn_align * (1.0 - self.freeze_q_gpu)
        ctx_mid = self.ctx_ring_TxLxD[self.half_lag]
        outer_all = ctx_mid[:, None, :, None] * self.bio_ring_TxD[None, :, None, :]
        self.C_lags_LxTxDxD.lerp_(outer_all, 0.010 * eff_lr)

        e_LT = (self.C_lags_LxTxDxD ** 2).sum(dim=(2, 3))
        e_lvl = e_LT.amax(dim=1)
        e_lvl_z = (e_lvl - e_lvl.mean()) / (e_lvl.std(unbiased=False) + 1e-6)
        self.dock_probs_5.lerp_(F.softmax(e_lvl_z * 2.2, dim=0), 0.05)

        # Scale-invariant Z-scored lag distribution (sharp peak instead of 437ms uniform smearing!)
        e0 = e_LT[0]
        e0_z = (e0 - e0.mean()) / (e0.std(unbiased=False) + 1e-6)
        w_lag0 = F.softmax(e0_z * 5.0, dim=0)
        self.best_lag_hops.lerp_((w_lag0 * self.lag_grid).sum(), 0.15)
        self.align_strength.lerp_(torch.sqrt(e_lvl.amax() + 1e-8), 0.10)

        # 1. Slow Orthogonal Procrustes Q_bio[0..4] in O(24)
        for l in range(self.L):
            el = e_LT[l]
            el_z = (el - el.mean()) / (el.std(unbiased=False) + 1e-6)
            w_l = F.softmax(el_z * 5.0, dim=0)
            C_best = (self.C_lags_LxTxDxD[l] * w_l.view(self.n_lags, 1, 1)).sum(dim=0)
            Q_targ = polar_ns5_real(C_best, self.eye_D)
            Q_new = polar_ns5_real((1.0 - 0.012 * eff_lr) * self.Q_bio_LxDxD[l] + (0.012 * eff_lr) * Q_targ, self.eye_D)
            self.Q_bio_LxDxD[l].copy_(Q_new)

        # 2. CRISP Peak-Lag (+/-10 ms) 144 -> 24 Leaky Online RLS!
        b_i = torch.argmax(e0).clamp(1, self.n_lags - 2)
        idx3 = torch.stack([b_i - 1, b_i, b_i + 1], dim=0)
        x3 = self.x144_ring_TxF.index_select(0, idx3)  # [3, 144]
        x_lag_144 = 0.25 * x3[0] + 0.50 * x3[1] + 0.25 * x3[2]

        aud_mid = self.aud_ring_TxD[self.half_lag]
        self.aud_mu_D.lerp_(aud_mid, 0.004 * eff_lr)
        aud_c = aud_mid - self.aud_mu_D

        px = torch.mv(self.P_rls_FxF, x_lag_144)
        denom = self.rls_gamma + torch.dot(x_lag_144, px)
        k_gain = (px / denom) * eff_lr
        err_24 = aud_c - torch.mv(self.W_rls_DxF, x_lag_144)
        self.W_rls_DxF.add_(torch.outer(err_24, k_gain))

        P_upd = (self.P_rls_FxF - torch.outer(k_gain, px)) / (1.0 - (1.0 - self.rls_gamma) * eff_lr)
        P_sym = 0.5 * (P_upd + P_upd.T)
        self.P_rls_FxF.copy_(P_sym * 0.9995 + self.eye_F * (0.0005 / self.rls_lam))

```

# neuro_wm_visualizer.py
```neuro_wm_visualizer.py
#!/usr/bin/env python3
"""NeuroPedal 64-Slot Pure-Phase Visualizer Window, Live Control Dock & Hardware UDP Bridge."""

from __future__ import annotations
import argparse
import json
import os
import socket
import sys
import torch
from PyQt6.QtCore import QCoreApplication, Qt, QTimer
from PyQt6.QtGui import QKeyEvent, QSurfaceFormat
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from neuro_vram_bus import HardwareVRAMBus
from neuro_vis_gl import ZeroCopyGLWidget
from neuro_vis_debug import EEGDebugBenchWidget

HW_UDP_PORT = 19816
HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"


class VisualizerWindow(QMainWindow):
    def __init__(self, width: int = 1360, height: int = 820, fps: int = 60, fullscreen: bool = False):
        super().__init__()
        self.setWindowTitle("NeuroPedal — Pure-Phase Heterarchical WM Visualizer & Hardware Bench")
        self.resize(width, height)
        self.bus = HardwareVRAMBus()
        self.attached = self.bus.try_attach_to_existing_vram()
        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._syncing_sliders = False
        self._last_hw_mtime = 0.0

        root = QWidget(self)
        root.setStyleSheet(
            "QWidget { background:#0b0e16; color:#e6edf3; font-family:monospace; font-size:11px; }"
            "QPushButton { background:#131b2c; border:1px solid #2a5f53; border-radius:6px; padding:5px 9px; font-weight:bold; }"
            "QPushButton:hover { background:#1c2b44; }"
            "QPushButton:checked { background:#2ee6a6; color:#05080f; }"
            "QComboBox { background:#111827; border:1px solid #2a5f53; border-radius:5px; padding:3px 6px; }"
            "QSlider::groove:horizontal { height:6px; background:#1c2538; border-radius:3px; }"
            "QSlider::handle:horizontal { width:14px; margin:-4px 0; background:#2ee6a6; border-radius:7px; }"
        )
        vbox = QVBoxLayout(root)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)

        self.stack = QStackedWidget(root)
        self.gl_widget = ZeroCopyGLWidget(self.bus, parent=self.stack)
        self.gl_widget.attached = self.attached
        self.debug_widget = EEGDebugBenchWidget(self.bus, parent=self.stack)
        self.debug_widget.attached = self.attached
        self.stack.addWidget(self.gl_widget)
        self.stack.addWidget(self.debug_widget)
        vbox.addWidget(self.stack, stretch=1)

        self.ctrl_dock = QWidget(root)
        self.ctrl_dock.setStyleSheet("background:#0e1320; border-top:1px solid #234942;")
        dock_v = QVBoxLayout(self.ctrl_dock)
        dock_v.setContentsMargins(10, 7, 10, 7)
        dock_v.setSpacing(6)

        # Row 1: Mode toggles, Presets & Verified Hardware SPI Controls
        r1 = QHBoxLayout()
        self.btn_debug = QPushButton("DEBUG [D]")
        self.btn_debug.setCheckable(True)
        self.btn_debug.clicked.connect(self.toggle_debug)
        r1.addWidget(self.btn_debug)

        self.btn_auto_c = QPushButton("🌀 Auto-C: ON")
        self.btn_auto_c.setCheckable(True); self.btn_auto_c.setChecked(True)
        self.btn_auto_c.clicked.connect(self._on_toggle_modes)
        r1.addWidget(self.btn_auto_c)

        self.btn_sign_m = QPushButton("⚡ Sign-ciPLV: OFF")
        self.btn_sign_m.setCheckable(True)
        self.btn_sign_m.clicked.connect(self._on_toggle_modes)
        r1.addWidget(self.btn_sign_m)

        btn_p0 = QPushButton("🤖 Blind Sim")
        btn_p5 = QPushButton("⚡ 50% Co-Pilot")
        btn_p9 = QPushButton("🧠 100% Brain")
        btn_p0.clicked.connect(lambda: self.apply_mix(0.0, 0.25))
        btn_p5.clicked.connect(lambda: self.apply_mix(0.50, 0.15))
        btn_p9.clicked.connect(lambda: self.apply_mix(1.0, 0.0))
        r1.addWidget(btn_p0); r1.addWidget(btn_p5); r1.addWidget(btn_p9)

        r1.addSpacing(8)
        r1.addWidget(QLabel("CHIP HW:"))
        self.cmb_pga = QComboBox()
        for g in (1, 2, 4, 8, 16, 32, 64, 128):
            self.cmb_pga.addItem(f"PGA {g}x", g)
        r1.addWidget(self.cmb_pga)

        self.cmb_sps = QComboBox()
        self.cmb_sps.addItem("250 SPS", 250); self.cmb_sps.addItem("500 SPS (180Hz)", 500)
        r1.addWidget(self.cmb_sps)

        self.cmb_mux = QComboBox()
        self.cmb_mux.addItem("MUX:Norm", 0); self.cmb_mux.addItem("MUX:Noise", 1); self.cmb_mux.addItem("MUX:DC", 2)
        r1.addWidget(self.cmb_mux)

        self.cmb_dc = QComboBox()
        self.cmb_dc.addItem("DCBlk:On", 15); self.cmb_dc.addItem("DCBlk:Off", 0)
        r1.addWidget(self.cmb_dc)

        self.btn_hw_apply = QPushButton("APPLY SPI")
        self.btn_hw_apply.setStyleSheet("background:#0d9488; color:#fff; border-color:#38bdf8;")
        self.btn_hw_apply.clicked.connect(self.send_hw_udp)
        r1.addWidget(self.btn_hw_apply)
        dock_v.addLayout(r1)

        # Row 2: Live GPU Sliders (including fixed sld_wet!)
        r2 = QHBoxLayout()
        self.lbl_simcap = QLabel("🧬 SimCap: 65%")
        self.lbl_simcap.setStyleSheet("color:#2ee6a6; font-weight:bold;")
        self.sld_simcap = QSlider(Qt.Orientation.Horizontal); self.sld_simcap.setRange(5, 100); self.sld_simcap.setValue(65)
        self.sld_simcap.valueChanged.connect(self._on_slider_changed)
        r2.addWidget(self.lbl_simcap); r2.addWidget(self.sld_simcap, 2)

        self.lbl_cfloor = QLabel("🌀 C-Floor: 1.5")
        self.lbl_cfloor.setStyleSheet("color:#f5b041; font-weight:bold;")
        self.sld_cfloor = QSlider(Qt.Orientation.Horizontal); self.sld_cfloor.setRange(4, 120); self.sld_cfloor.setValue(15)
        self.sld_cfloor.valueChanged.connect(self._on_slider_changed)
        r2.addWidget(self.lbl_cfloor); r2.addWidget(self.sld_cfloor, 1)

        self.lbl_mix = QLabel("Sim↔Brain: 0%")
        self.sld_mix = QSlider(Qt.Orientation.Horizontal); self.sld_mix.setRange(0, 100); self.sld_mix.setValue(0)
        self.sld_mix.valueChanged.connect(self._on_slider_changed)
        r2.addWidget(self.lbl_mix); r2.addWidget(self.sld_mix, 1)

        self.lbl_stoch = QLabel("Stoch: 0.25")
        self.sld_stoch = QSlider(Qt.Orientation.Horizontal); self.sld_stoch.setRange(0, 100); self.sld_stoch.setValue(25)
        self.sld_stoch.valueChanged.connect(self._on_slider_changed)
        r2.addWidget(self.lbl_stoch); r2.addWidget(self.sld_stoch, 1)

        self.lbl_wet = QLabel("Wet: 0.80")
        self.sld_wet = QSlider(Qt.Orientation.Horizontal); self.sld_wet.setRange(0, 100); self.sld_wet.setValue(80)
        self.sld_wet.valueChanged.connect(self._on_slider_changed)
        r2.addWidget(self.lbl_wet); r2.addWidget(self.sld_wet, 1)
        dock_v.addLayout(r2)

        vbox.addWidget(self.ctrl_dock)
        self.setCentralWidget(root)

        self._poll_verified_hw_state()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick_frame)
        self.timer.start(max(14, int(1000 / max(15, fps))))
        if fullscreen:
            self.showFullScreen()

    def _poll_verified_hw_state(self):
        if not os.path.exists(HW_STATE_FILE):
            return
        try:
            mt = os.path.getmtime(HW_STATE_FILE)
            if mt != self._last_hw_mtime:
                self._last_hw_mtime = mt
                with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                    d = json.load(f)
                g, sps, mux, dc = int(d.get("gain", 32)), int(d.get("sps", 250)), int(d.get("mux", 0)), int(d.get("dc", 0))
                verified = bool(d.get("verified", True))
                for cmb, val in ((self.cmb_pga, g), (self.cmb_sps, sps), (self.cmb_mux, mux), (self.cmb_dc, 15 if dc > 0 else 0)):
                    idx = cmb.findData(val)
                    if idx >= 0: cmb.setCurrentIndex(idx)
                self.btn_hw_apply.setText(f"{'OK' if verified else 'FAIL'} {g}x@{sps}")
        except Exception:
            pass

    def _push_sliders_to_vram(self):
        if not self.attached:
            return
        with torch.no_grad():
            self.bus.meta_64[54].fill_(1.0 if self.btn_auto_c.isChecked() else 0.0)
            self.bus.meta_64[55].fill_(1.0 if self.btn_sign_m.isChecked() else 0.0)
            self.bus.meta_64[58].fill_(self.sld_mix.value() / 100.0)
            self.bus.meta_64[59].fill_(self.sld_stoch.value() / 100.0)
            self.bus.meta_64[60].fill_(self.sld_wet.value() / 100.0)
            self.bus.meta_64[61].fill_(self.sld_simcap.value() / 100.0)
            self.bus.meta_64[63].fill_(self.sld_cfloor.value() / 10.0)
            self.bus.meta_64[57].fill_(1.0)

    def _on_toggle_modes(self):
        self.btn_auto_c.setText(f"🌀 Auto-C: {'ON' if self.btn_auto_c.isChecked() else 'LOCK'}")
        self.btn_sign_m.setText(f"⚡ Sign-ciPLV: {'1-BIT' if self.btn_sign_m.isChecked() else 'OFF'}")
        self._push_sliders_to_vram()

    def apply_mix(self, mix: float, stoch: float):
        self._syncing_sliders = True
        self.sld_mix.setValue(int(round(mix * 100)))
        self.sld_stoch.setValue(int(round(stoch * 100)))
        self.lbl_mix.setText(f"Sim↔Brain: {self.sld_mix.value()}%")
        self.lbl_stoch.setText(f"Stoch: {self.sld_stoch.value()/100.0:.2f}")
        self._syncing_sliders = False
        self._push_sliders_to_vram()

    def _on_slider_changed(self, _val: int):
        if self._syncing_sliders:
            return
        self.lbl_simcap.setText(f"🧬 SimCap: {self.sld_simcap.value()}%")
        self.lbl_cfloor.setText(f"🌀 C-Floor: {self.sld_cfloor.value()/10.0:.1f}")
        self.lbl_mix.setText(f"Sim↔Brain: {self.sld_mix.value()}%")
        self.lbl_stoch.setText(f"Stoch: {self.sld_stoch.value()/100.0:.2f}")
        self.lbl_wet.setText(f"Wet: {self.sld_wet.value()/100.0:.2f}")
        self._push_sliders_to_vram()

    def send_hw_udp(self):
        cmd = {
            "gain": int(self.cmb_pga.currentData()),
            "sps": int(self.cmb_sps.currentData()),
            "mux": int(self.cmb_mux.currentData()),
            "dc": int(self.cmb_dc.currentData()),
        }
        try:
            self.btn_hw_apply.setText("VERIFYING...")
            self.udp_sock.sendto(json.dumps(cmd).encode("utf-8"), ("127.0.0.1", HW_UDP_PORT))
        except Exception as e:
            self.btn_hw_apply.setText(f"ERR: {e}")

    def toggle_debug(self):
        is_dbg = (self.stack.currentIndex() == 0)
        self.stack.setCurrentIndex(1 if is_dbg else 0)
        self.btn_debug.setChecked(is_dbg)

    def _tick_frame(self):
        self._poll_verified_hw_state()
        if not self.attached:
            self.attached = self.bus.try_attach_to_existing_vram()
            self.gl_widget.attached = self.attached
            self.debug_widget.attached = self.attached
        if self.stack.currentIndex() == 0:
            self.gl_widget.update()
        else:
            self.debug_widget.pull_from_vram()
            self.debug_widget.update()

    def keyPressEvent(self, event: QKeyEvent):
        k = event.key()
        if k in (Qt.Key.Key_F, Qt.Key.Key_F11):
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif k == Qt.Key.Key_D:
            self.toggle_debug()
        elif k == Qt.Key.Key_C:
            self.ctrl_dock.setVisible(not self.ctrl_dock.isVisible())
        elif k == Qt.Key.Key_H:
            self.gl_widget.show_hud = not self.gl_widget.show_hud
        elif k == Qt.Key.Key_1:
            self.gl_widget.palette_mode = 1
        elif k == Qt.Key.Key_2:
            self.gl_widget.palette_mode = 2
        elif k == Qt.Key.Key_3:
            self.gl_widget.palette_mode = 3
        elif k in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()

    def closeEvent(self, event):
        if self.attached:
            self.bus.meta_64[62].zero_()
        self.gl_widget.release_gl()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description="100% GPU GLSL + Live Control + 16-ch EEG/WM Bench")
    parser.add_argument("--width", type=int, default=1360)
    parser.add_argument("--height", type=int, default=820)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--fullscreen", action="store_true", default=False)
    args = parser.parse_args()

    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    win = VisualizerWindow(width=args.width, height=args.height, fps=args.fps, fullscreen=args.fullscreen)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

```

# neuro_wm_geometry.py
```neuro_wm_geometry.py
#!/usr/bin/env python3
"""Physical 26-mm FreeEEG16-alpha2 geometry, Hodge O(120) basis, RDM bank, Notch & per-slot SLERP."""

from __future__ import annotations
import math
import torch

NUM_CHANNELS = 16
NUM_PAIRS = (NUM_CHANNELS * (NUM_CHANNELS - 1)) // 2  # 120
NUM_PAIRS_136 = NUM_PAIRS + NUM_CHANNELS              # 136

HETERARCHY_LEVEL = {"OZ": 0, "PZ": 1, "CZ": 2, "FCZ": 2, "F3": 3, "F4": 3, "AFZ": 4, "FPZ": 5}
REGION_CLASS_NAMES = ("Oz", "Pz", "Cz", "FCz", "F3/F4", "Fpz/AFz")

FREEEEG16_COORDS_X = (
    10.14,  7.43,  2.75,  2.72, -2.72, -2.75, -7.42, -10.14,
   -10.14, -7.43, -2.75, -2.72,  2.72,  2.75,  7.43,  10.14,
)
FREEEEG16_COORDS_Y = (
    -2.72, -7.43, -4.77, -10.15, -10.14, -4.77, -7.42, -2.73,
     2.72,  7.43,  4.76,  10.14,  10.15,  4.77,  7.42,  2.71,
)
REF_16_X, REF_16_Y = 5.50, 0.0
GND_16_X, GND_16_Y = -5.49, 0.0
REF_RING_IDX = (0, 1, 14, 15)
GND_RING_IDX = (6, 7, 8, 9)

NUM_BANDS = 7            # 0:Delta, 1:Theta, 2:Alpha/Beta, 3:SlowG, 4:FastG, 5:Ripple90, 6:HighG 105-180Hz (500 SPS)
BINS_PER_GROUP = 8
NUM_CONTENT_FREQS = NUM_BANDS * BINS_PER_GROUP  # 56
G_DELTA_SLOTS = 4
L_THETA_SLOTS = 16       # 16 phase slots per Theta (covers 90/6 = 15 cycles without bottleneck!)
NUM_SLOTS = G_DELTA_SLOTS * L_THETA_SLOTS       # 64


def quantize_q15(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round(x * 32768.0), -32768.0, 32767.0) * (1.0 / 32768.0)


def build_notch_biquad_coeffs(f0_hz: float, fs: float, q: float = 12.0) -> tuple[float, float, float, float, float]:
    if f0_hz <= 0.0 or f0_hz >= 0.48 * fs:
        return 1.0, 0.0, 0.0, 0.0, 0.0
    w0 = 2.0 * math.pi * f0_hz / fs
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    inv_a0 = 1.0 / (1.0 + alpha)
    return inv_a0, -2.0 * cw * inv_a0, inv_a0, -2.0 * cw * inv_a0, (1.0 - alpha) * inv_a0


def build_resonator_coeffs(freqs: torch.Tensor, bws: torch.Tensor, fs: float, q15: bool):
    f_safe = freqs.clamp(max=0.44 * fs)
    omega = 2.0 * math.pi * f_safe / fs
    r_pole = torch.exp(-math.pi * bws / fs).clamp(0.45, 0.9993)
    c_rot = (r_pole * torch.cos(omega)).unsqueeze(-1)
    s_rot = (r_pole * torch.sin(omega)).unsqueeze(-1)
    g_in = (1.0 - r_pole).unsqueeze(-1)
    enbw_gain = ((1.0 - r_pole) / (1.0 + r_pole)).clamp(min=1e-5)
    if q15:
        c_rot, s_rot, g_in = quantize_q15(c_rot), quantize_q15(s_rot), quantize_q15(g_in)
    return c_rot, s_rot, g_in, enbw_gain


def build_fan2024_toroidal_rdm_bank(i_idx: torch.Tensor, j_idx: torch.Tensor):
    idx16 = torch.arange(16, dtype=torch.float32)
    g_ang = (2.0 * math.pi / 4.0) * (idx16 // 4)
    l_ang = (2.0 * math.pi / 4.0) * (idx16 % 4)
    c_ang = (2.0 * math.pi / 16.0) * idx16
    eg_x, eg_y = torch.cos(g_ang), torch.sin(g_ang)
    el_x, el_y = torch.cos(l_ang), torch.sin(l_ang)
    ec_x, ec_y = torch.cos(c_ang), torch.sin(c_ang)
    deg_x, deg_y = eg_x[j_idx] - eg_x[i_idx], eg_y[j_idx] - eg_y[i_idx]
    del_x, del_y = el_x[j_idx] - el_x[i_idx], el_y[j_idx] - el_y[i_idx]
    dec_x, dec_y = ec_x[j_idx] - ec_x[i_idx], ec_y[j_idx] - ec_y[i_idx]
    dg2, dl2 = deg_x * deg_x + deg_y * deg_y, del_x * del_x + del_y * del_y
    dot_gl = deg_x * del_x + deg_y * del_y

    def _norm(v: torch.Tensor) -> torch.Tensor:
        vc = v - v.mean()
        return vc / (torch.sqrt((vc * vc).sum()) + 1e-8)

    rdm_global = _norm(torch.sqrt(dg2.clamp(min=1e-8)))
    rdm_local = _norm(torch.sqrt(dl2.clamp(min=1e-8)))
    rdm_chain = _norm(torch.sqrt((dec_x * dec_x + dec_y * dec_y).clamp(min=1e-8)))
    rdm_orth = _norm(torch.sqrt((dg2 + dl2).clamp(min=1e-8)))

    models, lga_table, lgs_table = [], [], []
    for ang_deg in torch.linspace(0.0, 180.0, 19):
        cos_a = math.cos(math.radians(float(ang_deg)))
        for s_val in torch.linspace(0.2, 1.8, 9):
            s = float(s_val)
            d = torch.sqrt((dg2 + (s * s) * dl2 + (2.0 * s * cos_a) * dot_gl).clamp(min=1e-8))
            models.append(_norm(d))
            lga_table.append(float(ang_deg))
            lgs_table.append(s)

    return (
        torch.stack(models, dim=0).contiguous(),
        torch.tensor(lga_table, dtype=torch.float32),
        torch.tensor(lgs_table, dtype=torch.float32),
        rdm_global, rdm_local, rdm_chain, rdm_orth,
    )


def build_hodge_26mm_basis() -> tuple[torch.Tensor, torch.Tensor]:
    M = NUM_PAIRS
    cx = torch.tensor(FREEEEG16_COORDS_X, dtype=torch.float64)
    cy = torch.tensor(FREEEEG16_COORDS_Y, dtype=torch.float64)
    i_idx, j_idx = torch.triu_indices(16, 16, offset=1)
    dx, dy = cx[j_idx] - cx[i_idx], cy[j_idx] - cy[i_idx]
    ux_120 = (dx / torch.sqrt(dx * dx + dy * dy + 1e-12)).to(torch.float32)

    B1 = torch.zeros(16, M, dtype=torch.float64)
    e_ar = torch.arange(M, dtype=torch.long)
    B1[i_idx, e_ar] = -1.0
    B1[j_idx, e_ar] = 1.0

    dmat2 = (cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2
    W16 = torch.exp(-dmat2 / (2.0 * 6.5 ** 2))
    W16.fill_diagonal_(0.0)
    _, evecs_16 = torch.linalg.eigh(torch.diag(W16.sum(dim=1)) - W16)

    Q_grad, _ = torch.linalg.qr(torch.mm(B1.T, evecs_16[:, 1:16]), mode="reduced")
    P_perp = torch.eye(M, dtype=torch.float64) - torch.mm(Q_grad, Q_grad.T)
    mx, my = 0.5 * (cx[i_idx] + cx[j_idx]), 0.5 * (cy[i_idx] + cy[j_idx])
    K_edge = torch.exp(-((mx[:, None] - mx[None, :]) ** 2 + (my[:, None] - my[None, :]) ** 2) / (2.0 * 6.0 ** 2))
    K_curl = torch.mm(torch.mm(P_perp, K_edge), P_perp)
    _, evecs_c = torch.linalg.eigh(0.5 * (K_curl + K_curl.T))
    Q_curl = evecs_c[:, 15:].flip(dims=[1])

    U_120 = torch.cat([Q_grad, Q_curl], dim=1).T.to(torch.float32).contiguous()
    return U_120, (ux_120 * 0.45).contiguous()


def build_1pole_lpf_matrix(cutoff_hz: float, fs: float, N: int) -> tuple[torch.Tensor, torch.Tensor]:
    r = math.exp(-2.0 * math.pi * cutoff_hz / fs)
    n_idx = torch.arange(N, dtype=torch.float32)
    diff = n_idx[:, None] - n_idx[None, :]
    H = ((1.0 - r) * (r ** diff.clamp(min=0.0)) * (diff >= 0).to(torch.float32)).contiguous()
    A = (r ** (n_idx + 1.0)).contiguous()
    return H, A


def sblend_norm_preserving(v_emu: torch.Tensor, v_eeg: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Per-slot equal-authority SLERP on S^(D-1) (100% CUDAGraph-safe & Web-parity)."""
    n_emu = torch.sqrt((v_emu * v_emu).sum(dim=-1, keepdim=True) + 1e-8)
    n_eeg = torch.sqrt((v_eeg * v_eeg).sum(dim=-1, keepdim=True) + 1e-8)
    u_lin = (1.0 - a) * (v_emu / n_emu) + a * (v_eeg / n_eeg)
    return u_lin * torch.rsqrt((u_lin * u_lin).sum(dim=-1, keepdim=True) + 1e-8) * n_emu

```

# neuro_voice_maze.py
```neuro_voice_maze.py
#!/usr/bin/env python3
"""
neuro_voice_maze.py — 100% GPU CUDAGraph + Zero-Copy GLSL 360° Continuous Vocal-Continuum Maze
- TRUE CONTINUOUS 360° ACOUSTIC SPACE (ZERO binary switching, ZERO discrete room quest!):
    * Angle [0..360 deg] continuously morphs vocal-tract formants, pitch & voicing (O<->A<->E<->I<->Y<->U<->H<->SH<->O).
    * Radius [0..1] continuously modulates both vocal presence (0 = silence) and maze velocity!
- Real 13x13 continuous wall-collision maze (BrainMazeScene.tsx physics + persistence + [F3] World/Rotating cam)
  computed 100% on GPU inside ONE CUDAGraph & rendered 100% in GLSL 330 Core via cuMemcpyDtoDAsync_v2!
- Keys: [F3] World/Rotating Cam | [F4] New Maze | [F5] Path Guide | [N] Null-Shuffle | [M] Mute Guide
        [F] Freeze Q | [Arrows / , .] Manual Drive | [S] Save | [ESC/Q] Quit
"""

from __future__ import annotations
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
from collections import deque
import ctypes
import json
import math
import sys
import threading
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PyQt6.QtCore import QCoreApplication, Qt, QTimer
from PyQt6.QtGui import QKeyEvent, QSurfaceFormat, QVector2D
from PyQt6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import QApplication, QMainWindow

torch.set_float32_matmul_precision("high")

from neuro_wm_core_universal import ThousandBrainsWMCore
from neuro_wm_geometry import NUM_CHANNELS, build_hodge_26mm_basis
from neuro_noise_basis import SpectralStochasticBasisGPU
from neuro_talker_models import HOP_DEFAULT, N_FFT, RawSTFTCodecGPU, build_64band_projection
from neuro_wave_cortex import HeterarchicalCorticalWaveFieldGPU, ScalpHodgeWaveFrontend, WAVE_DIM
from neuro_wave_thalamus import Patch4096LeadFieldEEG, VirtualThalamusCoAdapter

HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"
TWO_PI = 2.0 * math.pi
MAZE_DIM = 13
MAZE_BANK = 16
BFS_RES = 52          # 4x sub-cell resolution continuous 360-deg BFS vector field
TEX_W, TEX_H = 128, 128

GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_RED = 0x1903
GL_R32F = 0x822E
GL_FLOAT = 0x1406
GL_NEAREST = 0x2600
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_CLAMP_TO_EDGE = 0x812F
GL_PIXEL_UNPACK_BUFFER = 0x88EC
GL_STREAM_DRAW = 0x88E0
GL_TRIANGLE_STRIP = 0x0005
GL_COLOR_BUFFER_BIT = 0x00004000
CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD = 2


class VocalContinuumSynthGPU(nn.Module):
    """
    100% GPU CUDAGraph-safe Continuous 360° Vocal-Tract Continuum Synthesizer:
    Maps ANY continuous 2D point (vx, vy) inside the unit disk -> smooth organic vocal morph:
      0 deg (East):       O  (F1=500, F2=820,  F3=2400, f0=145, voiced=1.0)
      72 deg (South-East): A (F1=730, F2=1100, F3=2450, f0=130, voiced=1.0)
      144 deg (South-West): U(F1=310, F2=780,  F3=2250, f0=115, voiced=1.0)
      216 deg (North-West): I(F1=280, F2=2250, F3=2950, f0=165, voiced=1.0)
      288 deg (North-East): SH(fricative band 3.6-5.5kHz, voiced=0.0)
      Center (0, 0):      Pure Silence (amp = 0.0)
    Every intermediate angle produces a true single-voice vocal-tract glide (A<->E<->I<->Y<->U<->H<->SH<->O)!
    """

    def __init__(self, U_120: torch.Tensor, audio_fs: int = 48000, hop_size: int = HOP_DEFAULT, device=None):
        super().__init__()
        self.device = device or U_120.device
        self.audio_fs = int(audio_fs)
        self.hop_size = int(hop_size)

        nb = SpectralStochasticBasisGPU(U_120, audio_fs=audio_fs, block_size=hop_size, device=self.device)
        self.register_buffer("noise_bands_32xL", nb.noise_bands_32xL.clone())
        self.noise_len = self.noise_bands_32xL.shape[1]

        # 5 anchor vocal-tract states spaced evenly around 360 deg (72 deg apart)
        angs = torch.arange(5, dtype=torch.float32) * (TWO_PI / 5.0)
        self.register_buffer("anchor_cos_5", torch.cos(angs))
        self.register_buffer("anchor_sin_5", torch.sin(angs))
        self.register_buffer("anchor_f1_5", torch.tensor([500.0, 730.0, 310.0, 280.0, 620.0]))
        self.register_buffer("anchor_f2_5", torch.tensor([820.0, 1100.0, 780.0, 2250.0, 1950.0]))
        self.register_buffer("anchor_f3_5", torch.tensor([2400.0, 2450.0, 2250.0, 2950.0, 3100.0]))
        self.register_buffer("anchor_f0_5", torch.tensor([145.0, 130.0, 115.0, 165.0, 152.0]))
        self.register_buffer("anchor_vo_5", torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]))

        self.register_buffer("harm_k_32", torch.arange(1, 33, dtype=torch.float32))
        self.register_buffer("harm_disp_32", torch.arange(1, 33, dtype=torch.float32) * 0.22)
        self.register_buffer("t_idx", torch.arange(1, hop_size + 1, dtype=torch.float32))
        self.register_buffer("t_idx_long", torch.arange(hop_size, dtype=torch.long))
        self.register_buffer("phase_acc", torch.zeros(()))
        self.register_buffer("noise_ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("s_f1", torch.tensor(500.0))
        self.register_buffer("s_f2", torch.tensor(1300.0))
        self.register_buffer("s_f3", torch.tensor(2500.0))
        self.register_buffer("s_f0", torch.tensor(138.0))
        self.register_buffer("s_vo", torch.tensor(0.8))
        self.register_buffer("s_amp", torch.tensor(0.0))
        self.to(self.device)

    @torch.no_grad()
    def synthesize_from_xy_gpu(self, vx: torch.Tensor, vy: torch.Tensor) -> torch.Tensor:
        """Synthesizes 1 hop (512 samples) smoothly from ANY continuous 2D vector (vx, vy)."""
        mag = torch.sqrt(vx * vx + vy * vy + 1e-8)
        ux = vx / mag
        uy = vy / mag
        # Smooth circular von-Mises kernel around 360 deg -> 100% unbroken vocal continuum!
        cos_sim_5 = ux * self.anchor_cos_5 + uy * self.anchor_sin_5
        w5 = F.softmax(cos_sim_5 * 4.2, dim=0)

        f1_t = (w5 * self.anchor_f1_5).sum()
        f2_t = (w5 * self.anchor_f2_5).sum()
        f3_t = (w5 * self.anchor_f3_5).sum()
        f0_t = (w5 * self.anchor_f0_5).sum()
        vo_t = (w5 * self.anchor_vo_5).sum()
        amp_t = torch.tanh(mag * 1.45).clamp(0.0, 1.0)

        self.s_f1.lerp_(f1_t, 0.35)
        self.s_f2.lerp_(f2_t, 0.35)
        self.s_f3.lerp_(f3_t, 0.35)
        self.s_f0.lerp_(f0_t, 0.35)
        self.s_vo.lerp_(vo_t, 0.35)
        self.s_amp.lerp_(amp_t, 0.35)

        inc = self.s_f0 * (TWO_PI / float(self.audio_fs))
        ph = (self.phase_acc + inc * self.t_idx).remainder(TWO_PI)
        self.phase_acc.copy_(ph[-1])

        fh = self.harm_k_32 * self.s_f0
        def _lor(fc: torch.Tensor, bw: float):
            r = fh / fc
            return 1.0 / torch.sqrt((1.0 - r * r) ** 2 + (r / (fc / bw)) ** 2 + 0.025)

        amps = (_lor(self.s_f1, 95.0) + 0.72 * _lor(self.s_f2, 130.0) + 0.35 * _lor(self.s_f3, 180.0)) / (self.harm_k_32 ** 1.15)
        voiced = torch.mv(torch.sin(ph[:, None] * self.harm_k_32[None, :] + self.harm_disp_32[None, :]), amps) * 0.068

        n_idx = (self.noise_ptr + self.t_idx_long).remainder(self.noise_len)
        self.noise_ptr.copy_((self.noise_ptr + self.hop_size).remainder(self.noise_len))
        fric = self.noise_bands_32xL[4:14].index_select(1, n_idx).mean(dim=0) * 0.42
        return ((voiced * self.s_vo + fric * (1.0 - self.s_vo)) * self.s_amp).clamp(-1.0, 1.0)


def prebuild_13x13_maze_bank_gpu(n_mazes: int, device: torch.device) -> dict[str, torch.Tensor]:
    """
    Pre-generates 16 authentic 13x13 Hardest-Exit mazes + continuous 52x52 360-deg BFS vector fields
    directly into VRAM once at startup (ZERO runtime CPU BFS or maze generation!).
    """
    grids = np.ones((n_mazes, MAZE_DIM, MAZE_DIM), dtype=np.float32)
    bfs_vec = np.zeros((n_mazes, 2, BFS_RES, BFS_RES), dtype=np.float32)
    rng = np.random.default_rng(1337)

    for m in range(n_mazes):
        best_g, best_ex, best_sc = None, (1, 1), -1
        for _ in range(120):
            g = [[1] * MAZE_DIM for _ in range(MAZE_DIM)]
            def _carve(x, y):
                g[y][x] = 0
                dirs = [(0, 1), (0, -1), (1, 0), (-1, 0)]
                rng.shuffle(dirs)
                for dx, dy in dirs:
                    nx, ny = x + dx * 2, y + dy * 2
                    if 0 < nx < MAZE_DIM - 1 and 0 < ny < MAZE_DIM - 1 and g[ny][nx] == 1:
                        g[y + dy][x + dx] = 0
                        _carve(nx, ny)
            _carve(1, 1)
            q = deque([(1, 1, 0, 0, 0, 0)])
            vis = {(1, 1)}
            ce, cs = (1, 1), -1
            while q:
                x, y, d, pdx, pdy, tr = q.popleft()
                sc = d + tr * 3
                if sc > cs and (x != 1 or y != 1):
                    cs, ce = sc, (x, y)
                for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    nx, ny = x + dx, y + dy
                    if 0 < nx < MAZE_DIM - 1 and 0 < ny < MAZE_DIM - 1 and g[ny][nx] == 0 and (nx, ny) not in vis:
                        vis.add((nx, ny))
                        is_t = (pdx != 0 or pdy != 0) and (pdx != dx or pdy != dy)
                        q.append((nx, ny, d + 1, dx, dy, tr + (1 if is_t else 0)))
            if cs > best_sc:
                best_sc, best_g, best_ex = cs, [r[:] for r in g], ce
            if cs >= 35:
                break

        best_g[best_ex[1]][best_ex[0]] = 2
        grids[m] = np.asarray(best_g, dtype=np.float32)

        # Build exact distance field from exit
        df = np.full((MAZE_DIM, MAZE_DIM), 9999.0)
        q = deque([best_ex])
        df[best_ex[1], best_ex[0]] = 0.0
        while q:
            cx, cy = q.popleft()
            cd = df[cy, cx]
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < MAZE_DIM and 0 <= ny < MAZE_DIM and best_g[ny][nx] != 1 and df[ny, nx] > cd + 1:
                    df[ny, nx] = cd + 1
                    q.append((nx, ny))

        # Precompute smooth 360-deg lookahead vector field on 52x52 sub-cell grid!
        for sy in range(BFS_RES):
            wy = (sy + 0.5) * (MAZE_DIM / float(BFS_RES))
            cy0 = min(MAZE_DIM - 1, int(wy))
            for sx in range(BFS_RES):
                wx = (sx + 0.5) * (MAZE_DIM / float(BFS_RES))
                cx0 = min(MAZE_DIM - 1, int(wx))
                if best_g[cy0][cx0] == 1:
                    continue
                path = [(wx, wy)]
                tx, ty = cx0, cy0
                for _ in range(10):
                    if (tx, ty) == best_ex:
                        path.append((tx + 0.5, ty + 0.5)); break
                    bd = df[ty, tx]
                    nxt = None
                    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                        nx, ny = tx + dx, ty + dy
                        if 0 <= nx < MAZE_DIM and 0 <= ny < MAZE_DIM and best_g[ny][nx] != 1 and df[ny, nx] < bd:
                            bd = df[ny, nx]; nxt = (nx, ny)
                    if nxt is None: break
                    tx, ty = nxt
                    path.append((tx + 0.5, ty + 0.5))
                acc, tpt = 0.0, path[-1]
                for i in range(len(path) - 1):
                    sl = math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                    if acc + sl >= 2.0:
                        rat = (2.0 - acc) / (sl + 1e-6)
                        tpt = (path[i][0] + rat * (path[i + 1][0] - path[i][0]),
                               path[i][1] + rat * (path[i + 1][1] - path[i][1]))
                        break
                    acc += sl
                vx, vy = tpt[0] - wx, tpt[1] - wy
                vn = math.hypot(vx, vy) + 1e-6
                bfs_vec[m, 0, sy, sx] = vx / vn
                bfs_vec[m, 1, sy, sx] = vy / vn

    return {
        "grid": torch.from_numpy(grids).to(device).contiguous(),          # [16, 13, 13]
        "bfs_vec": torch.from_numpy(bfs_vec).to(device).contiguous(),     # [16, 2, 52, 52]
    }


class _CudaGLPBOBridge:
    def __init__(self, ctx):
        self.nbytes = TEX_W * TEX_H * 4
        self.libgl = ctypes.CDLL("libGL.so.1")
        self.glGenBuffers = self._gl(ctx, "glGenBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindBuffer = self._gl(ctx, "glBindBuffer", [ctypes.c_uint, ctypes.c_uint])
        self.glBufferData = self._gl(ctx, "glBufferData", [ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint])
        self.glDeleteBuffers = self._gl(ctx, "glDeleteBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glGenTextures = self._gl(ctx, "glGenTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindTexture = self._gl(ctx, "glBindTexture", [ctypes.c_uint, ctypes.c_uint])
        self.glTexImage2D = self._gl(ctx, "glTexImage2D", [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
        self.glTexSubImage2D = self._gl(ctx, "glTexSubImage2D", [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
        self.glTexParameteri = self._gl(ctx, "glTexParameteri", [ctypes.c_uint, ctypes.c_uint, ctypes.c_int])
        self.glDeleteTextures = self._gl(ctx, "glDeleteTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glActiveTexture = self._gl(ctx, "glActiveTexture", [ctypes.c_uint])
        self.glGenVertexArrays = self._gl(ctx, "glGenVertexArrays", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindVertexArray = self._gl(ctx, "glBindVertexArray", [ctypes.c_uint])
        self.glDeleteVertexArrays = self._gl(ctx, "glDeleteVertexArrays", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glViewport = self._gl(ctx, "glViewport", [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])
        self.glClearColor = self._gl(ctx, "glClearColor", [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float])
        self.glClear = self._gl(ctx, "glClear", [ctypes.c_uint])
        self.glDrawArrays = self._gl(ctx, "glDrawArrays", [ctypes.c_uint, ctypes.c_int, ctypes.c_int])

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.cuGraphicsGLRegisterBuffer = self.libcuda.cuGraphicsGLRegisterBuffer
        self.cuGraphicsGLRegisterBuffer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_uint]
        self.cuGraphicsGLRegisterBuffer.restype = ctypes.c_int
        self.cuGraphicsMapResources = self.libcuda.cuGraphicsMapResources
        self.cuGraphicsMapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsMapResources.restype = ctypes.c_int
        self.cuGraphicsResourceGetMappedPointer = self.libcuda.cuGraphicsResourceGetMappedPointer_v2
        self.cuGraphicsResourceGetMappedPointer.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p]
        self.cuGraphicsResourceGetMappedPointer.restype = ctypes.c_int
        self.cuMemcpyDtoDAsync = self.libcuda.cuMemcpyDtoDAsync_v2
        self.cuMemcpyDtoDAsync.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self.cuMemcpyDtoDAsync.restype = ctypes.c_int
        self.cuGraphicsUnmapResources = self.libcuda.cuGraphicsUnmapResources
        self.cuGraphicsUnmapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsUnmapResources.restype = ctypes.c_int
        self.cuGraphicsUnregisterResource = self.libcuda.cuGraphicsUnregisterResource
        self.cuGraphicsUnregisterResource.argtypes = [ctypes.c_void_p]
        self.cuGraphicsUnregisterResource.restype = ctypes.c_int

        vao = ctypes.c_uint(0); self.glGenVertexArrays(1, ctypes.byref(vao)); self.vao_id = vao.value
        pbo = ctypes.c_uint(0); self.glGenBuffers(1, ctypes.byref(pbo)); self.pbo_id = pbo.value
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glBufferData(GL_PIXEL_UNPACK_BUFFER, self.nbytes, None, GL_STREAM_DRAW)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

        self.cuda_res = ctypes.c_void_p(0)
        err = self.cuGraphicsGLRegisterBuffer(ctypes.byref(self.cuda_res), self.pbo_id, CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD)
        if err != 0:
            raise RuntimeError(f"cuGraphicsGLRegisterBuffer failed (CUDA err {err})")

        tex = ctypes.c_uint(0); self.glGenTextures(1, ctypes.byref(tex)); self.tex_id = tex.value
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        self.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, TEX_W, TEX_H, 0, GL_RED, GL_FLOAT, None)
        self.glBindTexture(GL_TEXTURE_2D, 0)
        self._dev_ptr = ctypes.c_uint64(0)
        self._mapped_sz = ctypes.c_size_t(0)

    def _gl(self, ctx, name: str, argtypes, restype=None):
        addr = ctx.getProcAddress(name.encode("ascii"))
        fn_addr = int(addr) if addr is not None else 0
        if fn_addr != 0:
            return ctypes.CFUNCTYPE(restype, *argtypes)(fn_addr)
        fn = getattr(self.libgl, name); fn.argtypes = argtypes; fn.restype = restype
        return fn

    def upload_vram(self, tex_gpu: torch.Tensor, cuda_stream: torch.cuda.Stream):
        sh = ctypes.c_void_p(cuda_stream.cuda_stream)
        self.cuGraphicsMapResources(1, ctypes.byref(self.cuda_res), sh)
        self.cuGraphicsResourceGetMappedPointer(ctypes.byref(self._dev_ptr), ctypes.byref(self._mapped_sz), self.cuda_res)
        self.cuMemcpyDtoDAsync(self._dev_ptr, ctypes.c_uint64(tex_gpu.data_ptr()), self.nbytes, sh)
        self.cuGraphicsUnmapResources(1, ctypes.byref(self.cuda_res), sh)
        cuda_stream.synchronize()

        self.glActiveTexture(GL_TEXTURE0)
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, TEX_W, TEX_H, GL_RED, GL_FLOAT, ctypes.c_void_p(0))
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

    def release(self):
        if self.cuda_res.value: self.cuGraphicsUnregisterResource(self.cuda_res); self.cuda_res = ctypes.c_void_p(0)
        if self.pbo_id: p = ctypes.c_uint(self.pbo_id); self.glDeleteBuffers(1, ctypes.byref(p)); self.pbo_id = 0
        if self.tex_id: t = ctypes.c_uint(self.tex_id); self.glDeleteTextures(1, ctypes.byref(t)); self.tex_id = 0
        if self.vao_id: v = ctypes.c_uint(self.vao_id); self.glDeleteVertexArrays(1, ctypes.byref(v)); self.vao_id = 0


_VS_SRC = """
#version 330 core
void main() {
    vec2 pos[4] = vec2[4](vec2(-1.0,-1.0), vec2(1.0,-1.0), vec2(-1.0,1.0), vec2(1.0,1.0));
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
"""

_FS_SRC = """
#version 330 core
uniform sampler2D uData;
uniform vec2 uRes;
out vec4 fragColor;

float fetch(int r, int c) { return texelFetch(uData, ivec2(c, r), 0).r; }

float segDist(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float t = clamp(dot(p - a, ab) / (dot(ab, ab) + 1e-6), 0.0, 1.0);
    return length((p - a) - t * ab);
}

vec3 hsv2rgb(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0/3.0, 1.0/3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}

vec3 phaseCol(float ph) {
    float a = ph * 3.14159265;
    return vec3(0.5 + 0.5 * cos(a), 0.5 + 0.5 * cos(a - 2.0944), 0.5 + 0.5 * cos(a + 2.0944));
}

int glyphBits(int idx) {
    if (idx == 0) return 11114; // O (0 deg)
    if (idx == 1) return 11245; // A (72 deg)
    if (idx == 2) return 23407; // U (144 deg)
    if (idx == 3) return 29847; // I (216 deg)
    return 29647;               // S (288 deg)
}

float drawGlyph(vec2 uv01, int idx) {
    if (uv01.x < 0.0 || uv01.x > 1.0 || uv01.y < 0.0 || uv01.y > 1.0) return 0.0;
    int gx = clamp(int(uv01.x * 3.0), 0, 2);
    int gy = clamp(int(uv01.y * 5.0), 0, 4);
    return float((glyphBits(idx) >> (14 - (gy * 3 + gx))) & 1);
}

void main() {
    vec2 px = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);
    vec2 R = uRes;
    vec3 col = vec3(0.022, 0.028, 0.044);

    vec2 avW       = vec2(fetch(68, 0), fetch(68, 1));
    float avAng    = fetch(68, 2);
    float pers     = clamp(fetch(68, 3), 0.0, 1.0);
    vec2 idealV    = vec2(fetch(68, 4), fetch(68, 5));
    vec2 bioV      = vec2(fetch(68, 6), fetch(68, 7));
    float rotCam   = fetch(68, 16);
    float showPath = fetch(68, 17);
    float nullOn   = fetch(68, 18);

    // -------------------------------------------------------------------------
    // 1. LEFT: 100% GPU Real 13x13 Continuous 360-Deg Maze (World OR Rotating!)
    // -------------------------------------------------------------------------
    float mapS = min(R.x * 0.50, R.y - 24.0);
    vec2 mapOrg = vec2(12.0, 0.5 * (R.y - mapS));
    if (px.x >= mapOrg.x && px.x < mapOrg.x + mapS && px.y >= mapOrg.y && px.y < mapOrg.y + mapS) {
        col = vec3(0.028, 0.036, 0.056);
        float cellPx = mapS / 13.0;
        vec2 wPos;
        if (rotCam < 0.5) {
            wPos = (px - mapOrg) / cellPx;
        } else {
            vec2 rel = (px - (mapOrg + 0.5 * mapS)) / cellPx;
            float ca = cos(avAng), sa = sin(avAng);
            wPos = avW + vec2(rel.x * ca - rel.y * sa, rel.x * sa + rel.y * ca);
        }

        if (wPos.x >= 0.0 && wPos.x < 13.0 && wPos.y >= 0.0 && wPos.y < 13.0) {
            int gx = clamp(int(wPos.x), 0, 12);
            int gy = clamp(int(wPos.y), 0, 12);
            int idx = gy * 13 + gx;
            float cellVal = fetch(64 + idx / 128, idx - (idx / 128) * 128);
            vec2 fCell = fract(wPos);
            if (cellVal > 0.5 && cellVal < 1.5) {
                // Wall with cyan persistence glow!
                vec3 wFill = vec3(0.04, 0.16 + pers * 0.42, 0.28 + pers * 0.46);
                float edge = min(min(fCell.x, 1.0 - fCell.x), min(fCell.y, 1.0 - fCell.y));
                col = mix(vec3(0.14, 0.85, 0.95), wFill, smoothstep(0.03, 0.08, edge));
            } else if (cellVal > 1.5) {
                // Glowing emerald Exit!
                float dc = length(fCell - vec2(0.5));
                col += vec3(0.0, 1.0, 0.45) * smoothstep(0.48, 0.30, dc);
                col = mix(col, vec3(1.0), smoothstep(0.18, 0.08, dc));
            } else {
                // Subtle floor grid
                float edge = min(min(fCell.x, 1.0 - fCell.x), min(fCell.y, 1.0 - fCell.y));
                col += vec3(0.025) * smoothstep(0.04, 0.0, edge);
            }

            // Smooth 32-point Avatar Trail (stored in row 66 cols 0..63)
            for (int k = 0; k < 31; k++) {
                vec2 ta = vec2(fetch(66, k * 2), fetch(66, k * 2 + 1));
                vec2 tb = vec2(fetch(66, (k + 1) * 2), fetch(66, (k + 1) * 2 + 1));
                float dt = segDist(wPos, ta, tb);
                float w = float(k) / 31.0;
                col += vec3(0.0, 0.72, 1.0) * smoothstep(0.08, 0.02, dt) * w * 0.55;
            }

            // Green Guide Vector (Ideal 360-deg direction to Exit!)
            if (showPath > 0.5) {
                float dg = segDist(wPos, avW, avW + idealV * 1.45);
                col = mix(col, vec3(0.10, 1.0, 0.45), smoothstep(0.09, 0.03, dg));
            }

            // Live Cyan 16-ch EEG Continuous Vector!
            float db = segDist(wPos, avW, avW + bioV * 1.45);
            col = mix(col, vec3(0.0, 0.95, 1.0), smoothstep(0.10, 0.035, db));

            // Avatar body + continuous vocal-angle rim color!
            float dAv = length(wPos - avW);
            float bAng = fract(atan(bioV.y, bioV.x) / 6.2831853 + 1.0);
            vec3 vocalCol = hsv2rgb(vec3(bAng, clamp(length(bioV), 0.0, 1.0), 1.0));
            col = mix(col, vocalCol, smoothstep(0.34, 0.25, dAv));
            col = mix(col, vec3(0.05, 0.10, 0.16), smoothstep(0.22, 0.16, dAv));
            col = mix(col, vec3(1.0), smoothstep(0.12, 0.06, dAv));
        }
    }

    // -------------------------------------------------------------------------
    // 2. RIGHT PANEL: 360° Vocal Continuum Wheel + 5 Wave Sheets + Live Spectrograms
    // -------------------------------------------------------------------------
    float rx0 = mapOrg.x + mapS + 18.0;
    float rw = R.x - rx0 - 14.0;
    if (rw > 180.0 && px.x >= rx0 && px.x < rx0 + rw) {
        // 2A. Top-Left: Full 360° Continuous Acoustic-Space Disk (Center = Silence, Rim = O/A/U/I/SH!)
        float diskR = min(rw * 0.23, R.y * 0.21);
        vec2 dC = vec2(rx0 + diskR + 12.0, 18.0 + diskR);
        vec2 dp = (px - dC) / diskR;
        float dr = length(dp);
        if (dr < 1.15) {
            if (dr < 1.0) {
                float hue = fract(atan(dp.y, dp.x) / 6.2831853 + 1.0);
                // Continuous radial brightness: dark center = silence, vibrant rim = full vocal presence!
                col = hsv2rgb(vec3(hue, 0.78, 0.10 + 0.52 * dr));
            }
            col = mix(col, (nullOn > 0.5) ? vec3(1.0, 0.25, 0.25) : vec3(0.45, 0.65, 0.85), smoothstep(0.03, 0.008, abs(dr - 1.0)));

            // 5 Vocal Anchor Glyphs around 360 deg (O, A, U, I, S)
            for (int a = 0; a < 5; a++) {
                float ang = float(a) * (6.2831853 / 5.0);
                vec2 ap = vec2(cos(ang), sin(ang)) * 0.82;
                float g = drawGlyph((dp - (ap - vec2(0.09, 0.13))) / vec2(0.18, 0.26), a);
                col = mix(col, vec3(1.0), g * 0.92);
            }

            // Target Vector (Green) & Live 16-ch EEG Voice Vector (Cyan + White Dot)
            if (showPath > 0.5) {
                float dG = segDist(dp, vec2(0.0), idealV * 0.92);
                col = mix(col, vec3(0.10, 1.0, 0.45), smoothstep(0.045, 0.015, dG));
            }
            float dB = segDist(dp, vec2(0.0), bioV * 0.92);
            col = mix(col, vec3(0.0, 0.96, 1.0), smoothstep(0.055, 0.02, dB));
            col = mix(col, vec3(1.0), smoothstep(0.07, 0.035, length(dp - bioV * 0.92)));
        }

        // 2B. Top-Right: Telemetry Bars (SelfR, BioCorr, Persistence, AlignStrength, wBio)
        float bx0 = rx0 + 2.0 * diskR + 28.0;
        float bw = max(80.0, rx0 + rw - bx0);
        float by0 = 20.0, bh = 2.0 * diskR;
        if (px.x >= bx0 && px.x < bx0 + bw && px.y >= by0 && px.y < by0 + bh) {
            float lx = (px.x - bx0) / bw;
            float ly = (px.y - by0) / bh;
            int ri = clamp(int(ly * 5.0), 0, 4);
            float fr = fract(ly * 5.0);
            if (fr > 0.18 && fr < 0.82) {
                float val = (ri == 0) ? clamp(0.5 + 0.5 * fetch(68, 19), 0.0, 1.0)
                          : (ri == 1) ? clamp(0.5 + 0.5 * fetch(68, 20), 0.0, 1.0)
                          : (ri == 2) ? pers
                          : (ri == 3) ? clamp(fetch(68, 21) * 2.5, 0.0, 1.0)
                          : clamp(fetch(68, 10), 0.0, 1.0);
                vec3 tc = (ri == 0) ? vec3(0.15, 0.95, 0.55)
                        : (ri == 1) ? vec3(0.0, 0.92, 1.0)
                        : (ri == 2) ? vec3(1.0, 0.82, 0.22)
                        : (ri == 3) ? vec3(0.75, 0.45, 1.0)
                        : vec3(1.0, 0.35, 0.65);
                col = (lx <= val) ? tc * 0.92 : tc * 0.14;
            }
        }

        // 2C. Mid-Right: All 5 Live 32x32 Cortical Wave-Field Phase Sheets (L0..L4)
        float sy0 = by0 + bh + 20.0;
        float shS = min((rw - 32.0) / 5.0, R.y * 0.24);
        int bestDock = 0; float bestDV = -1.0;
        for (int l = 0; l < 5; l++) {
            float dv = fetch(68, 11 + l);
            if (dv > bestDV) { bestDV = dv; bestDock = l; }
        }
        if (px.y >= sy0 && px.y < sy0 + shS + 18.0) {
            float cellW = shS + 8.0;
            int li = int((px.x - rx0) / cellW);
            if (li >= 0 && li < 5) {
                float lx = (px.x - (rx0 + float(li) * cellW)) / shS;
                float ly = (px.y - sy0) / shS;
                if (lx >= 0.0 && lx < 1.0 && ly >= 0.0 && ly < 1.0) {
                    int c32 = clamp(int(lx * 32.0), 0, 31);
                    int r32 = clamp(int(ly * 32.0), 0, 31);
                    float ph = (li < 4) ? fetch(r32, li * 32 + c32) : fetch(32 + r32, c32);
                    col = phaseCol(ph);
                    if (lx < 0.03 || lx > 0.97 || ly < 0.03 || ly > 0.97)
                        col = (li == bestDock) ? vec3(0.15, 1.0, 0.55) : vec3(0.22, 0.30, 0.42);
                } else if (lx >= 0.0 && lx < 1.0 && px.y >= sy0 + shS + 4.0 && px.y < sy0 + shS + 14.0) {
                    float dv = clamp(fetch(68, 11 + li), 0.0, 1.0);
                    vec3 dc = (li == bestDock) ? vec3(0.15, 1.0, 0.55) : vec3(0.25, 0.65, 0.95);
                    col = (lx <= dv) ? dc : dc * 0.15;
                }
            }
        }

        // 2D. Bottom-Right: Live Continuous Audio Spectrograms (Top = Target Continuum, Bottom = 16-ch EEG Voice!)
        float spy0 = sy0 + shS + 28.0;
        float sph = max(60.0, R.y - spy0 - 14.0);
        if (px.y >= spy0 && px.y < spy0 + sph) {
            float lx = (px.x - rx0) / rw;
            float ly = (px.y - spy0) / sph;
            int tf = clamp(int(lx * 128.0), 0, 127);
            if (ly < 0.48) {
                int fb = clamp(int((1.0 - ly / 0.48) * 16.0), 0, 15);
                float tv = clamp(fetch(70 + fb, tf) * 0.90, 0.0, 1.0);
                col = vec3(0.10, 0.96, 0.55) * tv + vec3(0.02, 0.03, 0.05);
            } else if (ly >= 0.52) {
                int fb = clamp(int((1.0 - (ly - 0.52) / 0.48) * 16.0), 0, 15);
                float pv = clamp(fetch(86 + fb, tf) * 0.90, 0.0, 1.0);
                col = vec3(0.0, 0.85, 1.0) * pv + vec3(0.02, 0.03, 0.05);
            }
        }
    }

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


def start_lsl_eeg_thread(raw_float_q: deque, lsl_meta: dict, stop_evt: threading.Event):
    from pylsl import StreamInlet, resolve_streams, cf_int32

    def _loop():
        inlet = None
        last_rx_t = time.perf_counter()
        while not stop_evt.is_set():
            if inlet is None:
                try:
                    st = [s for s in resolve_streams(wait_time=0.5) if s.channel_count() == NUM_CHANNELS]
                except Exception:
                    st = []
                if st:
                    inlet = StreamInlet(st[0], max_buflen=1, max_chunklen=8, recover=True)
                    nom = float(inlet.info().nominal_srate())
                    lsl_meta["is_int32"] = (inlet.info().channel_format() == cf_int32)
                    lsl_meta["sps"] = 500.0 if nom > 350.0 else 250.0
                    lsl_meta["connected"] = True
                    last_rx_t = time.perf_counter()
                    print(f"📡 [LSL] Connected: {st[0].name()} @ {lsl_meta['sps']:.0f} Hz", flush=True)
                else:
                    time.sleep(0.1)
                    continue
            try:
                chunk, _ = inlet.pull_chunk(timeout=0.004, max_samples=8)
                now = time.perf_counter()
                if chunk:
                    last_rx_t = now
                    for row in chunk:
                        raw_float_q.append(row)
                elif (now - last_rx_t) > 2.0:
                    inlet = None
                    lsl_meta["connected"] = False
            except Exception:
                inlet = None
                lsl_meta["connected"] = False
                time.sleep(0.1)

    threading.Thread(target=_loop, daemon=True).start()


class VoiceMazeGLWidget(QOpenGLWidget):
    def __init__(self, tex_gpu: torch.Tensor, parent=None):
        super().__init__(parent)
        self.tex_gpu = tex_gpu
        self.vis_stream = torch.cuda.Stream(priority=0)
        self.bridge: _CudaGLPBOBridge | None = None
        self.gl_prog: QOpenGLShaderProgram | None = None

    def initializeGL(self):
        torch.cuda.init()
        self.bridge = _CudaGLPBOBridge(self.context())
        prog = QOpenGLShaderProgram(self)
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VS_SRC):
            raise RuntimeError(f"VS error: {prog.log()}")
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FS_SRC):
            raise RuntimeError(f"FS error: {prog.log()}")
        if not prog.link():
            raise RuntimeError(f"Link error: {prog.log()}")
        prog.bind()
        prog.setUniformValue("uData", 0)
        prog.release()
        self.gl_prog = prog

    def resizeGL(self, w: int, h: int):
        if self.bridge is not None:
            dpr = self.devicePixelRatioF()
            self.bridge.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def paintGL(self):
        if self.bridge is None or self.gl_prog is None:
            return
        self.bridge.upload_vram(self.tex_gpu, self.vis_stream)
        dpr = self.devicePixelRatioF()
        rw, rh = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
        self.bridge.glViewport(0, 0, rw, rh)
        self.bridge.glClearColor(0.02, 0.025, 0.04, 1.0)
        self.bridge.glClear(GL_COLOR_BUFFER_BIT)
        self.gl_prog.bind()
        self.gl_prog.setUniformValue("uRes", QVector2D(float(rw), float(rh)))
        self.bridge.glBindVertexArray(self.bridge.vao_id)
        self.bridge.glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        self.bridge.glBindVertexArray(0)
        self.gl_prog.release()

    def release_gl(self):
        if self.bridge is not None:
            self.makeCurrent(); self.bridge.release(); self.doneCurrent()


class VoiceMazeWindow(QMainWindow):
    def __init__(self, tex_gpu: torch.Tensor, gpu_ctrl: dict, save_cb, mode_str: str):
        super().__init__()
        self.tex_gpu = tex_gpu
        self.gpu_ctrl = gpu_ctrl
        self.save_cb = save_cb
        self.mode_str = mode_str
        self.setWindowTitle(f"NeuroVoice 360° Vocal-Continuum Maze [100% GPU CUDAGraph + GLSL] | {mode_str}")
        self.resize(1380, 740)
        self.gl_widget = VoiceMazeGLWidget(tex_gpu, parent=self)
        self.setCentralWidget(self.gl_widget)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)
        self._cnt = 0

    def _tick(self):
        self.gl_widget.update()
        self._cnt += 1
        if (self._cnt % 30) == 0:
            m = self.tex_gpu[68, 8:21].detach().cpu().tolist()
            self.setWindowTitle(
                f"NeuroVoice 360° Continuum Maze [{self.mode_str}] | Wins={int(m[0])} | Lag={m[1]:+.0f}ms | "
                f"BioR={m[12]:+.2f} | {'[NULL!]' if m[10]>0.5 else '[F3] Cam [F4] Maze [F5] Path [N] Null [M] Mute [F] Freeze [S] Save'}"
            )

    def keyPressEvent(self, ev: QKeyEvent):
        k = ev.key()
        if k == Qt.Key.Key_F3: self.gpu_ctrl["rot_cam"].copy_(1.0 - self.gpu_ctrl["rot_cam"])
        elif k == Qt.Key.Key_F4: self.gpu_ctrl["next_maze"].fill_(1.0)
        elif k == Qt.Key.Key_F5: self.gpu_ctrl["show_path"].copy_(1.0 - self.gpu_ctrl["show_path"])
        elif k == Qt.Key.Key_N: self.gpu_ctrl["null_shuffle"].copy_(1.0 - self.gpu_ctrl["null_shuffle"])
        elif k == Qt.Key.Key_F: self.gpu_ctrl["freeze_q"].copy_(1.0 - self.gpu_ctrl["freeze_q"])
        elif k == Qt.Key.Key_M: self.gpu_ctrl["mute_guide"].copy_(1.0 - self.gpu_ctrl["mute_guide"])
        elif k == Qt.Key.Key_S: self.save_cb()
        elif k == Qt.Key.Key_Up: self.gpu_ctrl["key_xy"][1].fill_(-1.0)
        elif k == Qt.Key.Key_Down: self.gpu_ctrl["key_xy"][1].fill_(1.0)
        elif k == Qt.Key.Key_Left: self.gpu_ctrl["key_xy"][0].fill_(-1.0)
        elif k == Qt.Key.Key_Right: self.gpu_ctrl["key_xy"][0].fill_(1.0)
        elif k == Qt.Key.Key_Period: self.gpu_ctrl["key_tq"].fill_(1.0)
        elif k == Qt.Key.Key_Comma: self.gpu_ctrl["key_tq"].fill_(-1.0)
        elif k in (Qt.Key.Key_Q, Qt.Key.Key_Escape): self.close()

    def keyReleaseEvent(self, ev: QKeyEvent):
        k = ev.key()
        if k in (Qt.Key.Key_Up, Qt.Key.Key_Down): self.gpu_ctrl["key_xy"][1].zero_()
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Right): self.gpu_ctrl["key_xy"][0].zero_()
        elif k in (Qt.Key.Key_Period, Qt.Key.Key_Comma): self.gpu_ctrl["key_tq"].zero_()

    def closeEvent(self, ev):
        self.gl_widget.release_gl()
        super().closeEvent(ev)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    parser = argparse.ArgumentParser(description="100% GPU 360° Continuous Vocal-Continuum Maze")
    parser.add_argument("--mode", type=str, default="self-train", choices=["self-train", "live"])
    parser.add_argument("--eeg-fs", type=float, default=250.0)
    parser.add_argument("--gain", type=float, default=32.0)
    parser.add_argument("--sim-snr", type=float, default=1.2)
    parser.add_argument("--out-dir", type=str, default="session_out")
    parser.add_argument("--fresh", action="store_true", default=False)
    parser.add_argument("--no-audio", action="store_true", default=False)
    parser.add_argument("--audio-out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    audio_fs, hop_size = 48000, HOP_DEFAULT
    dt_hop = float(hop_size) / float(audio_fs)
    hop_dt_ms = dt_hop * 1000.0
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "continuum_maze_5L.pt")

    bank = prebuild_13x13_maze_bank_gpu(MAZE_BANK, device)

    init_gain, init_fs = float(args.gain), float(args.eeg_fs)
    if args.mode == "live" and os.path.exists(HW_STATE_FILE):
        try:
            with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                hw = json.load(f)
            if time.time() - float(hw.get("ts", 0)) < 3600:
                init_gain, init_fs = float(hw.get("gain", init_gain)), float(hw.get("sps", init_fs))
        except Exception:
            pass

    core = ThousandBrainsWMCore(eeg_fs=init_fs, gain_pga=init_gain, device=device)
    U_120, _ = build_hodge_26mm_basis()
    U_120 = U_120.to(device)
    B_64xBINS = build_64band_projection(audio_fs).to(device)

    frontend = ScalpHodgeWaveFrontend(U_120, wave_dim=WAVE_DIM, device=device)
    cortex = HeterarchicalCorticalWaveFieldGPU(B_64xBINS, G=32, dt=dt_hop, device=device)
    thalamus = VirtualThalamusCoAdapter(num_levels=5, wave_dim=WAVE_DIM, n_lags=41, echo_lag_hops=13, device=device)
    patch_eeg = Patch4096LeadFieldEEG(eeg_fs=init_fs, grid_n=64, lag_ms=55.0, snr=args.sim_snr, device=device) if args.mode == "self-train" else None

    # Continuous 360° Vocal-Tract Continuum Synthesizers (Right Ear = Path Continuum, Left Ear = 16-ch EEG Voice!)
    synth_guide = VocalContinuumSynthGPU(U_120, audio_fs=audio_fs, hop_size=hop_size, device=device)
    synth_bio = VocalContinuumSynthGPU(U_120, audio_fs=audio_fs, hop_size=hop_size, device=device)
    codec_an = RawSTFTCodecGPU(hop_size=hop_size, device=device)
    codec_bio_an = RawSTFTCodecGPU(hop_size=hop_size, device=device)

    # Continuous Wave(24D) -> Continuous 2D Velocity(vx, vy) NLMS Readout (ZERO discrete snapping!)
    W_wave_to_2d = torch.zeros((2, WAVE_DIM), device=device)

    if (not args.fresh) and os.path.exists(ckpt_path):
        try:
            ck = torch.load(ckpt_path, map_location=device, weights_only=True)
            cortex.load_state_dict(ck["cortex"], strict=True)
            thalamus.load_state_dict(ck["thalamus"], strict=True)
            frontend.load_state_dict(ck["frontend"], strict=True)
            W_wave_to_2d.copy_(ck["W_wave_to_2d"])
            print(f"📂 Loaded saved Continuum Maze from {ckpt_path}", flush=True)
        except Exception:
            pass

    # 100% GPU-resident Maze + Continuum + Telemetry Buffers (ZERO .item() / ZERO torch.tensor() inside graph!)
    maze_idx_gpu = torch.zeros((), dtype=torch.long, device=device)
    av_xy_gpu = torch.tensor([1.5, 1.5], device=device)
    av_start_xy = torch.tensor([1.5, 1.5], device=device)
    av_ang_gpu = torch.zeros((), device=device)
    ctrl_xy_gpu = torch.zeros(2, device=device)
    last_bio_xy = torch.zeros(2, device=device)
    pers_gpu = torch.zeros((), device=device)
    wins_gpu = torch.zeros((), device=device)
    trail_32x2 = torch.full((32, 2), 1.5, device=device)
    spec_targ_16x128 = torch.zeros((16, 128), device=device)
    spec_bio_16x128 = torch.zeros((16, 128), device=device)

    sx_eeg = torch.zeros(NUM_CHANNELS, device=device)
    scale_in_gpu = torch.tensor(1.0, device=device)
    guide_hop_gpu = torch.zeros(hop_size, device=device)
    guide_ring_gpu = torch.zeros(N_FFT, device=device)
    bio_ring_gpu = torch.zeros(N_FFT, device=device)
    out_stereo_gpu = torch.zeros((hop_size, 2), device=device)
    learn_gpu = torch.tensor(1.0, device=device)
    ext_gate_gpu = torch.tensor(1.0, device=device)

    # Interactive GPU controls
    rot_cam_gpu = torch.zeros((), device=device)
    next_maze_req = torch.zeros((), device=device)
    show_path_gpu = torch.ones((), device=device)
    mute_guide_gpu = torch.zeros((), device=device)
    key_xy_gpu = torch.zeros(2, device=device)
    key_tq_gpu = torch.zeros((), device=device)

    r_self_ema = torch.zeros((), device=device)
    r_bio_ema = torch.zeros((), device=device)
    tex_128x128 = torch.zeros((TEX_H, TEX_W), dtype=torch.float32, device=device)
    host_out_pin = torch.zeros((hop_size, 2), dtype=torch.float32, pin_memory=True)
    host_eeg_pin = torch.zeros(NUM_CHANNELS, dtype=torch.float32, pin_memory=True)
    host_eeg_np = host_eeg_pin.numpy()

    def _step_eeg():
        if patch_eeg is not None:
            patch_eeg.step_eeg_sample_gpu(sx_eeg)
            core.step_single_gpu(sx_eeg)
        else:
            core.step_single_gpu(sx_eeg * scale_in_gpu)

    def _step_hop():
        m1 = maze_idx_gpu.view(1)
        g_13x13 = bank["grid"].index_select(0, m1).squeeze(0)          # [13, 13]
        g_flat = g_13x13.reshape(169)
        bfs_1x2 = bank["bfs_vec"].index_select(0, m1)                  # [1, 2, 52, 52]

        # 1. Exact continuous 360° BFS direction at avatar's floating-point position (bilinear GPU sample!)
        norm_xy = ((av_xy_gpu / float(MAZE_DIM)) * 2.0 - 1.0).view(1, 1, 1, 2)
        ideal_xy = F.grid_sample(bfs_1x2, norm_xy, mode="bilinear", padding_mode="border", align_corners=False).view(2)
        # If manual arrow keys are pressed, use them as the continuous vocal-continuum drive!
        key_mag = torch.sqrt((key_xy_gpu * key_xy_gpu).sum() + 1e-8)
        prompt_xy = torch.where(key_mag > 0.1, key_xy_gpu / key_mag.clamp(min=1.0), ideal_xy)

        # 2. Continuous 360° Vocal-Tract Continuum Sound -> Raw STFT -> 5-Level Wave Cortex!
        g_mono = synth_guide.synthesize_from_xy_gpu(prompt_xy[0], prompt_xy[1])
        guide_hop_gpu.copy_(g_mono)
        guide_ring_gpu.copy_(torch.roll(guide_ring_gpu, shifts=-hop_size, dims=0))
        guide_ring_gpu[-hop_size:].copy_(guide_hop_gpu)

        t_mag, t_dpre, t_dpim, _ = codec_an.analyze_raw(guide_ring_gpu)
        z_aud_in, s64_targ = cortex.audio_map.observe_and_encode_gpu(t_mag, t_dpre, t_dpim, learn_gpu)

        # 3. Live 16-ch EEG -> 144 Hodge modes -> Virtual Thalamus -> 5-Level Wave Cortex (NO binary snapping!)
        x_bio_144, z_bio_24, bio_pers = frontend.extract_wave_coords_gpu(core)
        x_bio_clean, z_bio_clean, bio_votes_5xD, bio_weights_5, z_bio_l0 = thalamus.cancel_echo_and_project_votes_gpu(
            x_bio_144, z_bio_24, core.phase_consistency, bio_pers, learn_gpu
        )
        m_ctx_out, l3_5xD = cortex.step_cortex_gpu(z_aud_in, ext_gate_gpu, bio_votes_5xD, bio_weights_5, learn_gpu)
        if patch_eeg is not None:
            patch_eeg.latch_cortex_sheets_gpu(cortex)

        # Continuous 5-level stabilized EEG wave state (bottom-up 16-ch EEG + top-down p↓_bio — NO binary kWTA!)
        p_bio_td = cortex.step_bio_heterarchy_prediction_gpu(z_bio_l0)
        z_bio_cont = F.normalize(0.72 * z_bio_l0 + 0.28 * p_bio_td, p=2, dim=0)

        # Learn continuous Wave(24D) -> Continuous 2D Velocity(vx, vy) via Lyapunov-stable NLMS
        pred_aud_xy = torch.mv(W_wave_to_2d, z_aud_in)
        err_2d = prompt_xy - pred_aud_xy
        W_wave_to_2d.add_((0.06 / ((z_aud_in * z_aud_in).sum() + 0.10)) * torch.outer(err_2d, z_aud_in))
        W_wave_to_2d.mul_(0.9998)

        # Continuous 360° vector decoded STRICTLY from 16-ch EEG wave state!
        bio_xy_raw = torch.mv(W_wave_to_2d, z_bio_cont)
        bio_norm = torch.sqrt((bio_xy_raw * bio_xy_raw).sum() + 1e-8)
        bio_xy = bio_xy_raw * (torch.tanh(bio_norm * 1.15) / bio_norm)

        # Liquid continuous vocal continuum synthesized STRICTLY from 16-ch EEG decoded (vx, vy)!
        bio_mono = synth_bio.synthesize_from_xy_gpu(bio_xy[0], bio_xy[1])
        bio_ring_gpu.copy_(torch.roll(bio_ring_gpu, shifts=-hop_size, dims=0))
        bio_ring_gpu[-hop_size:].copy_(bio_mono)
        b_mag, _, _, _ = codec_bio_an.analyze_raw(bio_ring_gpu)
        s64_bio = torch.log1p(torch.mv(B_64xBINS, b_mag) * 16.0)

        thalamus.update_thalamus_alignment_gpu(x_bio_clean, z_bio_clean, l3_5xD, z_aud_in, z_bio_l0, learn_gpu)

        r_gain = (1.0 - mute_guide_gpu) * 0.40
        out_stereo_gpu[:, 0].copy_(bio_mono.clamp(-1.0, 1.0))
        out_stereo_gpu[:, 1].copy_((g_mono * r_gain).clamp(-1.0, 1.0))

        # 4. Continuous 360° 13x13 Maze Kinematics & Sub-Step Wall Collision (100% GPU!)
        drive_xy = torch.where(key_mag > 0.1, key_xy_gpu, bio_xy)
        mag_d = torch.sqrt((drive_xy * drive_xy).sum() + 1e-8)
        mag_l = torch.sqrt((last_bio_xy * last_bio_xy).sum() + 1e-8)
        cos_p = (drive_xy * last_bio_xy).sum() / (mag_d * mag_l + 1e-6)
        pers_up = ((mag_d > 0.12) & (cos_p > 0.78)).to(torch.float32)
        pers_gpu.copy_(torch.where(pers_up > 0.5, (pers_gpu + 0.015).clamp(max=1.0), pers_gpu * 0.985))
        last_bio_xy.copy_(drive_xy)

        ctrl_xy_gpu.lerp_(drive_xy, 0.12)
        av_ang_gpu.add_(key_tq_gpu * 0.045).remainder_(TWO_PI)
        speed_scale = 0.045 * (1.0 + pers_gpu * 2.4)
        step_xy = (ctrl_xy_gpu * speed_scale)
        step_m = torch.sqrt((step_xy * step_xy).sum() + 1e-8)
        step_xy = step_xy * (step_m.clamp(max=0.14) / step_m)

        # 3-substep exact wall sliding collision strictly in VRAM (zero tunneling!)
        sub_dx = step_xy[0] * (1.0 / 3.0)
        sub_dy = step_xy[1] * (1.0 / 3.0)
        cx, cy = av_xy_gpu[0], av_xy_gpu[1]
        for _ in range(3):
            nx = cx + sub_dx
            chk_x = (nx + torch.sign(sub_dx) * 0.22).floor().to(torch.long).clamp(0, 12)
            cur_yi = cy.floor().to(torch.long).clamp(0, 12)
            is_wx = (g_flat.index_select(0, (cur_yi * 13 + chk_x).view(1)).squeeze(0) > 0.5) & (g_flat.index_select(0, (cur_yi * 13 + chk_x).view(1)).squeeze(0) < 1.5)
            cx = torch.where(is_wx, cx, nx.clamp(0.3, 12.7))

            ny = cy + sub_dy
            chk_y = (ny + torch.sign(sub_dy) * 0.22).floor().to(torch.long).clamp(0, 12)
            cur_xi = cx.floor().to(torch.long).clamp(0, 12)
            is_wy = (g_flat.index_select(0, (chk_y * 13 + cur_xi).view(1)).squeeze(0) > 0.5) & (g_flat.index_select(0, (chk_y * 13 + cur_xi).view(1)).squeeze(0) < 1.5)
            cy = torch.where(is_wy, cy, ny.clamp(0.3, 12.7))

        # Check green Exit cell (cellVal == 2) or F4 manual reset!
        ex_idx = (cy.floor().to(torch.long).clamp(0, 12) * 13 + cx.floor().to(torch.long).clamp(0, 12)).view(1)
        is_win = (g_flat.index_select(0, ex_idx).squeeze(0) > 1.5)
        do_reset = is_win | (next_maze_req > 0.5)
        next_maze_req.zero_()

        wins_gpu.add_(is_win.to(torch.float32))
        maze_idx_gpu.copy_((maze_idx_gpu + do_reset.to(torch.long)).remainder(MAZE_BANK))
        av_xy_gpu[0].copy_(torch.where(do_reset, av_start_xy[0], cx))
        av_xy_gpu[1].copy_(torch.where(do_reset, av_start_xy[1], cy))

        trail_32x2.copy_(torch.where(do_reset, av_start_xy.unsqueeze(0).expand(32, 2), torch.roll(trail_32x2, shifts=-1, dims=0)))
        trail_32x2[-1].copy_(av_xy_gpu)

        # 5. Live Correlations & Pack 128x128 GL_R32F VRAM Texture (ZERO CPU copies!)
        cos_bio = (bio_xy * ideal_xy).sum() * torch.rsqrt((bio_xy * bio_xy).sum() * (ideal_xy * ideal_xy).sum() + 1e-6)
        r_bio_ema.lerp_(cos_bio.clamp(-1.0, 1.0), 0.04)
        cos_self = (pred_aud_xy * prompt_xy).sum() * torch.rsqrt((pred_aud_xy * pred_aud_xy).sum() * (prompt_xy * prompt_xy).sum() + 1e-6)
        r_self_ema.lerp_(cos_self.clamp(-1.0, 1.0), 0.06)

        spec_targ_16x128.copy_(torch.roll(spec_targ_16x128, shifts=-1, dims=1))
        spec_targ_16x128[:, -1].copy_(s64_targ.view(16, 4).mean(dim=1))
        spec_bio_16x128.copy_(torch.roll(spec_bio_16x128, shifts=-1, dims=1))
        spec_bio_16x128[:, -1].copy_(s64_bio.view(16, 4).mean(dim=1))

        T = tex_128x128
        for l_i in range(4):
            T[0:32, l_i * 32 : (l_i + 1) * 32].copy_(
                torch.atan2(cortex.levels[l_i].ca_im, cortex.levels[l_i].ca_re).view(32, 32) / math.pi
            )
        T[32:64, 0:32].copy_(torch.atan2(cortex.levels[4].ca_im, cortex.levels[4].ca_re).view(32, 32) / math.pi)
        T[64, 0:128].copy_(g_flat[0:128])
        T[65, 0:41].copy_(g_flat[128:169])
        T[66, 0:64].copy_(trail_32x2.reshape(64))
        T[68, 0:2].copy_(av_xy_gpu)
        T[68, 2].copy_(av_ang_gpu)
        T[68, 3].copy_(pers_gpu)
        T[68, 4:6].copy_(ideal_xy)
        T[68, 6:8].copy_(bio_xy)
        T[68, 8].copy_(wins_gpu)
        T[68, 9].copy_(thalamus.best_lag_hops * hop_dt_ms)
        T[68, 10].copy_(thalamus.w_bio_live)
        T[68, 11:16].copy_(thalamus.dock_probs_5)
        T[68, 16].copy_(rot_cam_gpu)
        T[68, 17].copy_(show_path_gpu)
        T[68, 18].copy_(frontend.null_shuffle_gpu)
        T[68, 19].copy_(r_self_ema)
        T[68, 20].copy_(r_bio_ema)
        T[68, 21].copy_(thalamus.align_strength)
        T[70:86, 0:128].copy_(spec_targ_16x128)
        T[86:102, 0:128].copy_(spec_bio_16x128)

    # Synchronously capture locked CUDAGraphs BEFORE opening audio/UI!
    work_stream = torch.cuda.Stream(device=device, priority=-1)
    work_stream.wait_stream(torch.cuda.current_stream())
    t0_c = time.perf_counter()
    with torch.cuda.stream(work_stream), torch.no_grad():
        for _ in range(3):
            _step_eeg()
            _step_hop()
    work_stream.synchronize()

    g_eeg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_eeg, stream=work_stream), torch.no_grad():
        _step_eeg()

    g_hop = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_hop, stream=work_stream), torch.no_grad():
        _step_hop()
    work_stream.synchronize()

    tb = time.perf_counter()
    with torch.cuda.stream(work_stream), torch.no_grad():
        for _ in range(60):
            g_eeg.replay()
            g_hop.replay()
    work_stream.synchronize()
    hop_us = ((time.perf_counter() - tb) / 60.0) * 1e6

    with torch.no_grad():
        wins_gpu.zero_(); av_xy_gpu.copy_(av_start_xy); trail_32x2.copy_(av_start_xy.unsqueeze(0).expand(32, 2))
        ctrl_xy_gpu.zero_(); pers_gpu.zero_(); maze_idx_gpu.zero_(); core.base_warmup_gpu.fill_(1.0)
        if patch_eeg is not None: patch_eeg.eeg_t.zero_()
    print(f"⚡ [100% GPU 360° VOCAL-CONTINUUM MAZE LOCKED in {time.perf_counter()-t0_c:.2f}s] Step: {hop_us:.0f} us!", flush=True)

    raw_float_q = deque(maxlen=256)
    lsl_meta = {"is_int32": False, "connected": False, "sps": init_fs}
    out_q = deque(maxlen=20)
    stop_evt = threading.Event()
    wake_evt = threading.Event()
    if args.mode == "live":
        start_lsl_eeg_thread(raw_float_q, lsl_meta, stop_evt)

    def _gpu_worker():
        sim_acc = 0.0
        while not stop_evt.is_set():
            if (not args.no_audio) and len(out_q) >= 14:
                wake_evt.wait(0.002); wake_evt.clear(); continue

            with torch.cuda.stream(work_stream), torch.no_grad():
                if patch_eeg is not None:
                    sim_acc += (core.eeg_fs * hop_size) / float(audio_fs)
                    while sim_acc >= 1.0:
                        sim_acc -= 1.0
                        g_eeg.replay()
                else:
                    if abs(float(lsl_meta["sps"]) - core.eeg_fs) > 1.0:
                        core.set_eeg_fs(float(lsl_meta["sps"]))
                    scale_in_gpu.fill_(core.uv_scale if lsl_meta["is_int32"] else 1.0)
                    pulled = 0
                    while pulled < 6 and raw_float_q:
                        host_eeg_np[:] = raw_float_q.popleft()
                        sx_eeg.copy_(host_eeg_pin, non_blocking=True)
                        g_eeg.replay()
                        pulled += 1

                g_hop.replay()
                if not args.no_audio:
                    host_out_pin.copy_(out_stereo_gpu, non_blocking=True)
                work_stream.synchronize()

            if not args.no_audio:
                out_q.append(host_out_pin.numpy().copy())

    threading.Thread(target=_gpu_worker, daemon=True).start()

    if not args.no_audio:
        import sounddevice as sd
        out_dev = int(args.audio_out) if (args.audio_out and args.audio_out.isdigit()) else args.audio_out
        def _out_writer():
            zeros = np.zeros((hop_size, 2), dtype=np.float32)
            with sd.OutputStream(samplerate=audio_fs, device=out_dev, channels=2, dtype="float32", latency="low") as ostream:
                while not stop_evt.is_set():
                    blk = out_q.popleft() if out_q else zeros
                    wake_evt.set()
                    ostream.write(blk)
        threading.Thread(target=_out_writer, daemon=True).start()

    def _save_ckpt():
        torch.save({
            "cortex": cortex.state_dict(), "thalamus": thalamus.state_dict(),
            "frontend": frontend.state_dict(), "W_wave_to_2d": W_wave_to_2d,
        }, ckpt_path)
        print(f"💾 Saved {ckpt_path}", flush=True)

    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    gpu_ctrl = {
        "rot_cam": rot_cam_gpu,
        "next_maze": next_maze_req,
        "show_path": show_path_gpu,
        "null_shuffle": frontend.null_shuffle_gpu,
        "freeze_q": thalamus.freeze_q_gpu,
        "mute_guide": mute_guide_gpu,
        "key_xy": key_xy_gpu,
        "key_tq": key_tq_gpu,
    }
    win = VoiceMazeWindow(tex_128x128, gpu_ctrl, _save_ckpt, args.mode.upper())
    win.show()
    try:
        app.exec()
    finally:
        stop_evt.set()
        wake_evt.set()
        _save_ckpt()


if __name__ == "__main__":
    main()

```

# neuro_wm_visualizer.sh
```neuro_wm_visualizer.sh
source venv/bin/activate
export all_proxy=""

python3 neuro_wm_visualizer.py --fps 60

```

# sim_freeeeg16_columns.py
```sim_freeeeg16_columns.py
#!/usr/bin/env python3
"""
===================================================================================
sim_freeeeg16_columns.py — Biophysical 26-mm FreeEEG16-alpha2 Forward Model & Audit
===================================================================================
Models a 2D sheet of ~400 coupled cortical columns (Hawkins TBT 2.0 / Kuramoto
cortical patch) beneath a 12-mm skull/scalp volume conductor, projected onto the
exact 16 active pogo-pins of FreeEEG16-alpha2 with local REF (+5.50, 0.0 mm)
subtraction, and audits:
1. Exact SVD effective rank & spatial resolution of the 26-mm sensor patch.
2. Discrete Hodge Decomposition (15 Gradient vs. 105 Curl/Loop modes) response to
   planar traveling waves vs. spiral cortical vortices.
3. SO(2) rotation invariance of the Beta/Gamma relative traveling-wave angle under
   an arbitrary physical rotation (+73 deg) of the 26-mm PCB on the scalp!
===================================================================================
"""

from __future__ import annotations
import math
import torch

from neuro_wm_core_universal import (
    CanonicalJEPAWMCore,
    FREEEEG16_COORDS_X,
    FREEEEG16_COORDS_Y,
    REF_16_X,
    REF_16_Y,
)
from neuro_dsp_engine import _build_hodge_26mm_basis


def build_freeeeg16_lead_field(
    grid_n: int = 20,
    patch_radius_mm: float = 16.0,
    skull_depth_mm: float = 12.0,
    rot_deg: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes exact 16 x (grid_n^2) surface-dipole Lead Field matrix L with local REF
    subtraction: V_c = Phi(r_c) - Phi(r_REF), using quasi-static radial dipole kernel
    z / (||r - r_col||^2 + z^2)^(3/2).
    """
    lin = torch.linspace(-patch_radius_mm, patch_radius_mm, grid_n, dtype=torch.float64)
    gx, gy = torch.meshgrid(lin, lin, indexing="ij")
    col_x = gx.reshape(-1)  # [N_col]
    col_y = gy.reshape(-1)  # [N_col]

    # Rotate sensor patch by rot_deg to test SO(2) invariance
    th = math.radians(rot_deg)
    ct, st = math.cos(th), math.sin(th)
    ex0 = torch.tensor(FREEEEG16_COORDS_X, dtype=torch.float64)
    ey0 = torch.tensor(FREEEEG16_COORDS_Y, dtype=torch.float64)
    ex = ex0 * ct - ey0 * st
    ey = ex0 * st + ey0 * ct
    rx = REF_16_X * ct - REF_16_Y * st
    ry = REF_16_X * st + REF_16_Y * ct

    z2 = skull_depth_mm ** 2
    d2_el = (ex[:, None] - col_x[None, :]) ** 2 + (ey[:, None] - col_y[None, :]) ** 2 + z2
    d2_ref = (rx - col_x) ** 2 + (ry - col_y) ** 2 + z2

    # Local-referenced Lead Field [16, N_col]
    L_el = skull_depth_mm * torch.pow(d2_el, -1.5)
    L_ref = skull_depth_mm * torch.pow(d2_ref, -1.5)
    L_16xN = L_el - L_ref[None, :]
    # Normalize gain so 1 uV column sheet yields realistic ~30 uV scalp EEG
    L_16xN = L_16xN * (30.0 / (L_16xN.abs().sum(dim=1).mean() + 1e-12))
    return L_16xN.to(torch.float32), col_x.to(torch.float32), col_y.to(torch.float32)


def simulate_cortical_sheet_eeg(
    L_16xN: torch.Tensor,
    col_x: torch.Tensor,
    col_y: torch.Tensor,
    mode: str = "planar",
    n_samples: int = 750,
    fs: float = 250.0,
) -> torch.Tensor:
    """
    Generates 3 seconds of 400-column cortical sheet activity projected through L_16xN:
    - mode='planar': Counter-propagating Beta (20 Hz, -x) and Fast-Gamma (72 Hz, +x)
      planar traveling waves (Luo & Ester, 2025; Hawkins TBT 2.0).
    - mode='spiral': Rotating spiral vortex in Gamma around the disk center (0, 0).
    """
    t = torch.arange(n_samples, dtype=torch.float32) / fs  # [T]
    ang = torch.atan2(col_y, col_x)                        # [N_col]
    rad = torch.sqrt(col_x * col_x + col_y * col_y + 1e-4) # [N_col]

    # Shared slow Delta (2.1 Hz) & Theta (5.4 Hz) carriers
    dl = 0.8 * torch.sin(2.0 * math.pi * 2.1 * t[:, None] + 0.04 * col_x[None, :])
    th = 0.7 * torch.sin(2.0 * math.pi * 5.4 * t[:, None] + 0.05 * col_y[None, :])

    if mode == "planar":
        # Top-down Beta traveling in -x, Bottom-up Fast-Gamma traveling in +x (anti-parallel -> cos_bg ~ -1)
        beta = 1.0 * torch.sin(2.0 * math.pi * 20.0 * t[:, None] - 0.16 * col_x[None, :])
        gam  = 1.2 * torch.sin(2.0 * math.pi * 72.0 * t[:, None] + 0.18 * col_x[None, :])
    else:
        # Spiral vortex wave in Gamma (phase winds 2*pi around the disk!) + radial Beta
        beta = 1.0 * torch.sin(2.0 * math.pi * 20.0 * t[:, None] - 0.12 * rad[None, :])
        gam  = 1.2 * torch.sin(2.0 * math.pi * 72.0 * t[:, None] + ang[None, :] + 0.08 * rad[None, :])

    sheet_TxN = dl + th + beta + gam
    eeg_Tx16 = torch.mm(sheet_TxN, L_16xN.T)
    # Add realistic pink/white sensor noise (1.5 uV)
    eeg_Tx16 = eeg_Tx16 + torch.randn_like(eeg_Tx16) * 1.5
    return eeg_Tx16


def main():
    torch.manual_seed(42)
    L0, col_x, col_y = build_freeeeg16_lead_field(skull_depth_mm=12.0, rot_deg=0.0)
    L73, _, _ = build_freeeeg16_lead_field(skull_depth_mm=12.0, rot_deg=73.0)

    # 1. Exact SVD Effective Spatial Rank of the 26-mm FreeEEG16-alpha2 patch
    s_vals = torch.linalg.svdvals(L0)
    var_frac = (s_vals ** 2) / (s_vals ** 2).sum()
    cum_var = torch.cumsum(var_frac, dim=0)
    eff_rank_99 = int((cum_var < 0.99).sum().item()) + 1
    eff_rank_999 = int((cum_var < 0.999).sum().item()) + 1

    print("=" * 84)
    print("1. BIOPHYSICAL SVD RANK OF 26-MM FreeEEG16-alpha2 (16 pins + local REF, z=12 mm)")
    print(f"   Singular values (top 10): {[round(v, 3) for v in s_vals[:10].tolist()]}")
    print(f"   Modes capturing 99.0% of variance: {eff_rank_99} / 16  |  99.9%: {eff_rank_999} / 16")
    print("=" * 84)

    U_hodge, _ = _build_hodge_26mm_basis()
    U_grad = U_hodge[0:15]    # 15 exact gradient modes
    U_curl = U_hodge[15:120]  # 105 co-exact curl/spiral modes

    for label, L_mat, mode in [
        ("Planar Wave (0 deg PCB)",  L0,  "planar"),
        ("Planar Wave (+73 deg PCB)", L73, "planar"),
        ("Spiral Vortex (0 deg PCB)", L0,  "spiral"),
    ]:
        core = CanonicalJEPAWMCore(eeg_fs=250.0, device="cpu")
        eeg = simulate_cortical_sheet_eeg(L_mat, col_x, col_y, mode=mode, n_samples=750)
        for n in range(eeg.shape[0]):
            core.step_single_gpu(eeg[n])

        c_gam = core.C_bands_6x120[4]  # Fast Gamma 120-dipole ciPLV
        e_grad = float((torch.mv(U_grad, c_gam) ** 2).sum().item())
        e_curl = float((torch.mv(U_curl, c_gam) ** 2).sum().item())
        grad_ratio = e_grad / (e_grad + e_curl + 1e-8)
        curl_ratio = e_curl / (e_grad + e_curl + 1e-8)
        print(
            f"2. [{label:26s}] "
            f"cos(W_beta, W_gamma)={core.wave_rel_cos_bg.item():+.3f} | "
            f"Hodge Grad={grad_ratio*100:5.1f}%  Curl/Loop={curl_ratio*100:5.1f}% | "
            f"Gamma Curl={core.wave_curl_6[4].item():+.4f}"
        )
    print("=" * 84)


if __name__ == "__main__":
    main()

```

# neuro_noise_basis.py
```neuro_noise_basis.py
#!/usr/bin/env python3
"""32-Band Orthonormal Spectral Noise Basis & Spherical Stochasticity-to-WM Replacer (100% GPU)."""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_geometry import NUM_PAIRS, sblend_norm_preserving

NOISE_RING_LEN = 16384  # 341 ms seamless periodic FFT ring at 48 kHz (0 loop clicks!)
NUM_NOISE_BANDS = 32    # 32 disjoint log-spaced spectral noise strips (2.4..16.5 kHz)
RNG_TABLE_LEN = 4096


class SpectralStochasticBasisGPU(nn.Module):
    """
    Replaces 100% of PRNG stochasticity (hi-hat/riser broadband texture, Gumbel note
    improvisation, analog micro-drift & psy-zap grain) gradiently with whitened 120-D
    Working Memory embeddings via norm-preserving spherical blending!
    - stochastic = 1.0 -> 100% studio PRNG Gaussian/Gumbel stochasticity
    - stochastic = 0.0 -> 0% PRNG anywhere; 100% deterministic 120-D Working Memory!
    """

    def __init__(self, U_120x120: torch.Tensor, audio_fs: int = 48000, block_size: int = 64, device=None):
        super().__init__()
        self.device = device or U_120x120.device
        self.audio_fs = int(audio_fs)
        self.block_size = int(block_size)

        # 1. Build 32 strictly disjoint, mathematically orthogonal spectral noise strips (2.4..16.5 kHz)
        gen = torch.Generator().manual_seed(909303)
        raw = torch.randn(NUM_NOISE_BANDS, NOISE_RING_LEN, generator=gen, dtype=torch.float32)
        X = torch.fft.rfft(raw, dim=-1)
        freqs = torch.fft.rfftfreq(NOISE_RING_LEN, d=1.0 / float(self.audio_fs))
        f_hi = min(16500.0, float(self.audio_fs) * 0.45)
        edges = torch.logspace(math.log10(2400.0), math.log10(f_hi), NUM_NOISE_BANDS + 1)
        for b in range(NUM_NOISE_BANDS):
            mask = ((freqs >= edges[b]) & (freqs < edges[b + 1])).to(torch.float32)
            X[b] = X[b] * mask
        bands = torch.fft.irfft(X, n=NOISE_RING_LEN, dim=-1)
        bands = bands / (bands.std(dim=-1, keepdim=True) + 1e-6) * 0.38
        self.register_buffer("noise_bands_32xL", bands.to(self.device).contiguous())

        # 2. Orthonormal 120-D -> 32-D projection from Hodge Curl + Gamma/Ripple space
        # Rows 15..110 (32 evenly spaced orthogonal Hodge Curl/Ripple modes -> 32 spectral strips!)
        idx_32 = torch.linspace(15, 118, NUM_NOISE_BANDS).round().to(torch.long)
        P_32x120 = U_120x120.index_select(0, idx_32.to(U_120x120.device)).contiguous()
        self.register_buffer("P_32x120", P_32x120)

        # Orthonormal stereo L/R sign pattern across the 32 strips (wide studio hats & risers!)
        pan_32 = torch.linspace(-0.75, 0.75, NUM_NOISE_BANDS, device=self.device) * ((-1.0) ** torch.arange(NUM_NOISE_BANDS, device=self.device))
        self.register_buffer("strip_pan_32", pan_32)

        # 3. Deterministic CUDAGraph-safe PRNG tables (used ONLY when stochastic > 0.0!)
        gen_r = torch.Generator().manual_seed(138138)
        g32 = torch.randn(RNG_TABLE_LEN, NUM_NOISE_BANDS, generator=gen_r, dtype=torch.float32)
        g32 = g32 * torch.rsqrt((g32 * g32).sum(dim=-1, keepdim=True) + 1e-8)
        u8 = torch.empty(RNG_TABLE_LEN, 8, dtype=torch.float32).uniform_(1e-5, 1.0 - 1e-5, generator=gen_r)
        gumbel_8 = -torch.log(-torch.log(u8))
        gumbel_8 = (gumbel_8 - gumbel_8.mean(dim=-1, keepdim=True)) / (gumbel_8.std(dim=-1, keepdim=True) + 1e-6)
        drift_8 = torch.randn(RNG_TABLE_LEN, 8, generator=gen_r, dtype=torch.float32)

        self.register_buffer("prng_spec_32", g32.to(self.device).contiguous())
        self.register_buffer("prng_gumbel_8", gumbel_8.to(self.device).contiguous())
        self.register_buffer("prng_drift_8", drift_8.to(self.device).contiguous())

        self.register_buffer("noise_ptr", torch.zeros((), dtype=torch.long, device=self.device))
        self.register_buffer("rng_step_ptr", torch.zeros((), dtype=torch.long, device=self.device))
        self.register_buffer("t_idx_0_N", torch.arange(self.block_size, dtype=torch.long, device=self.device))
        self.register_buffer("smooth_prng_drift_8", torch.zeros(8, device=self.device))
        self.register_buffer("smooth_spec_w_32", torch.full((NUM_NOISE_BANDS,), 1.0 / math.sqrt(NUM_NOISE_BANDS), device=self.device))
        self.to(self.device)

    @torch.no_grad()
    def sample_step_and_synthesize_noise_gpu(
        self,
        wm_highfreq_120: torch.Tensor,
        wm_syll_g8: torch.Tensor,
        wm_curl_s8: torch.Tensor,
        is_new_step: torch.Tensor,
        stochastic_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          - noise_L_N, noise_R_N: [N] stereo silky 2.4..16.5 kHz broadband texture
            (100% PRNG noise at stochastic=1.0 <-> 100% deterministic 120-D WM at stochastic=0.0!)
          - note_drive_8: [8] blended Gumbel vs WM note-selection vector
          - micro_drift_8: [8] blended analog micro-drift vs WM Curl modulation
        """
        s = stochastic_t.clamp(0.0, 1.0)
        # Advance PRNG table index cleanly on 16th-note step boundaries
        self.rng_step_ptr.copy_((self.rng_step_ptr + is_new_step.to(torch.long)).remainder(RNG_TABLE_LEN))
        idx_1 = self.rng_step_ptr.view(1)

        # A. 32-Band Spectral Noise Weights: Whitened 120-D WM (s=0) <-> Unit Gaussian (s=1)
        wm_32 = torch.mv(self.P_32x120, wm_highfreq_120)
        wm_32 = wm_32 - wm_32.mean() * 0.5
        wm_32_u = wm_32 * torch.rsqrt((wm_32 * wm_32).sum() + 1e-8)
        prng_32_u = self.prng_spec_32.index_select(0, idx_1).squeeze(0)
        # Norm-preserving spherical blend -> ALWAYS exact unit energy across 32 bands!
        w_32_targ = sblend_norm_preserving(wm_32_u, prng_32_u, s)
        self.smooth_spec_w_32.lerp_(w_32_targ, 0.20)

        # Pull N samples from the 32 disjoint spectral strips & mix to Stereo L/R!
        n_idx = (self.noise_ptr + self.t_idx_0_N).remainder(NOISE_RING_LEN)
        self.noise_ptr.copy_((self.noise_ptr + self.block_size).remainder(NOISE_RING_LEN))
        slice_32xN = self.noise_bands_32xL.index_select(1, n_idx)  # [32, N]

        w_l = self.smooth_spec_w_32 * (0.5 * (1.0 - self.strip_pan_32))
        w_r = self.smooth_spec_w_32 * (0.5 * (1.0 + self.strip_pan_32))
        noise_L_N = torch.mv(slice_32xN.T, w_l) * 2.2
        noise_R_N = torch.mv(slice_32xN.T, w_r) * 2.2

        # B. 8-Degree Note Improvisation Carrier: Deterministic WM (s=0) <-> Gumbel PRNG (s=1)
        wm_g8_n = (wm_syll_g8 - wm_syll_g8.mean()) / (wm_syll_g8.std(unbiased=False) + 1e-5)
        gumb_8 = self.prng_gumbel_8.index_select(0, idx_1).squeeze(0)
        note_drive_8 = sblend_norm_preserving(wm_g8_n, gumb_8, s)

        # C. 8-Channel Smooth Analog Micro-Drift: WM Curl (s=0) <-> Smooth OU PRNG (s=1)
        self.smooth_prng_drift_8.lerp_(self.prng_drift_8.index_select(0, idx_1).squeeze(0), 0.015)
        wm_c8_n = wm_curl_s8 / (torch.sqrt((wm_curl_s8 * wm_curl_s8).mean() + 1e-6) + 1e-4)
        micro_drift_8 = sblend_norm_preserving(wm_c8_n, self.smooth_prng_drift_8, s)

        return noise_L_N, noise_R_N, note_drive_8, micro_drift_8

```

# neuro_style_priors.py
```neuro_style_priors.py
#!/usr/bin/env python3
"""
===================================================================================
neuro_style_priors.py — 7-Octave Modal Matrices & 32-Step Rhythmic Style Priors
===================================================================================
Stable helper module: precomputes exact closed-form block-Toeplitz 7-octave modal
resonator matrices (50 Hz .. 6400 Hz) and 32-step (G=4 beats x L=8 substeps)
metric priors for style-assisted brain pattern synthesis.
===================================================================================
"""

from __future__ import annotations
import math
import torch

from neuro_wm_core_universal import NUM_PAIRS


def build_7octave_modal_matrices(audio_fs: int, block_size: int) -> dict[str, torch.Tensor]:
    """
    Precomputes exact closed-form block-Toeplitz IIR matrices for M=120 modes
    across 7 octaves (50 Hz .. 6400 Hz -> 17.143 bins/octave, 10 bins = 5th).
    """
    N = int(block_size)
    M = int(NUM_PAIRS)
    freqs = 50.0 * (2.0 ** (torch.arange(M, dtype=torch.float32) * (7.0 / float(M))))
    bw_hz = freqs * 0.038 + 4.5
    r_m = torch.exp(-math.pi * bw_hz / float(audio_fs)).clamp(0.50, 0.9993)
    w_m = 2.0 * math.pi * freqs / float(audio_fs)
    g_in = (1.0 - r_m) * 0.72

    n_idx = torch.arange(N, dtype=torch.float32)
    diff = n_idx[:, None] - n_idx[None, :]
    mask = (diff >= 0).to(torch.float32)
    d_pos = diff.clamp(min=0.0)

    pow_r = (r_m[:, None, None] ** d_pos[None, :, :]) * mask[None, :, :]
    ang = w_m[:, None, None] * d_pos[None, :, :]
    L_re = (pow_r * torch.cos(ang) * g_in[:, None, None]).reshape(M * N, N).contiguous()
    L_im = (pow_r * torch.sin(ang) * g_in[:, None, None]).reshape(M * N, N).contiguous()

    n_p1 = torch.arange(1, N + 1, dtype=torch.float32)
    a_pow = r_m[:, None] ** n_p1[None, :]
    a_ang = w_m[:, None] * n_p1[None, :]
    A_re = (a_pow * torch.cos(a_ang)).contiguous()
    A_im = (a_pow * torch.sin(a_ang)).contiguous()

    return {
        "freqs_120": freqs,
        "w_modes_120": w_m,
        "L_re": L_re,
        "L_im": L_im,
        "A_re": A_re,
        "A_im": A_im,
    }


def make_style_priors_flat32(style: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns flattened 32-step (G=4 beats x L=8 substeps) rhythmic priors:
    (prior_kick_32, prior_bass_32, prior_snare_32), 100% compatible with 1D index_select.
    """
    st = style.lower()
    k = torch.zeros(4, 8, dtype=torch.float32)
    b = torch.zeros(4, 8, dtype=torch.float32)
    s = torch.zeros(4, 8, dtype=torch.float32)

    if st in ("psytrance", "forest", "goa"):
        k[:, 0] = 1.0                                    # 4-on-the-floor kick anchor
        b[:, 2] = 0.95; b[:, 4] = 0.90; b[:, 6] = 1.00   # K - B - B - B 16th rolling bass
        if st == "forest":
            b[1, 7] = 0.65; b[3, 5] = 0.75; b[3, 7] = 0.80  # Forest 32nd-note organic gallops
        elif st == "goa":
            b[:, 3] = 0.60; b[:, 7] = 0.70                  # Goa 32nd-note arpeggio bounce
        s[1, 0] = 0.65; s[3, 0] = 0.80
    elif st == "techno":
        k[:, 0] = 1.0; k[3, 6] = 0.45
        b[:, 2] = 0.75; b[:, 4] = 1.00; b[:, 6] = 0.75
        s[1, 0] = 0.85; s[3, 0] = 0.90; s[:, 4] = 0.50
    elif st == "breakbeat":
        k[0, 0] = 1.0; k[1, 5] = 0.90; k[2, 2] = 0.85; k[3, 6] = 0.65
        b[0, 3] = 0.95; b[1, 2] = 0.85; b[2, 5] = 1.00; b[3, 3] = 0.90
        s[1, 0] = 1.00; s[3, 0] = 1.00; s[2, 7] = 0.65
    elif st == "idm":
        k[0, 0] = 1.0; k[1, 3] = 0.85; k[2, 6] = 0.90; k[3, 1] = 0.75
        b[0, 2] = 0.85; b[0, 5] = 0.90; b[1, 7] = 1.00; b[2, 3] = 0.85; b[3, 5] = 0.95
        s[1, 0] = 0.90; s[2, 4] = 0.80; s[3, 2] = 0.95
    else:  # "freeform" — minimal anchor, 100% brain-sculpted bar
        k[0, 0] = 0.45
        b[:, 4] = 0.35

    return k.reshape(32).contiguous(), b.reshape(32).contiguous(), s.reshape(32).contiguous()

```

# README_talker.md
```README_talker.md
# 🎙️ NeuroTalker & Cortical Wave-Field GPU — From 360° Pure-Phase Maze Control to Continuous Vocal-Tract & Speech Working Memory

### 100% GPU-Locked (`CUDAGraph` + Zero-Copy CUDA–OpenGL 3.3 Core GLSL PBO) Biophysical Working Memory & Voice-Continuum Suite for `FreeEEG16-alpha2` (Scalable `1×16 ch` → `8×16 = 128-ch uHD-EEG` Source-Space Arrays): `ThousandBrainsWMCore` + 5-Level Co-Rotating 2D Complex Cortical Wave-Field Heterarchy (`5 × 32×32 = 5,120` Laminar Columns) + `4,096`-Column Lead-Field Self-Neurofeedback + Orthogonal Virtual Thalamus (`144→24` Leaky RLS + True Corollary Discharge `F_CD`) + 360° Continuous Vocal-Continuum Maze (`neuro_voice_maze.py`)

[![PyTorch](https://img.shields.io/badge/PyTorch-CUDAGraph_%7C_Triton_%7C_BF16_%7C_CUDA--GL_PBO-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![Sensor](https://img.shields.io/badge/Sensor-FreeEEG16--alpha2_(16CH_26mm_→_8×16_128CH_uHD--EEG)-00b4d8.svg)](#2-sensor-biophysics-from-1-patch-4000-macrocolumns-to-8-boards-128-ch-inverse-problem)
[![Zero Hardcode](https://img.shields.io/badge/Stream-Zero_Stages_%7C_Zero_Labels_%7C_Zero_Silence_Hardcode-2ee6a6.svg)](#4-5-level-cortical-wave-field-working-memory--zero-tag-self-neurofeedback)
[![DOI:10.48550/arXiv.2507.05888](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2507.05888-red.svg)](https://doi.org/10.48550/arXiv.2507.05888)
[![DOI:10.1016/j.neuron.2018.09.023](https://img.shields.io/badge/DOI-10.1016%2Fj.neuron.2018.09.023-purple.svg)](https://doi.org/10.1016/j.neuron.2018.09.023)
[![DOI:10.1088/1741-2552/aacfe4](https://img.shields.io/badge/DOI-10.1088%2F1741--2552%2Faacfe4-yellow.svg)](https://doi.org/10.1088/1741-2552/aacfe4)
[![DOI:10.1016/j.neuroimage.2025.121437](https://img.shields.io/badge/DOI-10.1016%2Fj.neuroimage.2025.121437-ff6b6b.svg)](https://doi.org/10.1016/j.neuroimage.2025.121437)
[![DOI:10.1016/j.neuroimage.2025.121268](https://img.shields.io/badge/DOI-10.1016%2Fj.neuroimage.2025.121268-blue.svg)](https://doi.org/10.1016/j.neuroimage.2025.121268)
[![DOI:10.1016/j.cell.2025.06.015](https://img.shields.io/badge/DOI-10.1016%2Fj.cell.2025.06.015-brightgreen.svg)](https://doi.org/10.1016/j.cell.2025.06.015)
[![DOI:10.1038/s42256-024-00824-8](https://img.shields.io/badge/DOI-10.1038%2Fs42256--024--00824--8-teal.svg)](https://doi.org/10.1038/s42256-024-00824-8)
[![DOI:10.1038/s41586-025-09127-3](https://img.shields.io/badge/DOI-10.1038%2Fs41586--025--09127--3-orange.svg)](https://doi.org/10.1038/s41586-025-09127-3)

---

## 📑 Table of Contents
1. [Executive Summary: The Bridge from 360° Spatial Control to Voice & Speech](#1-executive-summary-the-bridge-from-360-spatial-control-to-voice--speech)
2. [Sensor Biophysics: From 1 Patch (~4,000 Macrocolumns) to 8 Boards (128-ch Inverse Problem & PSIICOS)](#2-sensor-biophysics-from-1-patch-4000-macrocolumns-to-8-boards-128-ch-inverse-problem--psiicos)
3. [Biophysical Working Memory Core (`ThousandBrainsWMCore`)](#3-biophysical-working-memory-core-thousandbrainswmcore)
4. [5-Level Cortical Wave-Field Working Memory & Zero-Tag Self-Neurofeedback (`neuro_wave_*`)](#4-5-level-cortical-wave-field-working-memory--zero-tag-self-neurofeedback-neuro_wave_)
5. [360° Continuous Vocal-Continuum Maze (`neuro_voice_maze.py`)](#5-360-continuous-vocal-continuum-maze-neuro_voice_mazepy)
6. [Online VSA Talker, Continuous 4,000-Column Probe & Anti-Fake Verification](#6-online-vsa-talker-continuous-4000-column-probe--anti-fake-verification)
7. [Modular File Architecture & Quick-Start CLI](#7-modular-file-architecture--quick-start-cli)
8. [Complete Scientific Bibliography & Verified DOIs](#8-complete-scientific-bibliography--verified-dois)

---

## 1. Executive Summary: The Bridge from 360° Spatial Control to Voice & Speech

Passive "mind-reading" of unconstrained thoughts from non-invasive scalp EEG faces fundamental signal-to-noise limits, whereas **closed-loop operant co-adaptation** (where the living cortex treats the sensor patch as a direct sensorimotor efferent port with `< 30 ms` feedback) enables reliable, repeatable real-time control — already demonstrated in 360° continuous maze navigation on `FreeEEG16-alpha2`.

This suite bridges **proven 360° pure-phase cortical control** into **continuous vocal-tract / speech synthesis** along three rigorously verified engineering steps:

1. **Zero-Tag Continuous Self-Neurofeedback (`neuro_wave_talker.py`):** A **5-Level Co-Rotating 2D Complex Cortical Wave-Field Heterarchy** (`L0..L4`, `5 × 32×32 = 5,120` laminar columns generating Planar Fronts, Radial Sources/Sinks, and CW/CCW Rotating Spirals) learns raw continuous audio streams (and silence!) with **zero labels, zero stages, and zero silence hardcoding**, projects its own `64×64 = 4,096` macrocolumns through the physical `FreeEEG16` Lead Field into noisy 16-ch µV EEG, and verifies blind 16-ch EEG speech decoding (`SelfR = +0.98`, `BioSpecR = +0.97`, `Acc = 77%`, `MinCls = 63%` across all 6 patterns, collapsing to chance under `[N]` Null-Shuffle).
2. **360° Continuous Vocal-Continuum Maze (`neuro_voice_maze.py`):** Connects proven continuous 360° maze navigation directly to a **liquid 360° vocal-tract continuum** (`O ↔ A ↔ E ↔ I ↔ Y ↔ U ↔ H ↔ SH ↔ O`, with **Silence = Stop** at center `(0, 0)`), rendered 100% on GPU (`CUDAGraph` + Zero-Copy CUDA–OpenGL PBO) — giving the user an immediate visual goal AND unmistakable audible vocal feedback at every degree.
3. **Multi-Board `8 × FreeEEG16` (`128-ch uHD-EEG`) Inverse-Problem Roadmap:** Built for seamless multi-device LSL streaming (`direct_ble_to_lsl.py` + `neuro_heterarchy_core.py`) and direct mathematical alignment with **ultra-low-latency causal state-space tracking (`HarPULL`)**, **leakage-suppressed functional connectivity (`PSIICOS / CD-PSIICOS`)**, and **compact interpretable speech decoding** developed at the Center for Bioelectric Interfaces (HSE / AIRI).

---

## 2. Sensor Biophysics: From 1 Patch (~4,000 Macrocolumns) to 8 Boards (128-ch Inverse Problem & PSIICOS)

* **Ultra-High-Density Spatial Nyquist Regime (*Schreiner et al., 2024* [24]; *Lee et al., 2022* [25]):**
  Standard `10–20` EEG caps (`60–65 mm` spacing) miss mesoscopic cortical wave topography. A single `FreeEEG16-alpha2` board packs `16` active pogo-pins + local `REF (+5.50, 0 mm)` + local `GND (-5.49, 0 mm)` inside a **26-mm circle** (`~4–6 mm` pitch, `~530 mm²`), sampling **~4,000 neocortical macrocolumns** (`300–600 µm` diameter each, *Hawkins et al., 2025/2026* [4]).
* **Lead Field Rank & Discrete Hodge Decomposition (`sim_freeeeg16_columns.py` & `neuro_wm_geometry.py`):**
  Through a `12 mm` skull/scalp volume conductor, a single 16-pin local-REF patch captures 99%+ of spatial variance in **~8–15 spatial modes**. Projecting the 120 pairwise pure-phase `ciPLV` dipoles onto the physical **Discrete Hodge Basis (`U_hodge_120x120`)** separates:
  - **15 exact Gradient modes (`U_hodge[0:15]`):** Planar traveling fronts ($\nabla\phi$) and radial Sources/Sinks ($\nabla\cdot\nabla\phi$).
  - **9 large-scale Curl modes (`U_hodge[15:24]`):** Mesoscopic rotating cortical spiral vortices ($\nabla\times\nabla\phi$) that survive skull blur, while discarding 96 skull-attenuated noise modes *before* any normalization.
* **Connection to `ciPLV`, `PSIICOS / CD-PSIICOS`, and `8 × 16 = 128-ch` Inverse Source Reconstruction:**
  - Every narrowband analytic state is projected strictly onto the unit circle ($P_{f,c}(t) = z_{f,c}(t)/|z_{f,c}(t)|$), and pairwise couplings are computed via **corrected imaginary PLV (`ciPLV`, *Bruña et al., 2018* [1])**:
    $$\text{ciPLV}_{b,ij}(t) = \frac{\Im\{\psi_{b,ij}(t)\}}{\sqrt{1 - \Re\{\psi_{b,ij}(t)\}^2 + \epsilon_{\text{reg}}}} \in [-1, 1]$$
    Zero-lag volume conduction and cranial EMG ($\Delta\phi = 0 \implies \Im\{\psi\} = 0$) cancel identically on every sample.
  - As shown analytically in **Ossadtchi et al. (2018, 2023) [21, 22]** and **Kleeva & Ossadtchi (2025, CD-PSIICOS) [23]**, imaginary cross-spectral components are immune to spatial leakage, while combining **8 synchronized `FreeEEG16-alpha2` boards (`128 channels`)** over a single functional area (e.g. left perisylvian `STG / vSMC / IFG / SMG`) enables full **source-space inverse reconstruction** and **CD-PSIICOS** projection to recover *both* lagged traveling waves and true zero-lag functional networks.
* **Causal Ultra-Low-Latency Tracking Parity (`HarPULL` — *Makarova, Fedosov, Nekrasova & Ossadtchi, 2025* [19]; *Semenkov et al., 2023* [20]):**
  All signal processing is 100% causal (2-pole constant-cycle resonators + causal 50/100/150 Hz IIR notches, zero non-causal lookahead, `~200 µs` GPU step in `CUDAGraph`), compatible with colored `1/f` steady-state Kalman phase tracking on hardware DSP/FPGA.

---

## 3. Biophysical Working Memory Core (`ThousandBrainsWMCore`)

`neuro_wm_core_universal.py` models the ~4,000 macrocolumns beneath each 26-mm patch by synthesizing the core neurophysiological mechanisms of Working Memory:

1. **Hawkins Thousand Brains Theory 2.0 (*Hawkins, Leadholm & Clay, 2025/2026* [4]):**
   - `L6a` allocentric phase reference frame (16 Theta slots addressed by true cortical phase $\phi_\theta(t)$ via von-Mises kernel) $\odot$ `L4` feature binding $\to$ `L3` Object ID temporal pooling (`L3_object_120`).
   - `L6b` / Virtual Thalamus orientation alignment (`Q_bio ∈ O(24)`) transforming egocentric sensor patch orientation into an allocentric cortical coordinate frame.
2. **Miller Working Memory 2.0 (*Miller, Lundqvist & Bastos, 2018* [3]; *Han et al., 2026* [11]):**
   - Sparse superficial (`L2/3`) Gamma/Ripple bursts refresh short-term **synaptic calcium traces ($\tau_{\text{WM}} \approx 240\text{–}350\text{ ms}$)**, gated by reciprocal deep-layer (`L5/6`) Alpha/Beta (`10–30 Hz`) executive inhibition (`wm_write_gate` / `wm_clear_gate`).
3. **Bieri Slow vs. Fast Gamma Routing (*Bieri, Bobbitt & Colgin, 2014* [14]):**
   - **Fast Gamma (`58–94 Hz`, Band 4):** bottom-up / current sensory encoding across full Theta precession.
   - **Slow Gamma (`31–55 Hz`, Band 3):** prospective memory retrieval restricted to late Theta phases.
4. **Dickey 89.5 Hz Cortical Co-Ripples (*Dickey, Verzhbinsky, Halgren et al., 2022* [15]):**
   - Adaptive Z-score detector centered at `89.5 Hz` (`~66 ms` waking ripple duration) gating distributed coincidence binding (`coripple_89hz_gate`).
5. **Orthogonal-Rotational Subspaces & 2-D Sequence Geometry (*Chen et al., 2024* [12]; *Yang & Yu, 2026* [13]; *Fan, Ding & Luo, 2024* [9]; *Ding et al., 2016* [16]; *Gao & Voytek, 2020* [17]; *Capilla et al., 2022* [18]):**
   - Incoming sensory items rotate across near-orthogonal rank subspaces (`Sensory`, `Memory-1`, `Memory-2`, `Memory-3`) and factorize into 2-D hierarchical geometry (`Local-Global Angle LGA ≈ 90°`), respecting regional natural frequencies (`STG` ~9.8 Hz Tau, `vSMC` ~22 Hz Beta, `ACC/SFG` ~5.5 Hz Theta) and dynamic cortical timescales $\tau$.

---

## 4. 5-Level Cortical Wave-Field Working Memory & Zero-Tag Self-Neurofeedback (`neuro_wave_*`)

Human intracranial recordings (*Bhattacharya & Miller, 2022* [29]; *Xu & Gong, 2023* [30]; *Luo & Ester, 2025* [10]; *Das & Jacobs, 2026*) reveal that cortical population activity organizes into **4 canonical 2D wave motifs** — **Planar Fronts**, **Radial Sources**, **Radial Sinks**, and **CW/CCW Rotating Spirals** — transitioning from fast sensory Sources/Fronts in lower areas (`A1/STG`) to long-lived Rotating Spirals in higher association/prefrontal areas (`SMG/IFG/PFC`).

`neuro_wave_cortex.py`, `neuro_wave_thalamus.py`, and `neuro_wave_talker.py` implement a neural architecture **of the exact same spatiotemporal wave nature as human cortex**:

```
  Raw Continuous Audio y(t) (WAV / espeak-ng TTS / Live Mic — ZERO tags, ZERO silence hardcoding!)
       │
       ▼
  [SelfOrganizingSTFTField (L0 Surface, 32 Phase-Coherent STFT Attractors)]
       • Exact 1-winner template tracking + Attract-Similar / Repel-Dissimilar on S^23
       • Unsupervised L6a temporal transitions T_trans + Hawkins L3 calcium evidence + Top-2 kWTA
       ▼
  [HeterarchicalCorticalWaveFieldGPU — 5 Co-Rotating 2D Complex CGL Wave Sheets (5 × 32×32 = 5,120 cols)]
       L0 (11 ms, Sources/Fronts)  <->  L1 (120 ms, Syllables)  <->  L2 (500 ms, Boundary Spirals)
       <->  L3 (2.0 s, PFC Rotating Spirals)  <->  L4 (7.5 s, Slow Singularity Drift)
       • 12 orthonormal 2D complex wave motifs (6 Planar + 2 Source/Sink + 4 CW/CCW Spirals = 24D)
       • Top-Down predictions p↓ & Bottom-Up anomalies a↑ via 100% local Lyapunov-stable NLMS (0 backprop!)
       ▲
       │  [VirtualThalamusCoAdapter]
       │  • True Corollary Discharge F_CD (24 -> 144): cancels speaker echo (~138 ms) from live EEG
       │  • 41-lag Orthogonal Procrustes Q_bio[0..4] in O(24) + Automatic 5-level cortical docking
       │  • Peak-Lag (+/-10 ms) 144 -> 24 Leaky Online RLS (decorrelates rare short sounds without labels!)
       ▲
  [ScalpHodgeWaveFrontend: 144 Physical Skull-Penetrating Modes (15 Grad + 9 Curl × 6 Bands)]
       ▲
  [ThousandBrainsWMCore (ciPLV)] ◄── 16-ch µV EEG (Live FreeEEG16 LSL OR Patch4096LeadFieldEEG!)
```

* **Single Eternal Continuous Stream (Zero Stages / Zero Timers):** Identical equations run from `t = 0.000 s` forever; `w_bio` opens naturally as cross-covariance `align_strength` rises.
* **Verified End-to-End Biophysical Results (`RTX 3060`, `< 200 µs/hop`, `1/f` + `50/100/150 Hz` + EMG + 12-mm skull blur):**
  - Unsupervised self-voice reproduction: **`SelfR = +0.97..+0.98`**, **`ReproMSE = 0.001..0.008`** (razor-sharp silences and articulation with zero silence thresholds).
  - Blind 16-ch microvolt EEG decoding: **`BioSpecR = +0.97`**, **`Acc = 77%`**, **`MinCls = 63%`** across all 6 patterns (including rare 320-ms fricative `Ш`), dropping immediately to chance under `[N]` (`Null-Shuffle`).
  - Automatic saving to `session_out/`: `wave_cortex_5L.pt` + `01_input_target.wav`, `02_cortex_self.wav`, and `03_eeg_decoded.wav`.

---

## 5. 360° Continuous Vocal-Continuum Maze (`neuro_voice_maze.py`)

To give real-time cortical voice control an unmistakable visual goal AND preserve a **true continuous acoustic space (zero binary snapping!)**, `neuro_voice_maze.py` maps the full continuous 360° disk of a `13×13` wall-collision maze onto a **liquid 360° Vocal-Tract Continuum** (*Chen, Wang & Flinker, 2024* [27]):

* **Angle $\theta \in [0^\circ, 360^\circ)$:** Continuously morphs vocal-tract formants, fundamental frequency, and voicing (`O ↔ A ↔ E ↔ I ↔ Y ↔ U ↔ H ↔ SH ↔ O`) at every degree — smooth single-voice glides on every diagonal!
* **Radius $r \in [0, 1]$:** Continuously controls both **avatar movement speed** (amplified by synaptic `persistence`) and **vocal presence** (`r = 0` at center = natural Silence & Stop!).
* **100% GPU Execution:** Prebuilt 16-maze bank + `52×52` bilinear continuous BFS vector fields + 3-substep wall collision + 5-level Wave Cortex + 4,096-col Lead Field EEG + `128×128` `GL_R32F` texture pack execute inside **ONE locked `CUDAGraph` (`~200 µs`)** and render at **60 FPS** in a single GLSL 330 Core shader via `cuMemcpyDtoDAsync_v2` (including `[F3]` World-Fixed ↔ Egocentric Rotating camera, 360° Color Vocal-Continuum Wheel, 5 live `32×32` wave sheets, and dual live spectrograms).

---

## 6. Online VSA Talker, Continuous 4,000-Column Probe & Anti-Fake Verification

* **`neuro_wm_online_talker.py` & `neuro_talker_vis.py`:** BF16 `ThousandBrainsWMNet` + 64-slot VSA Associative Item Memory (*Kleyko et al., 2022* [32]), PU-Router (`OVERT / COVERT / IDLE`, *Kunz et al., 2025* [28]), binaural Corollary Discharge (*Khalilian-Gourtani et al., 2024* [33]), and 100% GPU GLSL 5-panel Cortex Studio.
* **`neuro_wm_probe.py`:** Zero-pause real-time continuous 4,000-column & binaural (`67% Contralateral R-Ear / 33% Ipsilateral L-Ear Echo`) causal prequential RLS probe with 50× circular-shift permutation null testing.
* **Built-In Scientific Integrity Test (`[N]` Null-Shuffle):** Available live in every engine — randomly permutes the 120 EEG dipoles while preserving 100% of marginal signal power, amplitude, and EMG. Authentic pure-phase cortical decoding collapses immediately to chance, ruling out amplitude/EMG artifacts or data leakage.

---

## 7. Modular File Architecture & Quick-Start CLI

| File | Role |
| :--- | :--- |
| **`neuro_wm_core_universal.py` & `neuro_wm_geometry.py`** | `ThousandBrainsWMCore`, exact 26-mm `FreeEEG16-alpha2` geometry, Discrete Hodge $O(120)$ basis, 7-band `ciPLV` (`1.1–180 Hz`), 1-bit Sign-Matrix `ciPLV`, Fan (2024) RDM bank. |
| **`neuro_wave_cortex.py`** | 5-Level Co-Rotating 2D Complex CGL Wave-Field Heterarchy (`5 × 32×32`), `ScalpHodgeWaveFrontend` (`144` Hodge modes), `SelfOrganizingSTFTField` (`L6a` `T_trans` + `L3` evidence). |
| **`neuro_wave_thalamus.py`** | `Patch4096LeadFieldEEG` (`64×64 = 4,096` macrocolumns → 16-ch µV EEG) & `VirtualThalamusCoAdapter` (Corollary Discharge `F_CD`, 41-lag `Q_bio[0..4]`, `144→24` Peak-Lag Leaky RLS). |
| **`neuro_wave_talker.py`** | Single-stream continuous self-training & live LSL voice engine (`--audio-file`, `--tts-words`, `--use-mic`) with auto-saving of model + 3 WAVs (`01_input_target`, `02_cortex_self`, `03_eeg_decoded`). |
| **`neuro_voice_maze.py`** | 100% GPU `CUDAGraph` + Zero-Copy CUDA–OpenGL GLSL **360° Continuous Vocal-Continuum Maze** (`World-Fixed` & `[F3]` Rotating Camera, 360° Vocal Disk, 5 Wave Sheets, Live Spectrograms). |
| **`neuro_wm_online_talker.py`, `neuro_wm_probe.py`, `neuro_talker_*.py`** | BF16 VSA Talker, zero-pause continuous binaural RLS probe, and 5-panel GLSL Cortex Studio (`neuro_talker_vis.py`). |
| **`direct_ble_to_lsl.py` & `sim_freeeeg16_columns.py`** | Multi-device verified `ADS131M08` BLE-to-LSL bridge (scalable to `8 × 16 = 128-ch`) & biophysical 26-mm SVD/Hodge/$SO(2)$ audit. |

```bash
# 1. (With FreeEEG16 hardware, 1..8 boards) Verified ADS131M08 BLE-to-LSL Bridge:
python3 direct_ble_to_lsl.py --gain 32

# 2. 100% GPU 360° Continuous Vocal-Continuum Maze (4,096-col Sim OR Live FreeEEG16):
python3 neuro_voice_maze.py --mode self-train --fresh
python3 neuro_voice_maze.py --mode live
# Keys: [F3] World/Rotating Cam | [F4] New Maze | [F5] Path | [N] Null-Shuffle | [M] Mute Guide | [F] Freeze Q | [S] Save

# 3. Zero-Stage 5-Level Cortical Wave-Field Self-Neurofeedback (auto-saves model + 3 WAVs to session_out/):
python3 neuro_wave_talker.py --mode self-train --fresh --duration 35
python3 neuro_wave_talker.py --mode self-train --fresh --tts-words "да, нет, мама, вода" --duration 40
python3 neuro_wave_talker.py --mode self-train --fresh --audio-file my_voice.wav --duration 40
python3 neuro_wave_talker.py --mode live               # loads session_out/wave_cortex_5L.pt

# 4. Zero-Pause Continuous 4,000-Column Binaural Probe & 26-mm Forward-Model Audit:
python3 neuro_wm_probe.py --duration 45
python3 sim_freeeeg16_columns.py
```

---

## 8. Complete Scientific Bibliography & Verified DOIs

1. **Bruña, R., Maestú, F., & Pereda, E. (2018).** *Phase Locking Value revisited: teaching new tricks to an old dog.* J. Neural Eng., 15(5), 056011. https://doi.org/10.1088/1741-2552/aacfe4
2. **Lisman, J. E., & Jensen, O. (2013).** *The θ–γ neural code.* Neuron, 77(6), 1002–1016. https://doi.org/10.1016/j.neuron.2013.03.007
3. **Miller, E. K., Lundqvist, M., & Bastos, A. M. (2018).** *Working Memory 2.0.* Neuron, 100(2), 463–475. https://doi.org/10.1016/j.neuron.2018.09.023
4. **Hawkins, J., Leadholm, N., & Clay, V. (2025/2026).** *The Thousand Brains Theory 2.0: An Extension for the Long-Range Connections of the Neocortical Heterarchy.* arXiv:2507.05888v2. https://doi.org/10.48550/arXiv.2507.05888
5. **Hawkins, J., Ahmad, S., & Cui, Y. (2017).** *A theory of how columns in the neocortex enable learning the structure of the world.* Front. Neural Circuits, 11, 81. https://doi.org/10.3389/fncir.2017.00081
6. **Daume, J., Kamiński, J., Rutishauser, U., et al. (2024).** *Control of working memory by phase–amplitude coupling of human hippocampal neurons.* Nature, 629(8011), 393–401. https://doi.org/10.1038/s41586-024-07309-z
7. **Canolty, R. T., et al. (2006).** *High gamma power is phase-locked to theta oscillations in human neocortex.* Science, 313(5793), 1626–1628. https://doi.org/10.1126/science.1128115
8. **Palva, J. M., Monto, S., Kulashekhar, S., & Palva, S. (2010).** *Neuronal synchrony reveals working memory networks and predicts individual memory capacity.* PNAS, 107(16), 7580–7585. https://doi.org/10.1073/pnas.0913113107
9. **Fan, Y., Wang, M., Ding, N., & Luo, H. (2024).** *Two-dimensional neural geometry underpins hierarchical organization of sequence in human working memory.* Nature Human Behaviour, 8, 2150–2163 (bioRxiv 2024.02.20.581307). https://doi.org/10.1038/s41562-024-02047-8
10. **Luo, C., & Ester, E. F. (2025).** *Traveling waves link human visual and frontal cortex during working memory–guided behavior.* PNAS, 122(30), e2415573122. https://doi.org/10.1073/pnas.2415573122
11. **Han, H.-B., Brincat, S. L., Buschman, T. J., & Miller, E. K. (2026).** *Working memory readout varies with frontal theta rhythms.* Neuron, 114, 1–8. https://doi.org/10.1016/j.neuron.2025.09.031
12. **Chen, J., Zhang, C., Hu, P., Min, B., & Wang, L. (2024).** *Flexible control of sequence working memory in the macaque frontal cortex.* Neuron, 112(20), 3502–3514. https://doi.org/10.1016/j.neuron.2024.07.024
13. **Yang, B., & Yu, S. (2026).** *Orthogonal-rotational dynamics supports efficient encoding and updating for streaming information in working memory.* J. Neurosci., 46(3), e2220242025. https://doi.org/10.1523/JNEUROSCI.2220-24.2025
14. **Bieri, K. W., Bobbitt, K. N., & Colgin, L. L. (2014).** *Slow and fast gamma rhythms coordinate different spatial coding modes in hippocampal place cells.* Neuron, 82(3), 670–681. https://doi.org/10.1016/j.neuron.2014.03.013
15. **Dickey, C. W., Verzhbinsky, I. A., Jiang, X., Halgren, E., et al. (2022).** *Widespread ripples synchronize human cortical activity during sleep, waking, and memory recall.* PNAS, 119(28), e2107797119. https://doi.org/10.1073/pnas.2107797119
16. **Ding, N., Melloni, L., Zhang, H., Tian, X., & Poeppel, D. (2016).** *Cortical tracking of hierarchical linguistic structures in connected speech.* Nature Neuroscience, 19(1), 158–164. https://doi.org/10.1038/nn.4186
17. **Gao, R., van den Brink, R. L., Pfeffer, T., & Voytek, B. (2020).** *Neuronal timescales are functionally dynamic and shaped by cortical microarchitecture.* eLife, 9, e61277. https://doi.org/10.7554/eLife.61277
18. **Capilla, A., Arana, L., García-Huéscar, M., Melcón, M., Gross, J., & Campo, P. (2022).** *The natural frequencies of the resting human brain: An MEG-based atlas.* NeuroImage, 258, 119373. https://doi.org/10.1016/j.neuroimage.2022.119373
19. **Makarova, M., Fedosov, N., Nekrasova, J., & Ossadtchi, A. (2025).** *Hardware-enabled low latency rhythmic brain state tracking for brain stimulation applications (HarPULL).* NeuroImage, 319, 121437. https://doi.org/10.1016/j.neuroimage.2025.121437
20. **Semenkov, I., Fedosov, N., Makarov, I., & Ossadtchi, A. (2023).** *Real-time low latency estimation of brain rhythms with deep neural networks.* J. Neural Eng., 20(5), 056008. https://doi.org/10.1088/1741-2552/acf7f3
21. **Ossadtchi, A., Altukhov, D., & Jerbi, K. (2018).** *Phase shift invariant imaging of coherent sources (PSIICOS) from MEG data.* NeuroImage, 183, 950–971. https://doi.org/10.1016/j.neuroimage.2018.08.031
22. **Ossadtchi, A., et al. (2023).** *PSIICOS projection optimality for EEG and MEG based functional coupling detection.* NeuroImage, 280, 120333. https://doi.org/10.1016/j.neuroimage.2023.120333
23. **Kleeva, D., & Ossadtchi, A. (2025).** *Context-dependent PSIICOS: A novel framework for functional connectivity estimation accounting for task-related power leakage.* NeuroImage, 317, 121268. https://doi.org/10.1016/j.neuroimage.2025.121268
24. **Schreiner, L., Jordan, M., Sieghartsleitner, S., Guger, C., et al. (2024).** *Mapping of the central sulcus using non-invasive ultra-high-density brain recordings.* Scientific Reports, 14(1), 6527. https://doi.org/10.1038/s41598-024-57167-y
25. **Lee, H. S., Schreiner, L., Jo, S. H., Park, H. S., et al. (2022).** *Individual finger movement decoding using a novel ultra-high-density electroencephalography-based brain-computer interface system.* Front. Neurosci., 16, 1009878. https://doi.org/10.3389/fnins.2022.1009878
26. **Petrosyan, A., Voskoboinikov, A., Sukhinin, D., Sinkin, M., & Ossadtchi, A. (2022).** *Speech decoding from a small set of spatially segregated minimally invasive intracranial EEG electrodes with a compact and interpretable neural network.* J. Neural Eng., 19(6), 066016. https://doi.org/10.1088/1741-2552/aca1e1
27. **Chen, X., Wang, R., Khalilian-Gourtani, A., Wang, Y., & Flinker, A. (2024).** *A neural speech decoding framework leveraging deep learning and speech synthesis.* Nature Machine Intelligence, 6(4), 467–480. https://doi.org/10.1038/s42256-024-00824-8
28. **Kunz, E. M., Abramovich Krasa, B., Kamdar, F., Henderson, J. M., & Willett, F. R. (2025).** *Inner speech in motor cortex and implications for speech neuroprostheses.* Cell, 188, 4658–4673. https://doi.org/10.1016/j.cell.2025.06.015
29. **Bhattacharya, S., Brincat, S. L., Lundqvist, M., & Miller, E. K. (2022).** *Traveling waves in the prefrontal cortex during working memory.* PLoS Comput. Biol., 18, e1009827. https://doi.org/10.1371/journal.pcbi.1009827
30. **Xu, Y., Long, X., Feng, J., & Gong, P. (2023).** *Interacting spiral wave patterns underlie complex brain dynamics and are related to cognitive processing.* Nat. Hum. Behav., 7, 1196–1215. https://doi.org/10.1038/s41562-023-01626-5
31. **Wairagkar, M., Card, N. S., Brandman, D. M., & Stavisky, S. D. (2025).** *An instantaneous voice-synthesis neuroprosthesis.* Nature, 644(8075), 145–152. https://doi.org/10.1038/s41586-025-09127-3
32. **Kleyko, D., Davies, M., Frady, E. P., Kanerva, P., Sommer, F. T., et al. (2022).** *Vector symbolic architectures as a computing framework for emerging hardware.* Proc. IEEE, 110(10), 1538–1571. https://doi.org/10.1109/JPROC.2022.3209104
33. **Khalilian-Gourtani, A., Wang, R., Chen, X., Flinker, A., et al. (2024).** *A corollary discharge circuit in human speech.* PNAS, 121, e2404121121. https://doi.org/10.1073/pnas.2404121121
34. **Sadtler, P. T., Quick, K. M., Golub, M. D., Batista, A. P., et al. (2014).** *Neural constraints on learning.* Nature, 512, 423–426. https://doi.org/10.1038/nature13665
35. **Smetanin, N., Volkova, K., Zabodaev, S., Lebedev, M., & Ossadtchi, A. (2018).** *NFBLab — A versatile software for neurofeedback and brain-computer interface research.* Front. Neuroinform., 12, 100. https://doi.org/10.3389/fninf.2018.00100

```

# neuro_talker_vis.py
```neuro_talker_vis.py
#!/usr/bin/env python3
"""
neuro_talker_vis.py — 100% GPU Zero-Copy CUDA-OpenGL Functional Cortex & Sequence Studio
- Нулевая нагрузка на CPU-графику: cuMemcpyDtoDAsync_v2 копирует 128x128 GL_R32F текстуру напрямую из VRAM.
- 5 панелей полностью в GLSL 330 Core фрагментном шейдере:
  1) Верх-лево:  Граф 16 электродов и 120 диполей (статика / застывшая динамика vs быстрые переходы vs рипплы + 120-лучевая корона).
  2) Верх-центр: 3D-облако концептов/букв z_wm (384 точки, 6 центроидов, живая траектория — крутится мышкой или авто-орбитой).
  3) Верх-право: Живая пространственно-временная река [32x120], матрица метрики слотов G_32x32 и 8 норм слоёв гетерархии.
  4) Низ-лево:   Полная последовательность (~4.16с, 128 кадров): Target R(Guide) vs Decoded L(Net) спектрограммы + RMS + Corr.
  5) Низ-право:  Успех по каждой букве (_ А О У И Ш), матрица путаницы 6x6 и кросс-коррелограмма лага (-341..+341 мс).
"""

from __future__ import annotations
import argparse
import ctypes
import sys
import torch
from PyQt6.QtCore import QCoreApplication, Qt, QTimer
from PyQt6.QtGui import QKeyEvent, QSurfaceFormat, QVector2D
from PyQt6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import QApplication, QMainWindow

from neuro_talker_bus import BUS_H, BUS_W, TalkerVRAMBus

GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_RED = 0x1903
GL_R32F = 0x822E
GL_FLOAT = 0x1406
GL_NEAREST = 0x2600
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_CLAMP_TO_EDGE = 0x812F
GL_PIXEL_UNPACK_BUFFER = 0x88EC
GL_STREAM_DRAW = 0x88E0
GL_TRIANGLE_STRIP = 0x0005
GL_COLOR_BUFFER_BIT = 0x00004000
CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD = 2


class _TalkerCudaGLBridge:
    def __init__(self, ctx):
        self.nbytes = BUS_W * BUS_H * 4
        self.libgl = ctypes.CDLL("libGL.so.1")
        self.glGenBuffers = self._gl(ctx, "glGenBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindBuffer = self._gl(ctx, "glBindBuffer", [ctypes.c_uint, ctypes.c_uint])
        self.glBufferData = self._gl(ctx, "glBufferData", [ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint])
        self.glDeleteBuffers = self._gl(ctx, "glDeleteBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glGenTextures = self._gl(ctx, "glGenTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindTexture = self._gl(ctx, "glBindTexture", [ctypes.c_uint, ctypes.c_uint])
        self.glTexImage2D = self._gl(ctx, "glTexImage2D", [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
        self.glTexSubImage2D = self._gl(ctx, "glTexSubImage2D", [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
        self.glTexParameteri = self._gl(ctx, "glTexParameteri", [ctypes.c_uint, ctypes.c_uint, ctypes.c_int])
        self.glDeleteTextures = self._gl(ctx, "glDeleteTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glActiveTexture = self._gl(ctx, "glActiveTexture", [ctypes.c_uint])
        self.glGenVertexArrays = self._gl(ctx, "glGenVertexArrays", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindVertexArray = self._gl(ctx, "glBindVertexArray", [ctypes.c_uint])
        self.glDeleteVertexArrays = self._gl(ctx, "glDeleteVertexArrays", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glViewport = self._gl(ctx, "glViewport", [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])
        self.glClearColor = self._gl(ctx, "glClearColor", [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float])
        self.glClear = self._gl(ctx, "glClear", [ctypes.c_uint])
        self.glDrawArrays = self._gl(ctx, "glDrawArrays", [ctypes.c_uint, ctypes.c_int, ctypes.c_int])

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.cuGraphicsGLRegisterBuffer = self.libcuda.cuGraphicsGLRegisterBuffer
        self.cuGraphicsGLRegisterBuffer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_uint]
        self.cuGraphicsGLRegisterBuffer.restype = ctypes.c_int
        self.cuGraphicsMapResources = self.libcuda.cuGraphicsMapResources
        self.cuGraphicsMapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsMapResources.restype = ctypes.c_int
        self.cuGraphicsResourceGetMappedPointer = self.libcuda.cuGraphicsResourceGetMappedPointer_v2
        self.cuGraphicsResourceGetMappedPointer.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p]
        self.cuGraphicsResourceGetMappedPointer.restype = ctypes.c_int
        self.cuMemcpyDtoDAsync = self.libcuda.cuMemcpyDtoDAsync_v2
        self.cuMemcpyDtoDAsync.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self.cuMemcpyDtoDAsync.restype = ctypes.c_int
        self.cuGraphicsUnmapResources = self.libcuda.cuGraphicsUnmapResources
        self.cuGraphicsUnmapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsUnmapResources.restype = ctypes.c_int
        self.cuGraphicsUnregisterResource = self.libcuda.cuGraphicsUnregisterResource
        self.cuGraphicsUnregisterResource.argtypes = [ctypes.c_void_p]
        self.cuGraphicsUnregisterResource.restype = ctypes.c_int

        vao = ctypes.c_uint(0)
        self.glGenVertexArrays(1, ctypes.byref(vao))
        self.vao_id = vao.value

        pbo = ctypes.c_uint(0)
        self.glGenBuffers(1, ctypes.byref(pbo))
        self.pbo_id = pbo.value
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glBufferData(GL_PIXEL_UNPACK_BUFFER, self.nbytes, None, GL_STREAM_DRAW)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

        self.cuda_res = ctypes.c_void_p(0)
        err = self.cuGraphicsGLRegisterBuffer(ctypes.byref(self.cuda_res), self.pbo_id, CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD)
        if err != 0:
            raise RuntimeError(f"cuGraphicsGLRegisterBuffer failed (CUDA err {err})")

        tex = ctypes.c_uint(0)
        self.glGenTextures(1, ctypes.byref(tex))
        self.tex_id = tex.value
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        self.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, BUS_W, BUS_H, 0, GL_RED, GL_FLOAT, None)
        self.glBindTexture(GL_TEXTURE_2D, 0)

        self._dev_ptr = ctypes.c_uint64(0)
        self._mapped_sz = ctypes.c_size_t(0)

    def _gl(self, ctx, name: str, argtypes, restype=None):
        addr = ctx.getProcAddress(name.encode("ascii"))
        fn_addr = int(addr) if addr is not None else 0
        if fn_addr != 0:
            return ctypes.CFUNCTYPE(restype, *argtypes)(fn_addr)
        fn = getattr(self.libgl, name)
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def upload_vram_to_texture(self, tex_gpu: torch.Tensor, cuda_stream: torch.cuda.Stream):
        s_handle = ctypes.c_void_p(cuda_stream.cuda_stream)
        self.cuGraphicsMapResources(1, ctypes.byref(self.cuda_res), s_handle)
        self.cuGraphicsResourceGetMappedPointer(ctypes.byref(self._dev_ptr), ctypes.byref(self._mapped_sz), self.cuda_res)
        self.cuMemcpyDtoDAsync(self._dev_ptr, ctypes.c_uint64(tex_gpu.data_ptr()), self.nbytes, s_handle)
        self.cuGraphicsUnmapResources(1, ctypes.byref(self.cuda_res), s_handle)
        cuda_stream.synchronize()

        self.glActiveTexture(GL_TEXTURE0)
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, BUS_W, BUS_H, GL_RED, GL_FLOAT, ctypes.c_void_p(0))
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

    def release(self):
        if self.cuda_res.value:
            self.cuGraphicsUnregisterResource(self.cuda_res); self.cuda_res = ctypes.c_void_p(0)
        if self.pbo_id:
            p = ctypes.c_uint(self.pbo_id); self.glDeleteBuffers(1, ctypes.byref(p)); self.pbo_id = 0
        if self.tex_id:
            t = ctypes.c_uint(self.tex_id); self.glDeleteTextures(1, ctypes.byref(t)); self.tex_id = 0
        if self.vao_id:
            v = ctypes.c_uint(self.vao_id); self.glDeleteVertexArrays(1, ctypes.byref(v)); self.vao_id = 0


_VS_SRC = """
#version 330 core
void main() {
    vec2 pos[4] = vec2[4](vec2(-1.0,-1.0), vec2(1.0,-1.0), vec2(-1.0,1.0), vec2(1.0,1.0));
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
"""

_FS_SRC = """
#version 330 core
uniform sampler2D uData;
uniform vec2 uRes;
uniform vec2 uAngles;
uniform int uPalette;
out vec4 fragColor;

const vec2 ELEC[16] = vec2[16](
    vec2( 0.5931, -0.1591), vec2( 0.4346, -0.4346), vec2( 0.1608, -0.2790), vec2( 0.1591, -0.5937),
    vec2(-0.1591, -0.5931), vec2(-0.1608, -0.2790), vec2(-0.4340, -0.4340), vec2(-0.5931, -0.1597),
    vec2(-0.5931,  0.1591), vec2(-0.4346,  0.4346), vec2(-0.1608,  0.2784), vec2(-0.1591,  0.5931),
    vec2( 0.1591,  0.5937), vec2( 0.1608,  0.2790), vec2( 0.4340,  0.4340), vec2( 0.5931,  0.1585)
);
const vec2 REF_PIN = vec2( 0.3217, 0.0);
const vec2 GND_PIN = vec2(-0.3211, 0.0);

float fetch(int r, int c) { return texelFetch(uData, ivec2(c, r), 0).r; }
float fetchLin(int baseRow, int idx) { int r = baseRow + idx / 128; return fetch(r, idx - (idx / 128) * 128); }

vec3 symColor(int id) {
    if (id == 1) return vec3(1.00, 0.28, 0.34); // A
    if (id == 2) return vec3(1.00, 0.76, 0.18); // O
    if (id == 3) return vec3(0.20, 0.85, 1.00); // U
    if (id == 4) return vec3(0.18, 0.96, 0.58); // I
    if (id == 5) return vec3(0.74, 0.38, 1.00); // SH
    return vec3(0.45, 0.52, 0.62);              // _
}

vec3 heatRGB(float v, float signedVal) {
    float p = clamp(0.5 * (1.0 + signedVal), 0.0, 1.0);
    if (uPalette == 2) return vec3(v * (0.25 + 0.75 * p), v * (0.20 + 0.75 * sin(3.14159 * p)), v * (1.0 - 0.55 * p));
    return vec3(v * (0.15 + 0.85 * p), v * (0.85 - 0.30 * abs(p - 0.5)), v * (0.95 - 0.65 * p + 0.35 * p * p * p));
}

float segDist2(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float t = clamp(dot(p - a, ab) / (dot(ab, ab) + 1e-6), 0.0, 1.0);
    vec2 d = (p - a) - t * ab;
    return dot(d, d);
}

// 3x5 bitmap glyphs (15 bits, row-major top->bottom, bit 14 = top-left)
int glyphBits(int ch) {
    if (ch == 0) return 7;     // _
    if (ch == 1) return 11245; // A
    if (ch == 2) return 11114; // O
    if (ch == 3) return 23407; // U
    if (ch == 4) return 29847; // I
    if (ch == 5) return 29647; // S (SH)
    return 0;
}

float drawSymGlyph(vec2 uv01, int sym) {
    if (uv01.x < 0.0 || uv01.x > 1.0 || uv01.y < 0.0 || uv01.y > 1.0) return 0.0;
    int gx = clamp(int(uv01.x * 3.0), 0, 2);
    int gy = clamp(int(uv01.y * 5.0), 0, 4);
    int bit = 14 - (gy * 3 + gx);
    return float((glyphBits(sym) >> bit) & 1);
}

vec2 proj3D(vec3 p, float cy, float sy, float cp, float sp) {
    vec3 r1 = vec3(p.x * cy - p.z * sy, p.y, p.x * sy + p.z * cy);
    vec3 r2 = vec3(r1.x, r1.y * cp - r1.z * sp, r1.y * sp + r1.z * cp);
    float persp = 1.65 / (2.35 - r2.z);
    return r2.xy * persp;
}

void main() {
    vec2 px = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);
    vec2 R = uRes;
    vec3 col = vec3(0.016, 0.020, 0.030);

    float topH = R.y * 0.52;
    float botY = topH + 8.0;
    float botH = R.y - botY - 8.0;
    float w1 = R.x * 0.34;
    float w2 = R.x * 0.33;
    float x2 = w1 + 6.0;
    float x3 = x2 + w2 + 6.0;
    float w3 = R.x - x3 - 8.0;

    // -------------------------------------------------------------------------
    // 1. TOP-LEFT: 26-mm Cortical Patch Graph (Standing vs Dynamic + Ripples)
    // -------------------------------------------------------------------------
    if (px.x >= 8.0 && px.x < w1 && px.y >= 8.0 && px.y < topH) {
        float S = min(w1 - 16.0, topH - 16.0);
        vec2 org = vec2(8.0 + 0.5 * (w1 - 16.0 - S), 8.0 + 0.5 * (topH - 16.0 - S));
        vec2 uv = ((px - org) / (0.5 * S)) - 1.0;
        col = vec3(0.022, 0.028, 0.042);
        float r = length(uv);
        float theta = atan(uv.y, uv.x);

        if (r < 0.68) {
            int idx = 0;
            for (int i = 0; i < 16; i++) {
                for (int j = i + 1; j < 16; j++) {
                    float stMag = fetch(104, idx);
                    float dyMag = fetch(105, idx);
                    float rpMag = fetch(106, idx);
                    float e = exp(-segDist2(uv, ELEC[i], ELEC[j]) * 1200.0);
                    if (e > 0.01) {
                        col += vec3(0.10, 0.65, 0.95) * e * stMag * 2.2;  // Застывшая/опорная фаза
                        col += vec3(1.00, 0.72, 0.18) * e * dyMag * 4.5;  // Быстрая динамика dx
                        col += vec3(0.85, 0.28, 1.00) * e * rpMag * 1.4;  // Рипплы 70-200 Гц
                    }
                    idx++;
                }
            }
        }
        if (r >= 0.62 && r < 0.96) {
            for (int d = 0; d < 120; d++) {
                float da = sin(0.5 * (theta - (-3.14159265 + (6.2831853 * float(d)) / 120.0)));
                float amp = clamp(fetch(104, d) * 3.5 + fetch(105, d) * 6.0, 0.0, 1.0);
                float rayLen = 0.04 + 0.25 * amp;
                float c = exp(-(da * da) * 950.0) / (1.0 + exp(-((rayLen - (r - 0.63)) * 55.0)));
                col += heatRGB(c * 0.9, fetch(107, d) * 4.0);
            }
        }
        for (int i = 0; i < 16; i++) {
            vec2 de = uv - ELEC[i];
            float pinA = clamp(fetch(124, 24 + i) * 4.0, 0.15, 1.0);
            col += vec3(0.75, 0.92, 1.0) * exp(-dot(de, de) * 1800.0) * pinA;
        }
        col += vec3(1.0, 0.25, 0.15) * exp(-dot(uv - REF_PIN, uv - REF_PIN) * 1400.0);
        col += vec3(0.18, 1.0, 0.45) * exp(-dot(uv - GND_PIN, uv - GND_PIN) * 1400.0);
        col += vec3(0.45) * exp(-((r - 0.635) * (r - 0.635)) * 5500.0) * 0.25;
    }

    // -------------------------------------------------------------------------
    // 2. TOP-CENTER: 3D Cortical Concept / Letter Cloud (384 pts + 6 Centroids + Trajectory)
    // -------------------------------------------------------------------------
    if (px.x >= x2 && px.x < x2 + w2 && px.y >= 8.0 && px.y < topH) {
        vec2 box = vec2(w2, topH - 8.0);
        vec2 uv = ((px - vec2(x2, 8.0)) - 0.5 * box) / (0.46 * min(box.x, box.y));
        col = vec3(0.020, 0.024, 0.038);

        float cy = cos(uAngles.x), sy = sin(uAngles.x);
        float cp = cos(uAngles.y), sp = sin(uAngles.y);

        // 3D Axes
        vec2 o2 = proj3D(vec3(0.0), cy, sy, cp, sp);
        col += vec3(0.8, 0.2, 0.2) * exp(-segDist2(uv, o2, proj3D(vec3(0.55, 0.0, 0.0), cy, sy, cp, sp)) * 4000.0) * 0.45;
        col += vec3(0.2, 0.8, 0.3) * exp(-segDist2(uv, o2, proj3D(vec3(0.0, 0.55, 0.0), cy, sy, cp, sp)) * 4000.0) * 0.45;
        col += vec3(0.2, 0.4, 0.9) * exp(-segDist2(uv, o2, proj3D(vec3(0.0, 0.0, 0.55), cy, sy, cp, sp)) * 4000.0) * 0.45;

        // 384 Cloud Points (from 64-D z_wm)
        for (int k = 0; k < 384; k++) {
            int b = k * 5;
            vec3 p3 = vec3(fetchLin(108, b), fetchLin(108, b + 1), fetchLin(108, b + 2));
            int sid = clamp(int(round(fetchLin(108, b + 3))), 0, 5);
            vec2 p2 = proj3D(p3, cy, sy, cp, sp);
            vec2 d = uv - p2;
            float age = 0.25 + 0.75 * (float(k) / 383.0);
            col += symColor(sid) * exp(-dot(d, d) * 3200.0) * 0.38 * age;
        }

        // 6 Centroids + Halo
        for (int s = 0; s < 6; s++) {
            vec3 c3 = vec3(fetch(124, s * 4), fetch(124, s * 4 + 1), fetch(124, s * 4 + 2));
            vec2 c2 = proj3D(c3, cy, sy, cp, sp);
            vec2 d = uv - c2;
            float ring = exp(-pow(length(d) - 0.065, 2.0) * 4500.0);
            col += symColor(s) * (exp(-dot(d, d) * 1400.0) * 0.90 + ring * 0.65);
            col += vec3(1.0) * drawSymGlyph((uv - (c2 + vec2(0.05, -0.05))) / vec2(0.055, 0.085), s) * 0.85;
        }

        // 32-step Live Trajectory Ribbon
        vec2 prev2 = proj3D(vec3(fetch(123, 0), fetch(123, 1), fetch(123, 2)), cy, sy, cp, sp);
        for (int t = 1; t < 32; t++) {
            vec2 cur2 = proj3D(vec3(fetch(123, t * 4), fetch(123, t * 4 + 1), fetch(123, t * 4 + 2)), cy, sy, cp, sp);
            float w = float(t) / 31.0;
            col += vec3(1.0, 0.92, 0.45) * exp(-segDist2(uv, prev2, cur2) * 3500.0) * w * 0.75;
            prev2 = cur2;
        }
        col += vec3(1.0) * exp(-dot(uv - prev2, uv - prev2) * 1200.0);
    }

    // -------------------------------------------------------------------------
    // 3. TOP-RIGHT: [32x120] Pure-Phase River + [32x32] Slot Metric + Heterarchy
    // -------------------------------------------------------------------------
    if (px.x >= x3 && px.x < x3 + w3 && px.y >= 8.0 && px.y < topH) {
        float lx = (px.x - x3) / w3;
        float ly = (px.y - 8.0) / (topH - 8.0);
        if (ly < 0.50) {
            int sl = clamp(int(ly / 0.50 * 32.0), 0, 31);
            int dp = clamp(int(lx * 120.0), 0, 119);
            float mv = fetch(sl, dp);
            col = heatRGB(abs(mv) * 4.5, mv * 3.0);
        } else {
            float sy = (ly - 0.52) / 0.48;
            if (sy >= 0.0 && lx < 0.46) {
                int r32 = clamp(int(sy * 32.0), 0, 31);
                int c32 = clamp(int((lx / 0.46) * 32.0), 0, 31);
                float gv = fetch(32 + r32, c32);
                col = heatRGB(abs(gv), gv);
            } else if (sy >= 0.0 && lx >= 0.49) {
                float bx = (lx - 0.49) / 0.50;
                float rowF = sy * 8.0;
                int rowI = clamp(int(rowF), 0, 7);
                if (fract(rowF) > 0.16 && fract(rowF) < 0.84) {
                    float val = clamp(fetch(124, 40 + rowI) * ((rowI >= 6) ? 18.0 : 0.75), 0.0, 1.0);
                    vec3 bc = (rowI == 2 || rowI == 4) ? vec3(1.0, 0.45, 0.25) : (rowI >= 6 ? vec3(1.0, 0.85, 0.25) : vec3(0.20, 0.88, 0.82));
                    col = (bx <= val) ? bc * 0.92 : bc * 0.12;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. BOTTOM-LEFT: Full 4.16s Sequence (Target vs Decoded Spectrograms + RMS/Corr)
    // -------------------------------------------------------------------------
    float bw1 = R.x * 0.54;
    if (px.x >= 8.0 && px.x < bw1 && px.y >= botY && px.y < botY + botH) {
        float lx = (px.x - 8.0) / (bw1 - 8.0);
        float ly = (px.y - botY) / botH;
        int tf = clamp(int(lx * 128.0), 0, 127);
        int symAt = clamp(int(round(fetch(99, tf))), 0, 5);

        if (ly < 0.05) {
            col = symColor(symAt) * 0.85;
        } else if (ly < 0.39) {
            int fb = clamp(int((1.0 - (ly - 0.05) / 0.34) * 16.0), 0, 15);
            float tv = clamp(fetch(64 + fb, tf) * 1.15, 0.0, 1.0);
            col = vec3(0.10, 0.95, 0.55) * tv + vec3(0.02, 0.03, 0.04);
        } else if (ly >= 0.41 && ly < 0.75) {
            int fb = clamp(int((1.0 - (ly - 0.41) / 0.34) * 16.0), 0, 15);
            float pv = clamp(fetch(80 + fb, tf) * 1.15, 0.0, 1.0);
            col = vec3(1.00, 0.25, 0.72) * pv + vec3(0.02, 0.03, 0.04);
        } else if (ly >= 0.77) {
            float ry = 1.0 - (ly - 0.77) / 0.23;
            float tr = clamp(fetch(96, tf) * 5.0, 0.0, 1.0);
            float pr = clamp(fetch(97, tf) * 5.0, 0.0, 1.0);
            float rr = clamp(0.5 + 0.5 * fetch(98, tf), 0.0, 1.0);
            col = vec3(0.02, 0.025, 0.038);
            col += vec3(0.15, 0.95, 0.55) * exp(-pow(ry - tr, 2.0) * 1400.0);
            col += vec3(1.00, 0.25, 0.75) * exp(-pow(ry - pr, 2.0) * 1400.0);
            col += vec3(0.35, 0.75, 1.00) * exp(-pow(ry - rr, 2.0) * 1800.0) * 0.65;
        }
    }

    // -------------------------------------------------------------------------
    // 5. BOTTOM-RIGHT: Per-Symbol Scorecard + 6x6 Confusion + Lag Curve (-340..+340ms)
    // -------------------------------------------------------------------------
    float bx2 = bw1 + 10.0;
    float bw2 = R.x - bx2 - 8.0;
    if (px.x >= bx2 && px.x < bx2 + bw2 && px.y >= botY && px.y < botY + botH) {
        float lx = (px.x - bx2) / bw2;
        float ly = (px.y - botY) / botH;
        col = vec3(0.020, 0.024, 0.036);

        // Left half: 6 Per-Letter Accuracy/Cosine Bars
        if (lx < 0.48 && ly < 0.62) {
            float rowF = (ly / 0.62) * 6.0;
            int s = clamp(int(rowF), 0, 5);
            if (fract(rowF) > 0.15 && fract(rowF) < 0.85) {
                float gx = lx / 0.48;
                if (gx < 0.14) {
                    col = symColor(s) * drawSymGlyph(vec2(gx / 0.12, (fract(rowF) - 0.15) / 0.70), s);
                } else {
                    float bx = (gx - 0.16) / 0.82;
                    float cosVal = clamp(fetch(100, 12 + s), 0.0, 1.0);
                    float rmsRatio = clamp(fetch(100, s) / (fetch(100, 6 + s) + 0.02), 0.0, 1.0);
                    vec3 sc = symColor(s);
                    if (fract(rowF) < 0.50) col = (bx <= cosVal) ? sc * 0.92 : sc * 0.12;
                    else col = (bx <= rmsRatio) ? vec3(1.0, 0.82, 0.25) : vec3(0.12);
                }
            }
        }
        // Top-Right: 6x6 Confusion Matrix
        else if (lx >= 0.52 && ly < 0.62) {
            int rt = clamp(int((ly / 0.62) * 6.0), 0, 5);
            int cp = clamp(int(((lx - 0.52) / 0.48) * 6.0), 0, 5);
            float cv = clamp(fetch(101, rt * 6 + cp) * 1.5, 0.0, 1.0);
            col = (rt == cp) ? vec3(0.15, 0.95, 0.60) * cv : vec3(1.00, 0.30, 0.45) * cv;
            if (rt == cp) col += vec3(0.05);
        }
        // Bottom: -341ms .. +341ms Cross-Correlation Lag Curve
        else if (ly >= 0.66) {
            float cy = 1.0 - (ly - 0.66) / 0.34;
            int lagIdx = clamp(int(lx * 64.0), 0, 64);
            float lv = clamp(0.5 + 0.5 * fetch(102, lagIdx), 0.0, 1.0);
            col = vec3(0.024, 0.030, 0.045);
            if (abs(lx - 0.5) < 0.004) col += vec3(0.45);         // 0 ms center
            if (abs(cy - 0.5) < 0.015) col += vec3(0.18);         // r=0 baseline
            col += vec3(0.25, 0.92, 1.00) * exp(-pow(cy - lv, 2.0) * 1200.0);
        }
    }

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


class TalkerGLWidget(QOpenGLWidget):
    def __init__(self, bus: TalkerVRAMBus, parent=None):
        super().__init__(parent)
        self.bus = bus
        self.attached = False
        self.palette_mode = 1
        self.auto_orbit = True
        self.yaw = 0.4
        self.pitch = 0.25
        self._drag_pos = None
        self.vis_stream = torch.cuda.Stream(priority=0)
        self.bridge: _TalkerCudaGLBridge | None = None
        self.gl_prog: QOpenGLShaderProgram | None = None

    def initializeGL(self):
        torch.cuda.init()
        self.bridge = _TalkerCudaGLBridge(self.context())
        prog = QOpenGLShaderProgram(self)
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VS_SRC):
            raise RuntimeError(f"VS error: {prog.log()}")
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FS_SRC):
            raise RuntimeError(f"FS error: {prog.log()}")
        if not prog.link():
            raise RuntimeError(f"Link error: {prog.log()}")
        prog.bind()
        prog.setUniformValue("uData", 0)
        prog.release()
        self.gl_prog = prog

    def resizeGL(self, w: int, h: int):
        if self.bridge is not None:
            dpr = self.devicePixelRatioF()
            self.bridge.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def paintGL(self):
        if self.bridge is None or self.gl_prog is None:
            return
        if self.auto_orbit and self._drag_pos is None:
            self.yaw += 0.012
        if self.attached:
            self.bridge.upload_vram_to_texture(self.bus.tex_128x128, self.vis_stream)
        dpr = self.devicePixelRatioF()
        rw, rh = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
        self.bridge.glViewport(0, 0, rw, rh)
        self.bridge.glClearColor(0.015, 0.018, 0.028, 1.0)
        self.bridge.glClear(GL_COLOR_BUFFER_BIT)
        self.gl_prog.bind()
        self.gl_prog.setUniformValue("uRes", QVector2D(float(rw), float(rh)))
        self.gl_prog.setUniformValue("uAngles", QVector2D(float(self.yaw), float(self.pitch)))
        self.gl_prog.setUniformValue("uPalette", int(self.palette_mode))
        self.bridge.glBindVertexArray(self.bridge.vao_id)
        self.bridge.glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        self.bridge.glBindVertexArray(0)
        self.gl_prog.release()

    def mousePressEvent(self, e):
        self._drag_pos = e.position()

    def mouseMoveEvent(self, e):
        if self._drag_pos is not None:
            dp = e.position() - self._drag_pos
            self.yaw += dp.x() * 0.008
            self.pitch = max(-1.3, min(1.3, self.pitch + dp.y() * 0.008))
            self._drag_pos = e.position()

    def mouseReleaseEvent(self, e):
        self._drag_pos = None

    def release_gl(self):
        if self.bridge is not None:
            self.makeCurrent()
            self.bridge.release()
            self.doneCurrent()


class TalkerVisWindow(QMainWindow):
    def __init__(self, width: int = 1480, height: int = 860, fps: int = 60, fullscreen: bool = False):
        super().__init__()
        self.setWindowTitle("NeuroTalker GPU — Functional Cortex, 3D Concept Cloud & Per-Symbol Studio [100% GLSL]")
        self.resize(width, height)
        self.bus = TalkerVRAMBus()
        self.attached = self.bus.try_attach()
        self.gl_widget = TalkerGLWidget(self.bus, parent=self)
        self.gl_widget.attached = self.attached
        self.setCentralWidget(self.gl_widget)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(max(14, int(1000 / max(15, fps))))
        self._title_tick = 0
        if fullscreen:
            self.showFullScreen()

    def _tick(self):
        if not self.attached:
            self.attached = self.bus.try_attach()
            self.gl_widget.attached = self.attached
        self.gl_widget.update()
        self._title_tick += 1
        if self.attached and (self._title_tick % 20 == 0):
            m = self.bus.tex_128x128[103, 0:16].detach().cpu().tolist()
            self.setWindowTitle(
                f"NeuroTalker GPU | PeakLag={m[5]:+.0f}ms (r={m[6]:+.2f}) | Lead={m[7]:+.0f}ms | "
                f"Frozen={m[9]*100:.0f}% | Loss={m[0]:.3f} | Steps={int(m[10])} | [Space] Orbit [1/2] Palette"
            )

    def keyPressEvent(self, event: QKeyEvent):
        k = event.key()
        if k == Qt.Key.Key_Space:
            self.gl_widget.auto_orbit = not self.gl_widget.auto_orbit
        elif k == Qt.Key.Key_1:
            self.gl_widget.palette_mode = 1
        elif k == Qt.Key.Key_2:
            self.gl_widget.palette_mode = 2
        elif k in (Qt.Key.Key_F, Qt.Key.Key_F11):
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif k in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()

    def closeEvent(self, event):
        self.gl_widget.release_gl()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description="100% GPU Zero-Copy Functional Cortex & Talker Visualizer")
    parser.add_argument("--width", type=int, default=1480)
    parser.add_argument("--height", type=int, default=860)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--fullscreen", action="store_true", default=False)
    args = parser.parse_args()

    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    win = TalkerVisWindow(width=args.width, height=args.height, fps=args.fps, fullscreen=args.fullscreen)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

```

# neuro_wm_core_universal.py
```neuro_wm_core_universal.py
#!/usr/bin/env python3
"""
neuro_wm_core_universal.py — Biophysical Thousand Brains (TBT 2.0) + Working Memory 2.0 (Miller 2018)
+ Bieri (2014) Slow/Fast Gamma + Dickey (2022) 89.5 Hz Co-Ripple Z-Score + Chen/Yang Rotational Subspaces.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_geometry import (
    BINS_PER_GROUP,
    FREEEEG16_COORDS_X,
    FREEEEG16_COORDS_Y,
    G_DELTA_SLOTS,
    GND_16_X,
    GND_16_Y,
    GND_RING_IDX,
    HETERARCHY_LEVEL,
    L_THETA_SLOTS,
    NUM_BANDS,
    NUM_CHANNELS,
    NUM_CONTENT_FREQS,
    NUM_PAIRS,
    NUM_PAIRS_136,
    NUM_SLOTS,
    REF_16_X,
    REF_16_Y,
    REF_RING_IDX,
    REGION_CLASS_NAMES,
    build_fan2024_toroidal_rdm_bank,
    build_hodge_26mm_basis,
    build_notch_biquad_coeffs,
    build_resonator_coeffs,
    quantize_q15,
)


class ThousandBrainsWMCore(nn.Module):
    def __init__(
        self,
        eeg_fs: float = 250.0,
        gain_pga: float = 32.0,
        region: str = "FCz",
        fpga_sim_q15: bool = False,
        sign_matrix_ciplv: bool = False,
        mains_hz: float = 50.0,
        device: str | torch.device | None = None,
    ):
        super().__init__()
        self.device = torch.device(device) if device is not None else torch.device("cuda:0")
        self.eeg_fs = float(eeg_fs)
        self.mains_hz = float(mains_hz)
        self.region = str(region).upper()
        self.level = HETERARCHY_LEVEL.get(self.region, 2)
        self.fpga_sim_q15 = bool(fpga_sim_q15)
        self.gain_pga = float(gain_pga)
        self.uv_scale = float((1.2 / float(gain_pga) / 8388607.0) * 1e6)

        f_delta = torch.linspace(1.1, 3.4, BINS_PER_GROUP)
        f_theta = torch.linspace(3.8, 8.4, BINS_PER_GROUP)
        f_ab = torch.tensor([9.2, 10.6, 12.2, 14.5, 17.5, 21.0, 24.8, 28.8])
        f_slowg = torch.tensor([31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 53.0, 55.0])
        f_fastg = torch.linspace(58.0, 94.0, BINS_PER_GROUP)
        f_rip = torch.tensor([80.0, 83.0, 86.0, 88.5, 89.5, 91.5, 95.0, 99.0])
        f_highg = torch.tensor([108.0, 116.0, 125.0, 134.0, 141.0, 159.0, 169.0, 180.0])
        freqs_56 = torch.cat([f_delta, f_theta, f_ab, f_slowg, f_fastg, f_rip, f_highg], dim=0)
        bws_56 = torch.cat([
            torch.full((BINS_PER_GROUP,), 0.8),
            torch.full((BINS_PER_GROUP,), 1.4),
            torch.tensor([2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0]),
            torch.full((BINS_PER_GROUP,), 5.5),
            torch.full((BINS_PER_GROUP,), 8.5),
            torch.full((BINS_PER_GROUP,), 7.5),
            torch.full((BINS_PER_GROUP,), 14.0),
        ], dim=0)
        self.register_buffer("freqs_56", freqs_56)
        self.register_buffer("bws_56", bws_56)
        is_hf = torch.zeros(NUM_CONTENT_FREQS, 1, dtype=torch.float32)
        is_hf[24:, 0] = 1.0
        self.register_buffer("is_hf_56x1", is_hf)

        self.register_buffer("eeg_fs_gpu", torch.tensor(self.eeg_fs, dtype=torch.float32))
        self.register_buffer("high_gamma_active_gpu", torch.tensor(1.0 if self.eeg_fs >= 450.0 else 0.0))
        self.register_buffer("sign_matrix_gpu", torch.tensor(1.0 if sign_matrix_ciplv else 0.0))
        self.register_buffer("rail_uv_gpu", torch.tensor(0.98 * (1.2 / float(gain_pga)) * 1e6))
        self.register_buffer("n50_coeffs_5", torch.zeros(5))
        self.register_buffer("n100_coeffs_5", torch.zeros(5))
        self.register_buffer("n150_coeffs_5", torch.zeros(5))
        self.register_buffer("alpha_dc_gpu", torch.tensor(0.012))
        self.register_buffer("alpha_lp25_gpu", torch.tensor(0.06))
        self.register_buffer("dl_csg_3", torch.zeros(3))
        self.register_buffer("th_csg_3", torch.zeros(3))
        self.register_buffer("c_rot", torch.zeros(NUM_CONTENT_FREQS, 1))
        self.register_buffer("s_rot", torch.zeros(NUM_CONTENT_FREQS, 1))
        self.register_buffer("g_in", torch.zeros(NUM_CONTENT_FREQS, 1))
        self.register_buffer("enbw_gain_56", torch.ones(NUM_CONTENT_FREQS))
        self.register_buffer("whiten_pow_56", torch.ones(NUM_CONTENT_FREQS))
        self.register_buffer("alpha_psi_56", torch.full((NUM_CONTENT_FREQS, 1), 0.1))

        mean_f6 = torch.tensor([
            f_delta.mean().item(), f_theta.mean().item(), f_ab[:3].mean().item(),
            f_ab[3:].mean().item(), f_slowg.mean().item(), f_fastg.mean().item(),
        ])
        x_f6 = torch.log(mean_f6) - torch.log(mean_f6).mean()
        self.register_buffer("slope_w6", -x_f6 / (x_f6 * x_f6).sum())

        i_idx, j_idx = torch.triu_indices(NUM_CHANNELS, NUM_CHANNELS, offset=1)
        self.register_buffer("pair_i_120", i_idx.to(torch.long))
        self.register_buffer("pair_j_120", j_idx.to(torch.long))
        self.register_buffer("flat_triu_120", (i_idx * NUM_CHANNELS + j_idx).to(torch.long))
        self.register_buffer("ref_ring_idx", torch.tensor(REF_RING_IDX, dtype=torch.long))

        U_hodge, _ = build_hodge_26mm_basis()
        self.register_buffer("U_hodge_120x120", U_hodge)
        R_hodge = torch.roll(U_hodge, shifts=17, dims=0)
        self.register_buffer("R_rot_120x120", torch.mm(R_hodge.T, U_hodge).contiguous())

        th_centers = torch.linspace(0.0, 2.0 * math.pi * (15.0 / 16.0), L_THETA_SLOTS)
        dl_centers = torch.linspace(0.0, 2.0 * math.pi * (3.0 / 4.0), G_DELTA_SLOTS)
        self.register_buffer("th_slot_angles_16", th_centers)
        self.register_buffer("dl_slot_angles_4", dl_centers)

        rdm_m, rdm_lga, rdm_lgs, _, _, rdm_c, rdm_o = build_fan2024_toroidal_rdm_bank(i_idx, j_idx)
        self.register_buffer("rdm_models_171x120", rdm_m)
        self.register_buffer("rdm_lga_table_171", rdm_lga)
        self.register_buffer("rdm_lgs_table_171", rdm_lgs)
        self.register_buffer("rdm_chain_120", rdm_c)
        self.register_buffer("rdm_orth_120", rdm_o)

        cx, cy = torch.tensor(FREEEEG16_COORDS_X), torch.tensor(FREEEEG16_COORDS_Y)
        dx_120, dy_120 = cx[j_idx] - cx[i_idx], cy[j_idx] - cy[i_idx]
        dist_120 = torch.sqrt(dx_120 * dx_120 + dy_120 * dy_120 + 1e-6)
        dx_ref, dy_ref = REF_16_X - cx, REF_16_Y - cy
        dist_ref = torch.sqrt(dx_ref * dx_ref + dy_ref * dy_ref + 1e-6)
        dx_136, dy_136 = torch.cat([dx_120, dx_ref]), torch.cat([dy_120, dy_ref])
        dist_136 = torch.cat([dist_120, dist_ref])
        curl_136 = torch.cat([(cx[i_idx] * dy_120 - cy[i_idx] * dx_120) / 100.0, (cx * dy_ref - cy * dx_ref) / 100.0])
        self.register_buffer("ux_136", (dx_136 / dist_136) / float(NUM_PAIRS_136))
        self.register_buffer("uy_136", (dy_136 / dist_136) / float(NUM_PAIRS_136))
        self.register_buffer("curl_w_136", curl_136 / float(NUM_PAIRS_136))

        init_s = torch.ones(NUM_PAIRS) / math.sqrt(float(NUM_PAIRS))
        self.register_buffer("dc_state", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n50_z1", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n50_z2", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n100_z1", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n100_z2", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n150_z1", torch.zeros(NUM_CHANNELS))
        self.register_buffer("n150_z2", torch.zeros(NUM_CHANNELS))
        self.register_buffer("prev_x_17", torch.zeros(NUM_CHANNELS + 1))
        self.register_buffer("lp25_state_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("ch_rms_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("last_raw_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("eeg_ring_256x16", torch.zeros(256, NUM_CHANNELS))
        self.register_buffer("band_ring_256x6", torch.zeros(256, 6))
        self.register_buffer("psd_56_ema", torch.full((NUM_CONTENT_FREQS,), 1e-4))
        self.register_buffer("band_logp_ema", torch.zeros(6))
        self.register_buffer("aperiodic_slope", torch.tensor(1.2))
        self.register_buffer("rms_raw_uv", torch.tensor(0.0))
        self.register_buffer("rms_uv", torch.tensor(0.0))
        self.register_buffer("hum50_ratio", torch.tensor(0.0))
        self.register_buffer("sat_mask_16", torch.zeros(NUM_CHANNELS))
        self.register_buffer("sat_count", torch.tensor(0.0))

        for name in ("z_dl_re", "z_dl_im", "z_th_re", "z_th_im"):
            self.register_buffer(name, torch.zeros(NUM_CHANNELS))
        self.register_buffer("prev_p_dl_re", torch.tensor(1.0))
        self.register_buffer("prev_p_dl_im", torch.tensor(0.0))
        self.register_buffer("prev_p_th_re", torch.tensor(1.0))
        self.register_buffer("prev_p_th_im", torch.tensor(0.0))
        self.register_buffer("R_delta", torch.tensor(0.0))
        self.register_buffer("R_theta", torch.tensor(0.0))
        self.register_buffer("coherence_gate", torch.tensor(0.0))
        self.register_buffer("dl_freq_hz", torch.tensor(2.25))
        self.register_buffer("th_freq_hz", torch.tensor(5.80))
        self.register_buffer("th_dl_ratio", torch.tensor(2.5))
        self.register_buffer("dl_phase_01", torch.tensor(0.0))
        self.register_buffer("th_phase_01", torch.tensor(0.0))

        self.register_buffer("z1_re", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS + 1))
        self.register_buffer("z1_im", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS + 1))
        self.register_buffer("z_re", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS + 1))
        self.register_buffer("z_im", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS + 1))
        self.register_buffer("psi_re", torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS))
        self.register_buffer("psi_im", torch.zeros(NUM_CONTENT_FREQS, NUM_PAIRS))
        self.register_buffer("psi_ref_re", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))
        self.register_buffer("psi_ref_im", torch.zeros(NUM_CONTENT_FREQS, NUM_CHANNELS))

        self.register_buffer("C_bands_7x120", torch.zeros(NUM_BANDS, NUM_PAIRS))
        self.register_buffer("C_base_7x120", torch.zeros(NUM_BANDS, NUM_PAIRS))
        self.register_buffer("C_ref_7x16", torch.zeros(NUM_BANDS, NUM_CHANNELS))
        self.register_buffer("C_ref_base_7x16", torch.zeros(NUM_BANDS, NUM_CHANNELS))
        self.register_buffer("base_warmup_gpu", torch.tensor(1.0))

        self.register_buffer("L4_theta_slots_16x120", torch.zeros(L_THETA_SLOTS, NUM_PAIRS))
        self.register_buffer("L3_object_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("rank_subspaces_4x120", torch.zeros(4, NUM_PAIRS))
        self.register_buffer("wm_write_gate", torch.tensor(0.3))
        self.register_buffer("wm_clear_gate", torch.tensor(0.0))
        self.register_buffer("coripple_89hz_gate", torch.tensor(0.1))
        self.register_buffer("rip_base_coh", torch.tensor(0.20))
        self.register_buffer("rip_dev_coh", torch.tensor(0.04))
        self.register_buffer("beta_base_coh", torch.tensor(0.20))
        self.register_buffer("gam_base_coh", torch.tensor(0.20))
        self.register_buffer("prev_write_open", torch.tensor(0.0))

        self.register_buffer("M_word_64x120", torch.zeros(NUM_SLOTS, NUM_PAIRS))
        self.register_buffer("pred_down_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("u_mean_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("prev_u_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("vel_ema_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("vel_pow_120", torch.full((NUM_PAIRS,), 1e-4))
        self.register_buffer("fast_burst_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("hg_theta_re_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("hg_theta_im_120", torch.zeros(NUM_PAIRS))
        self.register_buffer("hg_theta_coh", torch.tensor(0.0))

        self.register_buffer("phase_consistency", torch.tensor(0.5))
        self.register_buffer("r_wm_brain", torch.tensor(2.0))
        self.register_buffer("s_state_120", init_s.clone())
        self.register_buffer("wave_vec_7x2", torch.zeros(NUM_BANDS, 2))
        self.register_buffer("wave_curl_7", torch.zeros(NUM_BANDS))
        self.register_buffer("wave_rel_cos_bg", torch.tensor(0.0))
        self.register_buffer("neural_rdm_16x16", torch.zeros(16, 16))
        self.register_buffer("wm_lga_deg", torch.tensor(90.0))
        self.register_buffer("wm_lgs", torch.tensor(0.8))
        self.register_buffer("rdm_fit_r", torch.tensor(0.0))
        self.register_buffer("wm_hrs", torch.tensor(0.0))
        self.register_buffer("region_probs_6", torch.full((6,), 1.0 / 6.0))

        self.register_buffer("_sim_step", torch.zeros(1))
        self.register_buffer("_sim_idx_8", torch.arange(8, dtype=torch.float32))
        self.register_buffer("_sim_x", cx * 0.08)
        self.register_buffer("_sim_y", cy * 0.08)

        self.to(self.device)
        self.set_eeg_fs(self.eeg_fs)

    @torch.no_grad()
    def set_gain_pga(self, gain_pga: float):
        g = max(1.0, float(gain_pga))
        self.gain_pga = g
        self.uv_scale = float((1.2 / g / 8388607.0) * 1e6)
        self.rail_uv_gpu.fill_(0.98 * (1.2 / g) * 1e6)

    @torch.no_grad()
    def set_sign_matrix_mode(self, enabled: bool):
        self.sign_matrix_gpu.fill_(1.0 if enabled else 0.0)

    @torch.no_grad()
    def set_eeg_fs(self, fs: float):
        fs = max(100.0, float(fs))
        self.eeg_fs = fs
        self.eeg_fs_gpu.fill_(fs)
        self.high_gamma_active_gpu.fill_(1.0 if fs >= 450.0 else 0.0)

        self.n50_coeffs_5.copy_(torch.tensor(build_notch_biquad_coeffs(self.mains_hz, fs, q=6.0), device=self.device))
        self.n100_coeffs_5.copy_(torch.tensor(build_notch_biquad_coeffs(self.mains_hz * 2.0, fs, q=12.0), device=self.device))
        self.n150_coeffs_5.copy_(torch.tensor(build_notch_biquad_coeffs(self.mains_hz * 3.0, fs, q=12.0), device=self.device))
        self.alpha_dc_gpu.fill_(1.0 - math.exp(-2.0 * math.pi * 0.5 / fs))
        self.alpha_lp25_gpu.fill_(min(0.40, 1.0 - math.exp(-2.0 * math.pi * 2.8 / fs)))

        dc, ds, dg, _ = build_resonator_coeffs(torch.tensor([2.1]), torch.tensor([1.4]), fs, self.fpga_sim_q15)
        tc, ts, tg, _ = build_resonator_coeffs(torch.tensor([5.8]), torch.tensor([2.4]), fs, self.fpga_sim_q15)
        self.dl_csg_3.copy_(torch.tensor([dc.item(), ds.item(), dg.item()], device=self.device))
        self.th_csg_3.copy_(torch.tensor([tc.item(), ts.item(), tg.item()], device=self.device))

        bws_pole = (self.bws_56.cpu() * 1.55).clamp(max=0.22 * fs)
        c_rot, s_rot, g_in, enbw = build_resonator_coeffs(self.freqs_56.cpu(), bws_pole, fs, self.fpga_sim_q15)
        self.c_rot.copy_(c_rot.to(self.device))
        self.s_rot.copy_(s_rot.to(self.device))
        self.g_in.copy_(g_in.to(self.device))
        self.enbw_gain_56.copy_((enbw * enbw).clamp(min=1e-6).to(self.device))

        f_safe = self.freqs_56.cpu().clamp(max=0.44 * fs)
        gw = (1.0 + 0.94 * 0.94 - 2.0 * 0.94 * torch.cos(2.0 * math.pi * f_safe / fs)).clamp(min=1e-4)
        wp = torch.ones(NUM_CONTENT_FREQS, dtype=torch.float32)
        wp[24:] = gw[24:]
        self.whiten_pow_56.copy_(wp.to(self.device))

        tau_56 = torch.tensor([0.100, 0.070, 0.050, 0.038, 0.028, 0.028, 0.024]).repeat_interleave(BINS_PER_GROUP)
        alpha_56 = (1.0 - torch.exp(-1.0 / (fs * tau_56).clamp(min=1.0))).clamp(0.010, 0.55).view(NUM_CONTENT_FREQS, 1)
        self.alpha_psi_56.copy_(alpha_56.to(self.device))

    @torch.no_grad()
    def unpack_freeeeg16_payload_gpu(self, payload_Mx48_uint8: torch.Tensor) -> torch.Tensor:
        b = payload_Mx48_uint8.to(device=self.device, dtype=torch.int32).view(-1, NUM_CHANNELS, 3)
        val = (b[:, :, 0] << 16) | (b[:, :, 1] << 8) | b[:, :, 2]
        return torch.where(val >= 0x800000, val - 0x1000000, val).to(torch.float32) * self.uv_scale

    @torch.no_grad()
    def synthesize_eeg_sample_gpu(self, n_samples: int = 1) -> torch.Tensor:
        t = (self._sim_step + self._sim_idx_8[:n_samples]) / self.eeg_fs_gpu
        self._sim_step.add_(float(n_samples))
        tc, sx, sy = t.unsqueeze(1), self._sim_x.unsqueeze(0), self._sim_y.unsqueeze(0)
        phi_dl = 2.0 * math.pi * (2.25 * tc + 0.08 * torch.sin(2.0 * math.pi * 0.04 * tc))
        phi_th = 2.6 * phi_dl
        th_g = 0.5 + 0.5 * torch.cos(phi_th)
        wf = sx * torch.cos(0.35 * tc) + sy * torch.sin(0.35 * tc)
        wf2 = sx * torch.sin(0.22 * tc) - sy * torch.cos(0.22 * tc)
        return (
            22.0 * torch.sin(phi_dl + 0.40 * wf)
            + 18.0 * torch.sin(phi_th + 0.50 * wf2)
            + 14.0 * torch.cos(2.0 * math.pi * 20.0 * tc - 0.65 * wf)
            + 13.0 * th_g * torch.sin(2.0 * math.pi * 72.0 * tc + 0.70 * wf2)
            + self.high_gamma_active_gpu * 9.0 * th_g * torch.sin(2.0 * math.pi * 142.0 * tc + 0.5 * sx - 0.3 * sy)
        )

    @staticmethod
    def _ciplv_real(psi_re: torch.Tensor, psi_im: torch.Tensor, eps_reg: float = 0.08) -> torch.Tensor:
        re_c = psi_re.clamp(-0.995, 0.995)
        return (psi_im * torch.rsqrt(1.0 - re_c * re_c + eps_reg)).clamp(-1.0, 1.0)

    @torch.no_grad()
    def step_single_gpu(self, x_t: torch.Tensor, **kwargs) -> torch.Tensor:
        self.last_raw_16.copy_(x_t)
        self.eeg_ring_256x16.copy_(torch.roll(self.eeg_ring_256x16, shifts=-1, dims=0))
        self.eeg_ring_256x16[-1].copy_(x_t)

        sat_now = (x_t.abs() >= self.rail_uv_gpu).to(torch.float32)
        self.sat_mask_16.copy_(sat_now)
        self.sat_count.copy_(sat_now.sum())

        self.dc_state.add_((x_t - self.dc_state) * self.alpha_dc_gpu)
        x_ac_raw = x_t - self.dc_state

        c50, c100, c150 = self.n50_coeffs_5, self.n100_coeffs_5, self.n150_coeffs_5
        y50 = c50[0] * x_ac_raw + self.n50_z1
        z1_50 = c50[1] * x_ac_raw - c50[3] * y50 + self.n50_z2
        self.n50_z2.copy_(c50[2] * x_ac_raw - c50[4] * y50); self.n50_z1.copy_(z1_50)

        y100 = c100[0] * y50 + self.n100_z1
        z1_100 = c100[1] * y50 - c100[3] * y100 + self.n100_z2
        self.n100_z2.copy_(c100[2] * y50 - c100[4] * y100); self.n100_z1.copy_(z1_100)

        x_ac = c150[0] * y100 + self.n150_z1
        z1_150 = c150[1] * y100 - c150[3] * x_ac + self.n150_z2
        self.n150_z2.copy_(c150[2] * y100 - c150[4] * x_ac); self.n150_z1.copy_(z1_150)

        self.ch_rms_16.lerp_(x_ac_raw.abs(), 0.04)
        rms_raw_now = torch.sqrt((x_ac_raw * x_ac_raw).mean() + 1e-6)
        rms_clean_now = torch.sqrt((x_ac * x_ac).mean() + 1e-6)
        self.rms_raw_uv.lerp_(rms_raw_now, 0.02)
        self.rms_uv.lerp_(rms_clean_now, 0.02)
        self.hum50_ratio.lerp_((torch.sqrt(((x_ac_raw - x_ac) ** 2).mean() + 1e-6) / (rms_raw_now + 1e-3)).clamp(0.0, 1.0), 0.02)
        self.lp25_state_16.lerp_(x_ac, self.alpha_lp25_gpu)

        x_safe = x_ac.clamp(-600.0, 600.0)
        auto_inv = 1.0 / self.rms_uv.clamp(min=8.0)
        xg = (x_safe * auto_inv).clamp(-4.0, 4.0)
        xth = ((x_safe - self.lp25_state_16) * auto_inv * 1.4).clamp(-4.0, 4.0)

        x_mean = x_safe.mean()
        x_17 = torch.cat([x_safe - x_mean, (-x_mean).view(1)], dim=0)
        x_white_17 = x_17 - 0.94 * self.prev_x_17
        self.prev_x_17.copy_(x_17)
        x_in = torch.where(self.is_hf_56x1 > 0.5, x_white_17.unsqueeze(0), x_17.unsqueeze(0)) * auto_inv

        ndl_r = self.dl_csg_3[0] * self.z_dl_re - self.dl_csg_3[1] * self.z_dl_im + self.dl_csg_3[2] * xg
        ndl_i = self.dl_csg_3[1] * self.z_dl_re + self.dl_csg_3[0] * self.z_dl_im
        nth_r = self.th_csg_3[0] * self.z_th_re - self.th_csg_3[1] * self.z_th_im + self.th_csg_3[2] * xth
        nth_i = self.th_csg_3[1] * self.z_th_re + self.th_csg_3[0] * self.z_th_im
        self.z_dl_re.copy_(ndl_r); self.z_dl_im.copy_(ndl_i)
        self.z_th_re.copy_(nth_r); self.z_th_im.copy_(nth_i)

        u_dl = torch.rsqrt(ndl_r * ndl_r + ndl_i * ndl_i + 1e-12)
        dl_kr, dl_ki = (ndl_r * u_dl).mean(), (ndl_i * u_dl).mean()
        r_dl_now = torch.sqrt(dl_kr * dl_kr + dl_ki * dl_ki + 1e-12).clamp(0.0, 1.0)
        p_dl_r, p_dl_i = dl_kr / (r_dl_now + 1e-6), dl_ki / (r_dl_now + 1e-6)

        u_th = torch.rsqrt(nth_r * nth_r + nth_i * nth_i + 1e-12)
        th_kr, th_ki = (nth_r * u_th).mean(), (nth_i * u_th).mean()
        r_th_now = torch.sqrt(th_kr * th_kr + th_ki * th_ki + 1e-12).clamp(0.0, 1.0)
        p_th_r, p_th_i = th_kr / (r_th_now + 1e-6), th_ki / (r_th_now + 1e-6)

        dphi_dl = torch.atan2(p_dl_i * self.prev_p_dl_re - p_dl_r * self.prev_p_dl_im, p_dl_r * self.prev_p_dl_re + p_dl_i * self.prev_p_dl_im)
        dphi_th = torch.atan2(p_th_i * self.prev_p_th_re - p_th_r * self.prev_p_th_im, p_th_r * self.prev_p_th_re + p_th_i * self.prev_p_th_im)
        self.prev_p_dl_re.copy_(p_dl_r); self.prev_p_dl_im.copy_(p_dl_i)
        self.prev_p_th_re.copy_(p_th_r); self.prev_p_th_im.copy_(p_th_i)

        inst_dl_hz = (dphi_dl.abs() * (self.eeg_fs_gpu / (2.0 * math.pi))).clamp(0.8, 3.5)
        inst_th_hz = (dphi_th.abs() * (self.eeg_fs_gpu / (2.0 * math.pi))).clamp(3.5, 9.5)
        self.R_delta.lerp_(r_dl_now, 0.05); self.R_theta.lerp_(r_th_now, 0.05)
        self.coherence_gate.lerp_((torch.sqrt(self.R_delta * self.R_theta + 1e-6) * 1.55 - 0.08).clamp(0.0, 1.0), 0.08)

        n1_re = self.c_rot * self.z1_re - self.s_rot * self.z1_im + self.g_in * x_in
        n1_im = self.s_rot * self.z1_re + self.c_rot * self.z1_im
        n_re = self.c_rot * self.z_re - self.s_rot * self.z_im + self.g_in * n1_re
        n_im = self.s_rot * self.z_re + self.c_rot * self.z_im + self.g_in * n1_im
        if self.fpga_sim_q15:
            n1_re, n1_im = quantize_q15(n1_re), quantize_q15(n1_im)
            n_re, n_im = quantize_q15(n_re), quantize_q15(n_im)
        self.z1_re.copy_(n1_re); self.z1_im.copy_(n1_im)
        self.z_re.copy_(n_re); self.z_im.copy_(n_im)

        mag2 = n_re * n_re + n_im * n_im
        inv_m = torch.rsqrt(mag2 + 1e-12)
        p_re_f32, p_im_f32 = n_re * inv_m, n_im * inv_m
        INV_SQRT2 = 0.70710678
        p_all_re = torch.where(self.sign_matrix_gpu > 0.5, torch.where(n_re >= 0.0, INV_SQRT2, -INV_SQRT2), p_re_f32)
        p_all_im = torch.where(self.sign_matrix_gpu > 0.5, torch.where(n_im >= 0.0, INV_SQRT2, -INV_SQRT2), p_im_f32)

        p_re, p_im = p_all_re[:, :NUM_CHANNELS], p_all_im[:, :NUM_CHANNELS]
        pr_r, pi_r = p_all_re[:, NUM_CHANNELS : NUM_CHANNELS + 1], p_all_im[:, NUM_CHANNELS : NUM_CHANNELS + 1]

        w6 = torch.stack([p_re[0:8].mean(), p_re[8:16].mean(), p_re[16:19].mean(), p_re[19:24].mean(), p_re[24:32].mean(), p_re[32:40].mean()])
        self.band_ring_256x6.copy_(torch.roll(self.band_ring_256x6, shifts=-1, dims=0))
        self.band_ring_256x6[-1].copy_(w6)

        psd_56 = (mag2[:, :NUM_CHANNELS].mean(dim=1)) / (self.enbw_gain_56 * self.whiten_pow_56)
        self.psd_56_ema.lerp_(psd_56, 0.08)
        bp6 = torch.stack([psd_56[0:8].mean(), psd_56[8:16].mean(), psd_56[16:19].mean(), psd_56[19:24].mean(), psd_56[24:32].mean(), psd_56[32:40].mean()])
        self.band_logp_ema.lerp_(torch.log(bp6 + 1e-7), 0.05)
        self.aperiodic_slope.lerp_((self.band_logp_ema * self.slope_w6).sum().clamp(-1.0, 4.5), 0.05)

        c_re = torch.bmm(p_re.unsqueeze(2), p_re.unsqueeze(1)) + torch.bmm(p_im.unsqueeze(2), p_im.unsqueeze(1))
        c_im = torch.bmm(p_im.unsqueeze(2), p_re.unsqueeze(1)) - torch.bmm(p_re.unsqueeze(2), p_im.unsqueeze(1))
        self.psi_re.add_((c_re.reshape(NUM_CONTENT_FREQS, 256).index_select(1, self.flat_triu_120) - self.psi_re) * self.alpha_psi_56)
        self.psi_im.add_((c_im.reshape(NUM_CONTENT_FREQS, 256).index_select(1, self.flat_triu_120) - self.psi_im) * self.alpha_psi_56)

        self.psi_ref_re.add_(((p_re * pr_r + p_im * pi_r) - self.psi_ref_re) * self.alpha_psi_56)
        self.psi_ref_im.add_(((p_im * pr_r - p_re * pi_r) - self.psi_ref_im) * self.alpha_psi_56)

        iplv_energy_56 = torch.sqrt((self.psi_im * self.psi_im).mean(dim=1) + 1e-10)
        iplv_7x8 = iplv_energy_56.view(NUM_BANDS, BINS_PER_GROUP)
        sub_w = (iplv_7x8 + 1e-4) / (iplv_7x8.sum(dim=1, keepdim=True) + 8e-4)

        plv_dl_hz = (torch.softmax(iplv_energy_56[0:8] * 8.0, dim=0) * self.freqs_56[0:8]).sum()
        plv_th_hz = (torch.softmax(iplv_energy_56[8:16] * 8.0, dim=0) * self.freqs_56[8:16]).sum()
        self.dl_freq_hz.lerp_((0.65 * plv_dl_hz + 0.35 * inst_dl_hz).clamp(0.9, 3.4), 0.035)
        self.th_freq_hz.lerp_((0.65 * plv_th_hz + 0.35 * inst_th_hz).clamp(3.8, 8.6), 0.040)
        self.th_dl_ratio.lerp_((self.th_freq_hz / self.dl_freq_hz.clamp(min=0.8)).clamp(1.5, 8.0), 0.05)

        dl_a = self.dl_phase_01 * (2.0 * math.pi)
        self.dl_phase_01.add_((self.dl_freq_hz / self.eeg_fs_gpu) + (0.055 * self.R_delta) * (p_dl_i * torch.cos(dl_a) - p_dl_r * torch.sin(dl_a))).remainder_(1.0)
        th_a = self.th_phase_01 * (2.0 * math.pi)
        self.th_phase_01.add_((self.th_freq_hz / self.eeg_fs_gpu) + (0.075 * self.R_theta) * (p_th_i * torch.cos(th_a) - p_th_r * torch.sin(th_a))).remainder_(1.0)

        psi_re_7 = (self.psi_re.view(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS) * sub_w.unsqueeze(-1)).sum(dim=1)
        psi_im_7 = (self.psi_im.view(NUM_BANDS, BINS_PER_GROUP, NUM_PAIRS) * sub_w.unsqueeze(-1)).sum(dim=1)
        C_7x120 = self._ciplv_real(psi_re_7, psi_im_7)
        C_ref_7 = self._ciplv_real(
            (self.psi_ref_re.view(NUM_BANDS, BINS_PER_GROUP, NUM_CHANNELS) * sub_w.unsqueeze(-1)).sum(dim=1),
            (self.psi_ref_im.view(NUM_BANDS, BINS_PER_GROUP, NUM_CHANNELS) * sub_w.unsqueeze(-1)).sum(dim=1),
        )

        c_hg_raw = C_7x120[6] * self.high_gamma_active_gpu
        self.hg_theta_re_120.lerp_(c_hg_raw * p_th_r, 0.04)
        self.hg_theta_im_120.lerp_(c_hg_raw * p_th_i, 0.04)
        hg_lock = (torch.sqrt(self.hg_theta_re_120 ** 2 + self.hg_theta_im_120 ** 2 + 1e-10) * 3.5).clamp(0.0, 1.0)
        self.hg_theta_coh.copy_(hg_lock.mean() * self.high_gamma_active_gpu)
        c_hg = c_hg_raw * hg_lock

        self.C_bands_7x120[:6].copy_(C_7x120[:6])
        self.C_bands_7x120[6].copy_(c_hg)
        self.C_ref_7x16.copy_(C_ref_7)

        C_7x136 = torch.cat([self.C_bands_7x120, C_ref_7], dim=1)
        wx_7, wy_7, wc_7 = torch.mv(C_7x136, self.ux_136), torch.mv(C_7x136, self.uy_136), torch.mv(C_7x136, self.curl_w_136)
        self.wave_vec_7x2.copy_(torch.stack([wx_7, wy_7], dim=1))
        self.wave_curl_7.copy_(wc_7)
        wb, wg = self.wave_vec_7x2[2], self.wave_vec_7x2[4]
        cos_bg = (wb * wg).sum() * torch.rsqrt((wb * wb).sum() * (wg * wg).sum() + 1e-10)
        self.wave_rel_cos_bg.lerp_(cos_bg.clamp(-1.0, 1.0), 0.08)

        self.base_warmup_gpu.mul_(0.996)
        alpha_base = 0.00025 + 0.035 * self.base_warmup_gpu
        self.C_base_7x120.lerp_(self.C_bands_7x120, alpha_base)
        self.C_ref_base_7x16.lerp_(self.C_ref_7x16, alpha_base)
        D_7x120 = self.C_bands_7x120 - 0.78 * self.C_base_7x120

        # ==============================================================================
        # HAWKINS TBT 2.0 + MILLER WM 2.0 + BIERI SLOW/FAST GAMMA + DICKEY 89.5 Hz Z-SCORE
        # ==============================================================================
        rip_rms_now = torch.sqrt((D_7x120[5] * D_7x120[5]).mean() + 1e-8)
        self.rip_base_coh.lerp_(rip_rms_now, 0.004)
        self.rip_dev_coh.lerp_((rip_rms_now - self.rip_base_coh).abs(), 0.004)
        rip_z = (rip_rms_now - self.rip_base_coh) / (self.rip_dev_coh + 0.012)
        coripple_now = torch.sigmoid((rip_z - 0.85) * 2.5)
        self.coripple_89hz_gate.lerp_(coripple_now, 0.22)

        coh_beta = torch.sqrt((D_7x120[2] * D_7x120[2]).mean() + 1e-8)
        th_rad = self.th_phase_01 * (2.0 * math.pi)
        # Bieri et al. (2014): FastG (retrospective/current encoding) vs SlowG (late-theta prospective retrieval)
        th_late_gate = (0.5 + 0.5 * torch.sin(th_rad - 0.5 * math.pi)).clamp(0.15, 1.0)
        u_retro_fast = 0.52 * D_7x120[4] + 0.38 * D_7x120[5] + 0.25 * D_7x120[6]
        u_prosp_slow = (0.65 * D_7x120[3] + 0.35 * D_7x120[1]) * th_late_gate
        u_superficial = 0.72 * u_retro_fast + 0.28 * u_prosp_slow

        coh_gam = torch.sqrt((u_superficial * u_superficial).mean() + 1e-8)
        self.beta_base_coh.lerp_(coh_beta, 0.004)
        self.gam_base_coh.lerp_(coh_gam, 0.004)
        rel_gam = (coh_gam - self.gam_base_coh) / (self.gam_base_coh + 0.02)
        rel_beta = (coh_beta - self.beta_base_coh) / (self.beta_base_coh + 0.02)

        theta_excit_gate = (0.60 + 0.40 * torch.cos(th_rad)).clamp(0.20, 1.0)
        write_gate_now = torch.sigmoid((rel_gam - 0.80 * rel_beta + 0.65 * (self.coripple_89hz_gate - 0.30)) * 3.5) * theta_excit_gate
        clear_gate_now = torch.sigmoid((rel_beta - 1.15 * rel_gam - 0.35) * 4.0)
        self.wm_write_gate.lerp_(write_gate_now, 0.22)
        self.wm_clear_gate.lerp_(clear_gate_now, 0.18)

        # Hawkins TBT 2.0 L6a Allocentric Theta-Phase Slots (16 slots addressed by true phi_theta)
        w_theta_16 = torch.softmax(4.5 * torch.cos(th_rad - self.th_slot_angles_16), dim=0)
        slot_upd_16x1 = (w_theta_16 * (0.04 + 0.45 * self.wm_write_gate)).unsqueeze(1)
        self.L4_theta_slots_16x120.add_(slot_upd_16x1 * (u_superficial.unsqueeze(0) - self.L4_theta_slots_16x120))

        # Hawkins L3 Object Pooling + Miller Synaptic Latch (syllabic timescale tau_WM ~ 220-300 ms, NOT 1067 ms!)
        l4_pooled_120 = 0.50 * self.L4_theta_slots_16x120.mean(dim=0) + 0.50 * (self.L4_theta_slots_16x120 * w_theta_16.unsqueeze(1)).sum(dim=0)
        is_latch_open = (self.wm_write_gate > 0.34).to(torch.float32)
        syn_write_lr = 0.015 + 0.16 * is_latch_open * self.wm_write_gate
        syn_clear_decay = 1.0 - 0.025 * self.wm_clear_gate
        self.L3_object_120.mul_(syn_clear_decay).lerp_(l4_pooled_120, syn_write_lr)

        # Chen (2024) & Yang & Yu (2026) Orthogonal-Rotational Rank Subspaces
        self.rank_subspaces_4x120[0].lerp_(u_superficial, 0.25)
        is_burst_onset = ((self.wm_write_gate > 0.46) & (self.prev_write_open <= 0.46)).to(torch.float32)
        self.prev_write_open.lerp_(self.wm_write_gate, 0.14)
        rot_rate = 0.008 + 0.25 * is_burst_onset
        r1_targ = torch.mv(self.R_rot_120x120, self.L3_object_120)
        r2_targ = torch.mv(self.R_rot_120x120, self.rank_subspaces_4x120[1])
        r3_targ = torch.mv(self.R_rot_120x120, self.rank_subspaces_4x120[2])
        self.rank_subspaces_4x120[3].lerp_(r3_targ, rot_rate * 0.5)
        self.rank_subspaces_4x120[2].lerp_(r2_targ, rot_rate * 0.7)
        self.rank_subspaces_4x120[1].lerp_(r1_targ, rot_rate)

        p_down_raw = 0.25 * D_7x120[1] + 0.25 * D_7x120[2] + 0.50 * self.L3_object_120
        self.pred_down_120.lerp_(p_down_raw, 0.15)
        a_up = u_superficial - 0.55 * self.pred_down_120
        self.fast_burst_120.copy_(a_up * (0.45 + 0.75 * self.wm_write_gate))

        dl_rad = self.dl_phase_01 * (2.0 * math.pi)
        w_delta_4 = torch.softmax(3.5 * torch.cos(dl_rad - self.dl_slot_angles_4), dim=0)
        w_64 = (w_delta_4[:, None] * w_theta_16[None, :]).reshape(NUM_SLOTS, 1)
        u_comb = self.L3_object_120 + 0.45 * a_up
        self.u_mean_120.lerp_(u_comb, alpha_base)
        u_dyn = u_comb - 0.78 * self.u_mean_120
        u_rms = torch.sqrt((u_dyn * u_dyn).mean() + 1e-8)
        u_now = u_dyn * (torch.tanh(u_rms * 2.8) / (u_rms * math.sqrt(float(NUM_PAIRS)) + 1e-6))
        self.M_word_64x120.add_((w_64 * (0.05 + 0.35 * self.wm_write_gate)) * (u_now.unsqueeze(0) - self.M_word_64x120))

        dv = u_now - self.prev_u_120
        self.prev_u_120.copy_(u_now)
        self.vel_ema_120.lerp_(dv, 0.25)
        self.vel_pow_120.lerp_(dv * dv, 0.08)
        pc_now = (((self.vel_ema_120 ** 2).sum() / (self.vel_pow_120.sum() + 1e-6)) * 2.1).clamp(0.0, 0.92)
        self.phase_consistency.lerp_(pc_now, 0.06)

        G4 = torch.mm(self.rank_subspaces_4x120, self.rank_subspaces_4x120.T)
        tr4 = torch.diagonal(G4).sum().clamp(min=1e-6)
        raw_rank = ((tr4 * tr4) / ((G4 * G4).sum() + 1e-8)).clamp(1.0, 4.0)
        snr_phi = (self.phase_consistency ** 2) / (1.0 - self.phase_consistency * 0.85).clamp(min=0.12)
        clean_gate = (1.0 - self.sat_count * 0.25).clamp(0.1, 1.0)
        self.r_wm_brain.lerp_((clean_gate * raw_rank * 0.65 * torch.log2(1.0 + snr_phi * 3.5) * (1.0 + 0.30 * self.coripple_89hz_gate)).clamp(0.0, 8.0), 0.08)

        sn = self.s_state_120 + 0.25 * (self.L3_object_120 - self.s_state_120) + 0.12 * a_up
        self.s_state_120.copy_(sn * torch.rsqrt((sn * sn).sum() + 1e-6))

        M16 = self.L4_theta_slots_16x120
        sq16 = (M16 * M16).sum(dim=1, keepdim=True)
        rdm16 = torch.sqrt((sq16 + sq16.T - 2.0 * torch.mm(M16, M16.T)).clamp(min=1e-6))
        self.neural_rdm_16x16.copy_(rdm16)
        rc = rdm16.reshape(256).index_select(0, self.flat_triu_120)
        rc = rc - rc.mean()
        ru = rc * torch.rsqrt((rc * rc).sum() + 1e-6)
        corr171 = torch.mv(self.rdm_models_171x120, ru)
        wm = torch.softmax(corr171 * 12.0, dim=0)
        self.rdm_fit_r.lerp_(corr171.amax().clamp(0.0, 1.0), 0.08)
        self.wm_lga_deg.lerp_((wm * self.rdm_lga_table_171).sum(), 0.08)
        self.wm_lgs.lerp_((wm * self.rdm_lgs_table_171).sum(), 0.08)
        self.wm_hrs.lerp_((ru * self.rdm_orth_120).sum() - (ru * self.rdm_chain_120).sum(), 0.08)
        return self.s_state_120


CanonicalJEPAWMCore = ThousandBrainsWMCore

```

# neuro_wm_probe.py
```neuro_wm_probe.py
#!/usr/bin/env python3
"""
neuro_wm_probe.py — 100% Real-Time, Zero-Pause, Zero-Leakage Continuous 4,000-Column Probe
- ZERO pauses: audio stream, column dynamics, and causal Online RLS decoding run continuously from t = 0.000 s.
- ZERO fake audio: Left Ear ALWAYS synthesizes strictly what the online brain decoder (`W_rls^T @ x_brain(t)`)
  reads from your EEG right now — never `guide_np`!
- Models the binaural projection into the Left Hemisphere (67% Contralateral R-Ear + 33% Ipsilateral L-Ear
  Decoder Feedback Echo) continuously in real time.
"""

from __future__ import annotations
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_wm_core_universal import ThousandBrainsWMCore
from neuro_wm_geometry import NUM_CHANNELS, NUM_PAIRS, build_hodge_26mm_basis
from neuro_noise_basis import SpectralStochasticBasisGPU
from neuro_talker_sim import BiophysicalEEGSymGPU, SimWM7BandGPU

TWO_PI = 2.0 * math.pi
HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"
BAND_NAMES = (
    "Band0 Delta  (1-3 Hz)  ",
    "Band1 Theta  (4-8 Hz)  ",
    "Band2 AlpBet (9-29 Hz) ",
    "Band3 SlowG  (31-55 Hz)",
    "Band4 FastG  (58-94 Hz)",
    "Band5 Ripple (80-99 Hz)",
    "Band6 HighG (108-180Hz)",
)


def select_out_device(sd, req: str | None):
    devs = sd.query_devices()
    if req is not None:
        return int(req) if req.isdigit() else req
    for pref in ("pipewire", "pulse", "default"):
        for idx, d in enumerate(devs):
            if d.get("max_output_channels", 0) >= 2 and pref in d.get("name", "").lower():
                return idx
    return None


class IndependentLeftEarSynthGPU(nn.Module):
    """
    100% независимый синтезатор для ЛЕВОГО уха. Не имеет доступа к правому уху (`guide_np`)!
    Генерирует звук исключительно из 6 предсказанных мозгом параметров [f1, f2, f3, f0, voiced, amp].
    """

    def __init__(self, U_120x120: torch.Tensor, audio_fs: int = 48000, hop_size: int = 512, device=None):
        super().__init__()
        self.device = device or U_120x120.device
        self.audio_fs = int(audio_fs)
        self.hop_size = int(hop_size)
        nb = SpectralStochasticBasisGPU(U_120x120, audio_fs=audio_fs, block_size=hop_size, device=self.device)
        self.register_buffer("noise_bands_32xL", nb.noise_bands_32xL.clone())
        self.noise_len = self.noise_bands_32xL.shape[1]
        self.register_buffer("harm_k_36", torch.arange(1, 37, device=self.device, dtype=torch.float32))
        self.register_buffer("harm_disp", torch.arange(1, 37, device=self.device, dtype=torch.float32) * 0.22)
        self.register_buffer("t_idx", torch.arange(1, hop_size + 1, device=self.device, dtype=torch.float32))
        self.register_buffer("t_idx_long", torch.arange(hop_size, device=self.device, dtype=torch.long))
        self.register_buffer("phase_acc", torch.tensor(0.0, device=self.device))
        self.register_buffer("noise_ptr", torch.tensor(0, dtype=torch.long, device=self.device))
        self.register_buffer("s_f1", torch.tensor(500.0, device=self.device))
        self.register_buffer("s_f2", torch.tensor(1500.0, device=self.device))
        self.register_buffer("s_f3", torch.tensor(2500.0, device=self.device))
        self.register_buffer("s_f0", torch.tensor(135.0, device=self.device))
        self.register_buffer("s_vo", torch.tensor(0.5, device=self.device))
        self.register_buffer("s_amp", torch.tensor(0.0, device=self.device))
        self.to(self.device)

    @torch.no_grad()
    def synthesize_from_brain_params(self, y_pred_6: torch.Tensor) -> torch.Tensor:
        f1_t = (y_pred_6[0] * 1000.0).clamp(220.0, 4200.0)
        f2_t = (y_pred_6[1] * 2500.0).clamp(600.0, 5500.0)
        f3_t = (y_pred_6[2] * 3500.0).clamp(1800.0, 6500.0)
        f0_t = (y_pred_6[3] * 200.0).clamp(90.0, 220.0)
        vo_t = y_pred_6[4].clamp(0.0, 1.0)
        amp_t = y_pred_6[5].clamp(0.0, 1.0)

        self.s_f1.lerp_(f1_t, 0.35)
        self.s_f2.lerp_(f2_t, 0.35)
        self.s_f3.lerp_(f3_t, 0.35)
        self.s_f0.lerp_(f0_t, 0.35)
        self.s_vo.lerp_(vo_t, 0.35)
        self.s_amp.lerp_(amp_t, 0.35)

        inc = self.s_f0 * (TWO_PI / float(self.audio_fs))
        ph = (self.phase_acc + inc * self.t_idx).remainder(TWO_PI)
        self.phase_acc.copy_(ph[-1])

        f_h = self.harm_k_36 * self.s_f0
        def _lor(fc: torch.Tensor, bw: float):
            r = f_h / fc
            return 1.0 / torch.sqrt((1.0 - r * r) ** 2 + (r / (fc / bw)) ** 2 + 0.025)

        amps = (_lor(self.s_f1, 95.0) + 0.70 * _lor(self.s_f2, 130.0) + 0.35 * _lor(self.s_f3, 180.0)) / (self.harm_k_36 ** 1.15)
        voiced_wave = torch.mv(torch.sin(ph[:, None] * self.harm_k_36[None, :] + self.harm_disp[None, :]), amps) * 0.068

        n_idx = (self.noise_ptr + self.t_idx_long).remainder(self.noise_len)
        self.noise_ptr.copy_((self.noise_ptr + self.hop_size).remainder(self.noise_len))
        fric = self.noise_bands_32xL[4:14].index_select(1, n_idx).mean(dim=0) * 0.42
        return ((voiced_wave * self.s_vo + fric * (1.0 - self.s_vo)) * self.s_amp).clamp(-1.0, 1.0)


@torch.no_grad()
def compute_continuous_stream_mi_bps(
    X_stream_TxD: torch.Tensor,
    Y_stream_TxK: torch.Tensor,
    fps_stream: float,
    lag_frames: int = 0,
    lam: float = 35.0,
) -> tuple[float, float]:
    """
    lag_frames > 0: X[lag:] отвечает на звук Y[:-lag] (после звука).
    lag_frames < 0: X[:lag] предсказывает звук Y[-lag:] (до звука).
    """
    if lag_frames > 0:
        X = X_stream_TxD[lag_frames:]
        Y = Y_stream_TxK[:-lag_frames]
    elif lag_frames < 0:
        X = X_stream_TxD[:lag_frames]
        Y = Y_stream_TxK[-lag_frames:]
    else:
        X, Y = X_stream_TxD, Y_stream_TxK

    N = X.shape[0]
    device = X.device
    Y_pred = torch.zeros_like(Y)
    n_folds = 5
    fold_sz = N // n_folds

    for f in range(n_folds):
        i0 = f * fold_sz
        i1 = N if f == n_folds - 1 else (f + 1) * fold_sz
        mask_tr = torch.ones(N, dtype=torch.bool, device=device)
        mask_tr[i0:i1] = False

        X_tr, Y_tr = X[mask_tr], Y[mask_tr]
        X_te = X[i0:i1]
        mu_x = X_tr.mean(dim=0, keepdim=True)
        sd_x = X_tr.std(dim=0, keepdim=True) + 1e-4
        X_tr_n = (X_tr - mu_x) / sd_x
        X_te_n = (X_te - mu_x) / sd_x

        D = X_tr_n.shape[1]
        C_xx = torch.mm(X_tr_n.T, X_tr_n) + lam * torch.eye(D, device=device)
        W = torch.linalg.solve(C_xx, torch.mm(X_tr_n.T, Y_tr))
        Y_pred[i0:i1] = torch.mm(X_te_n, W)

    vy_p = Y_pred - Y_pred.mean(dim=0, keepdim=True)
    vy_t = Y - Y.mean(dim=0, keepdim=True)
    r_k = (vy_p * vy_t).sum(dim=0) * torch.rsqrt(vy_p.pow(2).sum(dim=0) * vy_t.pow(2).sum(dim=0) + 1e-8)
    mean_r = float(r_k.clamp(-0.99, 0.99).mean().item())

    r2_pos = (r_k.clamp(min=0.0) ** 2).clamp(max=0.95)
    bits_per_frame = float((-0.5 * torch.log2(1.0 - r2_pos)).mean().item())
    bps = bits_per_frame * min(fps_stream, 6.0)
    return mean_r, bps


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    parser = argparse.ArgumentParser(description="100% Real-Time, Zero-Pause, Zero-Leakage 4,000-Column Probe")
    parser.add_argument("--duration", "--sec", type=float, default=60.0)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--gain", type=float, default=32.0)
    parser.add_argument("--audio-out", type=str, default=None)
    parser.add_argument("--mute-left-echo", action="store_true", default=False, help="Отключить левое ухо")
    parser.add_argument("--null-shuffle", action="store_true", default=False, help="Перемешать диполи ЭЭГ (проверка на отсутствие фейка)")
    parser.add_argument("--sim", action="store_true", default=False)
    args = parser.parse_args()

    total_sec = (float(args.trials) * 0.50) if args.trials is not None else float(args.duration)

    import sounddevice as sd
    device = torch.device("cuda:0")
    audio_fs = 48000
    hop_size = 512
    U_120, _ = build_hodge_26mm_basis()
    U_120 = U_120.to(device)
    U_grad_15 = U_120[:15]
    U_curl_105 = U_120[15:]
    U_comp_16 = U_120[:16]

    gain = float(args.gain)
    eeg_fs = 250.0
    if (not args.sim) and os.path.exists(HW_STATE_FILE):
        try:
            with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                hw = json.load(f)
            if time.time() - float(hw.get("ts", 0)) < 3600:
                gain = float(hw.get("gain", gain))
                eeg_fs = float(hw.get("sps", eeg_fs))
        except Exception:
            pass

    inlet = None
    uv_scale = 1.0
    if not args.sim:
        from pylsl import StreamInlet, resolve_streams, cf_int32
        print("🔍 Waiting for 16-ch FreeEEG16 LSL stream...", flush=True)
        while inlet is None:
            st = [s for s in resolve_streams(wait_time=0.8) if s.channel_count() == NUM_CHANNELS]
            if st:
                inlet = StreamInlet(st[0], max_buflen=4, max_chunklen=16, recover=True)
                nom = float(inlet.info().nominal_srate())
                eeg_fs = 500.0 if nom > 350.0 else 250.0
                is_int32 = (inlet.info().channel_format() == cf_int32)
                uv_scale = ((1.2 / gain / 8388607.0) * 1e6) if is_int32 else 1.0
                print(f"📡 Connected: {st[0].name()} @ {eeg_fs:.0f} Hz (PGA={gain:.0f}x)", flush=True)

    core = ThousandBrainsWMCore(eeg_fs=eeg_fs, gain_pga=gain, device=device)
    sim_wm = SimWM7BandGPU(U_120, audio_fs=audio_fs, hop_size=hop_size, lead_ms=0.0)
    left_synth = IndependentLeftEarSynthGPU(U_120, audio_fs=audio_fs, hop_size=hop_size, device=device)
    bio_eeg = BiophysicalEEGSymGPU(sim_wm, eeg_fs=eeg_fs, lag_ms=75.0, snr=1.0, hum_uv=18.0) if args.sim else None

    sx = torch.zeros(NUM_CHANNELS, device=device)
    mic_hop_gpu = torch.zeros(hop_size, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(3):
            if bio_eeg is not None:
                bio_eeg.step_sample_gpu(sx, sim_wm.sim_time)
            core.step_single_gpu(sx)
            sim_wm.step_mic_only(mic_hop_gpu, advance_time=True)
    stream.synchronize()

    g_eeg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_eeg, stream=stream), torch.no_grad():
        if bio_eeg is not None:
            bio_eeg.step_sample_gpu(sx, sim_wm.sim_time)
        core.step_single_gpu(sx)

    g_aud = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_aud, stream=stream), torch.no_grad():
        sim_wm.step_mic_only(mic_hop_gpu, advance_time=True)
    stream.synchronize()
    sim_wm.sim_time.zero_()

    # Real-Time Online RLS Decoder (ZERO pauses! Starts immediately at t = 0.000 s!)
    D_rls = 65
    lam_rls = 80.0
    gamma_rls = 0.9985
    P_rls = torch.eye(D_rls, device=device) / lam_rls
    W_rls = torch.zeros((D_rls, 6), device=device)
    x_rls_mean = torch.zeros(D_rls - 1, device=device)
    perm_120 = torch.randperm(NUM_PAIRS, device=device)

    out_dev = select_out_device(sd, args.audio_out)
    print(
        f"\n🌊 [ZERO-PAUSE REAL-TIME STREAM] {total_sec:.0f}s @ {eeg_fs:.0f} Hz {'[NULL-SHUFFLE ON!]' if args.null_shuffle else ''}\n"
        f"   ПРАВОЕ УХО = Пример (67% в левое полушарие)\n"
        f"   ЛЕВОЕ УХО  = ВСЕГДА только то, что декодер прямо сейчас читает из мозга (никаких пауз, 0% фейка!)",
        flush=True,
    )

    stream_L3 = []
    stream_bands_7x120 = []
    stream_rank1 = []
    stream_aud_R = []
    stream_aud_L_decoded = []

    stream_theta_autonomy = []
    stream_coripple_89 = []
    stream_miller_gate = []
    stream_hodge_grad = []
    stream_hodge_curl = []
    stream_l3_vel = []
    stream_l4_vel = []

    prev_L3 = torch.zeros(NUM_PAIRS, device=device)
    prev_L4 = torch.zeros((16, NUM_PAIRS), device=device)
    y_pred_live = torch.zeros(6, device=device)
    r_hist_ring = []
    l_hist_ring = []
    ECHO_FRAMES = 3    # ~128 ms ipsilateral Left-Ear echo re-entry
    BRAIN_LAG_FR = 4   # ~170 ms auditory -> Left Hemisphere cortical response lag

    t_start = time.perf_counter()
    last_print_t = t_start
    sim_eeg_acc = 0.0
    hop_count = 0
    frame_idx = 0

    with sd.OutputStream(samplerate=audio_fs, device=out_dev, channels=2, dtype="float32", latency="low") as ostream:
        while (time.perf_counter() - t_start) < total_sec:
            with torch.cuda.stream(stream), torch.no_grad():
                g_aud.replay()
                if args.sim:
                    sim_eeg_acc += (eeg_fs * hop_size) / float(audio_fs)
                    while sim_eeg_acc >= 1.0:
                        sim_eeg_acc -= 1.0
                        g_eeg.replay()
                else:
                    chunk, _ = inlet.pull_chunk(timeout=0.0, max_samples=12)
                    if chunk:
                        arr = np.asarray(chunk, dtype=np.float32) * float(uv_scale)
                        for r_i in range(arr.shape[0]):
                            sx.copy_(torch.from_numpy(arr[r_i]).to(device))
                            g_eeg.replay()

                l3_now = core.L3_object_120.clone()
                gate_now = float(core.wm_write_gate.item())
                rip_now = float(core.coripple_89hz_gate.item())

                # Left ear ALWAYS outputs ONLY what the brain decoder currently predicts (ZERO mute pause, ZERO guide_np!)
                if args.mute_left_echo:
                    left_ear_np = np.zeros(hop_size, dtype=np.float32)
                else:
                    left_ear_np = left_synth.synthesize_from_brain_params(y_pred_live).cpu().numpy()

                guide_np = mic_hop_gpu.cpu().numpy()
                stereo_blk = np.zeros((hop_size, 2), dtype=np.float32)
                stereo_blk[:, 1] = guide_np * 0.55   # Right Ear (Target Example)
                stereo_blk[:, 0] = left_ear_np       # Left Ear (100% Brain-Decoded Live Output)

            stream.synchronize()
            ostream.write(stereo_blk)
            hop_count += 1

            # Continuous 23.4375 Hz readout & causal online RLS update from frame 0
            if (hop_count & 3) == 0:
                with torch.no_grad():
                    frame_idx += 1
                    d_now = (core.C_bands_7x120 - 0.78 * core.C_base_7x120).clone()
                    l3_use = l3_now.index_select(0, perm_120) if args.null_shuffle else l3_now
                    d_use = d_now.index_select(1, perm_120) if args.null_shuffle else d_now
                    r1_now = core.rank_subspaces_4x120[1].clone()

                    aud_r_vec = torch.stack([
                        sim_wm.f1 / 1000.0, sim_wm.f2 / 2500.0, sim_wm.f3 / 3500.0,
                        sim_wm.f0 / 200.0, sim_wm.voiced, sim_wm.amp,
                    ])

                    # 1. Online mean centering from frame 1 (no pause needed!)
                    x_raw_64 = torch.cat([
                        torch.mv(U_comp_16, l3_use),
                        torch.mv(U_comp_16, d_use[1]),
                        torch.mv(U_comp_16, d_use[4]),
                        torch.mv(U_comp_16, d_use[5]),
                    ], dim=0)
                    alpha_mu = max(0.01, 1.0 / float(frame_idx))
                    x_rls_mean.lerp_(x_raw_64, alpha_mu)
                    x_feat = torch.cat([x_raw_64 - x_rls_mean, torch.ones(1, device=device)], dim=0)

                    # 2. STRICT CAUSAL PREQUENTIAL PREDICTION (BEFORE updating W_rls!)
                    y_pred_now = torch.mv(W_rls.T, x_feat)
                    y_pred_live.lerp_(y_pred_now, 0.55)

                    r_hist_ring.append(aud_r_vec)
                    l_hist_ring.append(y_pred_now.clamp(0.0, 1.5))

                    # 3. Immediate causal Online RLS update (begins as soon as physical lag buffer fills!)
                    if len(r_hist_ring) > 1:
                        r_idx = max(0, len(r_hist_ring) - 1 - BRAIN_LAG_FR)
                        l_idx = max(0, len(l_hist_ring) - 1 - BRAIN_LAG_FR - ECHO_FRAMES)
                        y_r_lag = r_hist_ring[r_idx]
                        y_l_echo = l_hist_ring[l_idx]
                        y_target_binaural = y_r_lag if args.mute_left_echo else (0.67 * y_r_lag + 0.33 * y_l_echo)

                        px = torch.mv(P_rls, x_feat)
                        denom = gamma_rls + torch.dot(x_feat, px)
                        k_gain = px / denom
                        err_6 = y_target_binaural - torch.mv(W_rls.T, x_feat)
                        W_rls.add_(torch.outer(k_gain, err_6))
                        P_rls.sub_(torch.outer(k_gain, px)).div_(gamma_rls)
                        P_rls.copy_(0.5 * (P_rls + P_rls.T))

                    e_grad_per_mode = float(torch.mv(U_grad_15, l3_now).pow(2).mean().item())
                    e_curl_per_mode = float(torch.mv(U_curl_105, l3_now).pow(2).mean().item())
                    e_tot = e_grad_per_mode + e_curl_per_mode + 1e-8

                    dl3 = float((l3_now - prev_L3).pow(2).mean().sqrt().item())
                    dl4 = float((core.L4_theta_slots_16x120 - prev_L4).pow(2).mean().sqrt().item())
                    prev_L3.copy_(l3_now)
                    prev_L4.copy_(core.L4_theta_slots_16x120)

                    stream_L3.append(l3_use)
                    stream_bands_7x120.append(d_use)
                    stream_rank1.append(r1_now)
                    stream_aud_R.append(aud_r_vec)
                    stream_aud_L_decoded.append(y_pred_now.clone())

                    stream_theta_autonomy.append(1.0 - float(core.R_theta.item()))
                    stream_coripple_89.append(rip_now)
                    stream_miller_gate.append(gate_now)
                    stream_hodge_grad.append(e_grad_per_mode / e_tot)
                    stream_hodge_curl.append(e_curl_per_mode / e_tot)
                    stream_l3_vel.append(dl3)
                    stream_l4_vel.append(dl4)

            now_t = time.perf_counter()
            if (now_t - last_print_t) >= 2.0 and len(stream_L3) >= 8:
                last_print_t = now_t
                el = now_t - t_start
                g_m = float(np.mean(stream_miller_gate[-24:]))
                rp_m = float(np.mean(stream_coripple_89[-24:]))
                aut_m = float(np.mean(stream_theta_autonomy[-24:]))
                pred_amp_m = float(y_pred_live[5].clamp(0.0, 1.0).item())
                pred_f1_m = float((y_pred_live[0] * 1000.0).clamp(220.0, 4200.0).item())
                print(
                    f"  [{el:4.1f}s/{total_sec:.0f}s] L_Ear(Amp={pred_amp_m:.2f} F1={pred_f1_m:4.0f}Hz) | "
                    f"Gate={g_m:.2f} CoRip89={rp_m:.2f} ClockAut={aut_m:.2f} R_WM={core.r_wm_brain.item():.2f}",
                    flush=True,
                )

    fps_stream = (audio_fs / float(hop_size)) / 4.0
    dt_frame_ms = 1000.0 / fps_stream

    L3_Tx120 = torch.stack(stream_L3, dim=0)
    Bands_Tx7x120 = torch.stack(stream_bands_7x120, dim=0)
    Rank1_Tx120 = torch.stack(stream_rank1, dim=0)
    Aud_R_Tx6 = torch.stack(stream_aud_R, dim=0)
    Aud_L_dec_Tx6 = torch.stack(stream_aud_L_decoded, dim=0)
    X_full_TxD = torch.cat([L3_Tx120, Bands_Tx7x120.reshape(L3_Tx120.shape[0], -1), Rank1_Tx120], dim=-1)

    # Full-stream causal online prequential correlation (no dropped warmup seconds!)
    p_r = Aud_L_dec_Tx6[BRAIN_LAG_FR:]
    t_r = Aud_R_Tx6[:-BRAIN_LAG_FR]
    vp = p_r - p_r.mean(dim=0, keepdim=True)
    vt = t_r - t_r.mean(dim=0, keepdim=True)
    r_online_vec = (vp * vt).sum(dim=0) * torch.rsqrt(vp.pow(2).sum(dim=0) * vt.pow(2).sum(dim=0) + 1e-8)
    online_preq_r = float(r_online_vec.clamp(-0.99, 0.99).mean().item())
    online_amp_r = float(r_online_vec[5].clamp(-0.99, 0.99).item())

    L3_u = F.normalize(L3_Tx120, p=2, dim=-1)
    acf_lags = [float((L3_u[:-lg] * L3_u[lg:]).sum(dim=-1).mean().item()) for lg in range(1, min(25, L3_u.shape[0] // 3))]
    acf_np = np.asarray(acf_lags)
    half_idx = int(np.argmax(acf_np < 0.50)) if np.any(acf_np < 0.50) else len(acf_np)
    tau_L3_ms = max(dt_frame_ms, (half_idx + 1) * dt_frame_ms)

    s_vals = torch.linalg.svdvals(L3_Tx120 - L3_Tx120.mean(dim=0, keepdim=True))
    p_svd = (s_vals ** 2) / ((s_vals ** 2).sum() + 1e-12)
    eff_dim_L3 = float(torch.exp(-(p_svd * torch.log(p_svd + 1e-12)).sum()).item())

    rip_arr = np.asarray(stream_coripple_89)
    rip_thresh = max(0.35, float(np.percentile(rip_arr, 75)))
    in_rip = (rip_arr >= rip_thresh).astype(np.int32)
    rip_onsets = int(np.sum((in_rip[1:] == 1) & (in_rip[:-1] == 0)))
    coripple_rate_hz = rip_onsets / max(1.0, total_sec)
    mean_rip_dur_ms = (float(np.mean(in_rip)) * total_sec * 1000.0) / max(1, rip_onsets)

    lag_steps = list(range(-8, 9))
    best_r, best_bps, best_lag_ms, best_lag_step = -1.0, 0.0, 0.0, 0
    lag_profile_str = []
    for l_st in lag_steps:
        r_l, bps_l = compute_continuous_stream_mi_bps(X_full_TxD, Aud_R_Tx6, fps_stream, lag_frames=l_st)
        l_ms = l_st * dt_frame_ms
        if l_st % 2 == 0:
            lag_profile_str.append(f"{l_ms:+4.0f}ms:{r_l:+.2f}")
        if r_l > best_r:
            best_r, best_bps, best_lag_ms, best_lag_step = r_l, bps_l, l_ms, l_st

    T_tot = Aud_R_Tx6.shape[0]
    null_rs = []
    for sh in np.linspace(25, max(26, T_tot - 25), 50).round().astype(int):
        r_n, _ = compute_continuous_stream_mi_bps(
            X_full_TxD, torch.roll(Aud_R_Tx6, shifts=int(sh), dims=0), fps_stream, lag_frames=best_lag_step
        )
        null_rs.append(r_n)
    null_r_mean = float(np.mean(null_rs))
    p_val_stream = float((sum(1 for rn in null_rs if rn >= best_r) + 1) / (len(null_rs) + 1))

    r_L3_only, _ = compute_continuous_stream_mi_bps(L3_Tx120, Aud_R_Tx6, fps_stream, lag_frames=best_lag_step, lam=15.0)
    r_rank1_mem, _ = compute_continuous_stream_mi_bps(Rank1_Tx120, Aud_R_Tx6, fps_stream, lag_frames=best_lag_step + 5, lam=15.0)
    l3_stab_ratio = float(np.mean(stream_l4_vel)) / max(1e-5, float(np.mean(stream_l3_vel)))

    print("\n" + "=" * 98)
    print(f"  ZERO-PAUSE REAL-TIME 4,000-COLUMN & BINAURAL REPORT ({total_sec:.1f}s{' | NULL SHUFFLE' if args.null_shuffle else ''})")
    print("=" * 98)
    print(f"  1. [LIVE HONEST LEFT-EAR PREQUENTIAL DECODER (ALWAYS ON, ZERO `guide_np` ACCESS!)]:")
    print(f"     Online Causal Prequential Corr r     : mean r = {online_preq_r:+.3f} | Amplitude Env r = {online_amp_r:+.3f}")
    print("-" * 98)
    print(f"  2. [COLONY AUTONOMY, 89.5 Hz CO-RIPPLES & HAWKINS L3 LIFETIME]:")
    print(f"     Local Theta Autonomy (1 - R_θ)       : {np.mean(stream_theta_autonomy)*100:4.1f}% | Co-Ripples = {coripple_rate_hz:4.2f}/s ({mean_rip_dur_ms:.0f} ms)")
    print(f"     Intrinsic L3 Consensus Lifetime τ_WM : {tau_L3_ms:5.0f} ms | L3 Stability = {l3_stab_ratio:4.2f}x | D_eff = {eff_dim_L3:5.2f}")
    print(f"     Per-Mode Cortical Wave Topology      : Planar Gradient = {np.mean(stream_hodge_grad)*100:4.1f}% | Spiral Vortex Curl = {np.mean(stream_hodge_curl)*100:4.1f}%")
    print("-" * 98)
    print(f"  3. [PURE 67% RIGHT-EAR CONTRALATERAL STREAM CV (+50x Circular Null, ZERO Echo Leak!)]:")
    print(f"     Note: +ms = Brain responds AFTER sound | -ms = Anticipatory / cyclic")
    print(f"     Full Column Stream Corr r @ {best_lag_ms:+4.0f}ms   : r = {best_r:+.3f} (Null r = {null_r_mean:+.3f}, p = {p_val_stream:.3f}){' ★' if p_val_stream<0.05 else ''} | Bitrate = {best_bps:4.2f} bps")
    print(f"     Hawkins L3 Object Stream Alone       : r = {r_L3_only:+.3f} | Chen/Yang Rotational Rank-1 (+210ms): r = {r_rank1_mem:+.3f}")
    print(f"     Continuous Lag Profile (-340..+340ms): {'  '.join(lag_profile_str)}")
    print("-" * 98)
    print("  4. [CONTINUOUS STREAM PER-BAND BREAKDOWN (Pure Right-Ear Target, 120 Dipoles Pure-Phase)]:")
    for b in range(7):
        if b == 6 and eeg_fs < 450.0:
            print(f"     {BAND_NAMES[b]} | [OFF @ 250 SPS — run --sps 500 to unlock!]")
            continue
        rb, bps_b = compute_continuous_stream_mi_bps(Bands_Tx7x120[:, b, :], Aud_R_Tx6, fps_stream, lag_frames=best_lag_step, lam=18.0)
        print(f"     {BAND_NAMES[b]} | Stream r = {rb:+.3f} | Stream Bitrate = {bps_b:4.2f} bps{' ★' if rb > null_r_mean + 0.05 else ''}")
    print("=" * 98)


if __name__ == "__main__":
    main()

```

# neuro_voice_hypermaze.py
```neuro_voice_hypermaze.py
#!/usr/bin/env python3
"""
neuro_voice_hypermaze.py — 100% GPU-Locked Zero-Copy CUDA-OpenGL 24-D Voice Hyper-Labyrinth
- ZERO Pygame, ZERO CPU rendering, ZERO .item()/.cpu() sync stalls in the compute or render path!
- Entire 5-level Wave Cortex + 4,096-col Lead-Field EEG + ThousandBrainsWMCore + Virtual Thalamus
  + 32-maze bank + 24-D corridor navigation + 128x128 GL_R32F texture packing run inside ONE CUDAGraph!
- 60 FPS rendering runs 100% in a single GLSL 330 Core shader fed via cuMemcpyDtoDAsync_v2 (VRAM -> PBO).
- Keys: [F4] Next Maze | [F5] Toggle Path | [N] Null-Shuffle | [M] Mute Guide | [F] Freeze Q | [S] Save | [0..7] Preview
"""

from __future__ import annotations
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
from collections import deque
import ctypes
import json
import math
import shutil
import subprocess
import sys
import threading
import time
import wave
import numpy as np
import torch
import torch.nn.functional as F
from PyQt6.QtCore import QCoreApplication, Qt, QTimer
from PyQt6.QtGui import QKeyEvent, QSurfaceFormat, QVector2D
from PyQt6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import QApplication, QMainWindow

torch.set_float32_matmul_precision("high")

from neuro_wm_core_universal import ThousandBrainsWMCore
from neuro_wm_geometry import NUM_CHANNELS, build_hodge_26mm_basis
from neuro_talker_models import HOP_DEFAULT, N_FFT, RawSTFTCodecGPU, build_64band_projection
from neuro_wave_cortex import HeterarchicalCorticalWaveFieldGPU, ScalpHodgeWaveFrontend, WAVE_DIM
from neuro_wave_thalamus import Patch4096LeadFieldEEG, VirtualThalamusCoAdapter

HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"
TWO_PI = 2.0 * math.pi
TEX_W, TEX_H = 128, 128
MAZE_R = 5
N_ROOMS = MAZE_R * MAZE_R  # 25
MAZE_BANK_SZ = 32
CLIP_LEN = 36864           # 72 hops = 0.768 s fixed GPU clip bank

GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_RED = 0x1903
GL_R32F = 0x822E
GL_FLOAT = 0x1406
GL_NEAREST = 0x2600
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_CLAMP_TO_EDGE = 0x812F
GL_PIXEL_UNPACK_BUFFER = 0x88EC
GL_STREAM_DRAW = 0x88E0
GL_TRIANGLE_STRIP = 0x0005
GL_COLOR_BUFFER_BIT = 0x00004000
CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD = 2


def build_concept_audio_bank_gpu(tts_words: str | None, audio_fs: int, out_dir: str, device: torch.device) -> tuple[list[str], torch.Tensor]:
    os.makedirs(out_dir, exist_ok=True)
    silence = np.zeros(CLIP_LEN, dtype=np.float32)

    def _fit_len(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] >= CLIP_LEN:
            out = arr[:CLIP_LEN].copy()
        else:
            out = np.zeros(CLIP_LEN, dtype=np.float32)
            out[: arr.shape[0]] = arr
        return out

    if tts_words:
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if exe is not None:
            words = [w.strip() for w in tts_words.split(",") if w.strip()]
            lang = "ru" if any(ord(c) > 127 for c in tts_words) else "en"
            labels, clips = ["_"], [silence]
            tmp_w = os.path.join(out_dir, "_tmp_concept.wav")
            for w in words[:7]:
                subprocess.run([exe, "-v", lang, "-s", "130", "-w", tmp_w, w], check=True)
                with wave.open(tmp_w, "rb") as wf:
                    fs = wf.getframerate()
                    arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    if wf.getnchannels() > 1:
                        arr = arr.reshape(-1, wf.getnchannels()).mean(axis=1)
                if fs != audio_fs:
                    n_new = int(round(arr.shape[0] * float(audio_fs) / float(fs)))
                    arr = np.interp(np.linspace(0, 1, n_new), np.linspace(0, 1, arr.shape[0]), arr).astype(np.float32)
                arr = arr * (0.72 / (float(np.max(np.abs(arr))) + 1e-6))
                labels.append(w)
                clips.append(_fit_len(arr))
            if os.path.exists(tmp_w):
                os.remove(tmp_w)
            return labels, torch.from_numpy(np.stack(clips, axis=0)).to(device).contiguous()

    t = np.arange(CLIP_LEN, dtype=np.float32) / float(audio_fs)
    hk = np.arange(1, 33, dtype=np.float32)[:, None]

    def _vowel(f0, f1, f2, f3):
        fh = hk * f0
        def _lor(fc, bw):
            r = fh / fc
            return 1.0 / np.sqrt((1.0 - r * r) ** 2 + (r / (fc / bw)) ** 2 + 0.025)
        amps = (_lor(f1, 95.0) + 0.72 * _lor(f2, 130.0) + 0.35 * _lor(f3, 180.0)) / (hk ** 1.15)
        sig = (np.sin(TWO_PI * fh * t[None, :] + hk * 0.22) * amps).sum(axis=0)
        return (sig / (np.max(np.abs(sig)) + 1e-6) * 0.62).astype(np.float32)

    rng = np.random.default_rng(42)
    X = np.fft.rfft(rng.standard_normal(CLIP_LEN).astype(np.float32))
    fr = np.fft.rfftfreq(CLIP_LEN, d=1.0 / float(audio_fs))
    X *= ((fr >= 2600.0) & (fr <= 6200.0)).astype(np.float32)
    fric = np.fft.irfft(X, n=CLIP_LEN).astype(np.float32)
    fric = (fric / (np.max(np.abs(fric)) + 1e-6) * 0.45).astype(np.float32)

    labels = ["_", "A", "O", "U", "I", "S"]
    clips = [
        silence,
        _vowel(130.0, 730.0, 1100.0, 2450.0),
        _vowel(145.0, 500.0,  820.0, 2400.0),
        _vowel(115.0, 310.0,  780.0, 2250.0),
        _vowel(165.0, 280.0, 2250.0, 2950.0),
        fric,
    ]
    return labels, torch.from_numpy(np.stack(clips, axis=0)).to(device).contiguous()


def prebuild_maze_bank_gpu(n_mazes: int, n_concepts: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Pre-generates 32 distinct Hardest-Exit 5x5 labyrinths into VRAM once at startup (ZERO runtime CPU!)."""
    adj_all = np.full((n_mazes, N_ROOMS, 4), -1, dtype=np.int64)
    mask_all = np.zeros((n_mazes, N_ROOMS, 4), dtype=np.float32)
    cid_all = np.zeros((n_mazes, N_ROOMS), dtype=np.int64)
    next_all = np.zeros((n_mazes, N_ROOMS), dtype=np.int64)
    exit_all = np.zeros((n_mazes,), dtype=np.int64)
    rng = np.random.default_rng(2026)

    for m in range(n_mazes):
        best_sc, best_adj, best_ex = -1, None, N_ROOMS - 1
        for _ in range(40):
            adj = [[] for _ in range(N_ROOMS)]
            vis = [False] * N_ROOMS

            def _carve(u: int):
                vis[u] = True
                ur, uc = divmod(u, MAZE_R)
                nbrs = [((ur + dr) * MAZE_R + (uc + dc)) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= ur + dr < MAZE_R and 0 <= uc + dc < MAZE_R]
                rng.shuffle(nbrs)
                for v in nbrs:
                    if not vis[v]:
                        adj[u].append(v); adj[v].append(u); _carve(v)

            _carve(0)
            q = deque([(0, 0, -1, 0)])
            seen = {0}
            ce, cs = 0, -1
            while q:
                u, d, pd, tr = q.popleft()
                sc = d + tr * 3
                if sc > cs and u != 0:
                    cs, ce = sc, u
                ur, uc = divmod(u, MAZE_R)
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        vr, vc = divmod(v, MAZE_R)
                        dc = (vr - ur, vc - uc)
                        q.append((v, d + 1, dc, tr + (1 if pd != -1 and dc != pd else 0)))
            if cs > best_sc:
                best_sc, best_adj, best_ex = cs, adj, ce

        dist = [999] * N_ROOMS
        dist[best_ex] = 0
        q = deque([best_ex])
        while q:
            u = q.popleft()
            for v in best_adj[u]:
                if dist[v] > dist[u] + 1:
                    dist[v] = dist[u] + 1; q.append(v)

        cids = [-1] * N_ROOMS
        for u in sorted(range(N_ROOMS), key=lambda x: dist[x]):
            forb = set()
            for v in best_adj[u]:
                if cids[v] >= 0: forb.add(cids[v])
                for w in best_adj[v]:
                    if w != u and cids[w] >= 0: forb.add(cids[w])
            ch = [c for c in range(n_concepts) if c not in forb]
            if not ch:
                imm = {cids[v] for v in best_adj[u] if cids[v] >= 0}
                ch = [c for c in range(n_concepts) if c not in imm] or list(range(n_concepts))
            cids[u] = int(ch[(u + m) % len(ch)])

        exit_all[m] = best_ex
        cid_all[m] = cids
        for u in range(N_ROOMS):
            next_all[m, u] = u if u == best_ex else min(best_adj[u], key=lambda v: dist[v])
            for k, v in enumerate(best_adj[u][:4]):
                adj_all[m, u, k] = v
                mask_all[m, u, k] = 1.0

    return {
        "adj": torch.from_numpy(adj_all).to(device),
        "adj_safe": torch.from_numpy(np.maximum(adj_all, 0)).to(device),
        "mask": torch.from_numpy(mask_all).to(device),
        "cid": torch.from_numpy(cid_all).to(device),
        "next": torch.from_numpy(next_all).to(device),
        "exit": torch.from_numpy(exit_all).to(device),
    }


class _CudaGLPBOBridge:
    """Zero-Copy VRAM -> OpenGL GL_R32F Texture bridge via cuMemcpyDtoDAsync_v2 (0 bytes through CPU!)."""

    def __init__(self, ctx):
        self.nbytes = TEX_W * TEX_H * 4
        self.libgl = ctypes.CDLL("libGL.so.1")
        self.glGenBuffers = self._gl(ctx, "glGenBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindBuffer = self._gl(ctx, "glBindBuffer", [ctypes.c_uint, ctypes.c_uint])
        self.glBufferData = self._gl(ctx, "glBufferData", [ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint])
        self.glDeleteBuffers = self._gl(ctx, "glDeleteBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glGenTextures = self._gl(ctx, "glGenTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindTexture = self._gl(ctx, "glBindTexture", [ctypes.c_uint, ctypes.c_uint])
        self.glTexImage2D = self._gl(ctx, "glTexImage2D", [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
        self.glTexSubImage2D = self._gl(ctx, "glTexSubImage2D", [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
        self.glTexParameteri = self._gl(ctx, "glTexParameteri", [ctypes.c_uint, ctypes.c_uint, ctypes.c_int])
        self.glDeleteTextures = self._gl(ctx, "glDeleteTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glActiveTexture = self._gl(ctx, "glActiveTexture", [ctypes.c_uint])
        self.glGenVertexArrays = self._gl(ctx, "glGenVertexArrays", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindVertexArray = self._gl(ctx, "glBindVertexArray", [ctypes.c_uint])
        self.glDeleteVertexArrays = self._gl(ctx, "glDeleteVertexArrays", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glViewport = self._gl(ctx, "glViewport", [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])
        self.glClearColor = self._gl(ctx, "glClearColor", [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float])
        self.glClear = self._gl(ctx, "glClear", [ctypes.c_uint])
        self.glDrawArrays = self._gl(ctx, "glDrawArrays", [ctypes.c_uint, ctypes.c_int, ctypes.c_int])

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.cuGraphicsGLRegisterBuffer = self.libcuda.cuGraphicsGLRegisterBuffer
        self.cuGraphicsGLRegisterBuffer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_uint]
        self.cuGraphicsGLRegisterBuffer.restype = ctypes.c_int
        self.cuGraphicsMapResources = self.libcuda.cuGraphicsMapResources
        self.cuGraphicsMapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsMapResources.restype = ctypes.c_int
        self.cuGraphicsResourceGetMappedPointer = self.libcuda.cuGraphicsResourceGetMappedPointer_v2
        self.cuGraphicsResourceGetMappedPointer.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p]
        self.cuGraphicsResourceGetMappedPointer.restype = ctypes.c_int
        self.cuMemcpyDtoDAsync = self.libcuda.cuMemcpyDtoDAsync_v2
        self.cuMemcpyDtoDAsync.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self.cuMemcpyDtoDAsync.restype = ctypes.c_int
        self.cuGraphicsUnmapResources = self.libcuda.cuGraphicsUnmapResources
        self.cuGraphicsUnmapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsUnmapResources.restype = ctypes.c_int
        self.cuGraphicsUnregisterResource = self.libcuda.cuGraphicsUnregisterResource
        self.cuGraphicsUnregisterResource.argtypes = [ctypes.c_void_p]
        self.cuGraphicsUnregisterResource.restype = ctypes.c_int

        vao = ctypes.c_uint(0); self.glGenVertexArrays(1, ctypes.byref(vao)); self.vao_id = vao.value
        pbo = ctypes.c_uint(0); self.glGenBuffers(1, ctypes.byref(pbo)); self.pbo_id = pbo.value
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glBufferData(GL_PIXEL_UNPACK_BUFFER, self.nbytes, None, GL_STREAM_DRAW)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

        self.cuda_res = ctypes.c_void_p(0)
        err = self.cuGraphicsGLRegisterBuffer(ctypes.byref(self.cuda_res), self.pbo_id, CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD)
        if err != 0:
            raise RuntimeError(f"cuGraphicsGLRegisterBuffer failed (CUDA err {err})")

        tex = ctypes.c_uint(0); self.glGenTextures(1, ctypes.byref(tex)); self.tex_id = tex.value
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        self.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, TEX_W, TEX_H, 0, GL_RED, GL_FLOAT, None)
        self.glBindTexture(GL_TEXTURE_2D, 0)
        self._dev_ptr = ctypes.c_uint64(0)
        self._mapped_sz = ctypes.c_size_t(0)

    def _gl(self, ctx, name: str, argtypes, restype=None):
        addr = ctx.getProcAddress(name.encode("ascii"))
        fn_addr = int(addr) if addr is not None else 0
        if fn_addr != 0:
            return ctypes.CFUNCTYPE(restype, *argtypes)(fn_addr)
        fn = getattr(self.libgl, name); fn.argtypes = argtypes; fn.restype = restype
        return fn

    def upload_vram(self, tex_gpu: torch.Tensor, cuda_stream: torch.cuda.Stream):
        sh = ctypes.c_void_p(cuda_stream.cuda_stream)
        self.cuGraphicsMapResources(1, ctypes.byref(self.cuda_res), sh)
        self.cuGraphicsResourceGetMappedPointer(ctypes.byref(self._dev_ptr), ctypes.byref(self._mapped_sz), self.cuda_res)
        self.cuMemcpyDtoDAsync(self._dev_ptr, ctypes.c_uint64(tex_gpu.data_ptr()), self.nbytes, sh)
        self.cuGraphicsUnmapResources(1, ctypes.byref(self.cuda_res), sh)
        cuda_stream.synchronize()

        self.glActiveTexture(GL_TEXTURE0)
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, TEX_W, TEX_H, GL_RED, GL_FLOAT, ctypes.c_void_p(0))
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

    def release(self):
        if self.cuda_res.value: self.cuGraphicsUnregisterResource(self.cuda_res); self.cuda_res = ctypes.c_void_p(0)
        if self.pbo_id: p = ctypes.c_uint(self.pbo_id); self.glDeleteBuffers(1, ctypes.byref(p)); self.pbo_id = 0
        if self.tex_id: t = ctypes.c_uint(self.tex_id); self.glDeleteTextures(1, ctypes.byref(t)); self.tex_id = 0
        if self.vao_id: v = ctypes.c_uint(self.vao_id); self.glDeleteVertexArrays(1, ctypes.byref(v)); self.vao_id = 0


_VS_SRC = """
#version 330 core
void main() {
    vec2 pos[4] = vec2[4](vec2(-1.0,-1.0), vec2(1.0,-1.0), vec2(-1.0,1.0), vec2(1.0,1.0));
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
"""

_FS_SRC = """
#version 330 core
uniform sampler2D uData;
uniform vec2 uRes;
out vec4 fragColor;

float fetch(int r, int c) { return texelFetch(uData, ivec2(c, r), 0).r; }

vec3 conceptCol(int cid) {
    if (cid == 0) return vec3(0.50, 0.56, 0.65);
    if (cid == 1) return vec3(1.00, 0.30, 0.36);
    if (cid == 2) return vec3(1.00, 0.76, 0.20);
    if (cid == 3) return vec3(0.20, 0.85, 1.00);
    if (cid == 4) return vec3(0.20, 0.96, 0.58);
    if (cid == 5) return vec3(0.76, 0.40, 1.00);
    if (cid == 6) return vec3(1.00, 0.50, 0.20);
    return vec3(0.38, 0.62, 1.00);
}

int glyphBits(int cid) {
    if (cid == 0) return 7;     // _
    if (cid == 1) return 11245; // A
    if (cid == 2) return 11114; // O
    if (cid == 3) return 23407; // U
    if (cid == 4) return 29847; // I
    if (cid == 5) return 29647; // S
    if (cid == 6) return 31183; // E
    return 29257;               // 7
}

float drawGlyph(vec2 uv01, int cid) {
    if (uv01.x < 0.0 || uv01.x > 1.0 || uv01.y < 0.0 || uv01.y > 1.0) return 0.0;
    int gx = clamp(int(uv01.x * 3.0), 0, 2);
    int gy = clamp(int(uv01.y * 5.0), 0, 4);
    return float((glyphBits(cid) >> (14 - (gy * 3 + gx))) & 1);
}

float segDist(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float t = clamp(dot(p - a, ab) / (dot(ab, ab) + 1e-6), 0.0, 1.0);
    return length((p - a) - t * ab);
}

vec2 roomCenter(int u, float mapS, vec2 mapOrg) {
    int r = u / 5;
    int c = u - r * 5;
    float pad = mapS * 0.12;
    float st = (mapS - 2.0 * pad) / 4.0;
    return mapOrg + vec2(pad + float(c) * st, pad + float(r) * st);
}

vec3 phaseColor(float phNorm) {
    float a = phNorm * 3.14159265;
    return vec3(0.5 + 0.5 * cos(a), 0.5 + 0.5 * cos(a - 2.0944), 0.5 + 0.5 * cos(a + 2.0944));
}

void main() {
    vec2 px = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);
    vec2 R = uRes;
    vec3 col = vec3(0.024, 0.032, 0.052);

    int curRoom    = clamp(int(round(fetch(68, 0))), 0, 24);
    int activeDoor = clamp(int(round(fetch(68, 1))), 0, 24);
    float cProg    = clamp(fetch(68, 2), 0.0, 1.0);
    int exitRoom   = clamp(int(round(fetch(68, 3))), 0, 24);
    int nextExit   = clamp(int(round(fetch(68, 4))), 0, 24);
    vec2 radXY     = vec2(fetch(68, 5), fetch(68, 6));
    float wallRes  = clamp(fetch(68, 7), 0.0, 1.5);
    float nullOn   = fetch(68, 16);
    float showPath = fetch(68, 18);

    // -------------------------------------------------------------------------
    // 1. LEFT HALF: 100% GPU Full 5x5 Topological 24-D Voice Hyper-Labyrinth
    // -------------------------------------------------------------------------
    float mapS = min(R.x * 0.49, R.y - 24.0);
    vec2 mapOrg = vec2(12.0, 0.5 * (R.y - mapS));
    if (px.x >= mapOrg.x && px.x < mapOrg.x + mapS && px.y >= mapOrg.y && px.y < mapOrg.y + mapS) {
        col = vec3(0.030, 0.040, 0.064);

        // Corridors
        for (int u = 0; u < 25; u++) {
            vec2 pu = roomCenter(u, mapS, mapOrg);
            for (int k = 0; k < 4; k++) {
                int v = int(round(fetch(64, u * 4 + k)));
                if (v > u && v < 25) {
                    vec2 pv = roomCenter(v, mapS, mapOrg);
                    float d = segDist(px, pu, pv);
                    col = mix(col, vec3(0.14, 0.21, 0.32), smoothstep(4.5, 2.0, d));
                }
            }
        }

        // Green BFS shortest path from curRoom to exitRoom
        if (showPath > 0.5) {
            int pNode = curRoom;
            for (int step = 0; step < 24; step++) {
                if (pNode == exitRoom) break;
                int pNext = clamp(int(round(fetch(66, pNode))), 0, 24);
                float d = segDist(px, roomCenter(pNode, mapS, mapOrg), roomCenter(pNext, mapS, mapOrg));
                col = mix(col, vec3(0.05, 0.85, 0.45), smoothstep(3.2, 1.2, d) * 0.85);
                pNode = pNext;
            }
        }

        // Live corridor progress beam
        vec2 pCur = roomCenter(curRoom, mapS, mapOrg);
        vec2 pDoor = roomCenter(activeDoor, mapS, mapOrg);
        vec2 avPos = mix(pCur, pDoor, cProg);
        float dBeam = segDist(px, pCur, avPos);
        vec3 beamCol = (activeDoor == nextExit) ? vec3(0.18, 1.0, 0.62) : vec3(1.0, 0.65, 0.20);
        col += beamCol * exp(-dBeam * dBeam * 0.09) * 0.90;

        // 25 Concept Rooms + Glyphs
        float rBase = mapS * 0.038;
        for (int u = 0; u < 25; u++) {
            vec2 pu = roomCenter(u, mapS, mapOrg);
            float du = length(px - pu);
            if (du < rBase * 1.55) {
                int cid = clamp(int(round(fetch(65, u))), 0, 7);
                bool isExit = (u == exitRoom);
                bool isCur  = (u == curRoom);
                bool isNext = (u == nextExit);
                bool isOpen = false;
                for (int k = 0; k < 4; k++) {
                    if (int(round(fetch(64, curRoom * 4 + k))) == u) isOpen = true;
                }
                float rad = isExit ? rBase * 1.25 : ((isCur || isOpen) ? rBase * 1.12 : rBase * 0.82);
                vec3 cc = conceptCol(cid);
                if (du < rad) {
                    col = isExit ? vec3(0.05, 0.28, 0.16) : ((isCur || isOpen) ? vec3(0.09, 0.13, 0.20) : vec3(0.05, 0.07, 0.11));
                    float g = drawGlyph((px - (pu - vec2(rad * 0.34, rad * 0.46))) / vec2(rad * 0.68, rad * 0.92), cid);
                    col = mix(col, (isCur || isOpen || isExit) ? vec3(1.0) : vec3(0.55), g);
                }
                float ringW = (isExit || isNext) ? 2.8 : 1.7;
                vec3 ringCol = isExit ? vec3(0.10, 1.0, 0.50) : ((isCur || isOpen) ? cc : vec3(0.24, 0.30, 0.40));
                col = mix(col, ringCol, smoothstep(ringW + 1.0, ringW * 0.3, abs(du - rad)));
            }
        }

        // Avatar + Off-Manifold Focus Halo (expands/reddens if thoughts drift off-corridor!)
        float dAv = length(px - avPos);
        float haloR = 12.0 + wallRes * 22.0;
        vec3 haloCol = (wallRes < 0.60) ? vec3(0.18, 0.95, 0.65) : vec3(1.0, 0.35, 0.35);
        col += haloCol * exp(-pow(dAv - haloR, 2.0) * 0.35);
        col = mix(col, vec3(0.0, 0.92, 1.0), smoothstep(10.5, 8.0, dAv));
        col = mix(col, vec3(1.0), smoothstep(4.5, 2.5, dAv));
    }

    // -------------------------------------------------------------------------
    // 2. RIGHT HALF: 24-D Geodesic Radar + Open-Door Bars + 5 Live 32x32 Wave Sheets
    // -------------------------------------------------------------------------
    float rx0 = mapOrg.x + mapS + 16.0;
    float rw  = R.x - rx0 - 14.0;
    if (rw > 180.0 && px.x >= rx0 && px.x < rx0 + rw) {
        // 2A. Top-Left: Dynamic 24-D Geodesic Thought-to-Exit Radar (North = Next Exit Door!)
        float radR = min(rw * 0.21, R.y * 0.21);
        vec2 rC = vec2(rx0 + radR + 10.0, 24.0 + radR);
        float dr = length(px - rC);
        if (dr < radR + 4.0) {
            col = mix(col, vec3(0.05, 0.08, 0.13), smoothstep(radR + 1.5, radR - 1.0, dr));
            col = mix(col, (nullOn > 0.5) ? vec3(1.0, 0.25, 0.25) : vec3(0.22, 0.36, 0.52), smoothstep(2.0, 0.5, abs(dr - radR)));
            // Green North arrow (Next Exit Door)
            float dN = segDist(px, rC, rC + vec2(0.0, -(radR - 8.0)));
            col = mix(col, vec3(0.10, 0.95, 0.50), smoothstep(2.6, 1.0, dN));
            // Horizontal alt axis
            float dH = segDist(px, rC - vec2(radR - 6.0, 0.0), rC + vec2(radR - 6.0, 0.0));
            col = mix(col, vec3(0.24, 0.30, 0.40), smoothstep(1.4, 0.5, dH));
            // Live Cyan 24-D EEG Thought Vector!
            vec2 tip = rC + vec2(radXY.x, -radXY.y) * (radR - 10.0);
            float dT = segDist(px, rC, tip);
            col = mix(col, vec3(0.0, 0.94, 1.0), smoothstep(3.5, 1.2, dT));
            col = mix(col, vec3(1.0), smoothstep(5.5, 3.0, length(px - tip)));
        }

        // 2B. Top-Right: 4 Open-Door 24-D Resonance Bars + Telemetry Bars
        float bx0 = rx0 + 2.0 * radR + 28.0;
        float bw = max(80.0, rx0 + rw - bx0);
        float by0 = 24.0, bh = 2.0 * radR;
        if (px.x >= bx0 && px.x < bx0 + bw && px.y >= by0 && px.y < by0 + bh) {
            float ly = (px.y - by0) / bh;
            float lx = (px.x - bx0) / bw;
            int rowI = clamp(int(ly * 4.0), 0, 3);
            float fRow = fract(ly * 4.0);
            int nbr = int(round(fetch(67, 4 + rowI)));
            if (nbr >= 0 && fRow > 0.18 && fRow < 0.82) {
                int dCid = clamp(int(round(fetch(67, 8 + rowI))), 0, 7);
                float sim01 = clamp((fetch(67, rowI) + 0.15) / 1.15, 0.0, 1.0);
                if (lx < 0.12) {
                    float g = drawGlyph(vec2(lx / 0.10, (fRow - 0.18) / 0.64), dCid);
                    col = mix(vec3(0.06, 0.09, 0.14), (nbr == nextExit) ? vec3(0.15, 1.0, 0.55) : conceptCol(dCid), g);
                } else {
                    float barX = (lx - 0.14) / 0.86;
                    vec3 bc = (nbr == nextExit) ? vec3(0.10, 0.96, 0.52) : conceptCol(dCid);
                    col = (barX <= sim01) ? bc * 0.92 : bc * 0.14;
                }
            }
        }

        // 2C. Mid-Right: All 5 Live 32x32 Cortical Wave-Field Phase Sheets (L0..L4)
        float sy0 = by0 + bh + 28.0;
        float shS = min((rw - 32.0) / 5.0, R.y * 0.28);
        int bestDock = 0;
        float bestDVal = -1.0;
        for (int l = 0; l < 5; l++) {
            float dv = fetch(68, 11 + l);
            if (dv > bestDVal) { bestDVal = dv; bestDock = l; }
        }
        if (px.y >= sy0 && px.y < sy0 + shS + 26.0) {
            float cellW = shS + 8.0;
            int li = int((px.x - rx0) / cellW);
            if (li >= 0 && li < 5) {
                float lx = (px.x - (rx0 + float(li) * cellW)) / shS;
                float ly = (px.y - sy0) / shS;
                if (lx >= 0.0 && lx < 1.0 && ly >= 0.0 && ly < 1.0) {
                    int c32 = clamp(int(lx * 32.0), 0, 31);
                    int r32 = clamp(int(ly * 32.0), 0, 31);
                    float ph = (li < 4) ? fetch(r32, li * 32 + c32) : fetch(32 + r32, c32);
                    col = phaseColor(ph);
                    if (lx < 0.03 || lx > 0.97 || ly < 0.03 || ly > 0.97) {
                        col = (li == bestDock) ? vec3(0.15, 1.0, 0.55) : vec3(0.22, 0.30, 0.42);
                    }
                } else if (lx >= 0.0 && lx < 1.0 && px.y >= sy0 + shS + 6.0 && px.y < sy0 + shS + 20.0) {
                    float dockV = clamp(fetch(68, 11 + li), 0.0, 1.0);
                    vec3 dc = (li == bestDock) ? vec3(0.15, 1.0, 0.55) : vec3(0.25, 0.65, 0.95);
                    col = (lx <= dockV) ? dc : dc * 0.15;
                }
            }
        }

        // 2D. Bottom-Right: Live Telemetry Bars (wBio, AlignStrength, WallFocus)
        float ty0 = sy0 + shS + 46.0;
        float th = max(36.0, R.y - ty0 - 18.0);
        if (px.y >= ty0 && px.y < ty0 + th) {
            float lx = (px.x - rx0) / rw;
            float ly = (px.y - ty0) / th;
            int ri = clamp(int(ly * 3.0), 0, 2);
            float fr = fract(ly * 3.0);
            if (fr > 0.20 && fr < 0.80) {
                float val = (ri == 0) ? clamp(fetch(68, 10), 0.0, 1.0)
                          : (ri == 1) ? clamp(fetch(68, 21) * 2.5, 0.0, 1.0)
                          : clamp(1.0 - wallRes * 0.75, 0.0, 1.0);
                vec3 tc = (ri == 0) ? vec3(0.18, 0.95, 0.65) : (ri == 1 ? vec3(0.20, 0.78, 1.0) : vec3(1.0, 0.78, 0.25));
                col = (lx <= val) ? tc * 0.92 : tc * 0.14;
            }
        }
    }

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


def start_lsl_eeg_thread(raw_float_q: deque, lsl_meta: dict, stop_evt: threading.Event):
    from pylsl import StreamInlet, resolve_streams, cf_int32

    def _loop():
        inlet = None
        last_rx_t = time.perf_counter()
        while not stop_evt.is_set():
            if inlet is None:
                try:
                    st = [s for s in resolve_streams(wait_time=0.5) if s.channel_count() == NUM_CHANNELS]
                except Exception:
                    st = []
                if st:
                    inlet = StreamInlet(st[0], max_buflen=1, max_chunklen=8, recover=True)
                    nom = float(inlet.info().nominal_srate())
                    lsl_meta["is_int32"] = (inlet.info().channel_format() == cf_int32)
                    lsl_meta["sps"] = 500.0 if nom > 350.0 else 250.0
                    lsl_meta["connected"] = True
                    last_rx_t = time.perf_counter()
                    print(f"📡 [LSL] Connected: {st[0].name()} @ {lsl_meta['sps']:.0f} Hz", flush=True)
                else:
                    time.sleep(0.1)
                    continue
            try:
                chunk, _ = inlet.pull_chunk(timeout=0.004, max_samples=8)
                now = time.perf_counter()
                if chunk:
                    last_rx_t = now
                    for row in chunk:
                        raw_float_q.append(row)
                elif (now - last_rx_t) > 2.0:
                    inlet = None
                    lsl_meta["connected"] = False
            except Exception:
                inlet = None
                lsl_meta["connected"] = False
                time.sleep(0.1)

    threading.Thread(target=_loop, daemon=True).start()


class HyperMazeGLWidget(QOpenGLWidget):
    def __init__(self, tex_gpu: torch.Tensor, parent=None):
        super().__init__(parent)
        self.tex_gpu = tex_gpu
        self.vis_stream = torch.cuda.Stream(priority=0)
        self.bridge: _CudaGLPBOBridge | None = None
        self.gl_prog: QOpenGLShaderProgram | None = None

    def initializeGL(self):
        torch.cuda.init()
        self.bridge = _CudaGLPBOBridge(self.context())
        prog = QOpenGLShaderProgram(self)
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VS_SRC):
            raise RuntimeError(f"VS error: {prog.log()}")
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FS_SRC):
            raise RuntimeError(f"FS error: {prog.log()}")
        if not prog.link():
            raise RuntimeError(f"Link error: {prog.log()}")
        prog.bind()
        prog.setUniformValue("uData", 0)
        prog.release()
        self.gl_prog = prog

    def resizeGL(self, w: int, h: int):
        if self.bridge is not None:
            dpr = self.devicePixelRatioF()
            self.bridge.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def paintGL(self):
        if self.bridge is None or self.gl_prog is None:
            return
        self.bridge.upload_vram(self.tex_gpu, self.vis_stream)
        dpr = self.devicePixelRatioF()
        rw, rh = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
        self.bridge.glViewport(0, 0, rw, rh)
        self.bridge.glClearColor(0.02, 0.03, 0.05, 1.0)
        self.bridge.glClear(GL_COLOR_BUFFER_BIT)
        self.gl_prog.bind()
        self.gl_prog.setUniformValue("uRes", QVector2D(float(rw), float(rh)))
        self.bridge.glBindVertexArray(self.bridge.vao_id)
        self.bridge.glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        self.bridge.glBindVertexArray(0)
        self.gl_prog.release()

    def release_gl(self):
        if self.bridge is not None:
            self.makeCurrent()
            self.bridge.release()
            self.doneCurrent()


class HyperMazeWindow(QMainWindow):
    def __init__(self, tex_gpu: torch.Tensor, gpu_ctrl: dict, save_cb, mode_str: str):
        super().__init__()
        self.tex_gpu = tex_gpu
        self.gpu_ctrl = gpu_ctrl
        self.save_cb = save_cb
        self.mode_str = mode_str
        self.setWindowTitle(f"NeuroVoice 24-D Hyper-Labyrinth [100% GPU CUDAGraph + GLSL] | {mode_str}")
        self.resize(1340, 700)
        self.gl_widget = HyperMazeGLWidget(tex_gpu, parent=self)
        self.setCentralWidget(self.gl_widget)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)  # 60 FPS GPU-only render!
        self._frame_cnt = 0

    def _tick(self):
        self.gl_widget.update()
        self._frame_cnt += 1
        if (self._frame_cnt % 30) == 0:
            # Tiny 12-float title refresh only twice per second!
            m = self.tex_gpu[68, 8:17].detach().cpu().tolist()
            self.setWindowTitle(
                f"NeuroVoice 24-D Hyper-Labyrinth [{self.mode_str}] | Wins={int(m[0])} | Lag={m[1]:+.0f}ms | "
                f"wBio={m[2]:.2f} | {'[NULL!]' if m[8]>0.5 else '[F4] Maze [F5] Path [N] Null [M] Mute [F] Freeze [S] Save'}"
            )

    def keyPressEvent(self, ev: QKeyEvent):
        k = ev.key()
        if k == Qt.Key.Key_F4:
            self.gpu_ctrl["next_maze"].fill_(1.0)
        elif k == Qt.Key.Key_F5:
            self.gpu_ctrl["show_path"].copy_(1.0 - self.gpu_ctrl["show_path"])
        elif k == Qt.Key.Key_N:
            self.gpu_ctrl["null_shuffle"].copy_(1.0 - self.gpu_ctrl["null_shuffle"])
        elif k == Qt.Key.Key_F:
            self.gpu_ctrl["freeze_q"].copy_(1.0 - self.gpu_ctrl["freeze_q"])
        elif k == Qt.Key.Key_M:
            self.gpu_ctrl["mute_guide"].copy_(1.0 - self.gpu_ctrl["mute_guide"])
        elif k == Qt.Key.Key_S:
            self.save_cb()
        elif Qt.Key.Key_0 <= k <= Qt.Key.Key_7:
            self.gpu_ctrl["manual_cid"].fill_(int(k - Qt.Key.Key_0))
        elif k in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            self.close()

    def keyReleaseEvent(self, ev: QKeyEvent):
        if Qt.Key.Key_0 <= ev.key() <= Qt.Key.Key_7:
            self.gpu_ctrl["manual_cid"].fill_(-1)

    def closeEvent(self, ev):
        self.gl_widget.release_gl()
        super().closeEvent(ev)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    parser = argparse.ArgumentParser(description="100% GPU CUDAGraph + Zero-Copy GLSL 24-D Voice Hyper-Labyrinth")
    parser.add_argument("--mode", type=str, default="self-train", choices=["self-train", "live"])
    parser.add_argument("--tts-words", type=str, default=None)
    parser.add_argument("--eeg-fs", type=float, default=250.0)
    parser.add_argument("--gain", type=float, default=32.0)
    parser.add_argument("--sim-snr", type=float, default=1.2)
    parser.add_argument("--out-dir", type=str, default="session_out")
    parser.add_argument("--fresh", action="store_true", default=False)
    parser.add_argument("--no-audio", action="store_true", default=False)
    parser.add_argument("--audio-out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    audio_fs, hop_size = 48000, HOP_DEFAULT
    dt_hop = float(hop_size) / float(audio_fs)
    hop_dt_ms = dt_hop * 1000.0
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "hypermaze_wave_5L.pt")

    labels, clips_CxL = build_concept_audio_bank_gpu(args.tts_words, audio_fs, args.out_dir, device)
    n_concepts = len(labels)
    bank = prebuild_maze_bank_gpu(MAZE_BANK_SZ, n_concepts, device)
    print(f"🗣️ Concepts ({n_concepts}): {labels} | Prebuilt {MAZE_BANK_SZ} Hardest-Exit labyrinths in VRAM", flush=True)

    init_gain, init_fs = float(args.gain), float(args.eeg_fs)
    if args.mode == "live" and os.path.exists(HW_STATE_FILE):
        try:
            with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                hw = json.load(f)
            if time.time() - float(hw.get("ts", 0)) < 3600:
                init_gain, init_fs = float(hw.get("gain", init_gain)), float(hw.get("sps", init_fs))
        except Exception:
            pass

    core = ThousandBrainsWMCore(eeg_fs=init_fs, gain_pga=init_gain, device=device)
    U_120, _ = build_hodge_26mm_basis()
    U_120 = U_120.to(device)
    B_64xBINS = build_64band_projection(audio_fs).to(device)

    frontend = ScalpHodgeWaveFrontend(U_120, wave_dim=WAVE_DIM, device=device)
    cortex = HeterarchicalCorticalWaveFieldGPU(B_64xBINS, G=32, dt=dt_hop, device=device)
    thalamus = VirtualThalamusCoAdapter(num_levels=5, wave_dim=WAVE_DIM, n_lags=41, echo_lag_hops=13, device=device)
    patch_eeg = Patch4096LeadFieldEEG(eeg_fs=init_fs, grid_n=64, lag_ms=55.0, snr=args.sim_snr, device=device) if args.mode == "self-train" else None

    if (not args.fresh) and os.path.exists(ckpt_path):
        try:
            ck = torch.load(ckpt_path, map_location=device, weights_only=True)
            cortex.load_state_dict(ck["cortex"], strict=True)
            thalamus.load_state_dict(ck["thalamus"], strict=True)
            frontend.load_state_dict(ck["frontend"], strict=True)
            print(f"📂 Loaded saved Hyper-Labyrinth cortex from {ckpt_path}", flush=True)
        except Exception:
            pass

    codec_an = RawSTFTCodecGPU(hop_size=hop_size, device=device)
    codec_bio = RawSTFTCodecGPU(hop_size=hop_size, device=device)
    codec_ctx = RawSTFTCodecGPU(hop_size=hop_size, device=device)

    # 100% GPU-resident labyrinth + audio + texture state (ZERO CPU ops in hot path!)
    gen_a = torch.Generator(device=device).manual_seed(707)
    concept_anchors_CxD = F.normalize(torch.randn(n_concepts, WAVE_DIM, generator=gen_a, device=device), p=2, dim=-1)
    eye_C = torch.eye(n_concepts, device=device)

    maze_idx_gpu = torch.zeros((), dtype=torch.long, device=device)
    cur_room_gpu = torch.zeros((), dtype=torch.long, device=device)
    active_door_gpu = bank["next"][0, 0].clone()
    corridor_prog_gpu = torch.zeros((), device=device)
    wins_gpu = torch.zeros((), device=device)
    hop_cnt_gpu = torch.zeros((), dtype=torch.long, device=device)
    clip_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
    t_idx_hop = torch.arange(hop_size, dtype=torch.long, device=device)

    sx_eeg = torch.zeros(NUM_CHANNELS, device=device)
    scale_in_gpu = torch.tensor(1.0, device=device)
    mic_hop_gpu = torch.zeros(hop_size, device=device)
    mic_ring_gpu = torch.zeros(N_FFT, device=device)
    out_stereo_gpu = torch.zeros((hop_size, 2), device=device)
    gain_one_gpu = torch.tensor(1.0, device=device)
    learn_gpu = torch.tensor(1.0, device=device)
    ext_gate_gpu = torch.tensor(1.0, device=device)
    zero_long = torch.zeros((), dtype=torch.long, device=device)
    one_long = torch.ones((), dtype=torch.long, device=device)

    # Interactive GPU control buffers (mutated safely by UI keypresses without breaking CUDAGraph!)
    next_maze_req = torch.zeros((), device=device)
    show_path_gpu = torch.ones((), device=device)
    mute_guide_gpu = torch.zeros((), device=device)
    manual_cid_gpu = torch.tensor(-1, dtype=torch.long, device=device)
    tex_128x128 = torch.zeros((TEX_H, TEX_W), dtype=torch.float32, device=device)
    host_out_pin = torch.zeros((hop_size, 2), dtype=torch.float32, pin_memory=True)
    host_eeg_pin = torch.zeros(NUM_CHANNELS, dtype=torch.float32, pin_memory=True)
    host_eeg_np = host_eeg_pin.numpy()

    def _step_eeg():
        if patch_eeg is not None:
            patch_eeg.step_eeg_sample_gpu(sx_eeg)
            core.step_single_gpu(sx_eeg)
        else:
            core.step_single_gpu(sx_eeg * scale_in_gpu)

    def _step_hop():
        # 1. Fetch current labyrinth topology strictly in VRAM
        m1 = maze_idx_gpu.view(1)
        adj_25x4 = bank["adj"].index_select(0, m1).squeeze(0)           # [25, 4]
        adj_safe_25x4 = bank["adj_safe"].index_select(0, m1).squeeze(0) # [25, 4]
        mask_25x4 = bank["mask"].index_select(0, m1).squeeze(0)         # [25, 4]
        cid_25 = bank["cid"].index_select(0, m1).squeeze(0)             # [25]
        next_25 = bank["next"].index_select(0, m1).squeeze(0)           # [25]
        exit_room = bank["exit"].index_select(0, m1).squeeze(0)

        r1 = cur_room_gpu.view(1)
        next_exit_room = next_25.index_select(0, r1).squeeze(0)
        cur_cid = cid_25.index_select(0, r1).squeeze(0)
        goal_cid = cid_25.index_select(0, next_exit_room.view(1)).squeeze(0)

        # Prompt concept: manual override if pressed, else initial brief sweep across concepts, else Exit Door!
        sweep_cid = ((hop_cnt_gpu // 40) % n_concepts)
        use_sweep = (hop_cnt_gpu < (n_concepts * 40))
        auto_cid = torch.where(use_sweep, sweep_cid, goal_cid)
        prompt_cid = torch.where((manual_cid_gpu >= 0) & (manual_cid_gpu < n_concepts), manual_cid_gpu, auto_cid)
        hop_cnt_gpu.add_(1)

        # Pull raw audio hop strictly in VRAM (zero CPU!)
        idx_w = (clip_ptr_gpu + t_idx_hop).remainder(CLIP_LEN)
        clip_ptr_gpu.copy_((clip_ptr_gpu + hop_size).remainder(CLIP_LEN))
        clip_row = clips_CxL.index_select(0, prompt_cid.view(1)).squeeze(0)
        mic_hop_gpu.copy_(clip_row.index_select(0, idx_w))

        mic_ring_gpu.copy_(torch.roll(mic_ring_gpu, shifts=-hop_size, dims=0))
        mic_ring_gpu[-hop_size:].copy_(mic_hop_gpu)

        # 2. 5-Level Cortical Wave Field + Virtual Thalamus + L3 Evidence (100% GPU!)
        t_mag, t_dpre, t_dpim, _ = codec_an.analyze_raw(mic_ring_gpu)
        z_aud_in, _ = cortex.audio_map.observe_and_encode_gpu(t_mag, t_dpre, t_dpim, learn_gpu)
        oh_p = eye_C.index_select(0, prompt_cid.view(1)).squeeze(0)
        concept_anchors_CxD.add_((0.20 * oh_p)[:, None] * (z_aud_in[None, :] - concept_anchors_CxD))
        concept_anchors_CxD.copy_(F.normalize(concept_anchors_CxD, p=2, dim=-1))

        x_bio_144, z_bio_24, bio_pers = frontend.extract_wave_coords_gpu(core)
        x_bio_clean, z_bio_clean, bio_votes_5xD, bio_weights_5, z_bio_l0 = thalamus.cancel_echo_and_project_votes_gpu(
            x_bio_144, z_bio_24, core.phase_consistency, bio_pers, learn_gpu
        )
        m_ctx_out, l3_5xD = cortex.step_cortex_gpu(z_aud_in, ext_gate_gpu, bio_votes_5xD, bio_weights_5, learn_gpu)
        if patch_eeg is not None:
            patch_eeg.latch_cortex_sheets_gpu(cortex)

        p_bio_td = cortex.step_bio_heterarchy_prediction_gpu(z_bio_l0)
        c_mag, c_dpre, c_dpim = cortex.audio_map.decode_wave_to_stft_gpu(m_ctx_out, sharpness=18.0)
        b_mag, b_dpre, b_dpim = cortex.audio_map.decode_bio_cortical_evidence_gpu(z_bio_l0, p_bio_td, sharpness=16.0)

        ctx_mono = codec_ctx.synthesize_hop_mono(c_mag, c_dpre, c_dpim, gain_one_gpu)
        bio_mono = codec_bio.synthesize_hop_mono(b_mag, b_dpre, b_dpim, gain_one_gpu)
        thalamus.update_thalamus_alignment_gpu(x_bio_clean, z_bio_clean, l3_5xD, z_aud_in, z_bio_l0, learn_gpu)

        # Stereo output: Left = 100% 16-ch EEG Voice, Right = Optional Exit-Door Guide
        r_gain = (1.0 - mute_guide_gpu) * 0.45
        out_stereo_gpu[:, 0].copy_(bio_mono.clamp(-1.0, 1.0))
        out_stereo_gpu[:, 1].copy_((ctx_mono * r_gain).clamp(-1.0, 1.0))

        # 3. Full-Rank 24-D Corridor Navigation + Geodesic Radar (100% GPU, ZERO .item()!)
        z_thought = F.normalize(torch.mv(cortex.audio_map.R_KxD.T, cortex.audio_map.prob_bio_K), p=2, dim=0)
        r_cur = concept_anchors_CxD.index_select(0, cur_cid.view(1)).squeeze(0)
        r_goal = concept_anchors_CxD.index_select(0, goal_cid.view(1)).squeeze(0)

        nbrs_4 = adj_25x4.index_select(0, r1).squeeze(0)         # [4] (-1 if invalid)
        nbrs_safe_4 = adj_safe_25x4.index_select(0, r1).squeeze(0)
        nbr_mask_4 = mask_25x4.index_select(0, r1).squeeze(0)    # [4] 1 or 0
        nbr_cids_4 = cid_25.index_select(0, nbrs_safe_4)         # [4]
        r_nbrs_4xD = concept_anchors_CxD.index_select(0, nbr_cids_4)  # [4, 24]

        sims_4 = torch.mv(r_nbrs_4xD, z_thought)
        sims_masked = sims_4 * nbr_mask_4 + (1.0 - nbr_mask_4) * (-2.0)
        best_k = torch.argmax(sims_masked)
        best_s = sims_masked.index_select(0, best_k.view(1)).squeeze(0)
        best_n = nbrs_safe_4.index_select(0, best_k.view(1)).squeeze(0)
        s_cur = torch.dot(z_thought, r_cur)

        # Geodesic Radar axes: u_goal (North = Exit Door), u_alt (Horizontal = other open doors)
        u_goal = F.normalize(r_goal - torch.dot(r_goal, r_cur) * r_cur + 1e-6, p=2, dim=0)
        is_alt_4 = nbr_mask_4 * (nbrs_safe_4 != next_exit_room).to(torch.float32)
        alt_sum = (r_nbrs_4xD * is_alt_4.unsqueeze(1)).sum(dim=0)
        u_alt_raw = alt_sum - torch.dot(alt_sum, r_cur) * r_cur - torch.dot(alt_sum, u_goal) * u_goal
        has_alt = (is_alt_4.sum() > 0.5).to(torch.float32)
        u_alt = F.normalize(u_alt_raw + 1e-6, p=2, dim=0) * has_alt

        rel_t = z_thought - r_cur
        rad_y = torch.dot(rel_t, u_goal).clamp(-1.0, 1.0)
        rad_x = torch.dot(rel_t, u_alt).clamp(-1.0, 1.0)
        wall_res = (rel_t - (rad_y * u_goal + rad_x * u_alt)).norm().clamp(0.0, 1.5)

        # Smooth progress along active 24-D corridor (100% branchless tensor math!)
        same_door = (best_n == active_door_gpu).to(torch.float32)
        adv = F.relu(best_s - (s_cur * 0.85).clamp(min=0.20))
        step_up = adv * 0.060 * (1.0 + bio_pers) - (adv < 0.02).to(torch.float32) * 0.015
        prog_new = (corridor_prog_gpu + same_door * step_up - (1.0 - same_door) * 0.045).clamp(0.0, 1.0)

        switch_door = ((1.0 - same_door) > 0.5) & (prog_new <= 0.02) & (best_s > 0.32)
        active_door_gpu.copy_(torch.where(switch_door, best_n, active_door_gpu))

        entered = (prog_new >= 0.999)
        cand_room = torch.where(entered, active_door_gpu, cur_room_gpu)
        is_win = (entered & (cand_room == exit_room))
        do_new_maze = is_win | (next_maze_req > 0.5)
        next_maze_req.zero_()

        wins_gpu.add_(is_win.to(torch.float32))
        maze_idx_gpu.copy_((maze_idx_gpu + do_new_maze.to(torch.long)).remainder(MAZE_BANK_SZ))
        cur_room_gpu.copy_(torch.where(do_new_maze, zero_long, cand_room))
        corridor_prog_gpu.copy_(torch.where(entered | do_new_maze, torch.zeros_like(prog_new), prog_new))

        # Re-anchor active_door cleanly after entering a new room or new maze
        m_new = maze_idx_gpu.view(1)
        nxt_after = bank["next"].index_select(0, m_new).squeeze(0).index_select(0, cur_room_gpu.view(1)).squeeze(0)
        active_door_gpu.copy_(torch.where(entered | do_new_maze, nxt_after, active_door_gpu))

        # 4. Pack 128x128 GL_R32F VRAM texture (ZERO CPU copies!)
        T = tex_128x128
        for l_i in range(4):
            T[0:32, l_i * 32 : (l_i + 1) * 32].copy_(
                torch.atan2(cortex.levels[l_i].ca_im, cortex.levels[l_i].ca_re).view(32, 32) / math.pi
            )
        T[32:64, 0:32].copy_(torch.atan2(cortex.levels[4].ca_im, cortex.levels[4].ca_re).view(32, 32) / math.pi)
        T[64, 0:100].copy_(adj_25x4.reshape(100).to(torch.float32))
        T[65, 0:25].copy_(cid_25.to(torch.float32))
        T[66, 0:25].copy_(next_25.to(torch.float32))
        T[67, 0:4].copy_(sims_4)
        T[67, 4:8].copy_(nbrs_4.to(torch.float32))
        T[67, 8:12].copy_(nbr_cids_4.to(torch.float32))
        T[68, 0].copy_(cur_room_gpu.to(torch.float32))
        T[68, 1].copy_(active_door_gpu.to(torch.float32))
        T[68, 2].copy_(corridor_prog_gpu)
        T[68, 3].copy_(exit_room.to(torch.float32))
        T[68, 4].copy_(next_exit_room.to(torch.float32))
        T[68, 5].copy_(rad_x)
        T[68, 6].copy_(rad_y)
        T[68, 7].copy_(wall_res)
        T[68, 8].copy_(wins_gpu)
        T[68, 9].copy_(thalamus.best_lag_hops * hop_dt_ms)
        T[68, 10].copy_(thalamus.w_bio_live)
        T[68, 11:16].copy_(thalamus.dock_probs_5)
        T[68, 16].copy_(frontend.null_shuffle_gpu)
        T[68, 17].copy_(thalamus.freeze_q_gpu)
        T[68, 18].copy_(show_path_gpu)
        T[68, 19].copy_(mute_guide_gpu)
        T[68, 20].fill_(float(n_concepts))
        T[68, 21].copy_(thalamus.align_strength)

    # Capture locked CUDAGraphs synchronously before starting audio & OpenGL UI!
    work_stream = torch.cuda.Stream(device=device, priority=-1)
    work_stream.wait_stream(torch.cuda.current_stream())
    t0_c = time.perf_counter()
    with torch.cuda.stream(work_stream), torch.no_grad():
        for _ in range(3):
            _step_eeg()
            _step_hop()
    work_stream.synchronize()

    g_eeg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_eeg, stream=work_stream), torch.no_grad():
        _step_eeg()

    g_hop = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_hop, stream=work_stream), torch.no_grad():
        _step_hop()
    work_stream.synchronize()

    tb = time.perf_counter()
    with torch.cuda.stream(work_stream), torch.no_grad():
        for _ in range(60):
            g_eeg.replay()
            g_hop.replay()
    work_stream.synchronize()
    hop_us = ((time.perf_counter() - tb) / 60.0) * 1e6

    # Reset maze counters cleanly after CUDAGraph warmup
    with torch.no_grad():
        wins_gpu.zero_(); cur_room_gpu.zero_(); corridor_prog_gpu.zero_(); hop_cnt_gpu.zero_(); clip_ptr_gpu.zero_()
        maze_idx_gpu.zero_(); active_door_gpu.copy_(bank["next"][0, 0]); core.base_warmup_gpu.fill_(1.0)
        if patch_eeg is not None: patch_eeg.eeg_t.zero_()
    print(f"⚡ [100% GPU CUDAGraph LOCKED in {time.perf_counter()-t0_c:.2f}s] Full step (EEG+5L Cortex+Maze+TexPack): {hop_us:.0f} us!", flush=True)

    raw_float_q = deque(maxlen=256)
    lsl_meta = {"is_int32": False, "connected": False, "sps": init_fs}
    out_q = deque(maxlen=20)
    stop_evt = threading.Event()
    wake_evt = threading.Event()
    if args.mode == "live":
        start_lsl_eeg_thread(raw_float_q, lsl_meta, stop_evt)

    def _gpu_audio_worker():
        sim_acc = 0.0
        while not stop_evt.is_set():
            if (not args.no_audio) and len(out_q) >= 14:
                wake_evt.wait(0.002); wake_evt.clear(); continue

            with torch.cuda.stream(work_stream), torch.no_grad():
                if patch_eeg is not None:
                    sim_acc += (core.eeg_fs * hop_size) / float(audio_fs)
                    while sim_acc >= 1.0:
                        sim_acc -= 1.0
                        g_eeg.replay()
                else:
                    if abs(float(lsl_meta["sps"]) - core.eeg_fs) > 1.0:
                        core.set_eeg_fs(float(lsl_meta["sps"]))
                    scale_in_gpu.fill_(core.uv_scale if lsl_meta["is_int32"] else 1.0)
                    pulled = 0
                    while pulled < 6 and raw_float_q:
                        host_eeg_np[:] = raw_float_q.popleft()
                        sx_eeg.copy_(host_eeg_pin, non_blocking=True)
                        g_eeg.replay()
                        pulled += 1

                g_hop.replay()
                if not args.no_audio:
                    host_out_pin.copy_(out_stereo_gpu, non_blocking=True)
                work_stream.synchronize()

            if not args.no_audio:
                out_q.append(host_out_pin.numpy().copy())

    threading.Thread(target=_gpu_audio_worker, daemon=True).start()

    if not args.no_audio:
        import sounddevice as sd
        out_dev = int(args.audio_out) if (args.audio_out and args.audio_out.isdigit()) else args.audio_out
        def _out_writer():
            zeros = np.zeros((hop_size, 2), dtype=np.float32)
            with sd.OutputStream(samplerate=audio_fs, device=out_dev, channels=2, dtype="float32", latency="low") as ostream:
                while not stop_evt.is_set():
                    blk = out_q.popleft() if out_q else zeros
                    wake_evt.set()
                    ostream.write(blk)
        threading.Thread(target=_out_writer, daemon=True).start()

    def _save_ckpt():
        torch.save({"cortex": cortex.state_dict(), "thalamus": thalamus.state_dict(), "frontend": frontend.state_dict()}, ckpt_path)
        print(f"💾 Saved {ckpt_path}", flush=True)

    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    gpu_ctrl = {
        "next_maze": next_maze_req,
        "show_path": show_path_gpu,
        "null_shuffle": frontend.null_shuffle_gpu,
        "freeze_q": thalamus.freeze_q_gpu,
        "mute_guide": mute_guide_gpu,
        "manual_cid": manual_cid_gpu,
    }
    win = HyperMazeWindow(tex_128x128, gpu_ctrl, _save_ckpt, args.mode.upper())
    win.show()
    try:
        app.exec()
    finally:
        stop_evt.set()
        wake_evt.set()
        _save_ckpt()


if __name__ == "__main__":
    main()

```

# direct_ble_to_lsl.py
```direct_ble_to_lsl.py
#!/usr/bin/env python3
"""
Zero-Loss Real-Time Multi-Device BLE-to-LSL Bridge + Verified ADS131M08 SPI Reader
- Reads ACTUAL silicon registers (0x03, 0x04, 0x05, 0x08, 0x09) BEFORE creating LSL StreamOutlet.
- Recreates LSL StreamOutlet automatically if live UDP command changes SPS (250 <-> 500 Hz).
- Publishes verified chip state to /dev/shm/freeeeg_hw_state.json (chmod 0600).
- Zero signal alteration: unaltered 24-bit signed ADC ints pushed to LSL.
"""

from __future__ import annotations
import os
import sys
import gc
import json
import socket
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

HW_STATE_FILE  = "/dev/shm/freeeeg_hw_state.json"
HW_UDP_PORT    = 19816

CHANNELS_PER_NODE = 16
PACKET_SIZE = 51

GAIN_LEVELS = [1, 2, 4, 8, 16, 32, 64, 128]
GAIN_TO_CODE = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5, 64: 6, 128: 7}
CODE_TO_GAIN = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16, 5: 32, 6: 64, 7: 128}
SPS_TO_OSR_MAP = {32000: 0, 16000: 1, 8000: 2, 4000: 3, 2000: 4, 1000: 5, 500: 6, 250: 7}
OSR_TO_SPS_MAP = {v: k for k, v in SPS_TO_OSR_MAP.items()}


def publish_verified_hw_state(gain: int, sps: int, mux: int, dc: int, verified: bool):
    try:
        tmp = f"{HW_STATE_FILE}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({
                "gain": int(gain), "sps": int(sps), "mux": int(mux), "dc": int(dc),
                "verified": bool(verified), "ts": time.time(),
            }, f)
        os.chmod(tmp, 0o600)
        os.replace(tmp, HW_STATE_FILE)
    except Exception:
        pass


def lsl_pusher_worker(packet_queue, outlet_box, state_dict, stop_event, logger):
    last_lsl_time = 0.0
    last_counter = -1
    total_lost = 0
    packets_received = 0

    channels_buf = [0] * CHANNELS_PER_NODE
    sec_min_uv = [float('inf')] * CHANNELS_PER_NODE
    sec_max_uv = [float('-inf')] * CHANNELS_PER_NODE
    last_diag_time = time.time()

    gc.disable()
    while not stop_event.is_set():
        outlet = outlet_box[0]
        if not packet_queue or outlet is None:
            time.sleep(0.0002)
            continue

        sample_dt = 1.0 / float(max(125, state_dict["sps"]))
        gains = state_dict["gains"]

        while packet_queue:
            recv_time, data = packet_queue.popleft()
            if len(data) != PACKET_SIZE or data[0] != 0xA0 or data[50] != 0xC0:
                continue

            counter = data[1]
            for i in range(CHANNELS_PER_NODE):
                k = 2 + i * 3
                msb = data[k]
                val = (msb << 16) | (data[k + 1] << 8) | data[k + 2]
                if msb & 0x80:
                    val -= 16777216
                channels_buf[i] = val

                v_uv = val * ((1.2 / float(gains[i]) / 8388607.0) * 1e6)
                if v_uv < sec_min_uv[i]: sec_min_uv[i] = v_uv
                if v_uv > sec_max_uv[i]: sec_max_uv[i] = v_uv

            if last_lsl_time == 0.0 or abs(recv_time - last_lsl_time) > 0.050:
                sample_time = recv_time
            else:
                sample_time = last_lsl_time + sample_dt
            last_lsl_time = sample_time

            cur_outlet = outlet_box[0]
            if cur_outlet is not None:
                cur_outlet.push_sample(channels_buf, timestamp=sample_time)

            if last_counter != -1:
                expected = (last_counter + 1) % 256
                if counter != expected:
                    lost = (counter - expected) % 256
                    total_lost += lost
                    logger.warning(f"⚠️ [DROPS]: {lost} (Cnt {last_counter}->{counter}) | Total: {total_lost}")

            last_counter = counter
            packets_received += 1

        now_t = time.time()
        if now_t - last_diag_time >= 1.0:
            sat_channels = []
            max_spread = 0
            rail_uv = 0.98 * (1.2 / float(gains[0])) * 1e6
            for i in range(CHANNELS_PER_NODE):
                min_v, max_v = sec_min_uv[i], sec_max_uv[i]
                sec_min_uv[i], sec_max_uv[i] = float('inf'), float('-inf')
                if min_v == float('inf') or max_v == float('-inf'):
                    continue
                spread = int(round(max_v - min_v))
                if spread > max_spread: max_spread = spread
                if max(abs(min_v), abs(max_v)) >= rail_uv:
                    sat_channels.append((i, spread))

            if sat_channels:
                diag_strs = [f"Ch{ch+1}:{sp}uV" for ch, sp in sat_channels]
                logger.warning(f"⚠️ [ADC RAIL @ {gains[0]}x]: {', '.join(diag_strs)}")
            else:
                logger.info(f"SPS: {packets_received:4d} Hz | Chip PGA: {gains[0]}x | Drops: {total_lost} | 16ch OK (PkPk: {max_spread} uV)")

            packets_received = 0
            last_diag_time = now_t


def device_worker_process(dev_index: int, mac_address: str, target_gain: int | None, target_sps: int | None, target_dc: int | None, hw_cmd_mp_queue, ready_event):
    clean_mac = mac_address.replace(":", "").replace("-", "").upper()
    logging.basicConfig(level=logging.INFO, format=f'[%(asctime)s] [Dev{dev_index}:{clean_mac[-4:]}] %(message)s', datefmt='%H:%M:%S')
    logger = logging.getLogger(f"Dev{dev_index}")

    stream_name = f'FreeEEG_Dev{dev_index}'
    outlet_box = [None]
    outlet_sps = [0]

    def ensure_lsl_outlet(verified_sps: int):
        if outlet_box[0] is not None and outlet_sps[0] == verified_sps:
            return
        info = StreamInfo(
            name=stream_name, type='EEG', channel_count=CHANNELS_PER_NODE,
            nominal_srate=float(verified_sps), channel_format='float32', # <-- заменить int32 на float32
            source_id=f'uid_freeeeg_{clean_mac}',
        )
        outlet_box[0] = StreamOutlet(info)
        outlet_sps[0] = verified_sps
        logger.info(f"📡 [LSL OUTLET] Published '{stream_name}' @ verified {verified_sps} Hz")

    packet_queue = deque(maxlen=4000)
    stop_event = threading.Event()
    cmd_event = asyncio.Event()
    last_cmd_response = (0, 0)
    state_dict = {"gains": [1] * CHANNELS_PER_NODE, "sps": 250, "mux": 0, "dc": 0}

    pusher_thread = threading.Thread(
        target=lsl_pusher_worker,
        args=(packet_queue, outlet_box, state_dict, stop_event, logger),
        daemon=True,
    )
    pusher_thread.start()

    def fast_data_handler(sender: int, data: bytearray):
        packet_queue.append((local_clock(), data))

    def cmd_handler(sender: int, data: bytearray):
        nonlocal last_cmd_response
        if len(data) >= 3:
            last_cmd_response = (data[0], (data[1] << 8) | data[2])
            cmd_event.set()

    async def read_register(client, reg_addr: int, max_attempts: int = 4) -> int | None:
        for _ in range(max_attempts):
            cmd_event.clear()
            await client.write_gatt_char(CMD_CHAR_UUID, bytearray([reg_addr]), response=False)
            try:
                await asyncio.wait_for(cmd_event.wait(), timeout=0.55)
                r_addr, r_val = last_cmd_response
                if r_addr == reg_addr:
                    return r_val
            except asyncio.TimeoutError:
                pass
            await asyncio.sleep(0.06)
        return None

    async def write_and_verify_register(client, reg_name: str, reg_addr: int, val: int, mask: int = 0xFFFF, max_attempts: int = 5) -> bool:
        for _ in range(max_attempts):
            if mask != 0xFFFF:
                payload = bytearray([reg_addr, (val >> 8) & 0xFF, val & 0xFF, (mask >> 8) & 0xFF, mask & 0xFF])
            else:
                payload = bytearray([reg_addr, (val >> 8) & 0xFF, val & 0xFF])
            await client.write_gatt_char(CMD_CHAR_UUID, payload, response=False)
            await asyncio.sleep(0.07)
            r_val = await read_register(client, reg_addr, max_attempts=2)
            if r_val is not None and (r_val & mask) == (val & mask):
                return True
            await asyncio.sleep(0.08)
        logger.error(f"❌ SPI Verify FAILED: {reg_name} (0x{reg_addr:02X})")
        return False

    async def read_actual_chip_state(client) -> bool:
        r03 = await read_register(client, 0x03)
        r04 = await read_register(client, 0x04)
        r05 = await read_register(client, 0x05)
        r08 = await read_register(client, 0x08)
        r09 = await read_register(client, 0x09)
        if None in (r03, r04, r05, r08, r09):
            logger.error("❌ Could not read actual registers from ADS131M08!")
            if dev_index == 0:
                publish_verified_hw_state(state_dict["gains"][0], state_dict["sps"], state_dict["mux"], state_dict["dc"], False)
            return False

        osr_code = (r03 & 0x001C) >> 2
        g1_code = r04 & 0x0007
        g2_code = r05 & 0x0007
        dc_code = r08 & 0x000F
        mux_code = r09 & 0x0003

        actual_gain = CODE_TO_GAIN.get(g1_code, 1)
        actual_sps = OSR_TO_SPS_MAP.get(osr_code, 250)
        state_dict["gains"] = [actual_gain] * CHANNELS_PER_NODE
        state_dict["sps"] = actual_sps
        state_dict["dc"] = dc_code
        state_dict["mux"] = mux_code

        ensure_lsl_outlet(actual_sps)
        ok = (g1_code == g2_code)
        if dev_index == 0:
            publish_verified_hw_state(actual_gain, actual_sps, mux_code, dc_code, ok)
        logger.info(f"🔍 [CHIP ACTUAL] PGA={actual_gain}x (0x04=0x{r04:04X}, 0x05=0x{r05:04X}) | SPS={actual_sps} | MUX={mux_code} | DC={dc_code}")
        return ok

    async def apply_requested_hw_config(client, gain: int, sps: int, mux: int, dc: int):
        code = GAIN_TO_CODE.get(int(gain), 0)
        gain_reg = (code << 12) | (code << 8) | (code << 4) | code
        osr_val = SPS_TO_OSR_MAP.get(int(sps), 7) << 2
        dc_val = int(dc) & 0x0F
        mux_val = int(mux) & 0x03

        ok1 = await write_and_verify_register(client, "CLOCK/OSR", 0x03, osr_val, mask=0x001C)
        ok2 = await write_and_verify_register(client, "DC_BLOCK", 0x08, dc_val, mask=0x000F)
        ok3 = await write_and_verify_register(client, "GAIN1", 0x04, gain_reg, mask=0x7777)
        ok4 = await write_and_verify_register(client, "GAIN2", 0x05, gain_reg, mask=0x7777)
        ok_mux = True
        for ch_i in range(8):
            if not await write_and_verify_register(client, f"MUX{ch_i}", 0x09 + ch_i * 5, mux_val, mask=0x0003):
                ok_mux = False

        await read_actual_chip_state(client)
        if not (ok1 and ok2 and ok3 and ok4 and ok_mux) and dev_index == 0:
            publish_verified_hw_state(state_dict["gains"][0], state_dict["sps"], state_dict["mux"], state_dict["dc"], False)

    async def live_cmd_worker(client):
        while client.is_connected:
            try:
                while not hw_cmd_mp_queue.empty():
                    cmd = hw_cmd_mp_queue.get_nowait()
                    await apply_requested_hw_config(
                        client,
                        int(cmd.get("gain", state_dict["gains"][0])),
                        int(cmd.get("sps", state_dict["sps"])),
                        int(cmd.get("mux", state_dict["mux"])),
                        int(cmd.get("dc", state_dict["dc"])),
                    )
            except Exception:
                pass
            await asyncio.sleep(0.08)

    async def run_client():
        while True:
            try:
                client = BleakClient(mac_address, timeout=25.0)
                await client.connect()
                logger.info("BLE Connected! Reading actual ADS131M08 registers...")
                await client.start_notify(CMD_CHAR_UUID, cmd_handler)
                await asyncio.sleep(0.20)

                await read_actual_chip_state(client)
                if target_gain is not None or target_sps is not None or target_dc is not None:
                    await apply_requested_hw_config(
                        client,
                        target_gain if target_gain is not None else state_dict["gains"][0],
                        target_sps if target_sps is not None else state_dict["sps"],
                        state_dict["mux"],
                        target_dc if target_dc is not None else state_dict["dc"],
                    )

                cmd_task = asyncio.create_task(live_cmd_worker(client))
                await client.start_notify(DATA_CHAR_UUID, fast_data_handler)
                logger.info(f"🚀 STREAM LIVE ({state_dict['sps']} Hz @ {state_dict['gains'][0]}x). UDP control active on :{HW_UDP_PORT}")
                ready_event.set()

                while client.is_connected:
                    await asyncio.sleep(1.0)
                cmd_task.cancel()
            except Exception as e:
                logger.warning(f"Disconnected: {e}. Reconnecting...")
                await asyncio.sleep(2.0)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(run_client())
    finally:
        stop_event.set()


def start_udp_hw_dispatcher(cmd_queues: list, logger):
    def _loop():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", HW_UDP_PORT))
            sock.settimeout(0.5)
            logger.info(f"🎛️ [UDP HW BRIDGE] Listening on 127.0.0.1:{HW_UDP_PORT}")
        except Exception as e:
            logger.warning(f"⚠️ UDP bind failed on :{HW_UDP_PORT}: {e}")
            return
        while True:
            try:
                raw, _ = sock.recvfrom(1024)
                cmd = json.loads(raw.decode("utf-8"))
                logger.info(f"📩 [UDP HW CMD] {cmd}")
                for q in cmd_queues:
                    q.put(cmd)
            except socket.timeout:
                continue
            except Exception:
                continue
    threading.Thread(target=_loop, daemon=True).start()


async def scan_and_launch(target_gain: int | None, target_sps: int | None, target_dc: int | None, explicit_macs=None):
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [Master] %(message)s', datefmt='%H:%M:%S')
    logger = logging.getLogger("Master")

    if explicit_macs:
        target_devices = explicit_macs
    else:
        logger.info(f"Scanning BLE (Service {SERVICE_UUID})...")
        found = await BleakScanner.discover(timeout=3.5, service_uuids=[SERVICE_UUID])
        target_devices = sorted([d.address for d in found])

    if not target_devices:
        logger.error("No FreeEEG16 devices found!")
        sys.exit(1)

    logger.info(f"Found {len(target_devices)} device(s): {target_devices}")
    processes, cmd_queues = [], []

    for dev_idx, mac in enumerate(target_devices):
        ready_event = mp.Event()
        cmd_q = mp.Queue()
        cmd_queues.append(cmd_q)
        p = mp.Process(
            target=device_worker_process,
            args=(dev_idx, mac, target_gain, target_sps, target_dc, cmd_q, ready_event),
            daemon=True,
        )
        p.start()
        processes.append(p)

        waited = 0.0
        while not ready_event.is_set() and waited < 10.0:
            await asyncio.sleep(0.4)
            waited += 0.4
        await asyncio.sleep(0.8)

    start_udp_hw_dispatcher(cmd_queues, logger)
    logger.info("✅ All FreeEEG16 boards verified & streaming unaltered 24-bit ADC data.")

    try:
        while True:
            await asyncio.sleep(1.0)
    except KeyboardInterrupt:
        for p in processes:
            p.terminate()


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser(description="Multi-Device Real-Time BLE to LSL Bridge for FreeEEG16")
    parser.add_argument('--gain', type=int, default=None, choices=GAIN_LEVELS)
    parser.add_argument('--sps', type=int, default=None, choices=list(SPS_TO_OSR_MAP.keys()))
    parser.add_argument('--dc', type=int, default=None, choices=range(16))
    parser.add_argument('--macs', nargs='+', default=None)
    args = parser.parse_args()

    try:
        asyncio.run(scan_and_launch(args.gain, args.sps, args.dc, args.macs))
    except KeyboardInterrupt:
        pass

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

# neuro_wm_emulator.py
```neuro_wm_emulator.py
#!/usr/bin/env python3
"""Full-120D Holographic Heterarchical Working Memory Emulator (Coherent Movement Across Entire 120-D Plane)."""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_geometry import NUM_PAIRS, NUM_SLOTS

FEIGEN_DELTA = 4.669201609
FEIGEN_ALPHA = 2.502907875
TWO_PI = 2.0 * math.pi


def build_holographic_orth_120(U_120x120: torch.Tensor) -> torch.Tensor:
    """
    Dense orthonormal matrix Q_120x120 = G_mix @ U_120x120 in O(120):
    - Every row spans ALL 120 dipoles of the 26-mm sensor equally (zero localized slices!).
    - Exact metric isometry: ||Qx|| = ||x|| and <Qx, Qy> = <x, y>.
    - Zero cuSOLVER/QR calls (pure Givens rotations).
    """
    Q = U_120x120.clone().to(torch.float64)
    strides = (1, 3, 7, 17, 31, 53)
    for s_i, st in enumerate(strides):
        for k in range(NUM_PAIRS):
            j = (k + st) % NUM_PAIRS
            if j == k:
                continue
            ang = 0.78539816 + 0.19 * math.sin(0.37 * k + 1.13 * s_i)
            c, s = math.cos(ang), math.sin(ang)
            rk = Q[k].clone()
            rj = Q[j].clone()
            Q[k] = c * rk - s * rj
            Q[j] = s * rk + c * rj
    return Q.to(torch.float32).contiguous()


class PsytranceHeterarchyWorld(nn.Module):
    def __init__(self, U_120x120: torch.Tensor, audio_fs: int = 48000, block_size: int = 64, bpm: float = 138.0, device=None):
        super().__init__()
        self.device = device or U_120x120.device
        self.dt_block = float(block_size) / float(audio_fs)
        self.register_buffer("dl_hz", torch.tensor(float(bpm) / 60.0, device=self.device))
        self.register_buffer("bar_phase_4", torch.tensor(0.0, device=self.device))
        self.to(self.device)

    @torch.no_grad()
    def step_block_gpu(self, dl_hz_cur: torch.Tensor) -> torch.Tensor:
        self.bar_phase_4.add_(dl_hz_cur * self.dt_block).remainder_(4.0)
        return self.bar_phase_4


class BlindHeterarchySolver(nn.Module):
    """
    Holographic Working Memory Emulator: moves a coherent multi-scale trajectory across the ENTIRE 120-D plane
    via dense orthonormal modes spanning all 120 dipoles simultaneously.
    """

    def __init__(self, U_120x120: torch.Tensor, sim_capacity: float = 0.70, audio_fs: int = 48000, block_size: int = 64, device=None):
        super().__init__()
        self.device = device or U_120x120.device
        self.dt_block = float(block_size) / float(audio_fs)
        U = U_120x120.to(device=self.device, dtype=torch.float32)
        Q = build_holographic_orth_120(U)
        self.register_buffer("U_120x120", U)
        self.register_buffer("Q_120x120", Q)
        self.register_buffer("sim_capacity_gpu", torch.tensor(float(max(0.05, min(1.0, sim_capacity))), device=self.device))

        f_sent = [1.0 / 40.0, 1.0 / 31.0, 1.0 / 24.0, 1.0 / 19.0, 1.0 / 15.5, 1.0 / 12.8, 1.0 / 10.5, 1.0 / 8.8]
        f_word = [1.0 / 7.20, 1.0 / 5.80, 1.0 / 4.60, 1.0 / 3.70, 1.0 / 3.05, 1.0 / 2.50, 1.0 / 2.10, 1.0 / 1.75]
        f_lett = [1.0 / 1.48, 1.0 / 1.24, 1.0 / 1.04, 1.0 / 0.88, 1.0 / 0.74, 1.0 / 0.62, 1.0 / 0.52, 1.0 / 0.44]
        f_strk = [1.0 / 0.38, 1.0 / 0.33, 1.0 / 0.29, 1.0 / 0.25, 1.0 / 0.22, 1.0 / 0.19, 1.0 / 0.165, 1.0 / 0.145]
        self.register_buffer("freqs_32", torch.tensor(f_sent + f_word + f_lett + f_strk, dtype=torch.float32, device=self.device))
        self.register_buffer("phases_32", torch.linspace(0.1, 5.9, 32, dtype=torch.float32, device=self.device))

        rank_8 = torch.linspace(0.0, 0.62, 8, dtype=torch.float32, device=self.device)
        self.register_buffer("thresh_32", rank_8.repeat(4))
        self.register_buffer("tier_boost_32", torch.tensor([1.0]*8 + [0.90]*8 + [0.85]*8 + [0.75]*8, dtype=torch.float32, device=self.device))

        # 32 holographic orthonormal basis directions across the ENTIRE 120-D dipole space!
        idx_32 = torch.linspace(0, NUM_PAIRS - 1, 32).round().to(torch.long).to(self.device)
        B32 = Q.index_select(0, idx_32).contiguous()
        self.register_buffer("B_32x120", B32)
        self.register_buffer("B_12x120", B32[0:12].clone().contiguous())

        self.register_buffer("M_word_64x120", torch.zeros(NUM_SLOTS, NUM_PAIRS, device=self.device))
        self.register_buffer("fifo_acc", torch.tensor(0.0, device=self.device))
        self.register_buffer("pred_down_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("prev_u_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("fast_burst_120", torch.zeros(NUM_PAIRS, device=self.device))
        self.register_buffer("s_state_120", torch.ones(NUM_PAIRS, device=self.device) / math.sqrt(float(NUM_PAIRS)))
        self.register_buffer("r_wm_sim", torch.tensor(2.5, device=self.device))
        self.to(self.device)

    @torch.no_grad()
    def step_blind_gpu(self, _unused_s_in: torch.Tensor | None = None) -> torch.Tensor:
        cap = self.sim_capacity_gpu.clamp(0.05, 1.0)
        speed = 0.25 + 0.90 * cap
        self.phases_32.add_(self.freqs_32 * (TWO_PI * self.dt_block * speed)).remainder_(TWO_PI)

        w32 = ((cap - self.thresh_32) * 1.85).clamp(0.0, 1.0) * self.tier_boost_32
        w32[0] = 0.25 + 0.75 * cap
        w32[16] = 0.22 + 0.78 * cap

        p = self.phases_32
        parent_p = torch.roll(p, shifts=8, dims=0)
        burst_gate = torch.cat([
            torch.ones(16, device=self.device),
            0.35 + 0.65 * torch.pow(0.5 + 0.5 * torch.cos(parent_p[16:]), 2.0),
        ])
        vals_32 = torch.sin(p + (0.45 * cap) * torch.sin(parent_p * 1.618034)) * w32 * burst_gate

        v_slow = torch.cat([vals_32[:16], torch.zeros(16, device=self.device)])
        v_fast = torch.cat([torch.zeros(16, device=self.device), vals_32[16:]])
        p_down_raw = torch.mv(self.B_32x120.T, v_slow)
        u_fast_raw = torch.mv(self.B_32x120.T, v_fast)

        self.pred_down_120.lerp_(p_down_raw, 0.14)
        a_up = u_fast_raw - 0.45 * self.pred_down_120

        u_comb = self.pred_down_120 + a_up
        u_norm = torch.sqrt((u_comb * u_comb).sum() + 1e-8)
        target_rad = (0.20 + 0.80 * cap) * torch.tanh(u_norm * 1.25)
        u_now = u_comb * (target_rad / u_norm)

        self.fast_burst_120.copy_(a_up * (0.35 + 0.75 * cap))
        self.prev_u_120.copy_(u_now)

        self.fifo_acc.add_(32.0 * self.dt_block)
        do_shift = (self.fifo_acc >= 1.0).to(torch.float32)
        self.fifo_acc.sub_(do_shift)
        rolled = torch.roll(self.M_word_64x120, shifts=-1, dims=0)
        self.M_word_64x120[:-1].copy_(torch.where(do_shift > 0.5, rolled[:-1], self.M_word_64x120[:-1]))
        self.M_word_64x120[-1].lerp_(u_now, 0.65 + 0.35 * do_shift)

        sn = self.s_state_120 + 0.25 * (self.M_word_64x120[-1] - self.M_word_64x120[0]) + 0.12 * (u_now - self.s_state_120)
        self.s_state_120.copy_(sn * torch.rsqrt((sn * sn).sum() + 1e-6))

        self.r_wm_sim.lerp_(0.8 + 7.8 * cap * cap, 0.06)
        return self.M_word_64x120

```

# neuro_talker_state.py
```neuro_talker_state.py
#!/usr/bin/env python3
"""
neuro_talker_state.py — CUDAGraph-Safe Inference & Telemetry Workspace for NeuroTalker GPU
- Читает истинные состояния кортикальной колонки Хокинса (TBT 2.0) и Миллера (WM 2.0).
- Включает каузальную компенсацию 33% ипсилатерального эха левого уха (Corollary Discharge, Khalilian-Gourtani 2024):
  вычитает предсказуемое эхо собственного выхода нейросети из входного состояния коры, чтобы исключить самовозбуждение.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F

from neuro_wm_geometry import NUM_CHANNELS, NUM_PAIRS
from neuro_talker_models import (
    MID_LAG,
    N_BINS,
    N_FFT,
    SLOW_LAG,
    TWO_PI,
    VEL_LAG,
)

ECHO_LAG_HOPS = 13  # ~138 ms ipsilateral Left-Ear feedback re-entry latency into Left Hemisphere


class TalkerGPUWorkspace:
    def __init__(
        self,
        hop_size: int,
        audio_fs: int,
        init_dh: int,
        mic_monitor: float,
        synth_vol: float,
        is_sim_wm: bool,
        is_sim_eeg: bool,
        stereo_demo: bool,
        use_virtual_mic: bool,
        B_64xBINS: torch.Tensor,
        device: torch.device,
    ):
        self.hop_size = int(hop_size)
        self.audio_fs = int(audio_fs)
        self.hop_dt_ms = (self.hop_size / float(self.audio_fs)) * 1000.0
        self.is_sim_wm = bool(is_sim_wm)
        self.is_sim_eeg = bool(is_sim_eeg)
        self.stereo_demo = bool(stereo_demo)
        self.use_virtual_mic = bool(use_virtual_mic)
        self.B_64xBINS = B_64xBINS
        self.device = device

        self.static_d = torch.zeros((7, NUM_PAIRS), device=device)
        self.static_ref = torch.zeros((7, NUM_CHANNELS), device=device)
        self.static_lam = torch.zeros((2, NUM_PAIRS), device=device)
        self.static_clk = torch.zeros(8, device=device)
        self.ema_d = torch.zeros((7, NUM_PAIRS), device=device)
        self.ema_ref = torch.zeros((7, NUM_CHANNELS), device=device)
        self.live_d_ring = torch.zeros((SLOW_LAG + 1, 7, NUM_PAIRS), device=device)

        # Causal Corollary Discharge buffer for 33% Left-Ear ipsilateral feedback echo cancellation
        self.echo_d_ring = torch.zeros((ECHO_LAG_HOPS + 1, 7, NUM_PAIRS), device=device)
        self.echo_out_rms_ring = torch.zeros(ECHO_LAG_HOPS + 1, device=device)

        self.null_shuffle_gpu = torch.tensor(0.0, device=device)
        self.perm_120 = torch.randperm(NUM_PAIRS, device=device)
        self.delay_hops_gpu = torch.tensor(int(init_dh), dtype=torch.long, device=device)

        self.static_mic_hop = torch.zeros(self.hop_size, device=device)
        self.static_out_stereo = torch.zeros((self.hop_size, 2), device=device)
        self.static_t_mag = torch.zeros(N_BINS, device=device)
        self.static_t_dpre = torch.zeros(N_BINS, device=device)
        self.static_t_dpim = torch.zeros(N_BINS, device=device)
        self.static_mic_rms = torch.zeros((), device=device)
        self.static_out_rms = torch.zeros((), device=device)
        self.static_wm_ok = torch.tensor(1.0, device=device)
        self.mic_quiet_ema = torch.tensor(0.002, device=device)

        self.overt_protos_32x64 = F.normalize(torch.randn(32, 64, device=device), p=2, dim=-1)
        self.proto_ptr = torch.tensor(0, dtype=torch.long, device=device)
        self.eye_32 = torch.eye(32, device=device)
        self.p_cov_base = torch.tensor(0.50, device=device)
        self.gpu_pu_4 = torch.zeros(4, device=device)
        self.host_pu_pin = torch.zeros(4, dtype=torch.float32, pin_memory=True)

        self.mic_ring = torch.zeros(N_FFT, device=device)
        self.mic_mon_gpu = torch.tensor(float(mic_monitor), device=device)
        self.synth_vol_gpu = torch.tensor(float(synth_vol), device=device)

        self.hist_mic_rms_64 = torch.zeros(64, device=device)
        self.hist_out_rms_64 = torch.zeros(64, device=device)
        self.hist_code_64 = torch.zeros(64, dtype=torch.long, device=device)
        self.hist_lt64_64x64 = torch.zeros((64, 64), device=device)
        self.hist_lp64_64x64 = torch.zeros((64, 64), device=device)
        self.corr_ring_mic = torch.zeros(128, device=device)
        self.corr_ring_out = torch.zeros(128, device=device)
        self.host_out_pin = torch.zeros((self.hop_size, 2), dtype=torch.float32, pin_memory=True)

        self.gpu_loss_ema = torch.zeros((), device=device)
        self.gpu_stats_9 = torch.zeros(9, device=device)
        self.host_stats_pin = torch.zeros(9, dtype=torch.float32, pin_memory=True)

        self.P_3x64 = torch.zeros((3, 64), device=device)
        self.P_3x64[0, 0] = 1.0; self.P_3x64[1, 1] = 1.0; self.P_3x64[2, 2] = 1.0
        self.eye_6 = torch.eye(6, device=device)
        i_triu, j_triu = torch.triu_indices(NUM_CHANNELS, NUM_CHANNELS, offset=1, device=device)
        self.pin_inc_16x120 = torch.zeros((NUM_CHANNELS, NUM_PAIRS), device=device)
        self.pin_inc_16x120[i_triu, torch.arange(NUM_PAIRS, device=device)] = 1.0 / 15.0
        self.pin_inc_16x120[j_triu, torch.arange(NUM_PAIRS, device=device)] = 1.0 / 15.0

        self.spec_seq_t = torch.zeros((16, 128), device=device)
        self.spec_seq_p = torch.zeros((16, 128), device=device)
        self.rms_seq_t = torch.zeros(128, device=device)
        self.rms_seq_p = torch.zeros(128, device=device)
        self.r_seq_spec = torch.zeros(128, device=device)
        self.code_seq = torch.zeros(128, device=device)
        self.lag_mic_192 = torch.zeros(192, device=device)
        self.lag_out_192 = torch.zeros(192, device=device)
        self.lag_curve_65 = torch.zeros(65, device=device)

        self.proto_log_t_6x64 = torch.zeros((6, 64), device=device)
        self.sym_pred_rms_6 = torch.zeros(6, device=device)
        self.sym_targ_rms_6 = torch.zeros(6, device=device)
        self.sym_cos_6 = torch.zeros(6, device=device)
        self.sym_acc_6 = torch.zeros(6, device=device)
        self.sym_cnt_6 = torch.zeros(6, device=device)
        self.conf_6x6 = torch.zeros((6, 6), device=device)

        self.cloud_384x5 = torch.zeros((384, 5), device=device)
        self.traj_32x4 = torch.zeros((32, 4), device=device)
        self.centroids_6x4 = torch.zeros((6, 4), device=device)
        self.gpu_vis_meta_16 = torch.zeros(16, device=device)
        self.gpu_tex_128x128 = torch.zeros((128, 128), device=device)

    @torch.no_grad()
    def reset_histories(self):
        for buf in (
            self.ema_d, self.ema_ref, self.live_d_ring,
            self.echo_d_ring, self.echo_out_rms_ring,
            self.hist_mic_rms_64, self.hist_out_rms_64, self.hist_code_64,
            self.hist_lt64_64x64, self.hist_lp64_64x64,
            self.corr_ring_mic, self.corr_ring_out,
            self.spec_seq_t, self.spec_seq_p, self.rms_seq_t, self.rms_seq_p,
            self.r_seq_spec, self.code_seq, self.lag_mic_192, self.lag_out_192,
            self.lag_curve_65, self.cloud_384x5, self.traj_32x4, self.centroids_6x4,
            self.conf_6x6, self.sym_pred_rms_6, self.sym_targ_rms_6,
            self.sym_cos_6, self.sym_acc_6, self.sym_cnt_6,
        ):
            buf.zero_()

    def step_hop_gpu(self, core, codec, sim_wm, f_infer):
        self.mic_ring.copy_(torch.roll(self.mic_ring, shifts=-self.hop_size, dims=0))
        self.mic_ring[-self.hop_size :].copy_(self.static_mic_hop)
        t_mag, t_dpre, t_dpim, mic_rms = codec.analyze_raw(self.mic_ring)
        self.static_t_mag.copy_(t_mag)
        self.static_t_dpre.copy_(t_dpre)
        self.static_t_dpim.copy_(t_dpim)
        self.static_mic_rms.lerp_(mic_rms, 0.25)

        if not self.is_sim_wm:
            self.ema_d.lerp_(core.C_bands_7x120 - 0.78 * core.C_base_7x120, 0.18)
            self.ema_ref.lerp_(core.C_ref_7x16 - 0.78 * core.C_ref_base_7x16, 0.18)

            # Corollary Discharge: cancel 33% ipsilateral Left-Ear echo of decoder's own previous output (~138 ms ago)
            self.echo_d_ring.copy_(torch.roll(self.echo_d_ring, shifts=-1, dims=0))
            self.echo_d_ring[-1].copy_(self.ema_d)
            echo_strength = (self.echo_out_rms_ring[0] * 3.0).clamp(0.0, 1.0) * 0.33
            d_echo_clean = self.ema_d - echo_strength * self.echo_d_ring[0]

            self.static_d.copy_(d_echo_clean)
            self.static_ref.copy_(self.ema_ref)
            self.static_lam[0].copy_(core.L3_object_120)
            self.static_lam[1].copy_(core.fast_burst_120)
            dl_r = core.dl_phase_01 * TWO_PI
            th_r = core.th_phase_01 * TWO_PI
            self.static_clk.copy_(torch.stack([
                torch.cos(dl_r), torch.sin(dl_r), torch.cos(th_r), torch.sin(th_r),
                core.wm_write_gate, core.coripple_89hz_gate,
                (core.r_wm_brain * 0.125).clamp(0.0, 1.0), core.wm_clear_gate,
            ]))

        d_use = torch.where(self.null_shuffle_gpu > 0.5, self.static_d.index_select(1, self.perm_120), self.static_d)
        lam_use = torch.where(self.null_shuffle_gpu > 0.5, self.static_lam.index_select(1, self.perm_120), self.static_lam)

        self.live_d_ring.copy_(torch.roll(self.live_d_ring, shifts=-1, dims=0))
        self.live_d_ring[-1].copy_(d_use)
        dd_fast = self.live_d_ring[-1] - self.live_d_ring[-1 - VEL_LAG]
        d_mid = self.live_d_ring[-1 - MID_LAG]
        d_slow = self.live_d_ring[0]

        p_mag, p_dpre, p_dpim, _, z_wm, l_norms, _ = f_infer(
            d_use.unsqueeze(0),
            dd_fast.unsqueeze(0),
            d_mid.unsqueeze(0),
            d_slow.unsqueeze(0),
            self.static_ref.unsqueeze(0),
            lam_use.unsqueeze(0),
            self.static_clk.unsqueeze(0),
        )

        zw = z_wm[0]
        max_proto_sim = torch.mv(self.overt_protos_32x64, zw).amax().clamp(-1.0, 1.0)
        e_ab = d_use[2].pow(2).mean().sqrt()
        e_gr = d_use[3:7].pow(2).mean().sqrt()
        bg_push = e_gr / (e_gr + e_ab + 1e-5)
        raw_cov_score = 0.50 * max_proto_sim + 0.30 * bg_push + 0.20 * self.static_clk[5]
        self.p_cov_base.lerp_(raw_cov_score, 0.005)
        p_covert = torch.sigmoid(8.0 * (raw_cov_score - self.p_cov_base))

        if self.use_virtual_mic:
            is_overt = (mic_rms > 0.008).to(torch.float32)
            is_covert = torch.zeros_like(is_overt)
            is_idle = 1.0 - is_overt
        else:
            self.mic_quiet_ema.lerp_(torch.minimum(mic_rms, self.mic_quiet_ema * 1.15 + 0.002), 0.02)
            is_overt = (mic_rms > (self.mic_quiet_ema * 2.4 + 0.008)).to(torch.float32)
            is_covert = (1.0 - is_overt) * (p_covert >= 0.55).to(torch.float32)
            is_idle = (1.0 - is_overt) * (p_covert < 0.55).to(torch.float32)

        upd_w = is_overt * 0.15
        oh32 = self.eye_32.index_select(0, self.proto_ptr.view(1)).squeeze(0)
        self.proto_ptr.copy_((self.proto_ptr + is_overt.to(torch.long)).remainder(32))
        self.overt_protos_32x64.add_((upd_w * oh32)[:, None] * (zw[None, :] - self.overt_protos_32x64))
        self.overt_protos_32x64.copy_(F.normalize(self.overt_protos_32x64, p=2, dim=-1))

        self.gpu_pu_4[0].copy_(is_overt); self.gpu_pu_4[1].copy_(is_covert)
        self.gpu_pu_4[2].copy_(is_idle);  self.gpu_pu_4[3].copy_(p_covert)

        p_mag0 = p_mag[0] * self.static_wm_ok
        out_mono = codec.synthesize_hop_mono(p_mag0, p_dpre[0], p_dpim[0], gain_gpu=self.synth_vol_gpu)
        out_rms = torch.sqrt((out_mono * out_mono).mean() + 1e-12)
        self.static_out_rms.lerp_(out_rms, 0.25)

        self.echo_out_rms_ring.copy_(torch.roll(self.echo_out_rms_ring, shifts=-1, dims=0))
        self.echo_out_rms_ring[-1].copy_(out_rms)

        if self.stereo_demo or self.is_sim_eeg:
            self.static_out_stereo.copy_(torch.stack([out_mono.clamp(-1.0, 1.0), (self.static_mic_hop * self.mic_mon_gpu).clamp(-1.0, 1.0)], dim=1))
        else:
            mix = (out_mono + self.static_mic_hop * self.mic_mon_gpu).clamp(-1.0, 1.0)
            self.static_out_stereo.copy_(torch.stack([mix, mix], dim=1))

        p_b64 = torch.mv(self.B_64xBINS, p_mag0)
        t_b64 = torch.mv(self.B_64xBINS, t_mag)
        lp64 = torch.log1p(p_b64 * 24.0)
        lt64 = torch.log1p(t_b64 * 24.0)
        lp16 = lp64.view(16, 4).mean(dim=1)
        lt16 = lt64.view(16, 4).mean(dim=1)
        cur_c = sim_wm.cur_code if self.use_virtual_mic else torch.zeros((), dtype=torch.long, device=self.device)

        self.hist_mic_rms_64.copy_(torch.roll(self.hist_mic_rms_64, shifts=-1, dims=0)); self.hist_mic_rms_64[-1].copy_(mic_rms)
        self.hist_out_rms_64.copy_(torch.roll(self.hist_out_rms_64, shifts=-1, dims=0)); self.hist_out_rms_64[-1].copy_(out_rms)
        self.hist_code_64.copy_(torch.roll(self.hist_code_64, shifts=-1, dims=0)); self.hist_code_64[-1].copy_(cur_c)
        self.hist_lt64_64x64.copy_(torch.roll(self.hist_lt64_64x64, shifts=-1, dims=0)); self.hist_lt64_64x64[-1].copy_(lt64)
        self.hist_lp64_64x64.copy_(torch.roll(self.hist_lp64_64x64, shifts=-1, dims=0)); self.hist_lp64_64x64[-1].copy_(lp64)

        idx_aud = (63 - (-self.delay_hops_gpu).clamp(0, 56)).view(1)
        idx_net = (63 - self.delay_hops_gpu.clamp(0, 56)).view(1)
        ev_mic_rms = self.hist_mic_rms_64.index_select(0, idx_aud).squeeze(0)
        ev_out_rms = self.hist_out_rms_64.index_select(0, idx_net).squeeze(0)
        ev_code = self.hist_code_64.index_select(0, idx_aud).squeeze(0)
        ev_lt64 = self.hist_lt64_64x64.index_select(0, idx_aud).squeeze(0)
        ev_lp64 = self.hist_lp64_64x64.index_select(0, idx_net).squeeze(0)
        ev_cf = ev_code.to(torch.float32)

        self.corr_ring_mic.copy_(torch.roll(self.corr_ring_mic, shifts=-1, dims=0)); self.corr_ring_mic[-1].copy_(ev_mic_rms)
        self.corr_ring_out.copy_(torch.roll(self.corr_ring_out, shifts=-1, dims=0)); self.corr_ring_out[-1].copy_(ev_out_rms)

        self.spec_seq_t.copy_(torch.roll(self.spec_seq_t, shifts=-1, dims=1)); self.spec_seq_t[:, -1].copy_(lt16)
        self.spec_seq_p.copy_(torch.roll(self.spec_seq_p, shifts=-1, dims=1)); self.spec_seq_p[:, -1].copy_(lp16)
        self.rms_seq_t.copy_(torch.roll(self.rms_seq_t, shifts=-1, dims=0)); self.rms_seq_t[-1].copy_(ev_mic_rms)
        self.rms_seq_p.copy_(torch.roll(self.rms_seq_p, shifts=-1, dims=0)); self.rms_seq_p[-1].copy_(ev_out_rms)
        self.code_seq.copy_(torch.roll(self.code_seq, shifts=-1, dims=0)); self.code_seq[-1].copy_(ev_cf)

        sp_c = ev_lp64 - ev_lp64.mean(); st_c = ev_lt64 - ev_lt64.mean()
        r_spec_now = (sp_c * st_c).sum() * torch.rsqrt(sp_c.pow(2).sum() * st_c.pow(2).sum() + 1e-6)
        cos_now = (ev_lp64 * ev_lt64).sum() * torch.rsqrt((ev_lp64.pow(2).sum() + 1e-5) * (ev_lt64.pow(2).sum() + 1e-5))
        self.r_seq_spec.copy_(torch.roll(self.r_seq_spec, shifts=-1, dims=0)); self.r_seq_spec[-1].copy_(r_spec_now)

        oh6 = self.eye_6.index_select(0, ev_code.view(1)).squeeze(0)
        self.proto_log_t_6x64.add_((0.04 * oh6)[:, None] * (ev_lt64[None, :] - self.proto_log_t_6x64))
        d2_proto = ((ev_lp64[None, :] - self.proto_log_t_6x64) ** 2).sum(dim=1)
        pred_cls = torch.argmin(d2_proto).view(1)
        oh_pred = self.eye_6.index_select(0, pred_cls).squeeze(0)
        is_hit = (oh6 * oh_pred).sum()

        self.sym_pred_rms_6.add_(0.008 * oh6 * (ev_out_rms - self.sym_pred_rms_6))
        self.sym_targ_rms_6.add_(0.008 * oh6 * (ev_mic_rms - self.sym_targ_rms_6))
        self.sym_cos_6.add_(0.008 * oh6 * (cos_now - self.sym_cos_6))
        self.sym_acc_6.add_(0.008 * oh6 * (is_hit - self.sym_acc_6))
        self.sym_cnt_6.mul_(0.9995); self.sym_cnt_6.add_(oh6 * 0.0005)
        self.conf_6x6.add_((0.008 * oh6)[:, None] * (oh_pred[None, :] - self.conf_6x6))

        self.lag_mic_192.copy_(torch.roll(self.lag_mic_192, shifts=-1, dims=0)); self.lag_mic_192[-1].copy_(mic_rms)
        self.lag_out_192.copy_(torch.roll(self.lag_out_192, shifts=-1, dims=0)); self.lag_out_192[-1].copy_(out_rms)
        lm_c = self.lag_mic_192[32:160] - self.lag_mic_192[32:160].mean()
        lm_n = lm_c * torch.rsqrt(lm_c.pow(2).sum() + 1e-8)
        lo_c = self.lag_out_192 - self.lag_out_192.mean()
        lo_sq = F.conv1d((lo_c * lo_c).view(1, 1, 192), torch.ones((1, 1, 128), device=self.device)).view(65)
        lo_dot = F.conv1d(lo_c.view(1, 1, 192), lm_n.view(1, 1, 128)).view(65)
        self.lag_curve_65.lerp_(lo_dot * torch.rsqrt(lo_sq + 1e-8), 0.12)

        y3 = torch.mv(self.P_3x64, zw)
        self.P_3x64.add_(0.015 * torch.outer(y3, zw - torch.mv(self.P_3x64.T, y3)))
        gram3 = torch.mm(self.P_3x64, self.P_3x64.T)
        self.P_3x64.copy_(1.5 * self.P_3x64 - 0.5 * torch.mm(gram3, self.P_3x64))
        pt3 = torch.mv(self.P_3x64, zw)

        stand_mag = (self.static_lam[0].abs() * 0.55).clamp(0.0, 0.35)
        dxf_mag = (dd_fast[4].abs() * 0.45).clamp(0.0, 0.30)
        rip_mag = (d_use[5].abs() * 0.45).clamp(0.0, 0.35)
        pac_mean = d_use[1]
        dyn_ratio = (dxf_mag.mean() / (stand_mag.mean() + 1e-5)).clamp(0.0, 2.0)

        self.traj_32x4.copy_(torch.roll(self.traj_32x4, shifts=-1, dims=0))
        self.traj_32x4[-1, 0:3].copy_(pt3); self.traj_32x4[-1, 3].copy_(ev_cf)
        self.cloud_384x5.copy_(torch.roll(self.cloud_384x5, shifts=-1, dims=0))
        self.cloud_384x5[-1, 0:3].copy_(pt3); self.cloud_384x5[-1, 3].copy_(ev_cf); self.cloud_384x5[-1, 4].copy_(dyn_ratio)
        self.centroids_6x4[:, :3].add_((0.04 * oh6)[:, None] * (pt3[None, :] - self.centroids_6x4[:, :3]))
        self.centroids_6x4[:, 3].lerp_(oh6, 0.08)

        M_32 = sim_wm.sim_M_32x120 if self.is_sim_wm else core.M_word_64x120.view(32, 2, NUM_PAIRS).mean(dim=1)
        u_m32 = F.normalize(M_32, p=2, dim=-1)
        g_m32 = torch.mm(u_m32, u_m32.T)

        pk_idx = torch.argmax(self.lag_curve_65).to(torch.float32)
        self.gpu_vis_meta_16[0].copy_(self.gpu_loss_ema)
        self.gpu_vis_meta_16[1].copy_(self.static_mic_rms)
        self.gpu_vis_meta_16[2].copy_(self.static_out_rms)
        self.gpu_vis_meta_16[4].copy_(ev_cf)
        self.gpu_vis_meta_16[5].copy_((pk_idx - 32.0) * self.hop_dt_ms)
        self.gpu_vis_meta_16[6].copy_(self.lag_curve_65.amax())
        self.gpu_vis_meta_16[9].copy_((1.0 - dyn_ratio).clamp(0.0, 1.0))

        T = self.gpu_tex_128x128
        T[0:32, 0:120].copy_(M_32)
        T[32:64, 0:32].copy_(g_m32)
        T[64:80, 0:128].copy_(self.spec_seq_t)
        T[80:96, 0:128].copy_(self.spec_seq_p)
        T[96, 0:128].copy_(self.rms_seq_t)
        T[97, 0:128].copy_(self.rms_seq_p)
        T[98, 0:128].copy_(self.r_seq_spec)
        T[99, 0:128].copy_(self.code_seq)
        T[100, 0:6].copy_(self.sym_pred_rms_6)
        T[100, 6:12].copy_(self.sym_targ_rms_6)
        T[100, 12:18].copy_(self.sym_cos_6)
        T[100, 18:24].copy_(self.sym_acc_6)
        T[100, 24:30].copy_(self.sym_cnt_6 / (self.sym_cnt_6.sum() + 1e-6))
        T[101, 0:36].copy_(self.conf_6x6.reshape(36))
        T[102, 0:65].copy_(self.lag_curve_65)
        T[103, 0:16].copy_(self.gpu_vis_meta_16)
        T[104, 0:120].copy_(stand_mag)
        T[105, 0:120].copy_(dxf_mag)
        T[106, 0:120].copy_(rip_mag)
        T[107, 0:120].copy_(pac_mean)
        T[108:123, 0:128].copy_(self.cloud_384x5.reshape(15, 128))
        T[123, 0:128].copy_(self.traj_32x4.reshape(128))
        T[124, 0:24].copy_(self.centroids_6x4.reshape(24))
        T[124, 24:40].copy_(torch.mv(self.pin_inc_16x120, stand_mag + dxf_mag))
        T[124, 40:46].copy_(l_norms[0])
        T[124, 46].copy_(p_covert)
        T[124, 47].copy_(bg_push)

```

# neuro_talker_bus.py
```neuro_talker_bus.py
#!/usr/bin/env python3
"""Zero-Copy CUDA-IPC 128x128 GL_R32F VRAM Bus for neuro_wm_online_talker & neuro_talker_vis."""

from __future__ import annotations
import json
import os
import time
import torch

BUS_W = 128
BUS_H = 128
TOTAL_TALKER_FLOATS = BUS_W * BUS_H  # 16384 floats (64 KB VRAM)
TALKER_IPC_FILE = "/dev/shm/neuro_talker_vram_v1_ipc.json"


class TalkerVRAMBus:
    def __init__(self, device: torch.device | None = None):
        self.device = device or torch.device("cuda:0")
        self.gpu_flat = torch.zeros(TOTAL_TALKER_FLOATS, dtype=torch.float32, device=self.device)
        self.tex_128x128 = self.gpu_flat.view(BUS_H, BUS_W)
        self.is_owner = False
        self.attached_pid = -1
        self._last_attach_attempt = 0.0

    def allocate_and_publish(self):
        if self.is_owner:
            return
        try:
            storage = self.gpu_flat.untyped_storage()
            tup = storage._share_cuda_()
            payload = {
                "pid": os.getpid(),
                "ts": time.time(),
                "total_floats": TOTAL_TALKER_FLOATS,
                "device_idx": int(tup[0]),
                "handle": tup[1].hex(),
                "size_bytes": int(tup[2]),
                "offset_bytes": int(tup[3]),
                "ref_counter_handle": tup[4].hex(),
                "ref_counter_offset": int(tup[5]),
                "event_handle": tup[6].hex(),
                "event_sync_required": bool(tup[7]),
            }
            tmp_path = f"{TALKER_IPC_FILE}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, TALKER_IPC_FILE)
            self.is_owner = True
            print(f"⚡ [TALKER VRAM-IPC] Published 128x128 GL_R32F bus (PID={os.getpid()})", flush=True)
        except Exception as e:
            print(f"⚠️ [TALKER VRAM-IPC Note]: {e}", flush=True)
            self.is_owner = True

    def try_attach(self) -> bool:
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

        if not os.path.exists(TALKER_IPC_FILE):
            return False
        try:
            with open(TALKER_IPC_FILE, "r", encoding="utf-8") as f:
                d = json.load(f)
            owner_pid = int(d["pid"])
            if owner_pid == os.getpid() or not os.path.exists(f"/proc/{owner_pid}"):
                return False
            if int(d.get("total_floats", 0)) != TOTAL_TALKER_FLOATS:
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
            self.gpu_flat = torch.empty(0, dtype=torch.float32, device=self.device).set_(
                shared_storage, 0, (TOTAL_TALKER_FLOATS,)
            )
            self.tex_128x128 = self.gpu_flat.view(BUS_H, BUS_W)
            self.attached_pid = owner_pid
            print(f"🔗 [TALKER VRAM-IPC] Attached zero-copy to PID={owner_pid}", flush=True)
            return True
        except Exception:
            self.attached_pid = -1
            return False

```

# README.md
```README.md
# 🧠 NeuroPedal GPU — 100% GPU-Locked Pure-Phase Working Memory, Holographic 120-D Synth & 5-Level Cortical Wave-Field Engine

### Compile-First Triton + `CUDAGraph` Biophysical Cortical Column Engine (`ThousandBrainsWMCore` + `5-Level 2D Complex Wave-Field Heterarchy` + `Holographic Full-120D Psytrance / Free-Rhythm Synth`), 7-Band Pure-Phase `ciPLV` (`1.1–180 Hz @ 500 SPS`), 1-Bit Sign-Matrix `ciPLV` (Bruña 2018), Unsupervised Zero-Tag Continuous Audio/EEG Co-Adaptation (`4,096-Column Lead Field` + `Orthogonal Virtual Thalamus` + `Corollary Discharge`), Verified `ADS131M08` SPI Bridge, and Zero-Copy CUDA–OpenGL PBO Visualizers

[![PyTorch](https://img.shields.io/badge/PyTorch-Compile--First_Triton_%7C_CUDAGraph_%7C_CUDA--GL_Interop-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![Policy](https://img.shields.io/badge/Compute-100%25_GPU--Locked_(Zero_CPU_Fallback)-00b4d8.svg)](#1-core-scientific--engineering-invariants)
[![Sensor](https://img.shields.io/badge/Sensor-FreeEEG16--alpha2_(16CH_26mm_~4000_Macrocolumns)-2ee6a6.svg)](#2-modular-repository-architecture)
[![DOI:10.1088/1741-2552/aacfe4](https://img.shields.io/badge/DOI-10.1088%2F1741--2552%2Faacfe4-yellow.svg)](https://doi.org/10.1088/1741-2552/aacfe4)
[![DOI:10.48550/arXiv.2507.05888](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2507.05888-red.svg)](https://doi.org/10.48550/arXiv.2507.05888)
[![DOI:10.1016/j.neuron.2018.09.023](https://img.shields.io/badge/DOI-10.1016%2Fj.neuron.2018.09.023-purple.svg)](https://doi.org/10.1016/j.neuron.2018.09.023)
[![DOI:10.1073/pnas.2107797119](https://img.shields.io/badge/DOI-10.1073%2Fpnas.2107797119-blue.svg)](https://doi.org/10.1073/pnas.2107797119)
[![DOI:10.1073/pnas.2415573122](https://img.shields.io/badge/DOI-10.1073%2Fpnas.2415573122-orange.svg)](https://doi.org/10.1073/pnas.2415573122)
[![DOI:10.1038/s41562-024-02047-8](https://img.shields.io/badge/DOI-10.1038%2Fs41562--024--02047--8-teal.svg)](https://doi.org/10.1038/s41562-024-02047-8)
[![DOI:10.1523/JNEUROSCI.2220-24.2025](https://img.shields.io/badge/DOI-10.1523%2FJNEUROSCI.2220--24.2025-cyan.svg)](https://doi.org/10.1523/JNEUROSCI.2220-24.2025)
[![DOI:10.1016/j.cell.2025.06.015](https://img.shields.io/badge/DOI-10.1016%2Fj.cell.2025.06.015-brightgreen.svg)](https://doi.org/10.1016/j.cell.2025.06.015)

---

## 📑 Table of Contents
1. [Core Scientific & Engineering Invariants](#1-core-scientific--engineering-invariants)
2. [Modular Repository Architecture](#2-modular-repository-architecture)
3. [Biophysical Core: `ThousandBrainsWMCore` (7 Bands `1.1–180 Hz`, Hodge $O(120)$ & Sign-Matrix `ciPLV`)](#3-biophysical-core-thousandbrainswmcore-7-bands-11180-hz-hodge-o120--sign-matrix-ciplv)
4. [Engine A — Holographic Full-120D Psytrance, Clockless Generator & Mic Duet (`neuro_pedal_gpu.py`)](#4-engine-a--holographic-full-120d-psytrance-clockless-generator--mic-duet-neuro_pedal_gpupy)
5. [Engine B — 5-Level Cortical Wave-Field WM & Zero-Tag Self-Neurofeedback (`neuro_wave_talker.py`)](#5-engine-b--5-level-cortical-wave-field-wm--zero-tag-self-neurofeedback-neuro_wave_talkerpy)
6. [Engine C — Online VSA Talker, Continuous 4,000-Column Probe & Zero-Copy GLSL Visualizers](#6-engine-c--online-vsa-talker-continuous-4000-column-probe--zero-copy-glsl-visualizers)
7. [Verified `FreeEEG16-alpha2` BLE-to-LSL Bridge & Live SPI Control](#7-verified-freeeeg16-alpha2-ble-to-lsl-bridge--live-spi-control)
8. [Quick-Start CLI & Live Hotkeys](#8-quick-start-cli--live-hotkeys)
9. [Scientific Bibliography & Verified DOIs](#9-scientific-bibliography--verified-dois)

---

## 1. Core Scientific & Engineering Invariants

1. **100% GPU-Locked Compile-First Execution (Zero CPU Fallback):**
   Requires a CUDA GPU (tested on `RTX 3060 12 GB`). Compiles Triton kernels (`torch.compile(..., fullgraph=True)`) and captures `torch.cuda.CUDAGraph`s synchronously **before** opening LSL, PortAudio, or telemetry loops. Zero `cuSOLVER/qr/svd` calls inside real-time loops (pure 5-step Newton–Schulz / Givens orthogonalization).
2. **100% Volume-Conduction-Free Pure Phase (`ciPLV`) — Zero Amplitude Gating:**
   All 56 narrowband resonators normalize strictly onto the unit circle $P = Z/|Z|$ (or 1-bit quadrant signs in `Sign-ciPLV` mode). All 120 pairwise + 16 local-REF couplings use corrected imaginary PLV (*Bruña et al., 2018*), canceling zero-lag volume conduction and cranial EMG identically on every sample.
3. **Strict Biophysical Continuity (Zero Artificial Labels, Tags, or Hardcoded Silence Gates):**
   In the 5-level Cortical Wave-Field engine (`neuro_wave_*`), there are **zero stages, zero trial windows, zero `is_silence` thresholds, and zero labels** — the system discovers all recurring spatiotemporal patterns (including silence!) directly from raw continuous physical streams.
4. **Honest End-to-End Biophysical Simulation (Zero EEG Bypass):**
   All simulation modes generate realistic 16-channel microvolt scalp EEG through the physical `26-mm FreeEEG16-alpha2` Lead Field (`z = 12 mm`, local `REF` at `+5.5, 0 mm`, `1/f` pink background, `50/100/150 Hz` mains hum, zero-lag EMG) and pass it sample-by-sample through `ThousandBrainsWMCore.step_single_gpu()`.
5. **Verified Silicon Truth (`ADS131M08`):**
   `direct_ble_to_lsl.py` reads back actual `ADS131M08` silicon registers (`0x03`, `0x04`, `0x05`, `0x08`, `0x09`) before publishing the LSL `StreamOutlet` and writes verified hardware truth to `/dev/shm/freeeeg_hw_state.json` (`0600`), automatically syncing `PGA` and `250 ↔ 500 SPS` inside the GPU engines without restarting.

---

## 2. Modular Repository Architecture

| File | Responsibility |
| :--- | :--- |
| **`neuro_wm_geometry.py`** | Exact 26-mm `FreeEEG16-alpha2` coordinates (`16 active + REF + GND` → 136 dipoles), Discrete Hodge Decomposition (`15 Gradient + 105 Curl`), 7-band / 56-resonator / 64-slot constants, causal Notch biquads, Fan (2024) 171-model Toroidal RDM bank, and per-slot SLERP. |
| **`neuro_wm_core_universal.py`** | **`ThousandBrainsWMCore`**: Causal 50/100/150 Hz notches, 56 2-pole resonators, 7-band `ciPLV` (`1.1–180 Hz @ 500 SPS` with pure-phase Theta-locking on Band 6), toggleable **1-bit Sign-Matrix `ciPLV`**, Hawkins `L6a` 16-slot Theta-phase binding & `L3` Object ID pooling, Miller `WM 2.0` write/clear gates, Bieri Slow/Fast Gamma routing, Dickey `89.5 Hz` Co-Ripple Z-score detector, Chen/Yang 4 orthogonal-rotational rank subspaces, and Fan (2024) live `LGA / LGS / HRS`. |
| **`neuro_wm_emulator.py`** | **`build_holographic_orth_120`** (dense 6-stride Givens orthonormal $Q_{120\times 120}$ spanning all 120 dipoles with zero QR calls) + **`BlindHeterarchySolver`** (32-timescale symmetric pure-phase `[64 × 120]` river navigator). |
| **`neuro_noise_basis.py`** | **`SpectralStochasticBasisGPU`**: 32 disjoint orthonormal spectral noise strips (`2.4–16.5 kHz`) + spherical `Stochastic ↔ 120-D WM` replacer (`0%` PRNG at `stochastic = 0.0`). |
| **`neuro_dsp_engine.py`** | **`GPUCoherentNeuroPedal`**: Holographic Full-120D Synthesizer (`124–164 BPM`, zero dipole slicing, zero decorative pad/delay wash) with step-indexed river rhythm section, 303 Acid, Dual-Formant FM Forest counter-voice, clockless `generator`, and 7-octave modal `accompaniment` duet. |
| **`neuro_pedal_gpu.py`** | Compile-first 100% GPU-locked host for `GPUCoherentNeuroPedal`: Triton + `CUDAGraph`, LSL/Serial ingestion, live `PGA/SPS` sync, PipeWire self-healing blocking-write audio fallback, VRAM CUDA-IPC bus publisher. |
| **`neuro_wave_cortex.py`** | **5-Level Co-Rotating 2D Complex Cortical Wave-Field WM (`5 × 32×32 = 5,120` laminar columns, `L0..L4`)**: Complex Ginzburg–Landau wave sheets (Planar Fronts, Sources/Sinks, CW/CCW Spirals), `ScalpHodgeWaveFrontend` (`144` physical Hodge modes), and `SelfOrganizingSTFTField` (32 unsupervised phase-coherent STFT attractors + `L6a` transitions `T_trans` + Hawkins `L3` evidence integration + Top-2 kWTA). |
| **`neuro_wave_thalamus.py`** | **`Patch4096LeadFieldEEG`** (`64×64 = 4,096` macrocolumn physical Lead Field → 16-ch µV EEG) + **`VirtualThalamusCoAdapter`** (true Corollary Discharge `F_CD`, 41-lag Orthogonal Procrustes `Q_bio[0..4]`, automatic 5-level cortical docking, Peak-Lag `144→24` Leaky Online RLS, and self-opening `w_bio` agency arbiter). |
| **`neuro_wave_talker.py`** | Single-stream eternal continuous host (`--mode self-train` or `--mode live`, `--audio-file`, `--tts-words`, `--use-mic`) with automatic saving of `wave_cortex_5L.pt` + `01_input_target.wav`, `02_cortex_self.wav`, and `03_eeg_decoded.wav`. |
| **`neuro_vis_gl.py`, `neuro_vis_debug.py`, `neuro_wm_visualizer.py`** | 60 FPS Zero-Copy CUDA–OpenGL PBO (`cuMemcpyDtoDAsync_v2`) Mandala + `[D]` Unclipped 16-CH EEG / 1–180 Hz Log-PSD / 6 Pure-Phase Waves / 8 Manifold Axes Bench + Live Dock & UDP `:19816` SPI bridge. |
| **`neuro_wm_online_talker.py`, `neuro_wm_probe.py`, `neuro_talker_*.py`** | BF16 `ThousandBrainsWMNet` + 64-slot VSA Associative Item Memory, zero-pause continuous 4,000-column RLS probe (`67% R-Contra / 33% L-Ipsi Echo`), and 5-panel GLSL Cortex Studio (`neuro_talker_vis.py`). |
| **`direct_ble_to_lsl.py` & `sim_freeeeg16_columns.py`** | Verified multi-device `ADS131M08` BLE-to-LSL bridge (UDP `:19816`) & biophysical 26-mm SVD rank / Hodge / $SO(2)$ rotation-invariance audit. |

---

## 3. Biophysical Core: `ThousandBrainsWMCore` (7 Bands `1.1–180 Hz`, Hodge $O(120)$ & Sign-Matrix `ciPLV`)

* **Discrete Hodge Decomposition on the 26-mm Patch (`16 active + REF + GND`):** Separates the 120 pairwise `ciPLV` dipoles into **15 exact Gradient modes** (planar traveling waves & radial sources/sinks) and **105 Curl modes** (cortical spiral vortices).
* **7 Frequency Bands & Live `250 ↔ 500 SPS` Switching:**
  - Bands `0–5`: Delta (`1.1–3.4 Hz`), Theta (`3.8–8.4 Hz`), Alpha/Beta (`9.2–28.8 Hz`), Slow Gamma (`31–55 Hz`), Fast Gamma (`58–94 Hz`), Cortical Co-Ripples (`80–99 Hz`, centered at `89.5 Hz`, *Dickey et al., 2022*).
  - Band `6`: High Gamma (`108–180 Hz`) automatically enables at `500 SPS` and is gated strictly by **pure-phase Theta-locking** (*Canolty et al., 2006*).
* **Toggleable 1-Bit Sign-Matrix `ciPLV` (`[s]`):** Switches live inside the running `CUDAGraph` between exact `float32 ciPLV` and 1-bit quadrant signs ($\mathbf{S} = (\operatorname{sgn}(\text{Re}) + i\operatorname{sgn}(\text{Im}))/\sqrt{2}$, FPGA-parity).
* **Hawkins TBT 2.0 + Miller WM 2.0 + Bieri + Chen/Yang State:** True instantaneous Theta phase addresses 16 `L4` slots via a von-Mises kernel, pools into the `L3` Object ID synaptic latch ($\tau_{\text{WM}} \approx 240\text{–}300\text{ ms}$) gated by deep Alpha/Beta push-pull, routes FastG (current encoding) vs. late-Theta SlowG (prospective retrieval), and rotates items across 4 orthogonal rank subspaces (`Sensory`, `Rank-1`, `Rank-2`, `Rank-3`).

---

## 4. Engine A — Holographic Full-120D Psytrance, Clockless Generator & Mic Duet (`neuro_pedal_gpu.py`)

* **Zero Dipole Slicing (`Q_120x120`):** Every coordinate of the synthesizer spans **all 120 dipoles** simultaneously via the dense Givens-orthogonal matrix `Q_120x120` (exact metric isometry, zero cuSOLVER).
* **100% Symmetric `Human ↔ Simulator` Currency:** Per-slot radius-preserving SLERP smoothly blends `BlindHeterarchySolver` (`0%`) and `ThousandBrainsWMCore` (`100%`).
* **Clean, Fluff-Free Synthesis (`124–164 BPM`, 5 Shared Roots & 5 Exotic Scales):**
  - **Step-Indexed Holistic River Rhythm:** Kick morphology & double-kicks, offbeat Bass gate/intervals/decay, 32-band Spectral Hats, Snare, and Wooden FM percussion emerge directly from live step energy & turning motion in the 64-slot river.
  - **Dual Antiphonal Voices:** 12-harmonic Saw/Square **303 Acid** (with 32nd-note ratchets & resonant cutoff) + **Dual-Formant FM Forest Counter-Voice** (hocketed in 303 rests).
  - **3 Modes:** `psytrance`, `generator` (zero beat clock, zero 16th chopper — pulses purely from holistic 120-D trajectory bursts), and `accompaniment` (7-octave modal guitar/mic duet).

---

## 5. Engine B — 5-Level Cortical Wave-Field WM & Zero-Tag Self-Neurofeedback (`neuro_wave_talker.py`)

Built to match the **exact spatiotemporal wave physics of the human neocortex** (*Das & Jacobs, 2026*; *Xu & Gong, 2023*; *Bhattacharya & Miller, 2022*; *Luo & Ester, 2025*):

```
  Raw Continuous Audio y(t) (WAV / TTS / Mic — ZERO tags, ZERO silence hardcoding!)
       │
       ▼
  [SelfOrganizingSTFTField (L0 Surface, 32 Phase-Coherent STFT Attractors)]
       • Exact 1-winner template tracking + Attract-Similar / Repel-Dissimilar on S^23
       • Unsupervised L6a sequence transitions T_trans + Hawkins L3 evidence + Top-2 kWTA
       ▼
  [HeterarchicalCorticalWaveFieldGPU — 5 Co-Rotating 2D Complex CGL Wave Sheets (5 x 32x32)]
       L0 (20ms, Sources/Fronts) <-> L1 (120ms, Syllables) <-> L2 (500ms, Boundary Spirals)
       <-> L3 (2.0s, PFC Rotating Spirals) <-> L4 (7.5s, Slow Singularity Drift)
       • Top-Down predictions p↓ & Bottom-Up anomalies a↑ trained via 100% local NLMS (0 backprop!)
       ▲
       │  (Orthogonal Procrustes Q_bio[0..4] + 144->24 Peak-Lag Leaky RLS + Corollary Discharge F_CD)
  [ScalpHodgeWaveFrontend (144 Clean Physical Modes: 15 Grad + 9 Curl x 6 Bands)]
       ▲
  [ThousandBrainsWMCore (ciPLV)] ◄── 16-ch uV EEG (Live FreeEEG16 LSL OR Patch4096LeadFieldEEG!)
```

* **Verified End-to-End Biophysical Performance (`--mode self-train`, 35 s, RTX 3060, `< 200 µs/hop`):**
  - **Zero stages, zero timers, zero silence hardcodes:** `SelfR = +0.97..+0.98` (clean silences + crisp articulation).
  - **16-ch Noisy Microvolt EEG Decoding (`1/f` + `50/100/150 Hz` + EMG + 12-mm skull blur):** `BioSpecR = +0.97`, `Acc = 77%` (`MinCls = 63%` across all 6 patterns including short 320-ms `Ш`), dropping cleanly to chance under `[n]` (`Null-Shuffle`).
  - **Auto-Saves to `session_out/`:** `wave_cortex_5L.pt` (all learned sounds, silence, 5-level wave weights, `Q_bio`, `F_CD`) + `01_input_target.wav`, `02_cortex_self.wav`, and `03_eeg_decoded.wav`.

---

## 6. Engine C — Online VSA Talker, Continuous 4,000-Column Probe & Zero-Copy GLSL Visualizers

* **`neuro_wm_visualizer.py` (`neuro_vis_gl.py` + `neuro_vis_debug.py`):** 60 FPS Zero-Copy CUDA–OpenGL PBO (`cuMemcpyDtoDAsync_v2`) Mandala + `[D]` Unclipped 16-CH EEG & 1–180 Hz Log-PSD bench + live control dock (`SimCap`, `C-Floor`, `Sim↔Brain`, `Stoch`, `Wet`, `Auto-C`, `Sign-ciPLV`, SPI `PGA/SPS/MUX/DCBlk`).
* **`neuro_wm_probe.py`:** Zero-pause real-time 4,000-column continuous probe modeling the `67% Contralateral Right-Ear / 33% Ipsilateral Left-Ear Echo` binaural transfer with independent causal prequential RLS decoding.
* **`neuro_wm_online_talker.py` + `neuro_talker_vis.py`:** BF16 `ThousandBrainsWMNet` + 64-slot VSA Associative Item Memory + 100% GPU GLSL 5-panel Cortex Studio.

---

## 7. Verified `FreeEEG16-alpha2` BLE-to-LSL Bridge & Live SPI Control

`direct_ble_to_lsl.py` connects over BLE, verifies actual `ADS131M08` silicon registers before creating/recreating the LSL `StreamOutlet` with the exact verified `SPS`, listens for live GUI hardware commands on UDP `127.0.0.1:19816`, and publishes verified chip state to `/dev/shm/freeeeg_hw_state.json` (`chmod 0600`).

---

## 8. Quick-Start CLI & Live Hotkeys

```bash
# 1. (Optional with FreeEEG16 hardware) Verified BLE-to-LSL Bridge:
python3 direct_ble_to_lsl.py --gain 32

# 2. Holographic Full-120D Psytrance / Clockless Generator / Mic Duet:
python3 neuro_pedal_gpu.py --mode psytrance --eeg-source lsl --publish-vram-bus
# Hotkeys: [z/x] SimCap | [c/v] CFloor | [a] Auto-C | [s] Sign-ciPLV | [[/]] Mix | [,/] Stoch | [0/5/9] Presets | [d] 16-ch uV

# 3. 60 FPS Zero-Copy CUDA-OpenGL Visualizer + Live SPI Dock + [D] Debug Bench:
python3 neuro_wm_visualizer.py --fps 60

# 4. 5-Level Cortical Wave-Field WM — Autonomous Biophysical Self-Training (saves model + 3 WAVs to session_out/):
python3 neuro_wave_talker.py --mode self-train --fresh --duration 35
# Or train on real spoken words via espeak-ng or your own 16-bit WAV file:
python3 neuro_wave_talker.py --mode self-train --fresh --tts-words "да, нет, мама, вода" --duration 40
python3 neuro_wave_talker.py --mode self-train --fresh --audio-file my_voice.wav --duration 40

# 5. 5-Level Cortical Wave-Field WM — Live FreeEEG16 Closed-Loop Co-Adaptation:
python3 neuro_wave_talker.py --mode live               # loads session_out/wave_cortex_5L.pt
python3 neuro_wave_talker.py --mode live --use-mic     # live mic/instrument + FreeEEG16
# Hotkeys: [n] Null-Shuffle | [f] Freeze Q_bio | [p] Autonomous Self-Talk | [b/B] BioAuth | [s] Save

# 6. Zero-Pause Continuous 4,000-Column Binaural Probe:
python3 neuro_wm_probe.py --duration 45
```

---

## 9. Scientific Bibliography & Verified DOIs

1. **Bruña, R., Maestú, F., & Pereda, E. (2018).** *Phase Locking Value revisited: teaching new tricks to an old dog.* J. Neural Eng., 15(5), 056011. https://doi.org/10.1088/1741-2552/aacfe4
2. **Hawkins, J., Leadholm, N., & Clay, V. (2025/2026).** *The Thousand Brains Theory 2.0: An Extension for the Long-Range Connections of the Neocortical Heterarchy.* arXiv:2507.05888v2. https://doi.org/10.48550/arXiv.2507.05888
3. **Miller, E. K., Lundqvist, M., & Bastos, A. M. (2018).** *Working Memory 2.0.* Neuron, 100(2), 463–475. https://doi.org/10.1016/j.neuron.2018.09.023
4. **Lisman, J. E., & Jensen, O. (2013).** *The θ–γ neural code.* Neuron, 77(6), 1002–1016. https://doi.org/10.1016/j.neuron.2013.03.007
5. **Bieri, K. W., Bobbitt, K. N., & Colgin, L. L. (2014).** *Slow and fast gamma rhythms coordinate different spatial coding modes in hippocampal place cells.* Neuron, 82(3), 670–681. https://doi.org/10.1016/j.neuron.2014.03.013
6. **Dickey, C. W., Verzhbinsky, I. A., Halgren, E., et al. (2022).** *Widespread ripples synchronize human cortical activity during sleep, waking, and memory recall.* PNAS, 119(28), e2107797119. https://doi.org/10.1073/pnas.2107797119
7. **Bhattacharya, S., Brincat, S. L., Lundqvist, M., & Miller, E. K. (2022).** *Traveling waves in the prefrontal cortex during working memory.* PLoS Comput. Biol., 18, e1009827. https://doi.org/10.1371/journal.pcbi.1009827
8. **Xu, Y., Long, X., Feng, J., & Gong, P. (2023).** *Interacting spiral wave patterns underlie complex brain dynamics and are related to cognitive processing.* Nat. Hum. Behav., 7, 1196–1215. https://doi.org/10.1038/s41562-023-01626-5
9. **Luo, C., & Ester, E. F. (2025).** *Traveling waves link human visual and frontal cortex during working memory–guided behavior.* PNAS, 122(30), e2415573122. https://doi.org/10.1073/pnas.2415573122
10. **Han, H.-B., Brincat, S. L., Buschman, T. J., & Miller, E. K. (2026).** *Working memory readout varies with frontal theta rhythms.* Neuron, 114, 1–8. https://doi.org/10.1016/j.neuron.2025.09.031
11. **Chen, J., Zhang, C., Hu, P., Min, B., & Wang, L. (2024).** *Flexible control of sequence working memory in the macaque frontal cortex.* Neuron, 112(20), 3502–3514. https://doi.org/10.1016/j.neuron.2024.07.024
12. **Yang, B., & Yu, S. (2026).** *Orthogonal-rotational dynamics supports efficient encoding and updating for streaming information in working memory.* J. Neurosci., 46(3), e2220242025. https://doi.org/10.1523/JNEUROSCI.2220-24.2025
13. **Fan, Y., Wang, M., Ding, N., & Luo, H. (2024).** *Two-dimensional neural geometry underpins hierarchical organization of sequence in human working memory.* Nat. Hum. Behav., 8, 2150–2163. https://doi.org/10.1038/s41562-024-02047-8
14. **Ding, N., Melloni, L., Zhang, H., Tian, X., & Poeppel, D. (2016).** *Cortical tracking of hierarchical linguistic structures in connected speech.* Nature Neuroscience, 19(1), 158–164. https://doi.org/10.1038/nn.4186
15. **Gao, R., van den Brink, R. L., Pfeffer, T., & Voytek, B. (2020).** *Neuronal timescales are functionally dynamic and shaped by cortical microarchitecture.* eLife, 9, e61277. https://doi.org/10.7554/eLife.61277
16. **Capilla, A., Arana, L., Gross, J., Campo, P., et al. (2022).** *The natural frequencies of the resting human brain: An MEG-based atlas.* NeuroImage, 258, 119373. https://doi.org/10.1016/j.neuroimage.2022.119373
17. **Makarova, M., Fedosov, N., Nekrasova, J., & Ossadtchi, A. (2025).** *Hardware-enabled low latency rhythmic brain state tracking for brain stimulation applications (HarPULL).* NeuroImage, 319, 121437. https://doi.org/10.1016/j.neuroimage.2025.121437
18. **Schreiner, L., Jordan, M., Guger, C., et al. (2024).** *Mapping of the central sulcus using non-invasive ultra-high-density brain recordings.* Scientific Reports, 14(1), 6527. https://doi.org/10.1038/s41598-024-57167-y
19. **Chen, X., Wang, R., Khalilian-Gourtani, A., Wang, Y., & Flinker, A. (2024).** *A neural speech decoding framework leveraging deep learning and speech synthesis.* Nature Machine Intelligence, 6(4), 467–480. https://doi.org/10.1038/s42256-024-00824-8
20. **Kunz, E. M., Abramovich Krasa, B., Henderson, J. M., & Willett, F. R. (2025).** *Inner speech in motor cortex and implications for speech neuroprostheses.* Cell, 188, 4658–4673. https://doi.org/10.1016/j.cell.2025.06.015
21. **Sadtler, P. T., Quick, K. M., Batista, A. P., et al. (2014).** *Neural constraints on learning.* Nature, 512, 423–426. https://doi.org/10.1038/nature13665
22. **Canolty, R. T., et al. (2006).** *High gamma power is phase-locked to theta oscillations in human neocortex.* Science, 313(5793), 1626–1628. https://doi.org/10.1126/science.1128115
23. **Kleyko, D., Davies, M., Kanerva, P., Sommer, F. T., et al. (2022).** *Vector symbolic architectures as a computing framework for emerging hardware.* Proc. IEEE, 110(10), 1538–1571. https://doi.org/10.1109/JPROC.2022.3209104

```

# neuro_pedal_gpu.sh
```neuro_pedal_gpu.sh
source venv/bin/activate
export all_proxy=""

#python neuro_pedal_gpu.py --input-mode live --eeg-source lsl --mode companion --wet 0.75 --block-size 128
#python neuro_pedal_gpu.py --input-mode live --eeg-source lsl --mode jepa_field --wet 0.75 --block-size 128
#python neuro_pedal_gpu.py --input-mode live --eeg-source lsl --mode word_echo --wet 0.75 --block-size 128

#python3 neuro_pedal_gpu.py --eeg-source lsl --region FCz --input-mode live --mode jepa_field --block-size 64
#python3 neuro_pedal_gpu.py --eeg-source lsl --region FCz --input-mode live --mode word_echo --block-size 64

#python3 neuro_pedal_gpu.py --eeg-source lsl --region Oz --input-mode psytrance --mode jepa_field --block-size 64

# 1. Чистый генератор из Рабочей Памяти (0% хардкода BPM/нот + компиляция на GPU):
#python3 neuro_pedal_gpu.py --mode generator --eeg-source lsl --compile --block-size 64
#python3 neuro_pedal_gpu.py --mode generator --test-pluck --eeg-source lsl --compile --block-size 64

# 2. Тест семантического аккомпанемента гитары (симуляция щипков гитары на GPU + ответы мозга в квинтах/октавах):
#python3 neuro_pedal_gpu.py --mode accompaniment --test-pluck --eeg-source lsl --compile --block-size 64

# 3. Живая гитара во вход звуковухи + живой FreeEEG16 по LSL (или --eeg-source serial):
#python3 neuro_pedal_gpu.py --mode accompaniment --eeg-source lsl --compile --block-size 64

# 1. Псайтранс, где ритм (бочка = Дельта, 16-е роллинг-бас = 2x Тета, лид/запы = 120-D JEPA) задаёт сам мозг:
#python3 neuro_pedal_gpu.py --mode psytrance --eeg-source sim --compile --block-size 64

# 2. Живой мозг (FreeEEG16 по LSL или Serial) рулит темпом, бочкой, басом и 120-D лидом в реальном времени:
#python3 neuro_pedal_gpu.py --mode psytrance --eeg-source lsl --compile --block-size 64
#python3 neuro_pedal_gpu.py --mode psytrance --eeg-source lsl --compile --block-size 128

# 3. Семантический дуэт с гитарой (тест встроенного щипка --test-pluck или живой вход гитары без флага):
#python3 neuro_pedal_gpu.py --mode accompaniment --test-pluck --eeg-source sim --compile --block-size 64
#python3 neuro_pedal_gpu.py --mode accompaniment --eeg-source lsl --compile --block-size 64

# 1. Лесной Dark/Forest Psytrance (по умолчанию --style forest --style-assist 0.55):
#python3 neuro_pedal_gpu.py --mode psytrance --style forest --style-assist 0.55 --eeg-source lsl --compile

# 2. Дать мозгу ещё больше власти над рисунком бочки, фригийскими прыжками баса и сбивками (--style-assist 0.25):
#python3 neuro_pedal_gpu.py --mode psytrance --style forest --style-assist 0.25 --eeg-source lsl --compile

# 3. Ломаный Breakbeat / IDM или 100% свободный рисунок мозга (--style breakbeat или --style freeform --style-assist 0.0):
#python3 neuro_pedal_gpu.py --mode psytrance --style breakbeat --style-assist 0.35 --eeg-source lsl --compile
python3 neuro_pedal_gpu.py --mode psytrance --eeg-source lsl --compile --publish-vram-bus

```

# neuro_vis_debug.py
```neuro_vis_debug.py
#!/usr/bin/env python3
"""[D] Unclipped 16-CH EEG Oscilloscope + 1-180 Hz Log-PSD + 6 Pure-Phase Waves + 8 Intrinsic Manifold Axes."""

from __future__ import annotations
import numpy as np
import torch
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget

from neuro_vram_bus import HardwareVRAMBus

# Monotonic 48 bins: Bands 0..4 (1.1..94 Hz) + Band 6 (108..180 Hz @ 500 SPS)
FREQS_MONO_48 = np.concatenate([
    np.linspace(1.1, 3.4, 8),
    np.linspace(3.8, 8.4, 8),
    np.array([9.2, 10.6, 12.2, 14.5, 17.5, 21.0, 24.8, 28.8]),
    np.array([31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 53.0, 55.0]),
    np.linspace(58.0, 94.0, 8),
    np.linspace(108.0, 180.0, 8),
]).astype(np.float32)
MONO_IDX_48 = np.concatenate([np.arange(0, 40), np.arange(48, 56)])


class EEGDebugBenchWidget(QWidget):
    """Unclipped Raw 16-ch EEG + 1..180 Hz Log-PSD + 6 Pure-Phase Band Waves + 8 Intrinsic Manifold Axes."""

    def __init__(self, bus: HardwareVRAMBus, parent=None):
        super().__init__(parent)
        self.bus = bus
        self.attached = False
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.eeg_256x16 = np.zeros((256, 16), dtype=np.float32)
        self.bands_256x6 = np.zeros((256, 6), dtype=np.float32)
        self.psd_56 = np.full(56, 1e-4, dtype=np.float32)
        self.ch_rms_16 = np.zeros(16, dtype=np.float32)
        self.ch_sat_16 = np.zeros(16, dtype=np.float32)
        self.stats_64 = np.zeros(64, dtype=np.float32)

    def pull_from_vram(self):
        if not self.attached:
            return
        with torch.no_grad():
            self.eeg_256x16 = self.bus.monty_l23_5x4096[0].reshape(256, 16).cpu().numpy()
            self.bands_256x6 = self.bus.monty_l23_5x4096[1, 0:1536].reshape(256, 6).cpu().numpy()
            meta = self.bus.monty_l23_5x4096[2, 0:152].cpu().numpy()
            self.psd_56 = meta[0:56]
            self.ch_rms_16 = meta[56:72]
            self.ch_sat_16 = meta[72:88]
            self.stats_64 = meta[88:152]

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(8, 10, 16))
        p.setFont(QFont("Monospace", 9))

        s = self.stats_64
        r_wm, comp_c, eps, cka = float(s[6]), float(s[7]), float(s[8]), float(s[11])
        phase_q, hg_on, sign_on = float(s[12]), (s[18] > 0.5), (s[19] > 0.5)
        f1_hz, f2_hz, note_hz, sat_cnt = float(s[20]), float(s[21]), float(s[22]), int(s[23])
        rms_cln, slope, hum50, eeg_fs = float(s[5]), float(s[10]), float(s[47]), max(250.0, float(s[49]))
        z_now_8 = s[38:46]

        top_y = 30
        usable_h = max(120, h - top_y - 8)
        left_w = int(w * 0.52)
        rx = left_w + 14
        rw = max(160, w - rx - 12)

        # 1. LEFT: 16-Channel RAW Unclipped Oscilloscope
        row_h = usable_h / 16.0
        centered = self.eeg_256x16 - np.mean(self.eeg_256x16, axis=0, keepdims=True)
        ac_rms = np.sqrt(np.mean(centered ** 2, axis=0))
        scale_uv = max(10.0, float(np.max(np.abs(centered)))) * 1.25

        p.fillRect(0, 0, w, 25, QColor(14, 18, 28))
        hdr_col = QColor("#2ee6a6") if eps < 0.35 else (QColor("#f5b041") if eps < 0.65 else QColor("#f87171"))
        p.setPen(hdr_col)
        p.drawText(
            10, 17,
            f"R_WM={r_wm:.2f} | C={comp_c:.2f} | ε={eps:.2f} | CKA={cka:.2f} | PhaseQ={int(phase_q*100)}% | "
            f"{'1-BIT Sign-ciPLV' if sign_on else 'F32 ciPLV'} | Fs={eeg_fs:.0f}Hz ({'108-180Hz ON' if hg_on else '250SPS'}) | "
            f"RMS={rms_cln:.1f}uV 50Hz={int(hum50*100)}% Sat={sat_cnt}/16",
        )

        x0 = 82
        xs = np.linspace(x0, max(x0 + 40, left_w), 256)
        for c in range(16):
            yc = top_y + (c + 0.5) * row_h
            p.setPen(QColor(255, 255, 255, 16))
            p.drawLine(x0, int(yc), left_w, int(yc))
            rmsc = float(ac_rms[c])
            is_sat = self.ch_sat_16[c] > 0.5
            is_flat = rmsc < 0.25
            col = QColor("#f87171") if is_sat else (QColor("#fbbf24") if is_flat else QColor("#2ee6a6"))
            p.setPen(col)
            p.drawText(6, int(yc + 4), f"C{c+1:02d} {rmsc:4.1f}uV")

            path = QPainterPath()
            ys = yc - (centered[:, c] / scale_uv) * (row_h * 0.48)
            path.moveTo(float(xs[0]), float(ys[0]))
            for i in range(1, 256):
                path.lineTo(float(xs[i]), float(ys[i]))
            p.setPen(QPen(QColor("#f87171") if is_sat else (QColor("#fbbf24") if is_flat else QColor("#38bdf8")), 1.1))
            p.drawPath(path)

        # 2. TOP-RIGHT: Live Log-PSD Spectrum (1..100 Hz @ 250 SPS or 1..180 Hz @ 500 SPS)
        sh1 = int(usable_h * 0.33)
        p.fillRect(rx, top_y, rw, sh1, QColor(12, 15, 24))
        max_f = 185.0 if hg_on else 100.0
        n_bins = 48 if hg_on else 40
        p.setPen(QColor("#e6edf3"))
        p.drawText(rx + 6, top_y + 14, f"LOG-PSD SPECTRUM (1..{int(max_f)} Hz) | Scale:±{scale_uv:.0f}uV | 1/f={slope:.2f}")

        sx0, sy0, sw, sh = rx + 8, top_y + 20, rw - 16, sh1 - 34
        psd_m = self.psd_56[MONO_IDX_48[:n_bins]]
        log_p = np.log10(np.maximum(psd_m, 1e-7))
        p_min, p_max = float(np.min(log_p)) - 0.3, float(np.max(log_p)) + 0.3
        p_span = max(1.0, p_max - p_min)

        x50 = sx0 + int((50.0 / max_f) * sw)
        p.setPen(QPen(QColor("#f87171"), 1, Qt.PenStyle.DashLine))
        p.drawLine(x50, sy0, x50, sy0 + sh)
        if hg_on:
            x105 = sx0 + int((105.0 / max_f) * sw)
            p.fillRect(x105, sy0, max(1, sx0 + sw - x105), sh, QColor(46, 230, 166, 26))

        spec_path = QPainterPath()
        for k in range(n_bins):
            px_k = sx0 + (float(FREQS_MONO_48[k]) / max_f) * sw
            py_k = sy0 + sh * (1.0 - (float(log_p[k]) - p_min) / p_span)
            if k == 0: spec_path.moveTo(px_k, py_k)
            else: spec_path.lineTo(px_k, py_k)
        p.setPen(QPen(QColor("#2ee6a6"), 1.6))
        p.drawPath(spec_path)

        p.setPen(QColor("#9ca3af"))
        ticks = (1, 20, 50, 80, 105, 140, 180) if hg_on else (1, 10, 20, 30, 50, 70, 95)
        for hz in ticks:
            p.drawText(sx0 + int((hz / max_f) * sw) - 8, sy0 + sh + 12, f"{hz}")

        # 3. MID-RIGHT: 6 Pure-Phase Unit-Circle Waves
        by0 = top_y + sh1 + 8
        sh2 = int(usable_h * 0.35)
        p.fillRect(rx, by0, rw, sh2, QColor(12, 15, 24))
        p.setPen(QColor("#e6edf3"))
        p.drawText(rx + 6, by0 + 13, "6 PURE-PHASE UNIT-CIRCLE WAVES (P = Z / |Z|, ZERO AMPLITUDE)")
        b_names = ("Δ 1-3", "θ 4-8", "α 9-13", "β 14-29", "sγ 31-55", "fγ 58-94")
        b_cols = ("#60a5fa", "#2ee6a6", "#a78bfa", "#f5b041", "#f472b6", "#fb7185")
        b_row_h = (sh2 - 20) / 6.0
        bx_s = np.linspace(rx + 64, rx + rw - 8, 256)
        for b in range(6):
            yc = by0 + 18 + (b + 0.5) * b_row_h
            p.setPen(QColor(b_cols[b]))
            p.drawText(rx + 6, int(yc + 4), b_names[b])
            tr = self.bands_256x6[:, b]
            path = QPainterPath()
            ys = yc - tr * (b_row_h * 0.44)
            path.moveTo(float(bx_s[0]), float(ys[0]))
            for i in range(1, 256, 2):
                path.lineTo(float(bx_s[i]), float(ys[i]))
            p.setPen(QPen(QColor(b_cols[b]), 1.2))
            p.drawPath(path)

        # 4. BOT-RIGHT: 8 Live Intrinsic Manifold Axes (Auditory Glyph Coordinates!)
        cy0 = by0 + sh2 + 8
        sh3 = max(60, top_y + usable_h - cy0)
        p.fillRect(rx, cy0, rw, sh3, QColor(12, 15, 24))
        p.setPen(QColor("#2ee6a6"))
        p.drawText(rx + 6, cy0 + 14, f"INTRINSIC MANIFOLD (8 ORTHOGONAL AXES) | Vowels F1/F2={f1_hz:.0f}/{f2_hz:.0f}Hz Note={note_hz:.0f}Hz")

        ax_lbl = ("F1 Vow", "F2 Vow", "ChrmX", "ChrmY", "Oct", "FM", "Pan", "Mod")
        bar_y0, bar_h, bar_w = cy0 + 22, max(24, sh3 - 38), (rw - 16) / 8.0
        for k in range(8):
            bx = rx + 8 + int(k * bar_w)
            norm = max(0.05, min(1.0, 0.5 + float(z_now_8[k]) * 0.9))
            bh = int(bar_h * norm)
            bc = QColor("#f5b041") if k < 2 else (QColor("#2ee6a6") if k < 5 else QColor("#38bdf8"))
            p.fillRect(bx + 2, bar_y0 + (bar_h - bh), int(bar_w - 6), bh, bc)
            p.setPen(QColor("#e6edf3"))
            p.drawText(bx + 4, bar_y0 + bar_h + 12, ax_lbl[k])
        p.end()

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

# neuro_pedal_gpu.py
```neuro_pedal_gpu.py
#!/usr/bin/env python3
"""100% GPU-Locked Pure-Phase Heterarchical WM & Multi-Style Psytrance Host (Compile-First Triton + CUDAGraph)."""

from __future__ import annotations
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
from collections import deque
import gc
import json
import select
import sys
import threading
import time
import numpy as np
import torch

from neuro_wm_core_universal import CanonicalJEPAWMCore, NUM_CHANNELS, NUM_PAIRS
from neuro_dsp_engine import GPUCoherentNeuroPedal, NUM_TELEMETRY

try:
    from neuro_vram_bus import HardwareVRAMBus, IPC_HANDLE_FILE
    HAS_VRAM_BUS = True
except ImportError:
    HAS_VRAM_BUS = False
    IPC_HANDLE_FILE = ""

HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"


def select_audio_output_device(sd, requested_dev: str | None) -> tuple[int | str | None, str]:
    devs = sd.query_devices()
    if requested_dev:
        if requested_dev.isdigit():
            idx = int(requested_dev)
            return idx, devs[idx]["name"]
        return requested_dev, requested_dev
    for pref in ("pipewire", "pulse", "default"):
        for idx, d in enumerate(devs):
            if d.get("max_output_channels", 0) >= 2 and pref in d.get("name", "").lower():
                return idx, f"#{idx} {d['name']}"
    for idx, d in enumerate(devs):
        if d.get("max_output_channels", 0) >= 2:
            return idx, f"#{idx} {d['name']}"
    return None, "system-default"


def start_eeg_io_thread(eeg_source, serial_port, baud_rate, raw_byte_queue, raw_float_queue, lsl_meta, stop_evt):
    if eeg_source == "serial":
        import serial
        def _loop():
            buf, ser = bytearray(), None
            while not stop_evt.is_set():
                if ser is None:
                    try:
                        ser = serial.Serial(serial_port, baud_rate, timeout=0.005)
                        print(f"[SERIAL] {serial_port}", flush=True)
                    except Exception:
                        time.sleep(0.5); continue
                try:
                    data = ser.read(256)
                    if not data: continue
                    buf.extend(data)
                    while len(buf) >= 51:
                        if buf[0] == 0xA0 and buf[50] == 0xC0:
                            raw_byte_queue.append(bytes(buf[2:50])); del buf[:51]
                        else:
                            buf.pop(0)
                except Exception:
                    ser = None; time.sleep(0.2)
        threading.Thread(target=_loop, daemon=True).start()
    elif eeg_source == "lsl":
        from pylsl import StreamInlet, resolve_streams, cf_int32
        def _loop():
            inlet = None
            last_rx_t = time.perf_counter()
            while not stop_evt.is_set():
                if inlet is None:
                    st = [s for s in resolve_streams(wait_time=0.5) if s.channel_count() == NUM_CHANNELS]
                    if st:
                        inlet = StreamInlet(st[0], max_buflen=1, max_chunklen=8, recover=True)
                        lsl_meta["is_int32"] = (inlet.info().channel_format() == cf_int32)
                        lsl_meta["connected"] = True
                        last_rx_t = time.perf_counter()
                        print(f"[LSL] Connected: {st[0].name()} ({inlet.info().nominal_srate():.0f} Hz)", flush=True)
                    else:
                        continue
                chunk, _ = inlet.pull_chunk(timeout=0.005, max_samples=8)
                if chunk:
                    last_rx_t = time.perf_counter()
                    lsl_meta["rx_samples"] += len(chunk)
                    for row in chunk:
                        raw_float_queue.append(row)
                elif (time.perf_counter() - last_rx_t) > 2.0:
                    print("[LSL] Stream idle >2s, re-resolving...", flush=True)
                    inlet = None
                    lsl_meta["connected"] = False
        threading.Thread(target=_loop, daemon=True).start()


def compile_and_lock_gpu_graphs(core, pedal, test_pluck: bool, enable_triton: bool, eeg_source: str, stream: torch.cuda.Stream):
    """
    Synchronous compile-first phase: compiles Triton GPU kernels + captures CUDAGraphs + verifies
    pure GPU latency BEFORE any EEG I/O, audio stream, or UI loop is allowed to start!
    """
    device = core.device
    sx_raw = torch.zeros(NUM_CHANNELS, device=device, dtype=torch.float32)
    scale_in_gpu = torch.tensor(1.0, device=device, dtype=torch.float32)

    def _wm(x_raw, sc):
        core.step_single_gpu(x_raw * sc)

    def _sim():
        core.step_single_gpu(core.synthesize_eeg_sample_gpu(1)[0])

    def _aud():
        if pedal.mode == "accompaniment" and test_pluck:
            pedal.static_x_aud.copy_(pedal.synth_test_guitar_pluck_gpu())
        pedal.process_block_gpu(pedal.static_x_aud, core)
        pedal.pack_telemetry_gpu(core)

    t0 = time.perf_counter()
    if enable_triton and hasattr(torch, "compile"):
        print("⏳ [GPU COMPILE] Compiling Triton kernels (full GPU lock, no CPU fallback)...", flush=True)
        inductor_opts = {"triton.cudagraphs": False, "max_autotune": False}
        f_wm = torch.compile(_wm, fullgraph=True, options=inductor_opts)
        f_sim = torch.compile(_sim, fullgraph=True, options=inductor_opts) if eeg_source == "sim" else None
        f_aud = torch.compile(_aud, fullgraph=True, options=inductor_opts)
    else:
        print("⏳ [GPU LOCK] Capturing CUDAGraphs...", flush=True)
        f_wm = _wm
        f_sim = _sim if eeg_source == "sim" else None
        f_aud = _aud

    # Warmup & Triton compilation synchronously on audio_stream
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(4):
            f_wm(sx_raw, scale_in_gpu)
            if f_sim is not None:
                f_sim()
            f_aud()
    stream.synchronize()

    # Capture locked CUDAGraphs
    g_wm = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_wm, stream=stream), torch.no_grad():
        f_wm(sx_raw, scale_in_gpu)

    g_sim = None
    if f_sim is not None:
        g_sim = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sim, stream=stream), torch.no_grad():
            f_sim()

    g_aud = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_aud, stream=stream), torch.no_grad():
        f_aud()
    stream.synchronize()

    # Verify locked GPU execution speed over 100 replays
    tb = time.perf_counter()
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(100):
            g_wm.replay()
            g_aud.replay()
    stream.synchronize()
    us_per_step = ((time.perf_counter() - tb) / 100.0) * 1e6

    print(
        f"✅ [GPU LOCKED] {'Triton + ' if enable_triton else ''}CUDAGraph compiled in {time.perf_counter() - t0:.2f}s "
        f"| Verified pure GPU step (WM+Synth): {us_per_step:.0f} us",
        flush=True,
    )
    return sx_raw, scale_in_gpu, g_wm, g_sim, g_aud


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("❌ Strict GPU-only policy: CUDA GPU is required! CPU execution is disabled.")

    p = argparse.ArgumentParser(description="100% GPU-Locked Pure-Phase Heterarchical WM & Psytrance Synth")
    p.add_argument("--mode", type=str, default="psytrance", choices=["psytrance", "generator", "accompaniment"])
    p.add_argument("--eeg-mix", type=float, default=0.0)
    p.add_argument("--sim-capacity", type=float, default=0.70, help="Simulator WM breadth [0.05..1.0]")
    p.add_argument("--c-floor", type=float, default=1.5)
    p.add_argument("--no-auto-c", action="store_true", default=False)
    p.add_argument("--sign-ciplv", action="store_true", default=False, help="Enable 1-bit Sign-Matrix ciPLV (Bruña 2018)")
    p.add_argument("--stochastic", type=float, default=0.25)
    p.add_argument("--emu-bpm", type=float, default=138.0)
    p.add_argument("--eeg-source", type=str, default="sim", choices=["sim", "serial", "lsl"])
    p.add_argument("--serial-port", type=str, default="/dev/ttyACM0")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--eeg-fs", type=float, default=250.0)
    p.add_argument("--mains-hz", type=float, default=50.0)
    p.add_argument("--gain", type=float, default=32.0)
    p.add_argument("--audio-fs", type=int, default=48000)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--pa-blocksize", type=int, default=256)
    p.add_argument("--queue-blocks", type=int, default=12)
    p.add_argument("--audio-device", type=str, default=None)
    p.add_argument("--list-devices", action="store_true", default=False)
    p.add_argument("--wet", type=float, default=0.80)
    p.add_argument("--compile", action="store_true", default=True, help="Triton compile (ON by default)")
    p.add_argument("--no-compile", dest="compile", action="store_false", help="Skip Triton compile (CUDAGraph only)")
    p.add_argument("--debug-eeg", action="store_true", default=False)
    p.add_argument("--test-pluck", action="store_true", default=False)
    p.add_argument("--fpga-sim", action="store_true", default=False)
    p.add_argument("--publish-vram-bus", action="store_true", default=False)
    args = p.parse_args()

    import sounddevice as sd
    if args.list_devices:
        print(sd.query_devices()); return

    out_dev, out_dev_name = select_audio_output_device(sd, args.audio_device)

    init_gain, init_fs = float(args.gain), float(args.eeg_fs)
    if os.path.exists(HW_STATE_FILE):
        try:
            with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                hw_s = json.load(f)
            if time.time() - float(hw_s.get("ts", 0)) < 3600:
                init_gain = float(hw_s.get("gain", init_gain))
                init_fs = float(hw_s.get("sps", init_fs))
                print(f"🔗 [HW SYNC] PGA={init_gain:.0f}x SPS={init_fs:.0f}Hz from {HW_STATE_FILE}", flush=True)
        except Exception:
            pass

    # STEP 1: Allocate strictly on CUDA GPU & COMPILE SYNCHRONOUSLY BEFORE STARTING ANYTHING ELSE!
    device = torch.device("cuda:0")
    core = CanonicalJEPAWMCore(
        eeg_fs=init_fs, gain_pga=init_gain, fpga_sim_q15=args.fpga_sim,
        sign_matrix_ciplv=args.sign_ciplv, mains_hz=args.mains_hz, device=device,
    )
    pedal = GPUCoherentNeuroPedal(
        audio_fs=args.audio_fs, block_size=args.block_size, mode=args.mode,
        eeg_mix=args.eeg_mix, sim_capacity=args.sim_capacity,
        auto_complexity=(not args.no_auto_c), c_floor=args.c_floor,
        stochastic=args.stochastic, emu_bpm=args.emu_bpm, wet_mix=args.wet, device=device,
    )
    audio_stream = torch.cuda.Stream(device=device, priority=-1)
    sx_raw, scale_in_gpu, g_wm, g_sim, g_aud = compile_and_lock_gpu_graphs(
        core, pedal, args.test_pluck, args.compile, args.eeg_source, audio_stream
    )

    # STEP 2: Publish VRAM Bus AFTER compilation is complete
    vram_bus = HardwareVRAMBus() if (args.publish_vram_bus and HAS_VRAM_BUS) else None
    if vram_bus is not None:
        vram_bus.allocate_and_publish_vram_handle()
        try:
            if os.path.exists(IPC_HANDLE_FILE):
                os.chmod(IPC_HANDLE_FILE, 0o600)
        except Exception:
            pass
        vram_bus.meta_64[54].fill_(0.0 if args.no_auto_c else 1.0)
        vram_bus.meta_64[55].fill_(1.0 if args.sign_ciplv else 0.0)
        vram_bus.meta_64[57].zero_()
        vram_bus.meta_64[58].fill_(float(args.eeg_mix))
        vram_bus.meta_64[59].fill_(float(args.stochastic))
        vram_bus.meta_64[60].fill_(float(args.wet))
        vram_bus.meta_64[61].fill_(float(args.sim_capacity))
        vram_bus.meta_64[63].fill_(float(args.c_floor))

    # STEP 3: Start EEG I/O & Locked GPU Replay Worker
    raw_byte_q, raw_float_q = deque(maxlen=128), deque(maxlen=128)
    lsl_meta = {"is_int32": False, "connected": False, "rx_samples": 0}
    stop_evt = threading.Event()
    start_eeg_io_thread(args.eeg_source, args.serial_port, args.baud, raw_byte_q, raw_float_q, lsl_meta, stop_evt)

    N = pedal.block_size
    target_blocks = max(6, int(args.queue_blocks))
    need_live_duplex = (args.mode == "accompaniment") and (not args.test_pluck)
    in_audio_q, out_audio_q = deque(maxlen=target_blocks + 16), deque(maxlen=target_blocks + 16)
    gpu_wake_evt = threading.Event()
    shared = {
        "ticks": 0, "drained": 0, "xruns": 0, "gpu_us": 0.0,
        "stats": [0.0] * NUM_TELEMETRY, "ch_rms": [0.0] * NUM_CHANNELS,
        "mix": float(args.eeg_mix), "stoch": float(args.stochastic), "wet": float(args.wet),
        "sim_cap": float(args.sim_capacity), "c_floor": float(args.c_floor),
        "auto_c": (not args.no_auto_c), "sign_m": bool(args.sign_ciplv),
        "debug_eeg": bool(args.debug_eeg), "eeg_live_rx": 0, "hw_mtime": 0.0,
        "audio_mode": "callback",
    }

    host_eeg_pin = torch.zeros(NUM_CHANNELS, dtype=torch.float32, pin_memory=True)
    host_eeg_np = host_eeg_pin.numpy()

    def _gpu_worker():
        sim_acc = 0.0
        gc.disable()
        try:
            while not stop_evt.is_set():
                if need_live_duplex:
                    if not in_audio_q:
                        gpu_wake_evt.wait(0.002); gpu_wake_evt.clear(); continue
                    in_chunk = in_audio_q.popleft()
                else:
                    if len(out_audio_q) >= target_blocks:
                        gpu_wake_evt.wait(0.002); gpu_wake_evt.clear(); continue
                    in_chunk = None

                t0 = time.perf_counter()
                with torch.cuda.stream(audio_stream), torch.no_grad():
                    if vram_bus is not None and (shared["ticks"] & 15) == 0:
                        if float(vram_bus.meta_64[57].item()) > 0.5:
                            pedal.auto_complexity_gpu.copy_(vram_bus.meta_64[54].clamp(0.0, 1.0), non_blocking=True)
                            core.sign_matrix_gpu.copy_(vram_bus.meta_64[55].clamp(0.0, 1.0), non_blocking=True)
                            pedal.eeg_mix_gpu.copy_(vram_bus.meta_64[58].clamp(0.0, 1.0), non_blocking=True)
                            pedal.stochastic_gpu.copy_(vram_bus.meta_64[59].clamp(0.0, 1.0), non_blocking=True)
                            pedal.wet_mix_gpu.copy_(vram_bus.meta_64[60].clamp(0.0, 1.0), non_blocking=True)
                            pedal.solver.sim_capacity_gpu.copy_(vram_bus.meta_64[61].clamp(0.05, 1.0), non_blocking=True)
                            pedal.c_floor_gpu.copy_(vram_bus.meta_64[63].clamp(0.4, 12.0), non_blocking=True)
                            shared["auto_c"] = float(vram_bus.meta_64[54].item()) > 0.5
                            shared["sign_m"] = float(vram_bus.meta_64[55].item()) > 0.5
                            shared["mix"] = float(vram_bus.meta_64[58].item())
                            shared["stoch"] = float(vram_bus.meta_64[59].item())
                            shared["wet"] = float(vram_bus.meta_64[60].item())
                            shared["sim_cap"] = float(vram_bus.meta_64[61].item())
                            shared["c_floor"] = float(vram_bus.meta_64[63].item())
                            vram_bus.meta_64[57].zero_()

                    # 100% Locked CUDAGraph replays (ZERO CPU math!)
                    max_pull = 2 if core.eeg_fs > 350.0 else 1
                    pulled = 0
                    if args.eeg_source == "serial":
                        scale_in_gpu.fill_(1.0)
                        while pulled < max_pull and raw_byte_q:
                            xe = core.unpack_freeeeg16_payload_gpu(torch.frombuffer(bytearray(raw_byte_q.popleft()), dtype=torch.uint8))[0]
                            shared["eeg_live_rx"] += 1
                            sx_raw.copy_(xe, non_blocking=True)
                            g_wm.replay()
                            pulled += 1
                    elif args.eeg_source == "lsl":
                        scale_in_gpu.fill_(core.uv_scale if lsl_meta["is_int32"] else 1.0)
                        while pulled < max_pull and raw_float_q:
                            host_eeg_np[:] = raw_float_q.popleft()
                            shared["eeg_live_rx"] += 1
                            sx_raw.copy_(host_eeg_pin, non_blocking=True)
                            g_wm.replay()
                            pulled += 1
                    elif args.eeg_source == "sim":
                        sim_acc += (core.eeg_fs * N) / float(args.audio_fs)
                        while sim_acc >= 1.0:
                            sim_acc -= 1.0
                            g_sim.replay()

                    if in_chunk is not None:
                        pedal.host_in_pin.copy_(torch.from_numpy(in_chunk))
                        pedal.static_x_aud.copy_(pedal.host_in_pin, non_blocking=True)
                    g_aud.replay()

                    if vram_bus is not None and (shared["ticks"] & 7) == 0:
                        vram_bus.wm_field_5x5x32x120[1, 3].copy_(pedal.M_agent_64x120.view(32, 2, NUM_PAIRS).mean(dim=1), non_blocking=True)
                        vram_bus.meta_64[0:38].copy_(pedal.static_stats_64[0:38], non_blocking=True)
                        vram_bus.meta_64[38:50].copy_(core.wave_vec_7x2[:6].reshape(12), non_blocking=True)
                        vram_bus.meta_64[50:54].copy_(pedal.static_stats_64[6:10], non_blocking=True)
                        vram_bus.ripple_dag_5x16x16[1].copy_(core.neural_rdm_16x16, non_blocking=True)
                        vram_bus.monty_l23_5x4096[0].copy_(core.eeg_ring_256x16.reshape(4096), non_blocking=True)
                        vram_bus.monty_l23_5x4096[1, 0:1536].copy_(core.band_ring_256x6.reshape(1536), non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 0:56].copy_(core.psd_56_ema, non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 56:72].copy_(core.ch_rms_16, non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 72:88].copy_(core.sat_mask_16, non_blocking=True)
                        vram_bus.monty_l23_5x4096[2, 88:152].copy_(pedal.static_stats_64, non_blocking=True)

                    pedal.host_out_pin.copy_(pedal.static_out_stereo, non_blocking=True)
                    want_s = ((shared["ticks"] & 31) == 0)
                    if want_s:
                        pedal.host_stats_pin.copy_(pedal.static_stats_64, non_blocking=True)
                        pedal.host_ch_rms_pin.copy_(pedal.static_ch_rms_16, non_blocking=True)
                    audio_stream.synchronize()

                    out_audio_q.append(pedal.host_out_pin.numpy().copy())
                    if want_s:
                        shared["stats"] = pedal.host_stats_pin.tolist()
                        shared["ch_rms"] = pedal.host_ch_rms_pin.tolist()
                    shared["ticks"] += 1
                    shared["gpu_us"] = 0.90 * shared["gpu_us"] + 0.10 * ((time.perf_counter() - t0) * 1e6)
        finally:
            gc.enable()

    threading.Thread(target=_gpu_worker, daemon=True).start()

    # Pre-fill audio queue before opening PortAudio
    t_w = time.perf_counter()
    while (not need_live_duplex) and len(out_audio_q) < min(6, target_blocks) and (time.perf_counter() - t_w) < 2.0:
        time.sleep(0.002)

    out_carry = np.zeros((N, 2), dtype=np.float32)
    carry_len = 0
    in_ring = np.zeros(N * 4, dtype=np.float32)
    in_len = 0

    def _drain(outdata):
        nonlocal carry_len
        need, filled = outdata.shape[0], 0
        if carry_len > 0:
            take = min(need, carry_len)
            outdata[:take] = out_carry[:take]
            if take < carry_len:
                out_carry[:carry_len - take] = out_carry[take:carry_len]
            carry_len -= take; filled += take
        while filled < need and out_audio_q:
            blk = out_audio_q.popleft()
            shared["drained"] += 1
            take = min(need - filled, blk.shape[0])
            outdata[filled:filled + take] = blk[:take]
            if take < blk.shape[0]:
                rem = blk.shape[0] - take
                out_carry[:rem] = blk[take:]
                carry_len = rem
            filled += take
        if filled < need:
            outdata[filled:] = 0.0
        gpu_wake_evt.set()

    def _blocking_writer_fallback():
        shared["audio_mode"] = "blocking-write"
        print(f"⚡ [AUDIO SELF-HEAL] Switching to direct blocking stream.write() on {out_dev_name}...", flush=True)
        write_buf = np.zeros((N * 4, 2), dtype=np.float32)
        try:
            with sd.OutputStream(samplerate=args.audio_fs, device=out_dev, channels=2, dtype="float32", latency="low") as b_stream:
                while not stop_evt.is_set():
                    cnt = 0
                    while cnt < 4 and out_audio_q:
                        write_buf[cnt * N:(cnt + 1) * N] = out_audio_q.popleft()
                        shared["drained"] += 1
                        cnt += 1
                    gpu_wake_evt.set()
                    if cnt > 0:
                        b_stream.write(write_buf[:cnt * N])
                    else:
                        time.sleep(0.001)
        except Exception as e:
            print(f"⚠️ [AUDIO ERROR]: {e}", flush=True)

    print(
        f"🔊 [AUDIO OUT] {out_dev_name} | PGA={core.gain_pga:.0f}x | Fs={core.eeg_fs:.0f}SPS\n"
        f"🧬 [COHESIVE MULTI-STYLE PSYTRANCE] SimCap={args.sim_capacity*100:.0f}% | Mix={args.eeg_mix*100:.0f}% | Sign-ciPLV={args.sign_ciplv}\n"
        f"   Keys: [z/x] SimCap | [c/v] CFloor | [a] Auto-C | [s] Sign-ciPLV | [[/]] Mix | [,/] Stoch | [0/5/9] Presets | [d] 16-ch uV",
        flush=True,
    )

    old_tty = None
    try:
        import termios, tty
        if sys.stdin.isatty():
            old_tty = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
    except Exception:
        old_tty = None

    def _sync_hw_state_file():
        if not os.path.exists(HW_STATE_FILE): return
        try:
            mt = os.path.getmtime(HW_STATE_FILE)
            if mt != shared["hw_mtime"]:
                shared["hw_mtime"] = mt
                with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                    d = json.load(f)
                g = float(d.get("gain", core.gain_pga))
                sps = float(d.get("sps", core.eeg_fs))
                if abs(g - core.gain_pga) > 0.1:
                    core.set_gain_pga(g)
                    print(f"🔗 [HW SYNC] PGA -> {g:.0f}x", flush=True)
                if abs(sps - core.eeg_fs) > 1.0:
                    core.set_eeg_fs(sps)
                    print(f"🔗 [HW SYNC] SPS -> {sps:.0f} Hz (108-180Hz {'ON' if sps >= 450 else 'OFF'})", flush=True)
        except Exception:
            pass

    def _poll_keys():
        if old_tty is None: return
        while select.select([sys.stdin], [], [], 0.0)[0]:
            ch = sys.stdin.read(1)
            if ch in ("z", "Z"):
                shared["sim_cap"] = max(0.05, shared["sim_cap"] - 0.05)
                pedal.solver.sim_capacity_gpu.fill_(shared["sim_cap"])
            elif ch in ("x", "X"):
                shared["sim_cap"] = min(1.0, shared["sim_cap"] + 0.05)
                pedal.solver.sim_capacity_gpu.fill_(shared["sim_cap"])
            elif ch in ("c", "C"):
                shared["c_floor"] = max(0.4, shared["c_floor"] - 0.25)
                pedal.c_floor_gpu.fill_(shared["c_floor"])
            elif ch in ("v", "V"):
                shared["c_floor"] = min(12.0, shared["c_floor"] + 0.25)
                pedal.c_floor_gpu.fill_(shared["c_floor"])
            elif ch in ("a", "A"):
                shared["auto_c"] = not shared["auto_c"]
                pedal.auto_complexity_gpu.fill_(1.0 if shared["auto_c"] else 0.0)
            elif ch in ("s", "S"):
                shared["sign_m"] = not shared["sign_m"]
                core.set_sign_matrix_mode(shared["sign_m"])
            elif ch in ("[", "-"):
                shared["mix"] = max(0.0, shared["mix"] - 0.05); pedal.eeg_mix_gpu.fill_(shared["mix"])
            elif ch in ("]", "+", "="):
                shared["mix"] = min(1.0, shared["mix"] + 0.05); pedal.eeg_mix_gpu.fill_(shared["mix"])
            elif ch in (",", "<"):
                shared["stoch"] = max(0.0, shared["stoch"] - 0.05); pedal.stochastic_gpu.fill_(shared["stoch"])
            elif ch in (".", ">"):
                shared["stoch"] = min(1.0, shared["stoch"] + 0.05); pedal.stochastic_gpu.fill_(shared["stoch"])
            elif ch == "0":
                shared["mix"] = 0.0; pedal.eeg_mix_gpu.fill_(0.0)
            elif ch == "5":
                shared["mix"] = 0.5; pedal.eeg_mix_gpu.fill_(0.5)
            elif ch == "9":
                shared["mix"] = 1.0; shared["stoch"] = 0.0; pedal.eeg_mix_gpu.fill_(1.0); pedal.stochastic_gpu.fill_(0.0)
            elif ch in ("d", "D"):
                shared["debug_eeg"] = not shared["debug_eeg"]

    last_rx, last_t = 0, time.perf_counter()

    def _print_status():
        nonlocal last_rx, last_t
        _poll_keys(); _sync_hw_state_file()
        now = time.perf_counter()
        eeg_sps = (shared["eeg_live_rx"] - last_rx) / max(0.05, now - last_t)
        last_rx, last_t = shared["eeg_live_rx"], now
        s = shared["stats"]
        src = f"LIVE({eeg_sps:3.0f}SPS@{core.gain_pga:.0f}x)" if (args.eeg_source != "sim" and eeg_sps > 1.0) else ("WAIT_EEG" if args.eeg_source != "sim" else f"SIM({core.eeg_fs:.0f}SPS)")
        print(
            f"[{src}] Mix={s[30]*100:3.0f}% SimCap={s[24]*100:3.0f}% | "
            f"BPM={s[60]:5.1f} Brk={s[61]*100:2.0f}% Pat={int(round(s[62]))} Scale={int(round(s[63]))} | "
            f"R_WM={s[6]:4.2f} Note={s[22]:4.0f}Hz Fc={s[20]:4.0f}Hz | "
            f"{'1BIT' if s[19]>0.5 else 'F32 '} 180Hz={'ON' if s[18]>0.5 else '--'} GPU={shared['gpu_us']:3.0f}us ({shared['audio_mode']})",
            flush=True,
        )
        if shared["debug_eeg"]:
            ch = shared["ch_rms"]
            print("   [16-CH uV] " + " ".join(f"C{i+1:02d}:{ch[i]:5.1f}" for i in range(8)), flush=True)
            print("              " + " ".join(f"C{i+1:02d}:{ch[i]:5.1f}" for i in range(8, 16)), flush=True)

    try:
        if need_live_duplex:
            def cb_dup(indata, outdata, frames, time_info, status):
                nonlocal in_len
                if status: shared["xruns"] += 1
                n_in = indata.shape[0]
                if in_len + n_in <= in_ring.shape[0]:
                    in_ring[in_len:in_len + n_in] = indata[:, 0]; in_len += n_in
                while in_len >= N:
                    in_audio_q.append(in_ring[:N].copy())
                    in_ring[:in_len - N] = in_ring[N:in_len]; in_len -= N
                _drain(outdata)
            with sd.Stream(samplerate=args.audio_fs, device=out_dev, blocksize=args.pa_blocksize, channels=(1, 2), dtype="float32", latency="low", callback=cb_dup):
                while True: time.sleep(0.4); _print_status()
        else:
            def cb_out(outdata, frames, time_info, status):
                if status: shared["xruns"] += 1
                _drain(outdata)
            stream = sd.OutputStream(
                samplerate=args.audio_fs, device=out_dev, blocksize=args.pa_blocksize,
                channels=2, dtype="float32", latency="low", callback=cb_out,
            )
            stream.start()
            time.sleep(0.35)
            if shared["drained"] == 0:
                try:
                    stream.stop(); stream.close()
                except Exception:
                    pass
                threading.Thread(target=_blocking_writer_fallback, daemon=True).start()
            while True:
                time.sleep(0.4); _print_status()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if old_tty is not None:
            try:
                import termios
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
            except Exception:
                pass
        stop_evt.set(); gpu_wake_evt.set()


if __name__ == "__main__":
    main()

```

# neuro_wm_online_talker.py
```neuro_wm_online_talker.py
#!/usr/bin/env python3
"""
neuro_wm_online_talker.py — Real-Time 100% GPU Thousand Brains (TBT 2.0) + WM 2.0 + VSA Working-Memory-to-Audio Host
Modes:
  --eeg-source lsl     : Live FreeEEG16-alpha2 -> ThousandBrainsWMCore -> ThousandBrainsWMNet -> RawSTFTCodecGPU
  --eeg-source sim     : Biophysical 16-ch µV EEG (1/f + EMG + 50/100/150Hz + vol.cond + pauses + lag) -> ThousandBrainsWMCore
  --eeg-source sim-eeg : Same biophysical 16-ch µV EEG simulator (ZERO bypassing of EEG core!)
"""

from __future__ import annotations
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
from collections import deque
import json
import select
import sys
import threading
import time
import traceback
import numpy as np
import torch
import torch.nn as nn

torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from neuro_wm_core_universal import ThousandBrainsWMCore
from neuro_wm_geometry import NUM_CHANNELS, NUM_PAIRS, build_hodge_26mm_basis
from neuro_talker_bus import TalkerVRAMBus
from neuro_talker_models import (
    HOP_DEFAULT,
    N_BINS,
    AudioAtomEncoder,
    ContiguousTimelineReplayRing,
    RawSTFTCodecGPU,
    ThousandBrainsWMNet,
    build_64band_projection,
    compute_wolpaw_itr_bps,
)
from neuro_talker_sim import BiophysicalEEGSymGPU, SimWM7BandGPU
from neuro_talker_state import TalkerGPUWorkspace
from neuro_talker_trainer import train_talker_batch_gpu

HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"


def select_audio_devices(sd, req_in: str | None, req_out: str | None):
    devs = sd.query_devices()

    def _pick(req, ch_key: str):
        if req is not None:
            if req.isdigit():
                idx = int(req)
                return idx, f"#{idx} {devs[idx]['name']}"
            return req, req
        for pref in ("pipewire", "pulse", "default"):
            for idx, d in enumerate(devs):
                if d.get(ch_key, 0) >= 1 and pref in d.get("name", "").lower():
                    return idx, f"#{idx} {d['name']}"
        for idx, d in enumerate(devs):
            if d.get(ch_key, 0) >= 1:
                return idx, f"#{idx} {d['name']}"
        return None, "system-default"

    return (*_pick(req_in, "max_input_channels"), *_pick(req_out, "max_output_channels"))


def start_lsl_eeg_thread(raw_float_q: deque, lsl_meta: dict, stop_evt: threading.Event):
    from pylsl import StreamInlet, resolve_streams, cf_int32

    def _loop():
        inlet = None
        last_rx_t = time.perf_counter()
        while not stop_evt.is_set():
            if inlet is None:
                try:
                    st = [s for s in resolve_streams(wait_time=0.5) if s.channel_count() == NUM_CHANNELS]
                except Exception:
                    st = []
                if st:
                    inlet = StreamInlet(st[0], max_buflen=1, max_chunklen=8, recover=True)
                    nom_sps = float(inlet.info().nominal_srate())
                    lsl_meta["is_int32"] = (inlet.info().channel_format() == cf_int32)
                    lsl_meta["sps"] = 500.0 if nom_sps > 350.0 else 250.0
                    lsl_meta["connected"] = True
                    last_rx_t = time.perf_counter()
                    lsl_meta["last_rx_t"] = last_rx_t
                    print(f"📡 [LSL] Connected: {st[0].name()} @ {lsl_meta['sps']:.0f} Hz (int32={lsl_meta['is_int32']})", flush=True)
                else:
                    time.sleep(0.1)
                    continue
            try:
                chunk, _ = inlet.pull_chunk(timeout=0.004, max_samples=8)
                now = time.perf_counter()
                if chunk:
                    last_rx_t = now
                    lsl_meta["last_rx_t"] = now
                    lsl_meta["rx_samples"] += len(chunk)
                    for row in chunk:
                        raw_float_q.append(row)
                elif (now - last_rx_t) > 2.0:
                    print("🔌 [LSL] Stream idle >2s, re-resolving...", flush=True)
                    inlet = None
                    lsl_meta["connected"] = False
            except Exception:
                inlet = None
                lsl_meta["connected"] = False
                time.sleep(0.1)

    threading.Thread(target=_loop, daemon=True).start()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    parser = argparse.ArgumentParser(description="Thousand Brains (TBT 2.0) + WM 2.0 + VSA Pure-Phase WM Decoder")
    parser.add_argument("--eeg-source", type=str, default="lsl", choices=["lsl", "sim", "sim-eeg"])
    parser.add_argument("--stereo-demo", action="store_true", default=False)
    parser.add_argument("--eeg-fs", type=float, default=250.0)
    parser.add_argument("--gain", type=float, default=32.0)
    parser.add_argument("--mains-hz", type=float, default=50.0)
    parser.add_argument("--audio-fs", type=int, default=48000)
    parser.add_argument("--hop-size", type=int, default=HOP_DEFAULT)
    parser.add_argument("--motor-lead-ms", type=float, default=None)
    parser.add_argument("--auto-lead", action="store_true", default=False)
    parser.add_argument("--sim-speed", type=float, default=1.0)
    parser.add_argument("--sim-eeg-lag-ms", type=float, default=75.0)
    parser.add_argument("--sim-eeg-snr", type=float, default=1.0)
    parser.add_argument("--sim-eeg-hum", type=float, default=18.0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-sleep", type=float, default=0.020)
    parser.add_argument("--compile", action="store_true", default=True)
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    parser.add_argument("--eval-only", "--freeze", action="store_true", default=False)
    parser.add_argument("--no-vram-bus", action="store_true", default=False)
    parser.add_argument("--mic-monitor", type=float, default=None)
    parser.add_argument("--synth-vol", type=float, default=1.0)
    parser.add_argument("--audio-in", type=str, default=None)
    parser.add_argument("--audio-out", type=str, default=None)
    parser.add_argument("--list-devices", action="store_true", default=False)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--init-ckpt", type=str, default=None)
    args = parser.parse_args()

    import sounddevice as sd
    if args.list_devices:
        print(sd.query_devices())
        return

    # STRICT RULE: --eeg-source sim MUST run through BiophysicalEEGSymGPU -> ThousandBrainsWMCore (no EEG bypass!)
    is_sim_wm = False
    is_sim_eeg = (args.eeg_source in ("sim", "sim-eeg"))
    is_lsl = (args.eeg_source == "lsl")
    use_virtual_mic = is_sim_eeg or bool(args.stereo_demo)

    if args.motor_lead_ms is None:
        if is_sim_eeg:
            args.motor_lead_ms = -(float(args.sim_eeg_lag_ms) + 85.0)
        else:
            args.motor_lead_ms = -160.0 if args.stereo_demo else 40.0
    if args.mic_monitor is None:
        args.mic_monitor = 0.55 if (args.stereo_demo or is_sim_eeg) else 0.0
    if args.ckpt is None:
        if is_sim_eeg:
            args.ckpt = "wm_tbt120_simeeg.pt"
        elif args.stereo_demo:
            args.ckpt = "wm_tbt120_stereo.pt"
        else:
            args.ckpt = "wm_tbt120_lsl.pt"

    init_gain, init_fs = float(args.gain), float(args.eeg_fs)
    if is_lsl and os.path.exists(HW_STATE_FILE):
        try:
            with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                hw_s = json.load(f)
            if time.time() - float(hw_s.get("ts", 0)) < 3600:
                init_gain = float(hw_s.get("gain", init_gain))
                init_fs = float(hw_s.get("sps", init_fs))
                print(f"🔗 [HW SYNC] PGA={init_gain:.0f}x SPS={init_fs:.0f}Hz from {HW_STATE_FILE}", flush=True)
        except Exception:
            pass

    in_dev, in_name, out_dev, out_name = select_audio_devices(sd, args.audio_in, args.audio_out)
    device = torch.device("cuda:0")
    work_stream = torch.cuda.Stream(device=device, priority=-1)
    train_stream = torch.cuda.Stream(device=device, priority=0)

    core = ThousandBrainsWMCore(eeg_fs=init_fs, gain_pga=init_gain, mains_hz=args.mains_hz, device=device)
    U_120, _ = build_hodge_26mm_basis()
    U_120 = U_120.to(device)

    net_infer = ThousandBrainsWMNet(U_120).to(device)
    net_infer.eval()
    for p in net_infer.parameters():
        p.requires_grad_(False)

    net_train = ThousandBrainsWMNet(U_120).to(device)
    n_params = sum(p.numel() for p in net_train.parameters()) / 1e6
    aud_enc = AudioAtomEncoder(n_atoms=net_train.n_atoms).to(device)
    aud_proj = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64)).to(device)
    B_64xBINS = build_64band_projection(args.audio_fs).to(device)

    load_path = None
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        load_path = args.init_ckpt
    elif os.path.exists(args.ckpt):
        load_path = args.ckpt

    loaded_weights = False
    if load_path is not None:
        try:
            sd_w = torch.load(load_path, map_location=device, weights_only=True)
            net_infer.load_state_dict(sd_w, strict=True)
            net_train.load_state_dict(sd_w, strict=True)
            loaded_weights = True
            print(f"📂 Loaded session from {load_path} ({n_params:.2f}M params)", flush=True)
        except Exception as e:
            print(f"⚠️ Checkpoint {load_path} upgraded to ThousandBrainsWMNet ({e}); starting fresh ({n_params:.2f}M params)", flush=True)
    else:
        net_train.load_state_dict(net_infer.state_dict())
        print(f"🧬 Initialized Thousand Brains (TBT 2.0 + WM 2.0 + VSA Item Memory) Net: {n_params:.2f}M params", flush=True)

    train_params = list(net_train.parameters()) + list(aud_enc.parameters()) + list(aud_proj.parameters())
    staged_params = [p.detach().clone() for p in net_train.parameters()]
    staged_vsa_keys = net_train.vsa_keys_64x128.detach().clone()
    staged_vsa_atoms = net_train.vsa_atoms_64x96.detach().clone()
    optimizer = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-2)

    codec = RawSTFTCodecGPU(hop_size=args.hop_size, device=device)
    sim_wm = (
        SimWM7BandGPU(U_120, audio_fs=args.audio_fs, hop_size=args.hop_size, lead_ms=0.0 if is_sim_eeg else args.motor_lead_ms)
        if use_virtual_mic
        else None
    )
    if sim_wm is not None:
        sim_wm.sim_speed_gpu.fill_(float(args.sim_speed))

    bio_eeg = (
        BiophysicalEEGSymGPU(
            sim_wm, eeg_fs=init_fs, lag_ms=args.sim_eeg_lag_ms,
            snr=args.sim_eeg_snr, hum_uv=args.sim_eeg_hum, mains_hz=args.mains_hz,
        )
        if is_sim_eeg
        else None
    )

    hop_dt_ms = (args.hop_size / float(args.audio_fs)) * 1000.0
    init_dh = int(round(args.motor_lead_ms / hop_dt_ms))
    ws = TalkerGPUWorkspace(
        hop_size=args.hop_size, audio_fs=args.audio_fs, init_dh=init_dh,
        mic_monitor=args.mic_monitor, synth_vol=args.synth_vol,
        is_sim_wm=is_sim_wm, is_sim_eeg=is_sim_eeg,
        stereo_demo=args.stereo_demo, use_virtual_mic=use_virtual_mic,
        B_64xBINS=B_64xBINS, device=device,
    )

    host_eeg_pin = torch.zeros(NUM_CHANNELS, dtype=torch.float32, pin_memory=True)
    host_eeg_np = host_eeg_pin.numpy()
    sx_raw = torch.zeros(NUM_CHANNELS, device=device, dtype=torch.float32)
    scale_in_gpu = torch.tensor(1.0, device=device, dtype=torch.float32)

    vram_bus = None if args.no_vram_bus else TalkerVRAMBus(device=device)
    if vram_bus is not None:
        vram_bus.allocate_and_publish()

    use_triton = bool(args.compile and hasattr(torch, "compile"))
    inductor_opts = {"triton.cudagraphs": False, "max_autotune": False}

    def _wm_step_fn(x_raw, sc):
        core.step_single_gpu(x_raw * sc)

    def _sim_eeg_step_fn(x_raw, sim_t):
        bio_eeg.step_sample_gpu(x_raw, sim_t)
        core.step_single_gpu(x_raw)

    def _infer_call(d, dd, dmid, dslow, ref, lam, clk):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return net_infer(d, dd, dmid, dslow, ref, lam, clk)

    def _train_call(d, dd, dmid, dslow, ref, lam, clk):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return net_train(d, dd, dmid, dslow, ref, lam, clk)

    if use_triton:
        print("⏳ [GPU COMPILE] Compiling active graphs in Triton...", flush=True)
        f_wm = torch.compile(_wm_step_fn, fullgraph=True, options=inductor_opts) if is_lsl else None
        f_sim_eeg = torch.compile(_sim_eeg_step_fn, fullgraph=True, options=inductor_opts) if is_sim_eeg else None
        f_infer = torch.compile(_infer_call, fullgraph=True, options=inductor_opts)
        f_train = torch.compile(_train_call, fullgraph=True, options=inductor_opts)
    else:
        print("⏳ [GPU LOCK] Capturing CUDAGraphs (--no-compile)...", flush=True)
        f_wm = _wm_step_fn if is_lsl else None
        f_sim_eeg = _sim_eeg_step_fn if is_sim_eeg else None
        f_infer = _infer_call
        f_train = _train_call

    t0_cmp = time.perf_counter()
    work_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(work_stream), torch.no_grad():
        for _ in range(3):
            if is_lsl:
                f_wm(sx_raw, scale_in_gpu)
            elif is_sim_eeg:
                f_sim_eeg(sx_raw, sim_wm.sim_time)
            if use_virtual_mic:
                sim_wm.step_mic_only(ws.static_mic_hop, advance_time=True)
            ws.step_hop_gpu(core, codec, sim_wm, f_infer)
    work_stream.synchronize()

    if not args.eval_only:
        d0 = torch.zeros((args.batch_size, 7, NUM_PAIRS), device=device)
        r0 = torch.zeros((args.batch_size, 7, NUM_CHANNELS), device=device)
        l0 = torch.zeros((args.batch_size, 2, NUM_PAIRS), device=device)
        c0 = torch.zeros((args.batch_size, 8), device=device)
        m0 = torch.zeros((args.batch_size, N_BINS), device=device)
        dr0 = torch.ones((args.batch_size, N_BINS), device=device)
        di0 = torch.zeros((args.batch_size, N_BINS), device=device)
        ia0 = torch.ones((args.batch_size,), device=device)
        dummy_batch = (d0, d0, d0, d0, r0, l0, c0, m0, dr0, di0, ia0)
        with torch.cuda.stream(train_stream):
            for _ in range(3):
                train_talker_batch_gpu(net_train, f_train, aud_enc, aud_proj, B_64xBINS, optimizer, train_params, dummy_batch)
        train_stream.synchronize()
        if not loaded_weights:
            with torch.no_grad():
                net_train.load_state_dict(net_infer.state_dict())

    g_wm, g_sim_eeg, g_sim_mic = None, None, None
    if is_lsl:
        g_wm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_wm, stream=work_stream), torch.no_grad():
            f_wm(sx_raw, scale_in_gpu)
    elif is_sim_eeg:
        g_sim_eeg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sim_eeg, stream=work_stream), torch.no_grad():
            f_sim_eeg(sx_raw, sim_wm.sim_time)

    if use_virtual_mic:
        g_sim_mic = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sim_mic, stream=work_stream), torch.no_grad():
            sim_wm.step_mic_only(ws.static_mic_hop, advance_time=True)

    g_hop = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_hop, stream=work_stream), torch.no_grad():
        ws.step_hop_gpu(core, codec, sim_wm, f_infer)
    work_stream.synchronize()

    tb = time.perf_counter()
    with torch.cuda.stream(work_stream), torch.no_grad():
        for _ in range(60):
            if g_sim_eeg is not None: g_sim_eeg.replay()
            elif g_wm is not None: g_wm.replay()
            if g_sim_mic is not None: g_sim_mic.replay()
            g_hop.replay()
    work_stream.synchronize()
    hop_us = ((time.perf_counter() - tb) / 60.0) * 1e6

    train_ms = 0.0
    if not args.eval_only:
        tt = time.perf_counter()
        with torch.cuda.stream(train_stream):
            for _ in range(5):
                train_talker_batch_gpu(net_train, f_train, aud_enc, aud_proj, B_64xBINS, optimizer, train_params, dummy_batch)
        train_stream.synchronize()
        train_ms = ((time.perf_counter() - tt) / 5.0) * 1000.0
        if not loaded_weights:
            with torch.no_grad():
                net_train.load_state_dict(net_infer.state_dict())

    ws.reset_histories()
    core.base_warmup_gpu.fill_(1.0)
    if use_virtual_mic:
        sim_wm.sim_time.zero_()
    if bio_eeg is not None:
        bio_eeg.eeg_t.zero_()

    print(
        f"✅ [GPU LOCKED in {time.perf_counter()-t0_cmp:.1f}s] {'Triton + ' if use_triton else ''}CUDAGraph | "
        f"Hop: {hop_us:.0f} us (budget {hop_dt_ms*1000:.0f} us) | Train step: {train_ms:.1f} ms (+{args.train_sleep*1000:.0f}ms sleep)",
        flush=True,
    )

    replay = ContiguousTimelineReplayRing(capacity=16384, act_cap=12288, idl_cap=4096, device=device)
    raw_float_q = deque(maxlen=256)
    lsl_meta = {"is_int32": False, "connected": False, "rx_samples": 0, "sps": init_fs, "last_rx_t": 0.0}
    in_q = deque(maxlen=32)
    out_q = deque(maxlen=24)
    stop_evt = threading.Event()
    wake_evt = threading.Event()

    if is_lsl:
        start_lsl_eeg_thread(raw_float_q, lsl_meta, stop_evt)

    state = {
        "learn_scale": 0.0 if args.eval_only else 1.0,
        "saved_scale": 1.0,
        "out_enabled": True,
        "auto_lead": bool(args.auto_lead),
        "null_shuffle": False,
        "sim_speed": float(args.sim_speed),
        "staged_ready": False,
        "mic_monitor": float(args.mic_monitor),
        "motor_lead_ms": float(args.motor_lead_ms),
        "delay_hops": init_dh,
        "steps": 0,
        "hops": 0,
        "hops_hz": 93.75,
        "xruns": 0,
        "hw_mtime": 0.0,
        "out_cb_hits": 0,
        "in_cb_hits": 0,
    }

    def trainer_worker():
        local_steps = 0
        while not stop_evt.is_set():
            try:
                l_scale = float(state["learn_scale"])
                dh = int(state["delay_hops"])
                if l_scale <= 0.001 or replay.act_count < 32:
                    time.sleep(0.020)
                    continue

                for pg in optimizer.param_groups:
                    pg["lr"] = args.lr * l_scale

                with torch.cuda.stream(train_stream):
                    batch = replay.sample(args.batch_size, delay_hops=dh)
                    if batch is None:
                        time.sleep(0.020)
                        continue
                    loss_det = train_talker_batch_gpu(
                        net_train, f_train, aud_enc, aud_proj, B_64xBINS, optimizer, train_params, batch
                    )
                    with torch.no_grad():
                        ws.gpu_loss_ema.lerp_(loss_det, 0.10 if local_steps > 0 else 1.0)
                    local_steps += 1
                    state["steps"] = local_steps

                    if (local_steps & 3) == 0 and (not state["staged_ready"]):
                        with torch.no_grad():
                            for p_st, p_tr in zip(staged_params, net_train.parameters()):
                                p_st.copy_(p_tr.data)
                            staged_vsa_keys.copy_(net_train.vsa_keys_64x128)
                            staged_vsa_atoms.copy_(net_train.vsa_atoms_64x96)
                        train_stream.synchronize()
                        state["staged_ready"] = True
                    else:
                        train_stream.synchronize()

                if args.train_sleep > 0.0:
                    time.sleep(args.train_sleep)
            except Exception:
                traceback.print_exc()
                time.sleep(0.1)

    def audio_worker():
        sim_eeg_acc = 0.0
        while not stop_evt.is_set():
            try:
                if len(out_q) >= 16:
                    wake_evt.wait(0.002)
                    wake_evt.clear()
                    continue

                with torch.cuda.stream(work_stream), torch.no_grad():
                    if state["staged_ready"]:
                        for p_inf, p_st in zip(net_infer.parameters(), staged_params):
                            p_inf.data.copy_(p_st)
                        net_infer.vsa_keys_64x128.copy_(staged_vsa_keys)
                        net_infer.vsa_atoms_64x96.copy_(staged_vsa_atoms)
                        state["staged_ready"] = False

                    got_mic = False
                    if is_sim_eeg:
                        sim_eeg_acc += (core.eeg_fs * args.hop_size) / float(args.audio_fs)
                        while sim_eeg_acc >= 1.0:
                            sim_eeg_acc -= 1.0
                            g_sim_eeg.replay()
                        g_sim_mic.replay()
                        wm_ok = True
                        got_mic = True
                    else:
                        if abs(float(lsl_meta["sps"]) - core.eeg_fs) > 1.0:
                            core.set_eeg_fs(float(lsl_meta["sps"]))
                        scale_in_gpu.fill_(core.uv_scale if lsl_meta["is_int32"] else 1.0)
                        while len(raw_float_q) > 48:
                            raw_float_q.popleft()
                        max_pull = 8 if core.eeg_fs > 350.0 else 4
                        pulled = 0
                        while pulled < max_pull and raw_float_q:
                            host_eeg_np[:] = raw_float_q.popleft()
                            sx_raw.copy_(host_eeg_pin, non_blocking=True)
                            g_wm.replay()
                            pulled += 1

                        wm_ok = bool(lsl_meta["connected"] and (time.perf_counter() - lsl_meta["last_rx_t"]) < 1.0)
                        ws.static_wm_ok.fill_(1.0 if wm_ok else 0.0)

                        if args.stereo_demo:
                            if wm_ok:
                                g_sim_mic.replay()
                                got_mic = True
                            else:
                                ws.static_mic_hop.zero_()
                        else:
                            while len(in_q) > 4:
                                in_q.popleft()
                            if in_q:
                                ws.static_mic_hop.copy_(torch.from_numpy(in_q.popleft()), non_blocking=True)
                                got_mic = True
                            else:
                                ws.static_mic_hop.zero_()

                    g_hop.replay()
                    ws.host_out_pin.copy_(ws.static_out_stereo, non_blocking=True)
                    ws.host_pu_pin.copy_(ws.gpu_pu_4, non_blocking=True)

                    state["hops"] += 1
                    if state["auto_lead"] and (state["hops"] & 63) == 0:
                        pk_val = float(ws.lag_curve_65.amax().item())
                        if pk_val > 0.30:
                            pk_idx = int(torch.argmax(ws.lag_curve_65).item())
                            meas_ms = (32 - pk_idx) * hop_dt_ms
                            new_ms = 0.94 * float(state["motor_lead_ms"]) + 0.06 * meas_ms
                            state["motor_lead_ms"] = max(-320.0, min(320.0, new_ms))
                            state["delay_hops"] = int(round(state["motor_lead_ms"] / hop_dt_ms))
                            ws.delay_hops_gpu.fill_(state["delay_hops"])

                    if (state["hops"] & 1) == 0 and (vram_bus is not None):
                        ws.gpu_vis_meta_16[3].copy_(ws.gpu_stats_9[4])
                        ws.gpu_vis_meta_16[7].fill_(float(state["motor_lead_ms"]))
                        ws.gpu_vis_meta_16[8].fill_(float(state["learn_scale"]))
                        ws.gpu_vis_meta_16[10].fill_(float(state["steps"]))
                        ws.gpu_vis_meta_16[11].fill_(float(replay.act_count))
                        ws.gpu_vis_meta_16[12].fill_(float(state["xruns"]))
                        ws.gpu_vis_meta_16[13].fill_(float(core.eeg_fs))
                        ws.gpu_vis_meta_16[14].fill_(1.0 if wm_ok else 0.0)
                        ws.gpu_vis_meta_16[15].fill_(float(state["hops_hz"]))
                        ws.gpu_tex_128x128[103, 0:16].copy_(ws.gpu_vis_meta_16)
                        vram_bus.tex_128x128.copy_(ws.gpu_tex_128x128, non_blocking=True)

                    if (state["hops"] & 3) == 0:
                        vm = ws.corr_ring_mic - ws.corr_ring_mic.mean()
                        vo = ws.corr_ring_out - ws.corr_ring_out.mean()
                        r_live = (vm * vo).sum() * torch.rsqrt(vm.pow(2).sum() * vo.pow(2).sum() + 1e-8)

                        ws.gpu_stats_9[0].copy_(ws.gpu_loss_ema)
                        ws.gpu_stats_9[1].copy_(ws.static_mic_rms)
                        ws.gpu_stats_9[2].copy_(ws.static_out_rms)
                        ws.gpu_stats_9[3].copy_(sim_wm.cur_code.to(torch.float32) if use_virtual_mic else torch.zeros_like(ws.gpu_loss_ema))
                        ws.gpu_stats_9[4].copy_(r_live)
                        ws.gpu_stats_9[5].copy_(ws.sym_acc_6.mean())
                        ws.gpu_stats_9[6].copy_(core.r_wm_brain)
                        ws.gpu_stats_9[7].copy_(ws.gpu_vis_meta_16[5])
                        ws.gpu_stats_9[8].copy_(ws.gpu_vis_meta_16[6])
                        ws.host_stats_pin.copy_(ws.gpu_stats_9, non_blocking=True)

                    work_stream.synchronize()
                    out_q.append(ws.host_out_pin.numpy().copy())

                    if wm_ok and got_mic and state["learn_scale"] > 0.001:
                        pu = ws.host_pu_pin.tolist()
                        pu_cls = 1 if pu[0] > 0.5 else (0 if pu[2] > 0.5 else 2)
                        replay.push(ws.static_d, ws.static_ref, ws.static_lam, ws.static_clk, ws.static_t_mag, ws.static_t_dpre, ws.static_t_dpim, pu_cls)
            except Exception:
                traceback.print_exc()
                time.sleep(0.05)

    threading.Thread(target=trainer_worker, daemon=True).start()
    threading.Thread(target=audio_worker, daemon=True).start()

    t_w = time.perf_counter()
    while len(out_q) < 12 and (time.perf_counter() - t_w) < 1.5:
        time.sleep(0.002)

    out_carry = np.zeros((args.hop_size, 2), dtype=np.float32)
    carry_len = 0
    in_ring = np.zeros(args.hop_size * 16, dtype=np.float32)
    in_len = 0

    def out_callback(outdata, frames, time_info, status):
        nonlocal carry_len
        state["out_cb_hits"] += 1
        need, filled = outdata.shape[0], 0
        if carry_len > 0:
            take = min(need, carry_len)
            outdata[:take] = out_carry[:take]
            if take < carry_len:
                out_carry[: carry_len - take] = out_carry[take:carry_len]
            carry_len -= take
            filled += take
        while filled < need and out_q:
            blk = out_q.popleft()
            take = min(need - filled, blk.shape[0])
            outdata[filled : filled + take] = blk[:take]
            if take < blk.shape[0]:
                rem = blk.shape[0] - take
                out_carry[:rem] = blk[take:]
                carry_len = rem
            filled += take
        if filled < need:
            outdata[filled:] = 0.0
            state["xruns"] += 1
        wake_evt.set()

    def in_callback(indata, frames, time_info, status):
        nonlocal in_len
        state["in_cb_hits"] += 1
        n_in = indata.shape[0]
        if in_len + n_in <= in_ring.shape[0]:
            in_ring[in_len : in_len + n_in] = indata[:, 0]
            in_len += n_in
        while in_len >= args.hop_size:
            in_q.append(in_ring[: args.hop_size].copy())
            in_ring[: in_len - args.hop_size] = in_ring[args.hop_size : in_len]
            in_len -= args.hop_size

    def _start_blocking_out():
        print(f"⚡ [AUDIO SELF-HEAL] Output switching to blocking write ({out_name})", flush=True)
        def _writer():
            try:
                with sd.OutputStream(samplerate=args.audio_fs, device=out_dev, channels=2, dtype="float32", latency="low") as ostream:
                    zeros = np.zeros((args.hop_size, 2), dtype=np.float32)
                    while not stop_evt.is_set():
                        blk = out_q.popleft() if out_q else zeros
                        wake_evt.set()
                        ostream.write(blk)
            except Exception as e:
                print(f"⚠️ [OUT ERROR]: {e}", flush=True)
        threading.Thread(target=_writer, daemon=True).start()

    def _start_blocking_in():
        print(f"⚡ [MIC SELF-HEAL] Mic switching to blocking read ({in_name})", flush=True)
        def _reader():
            for ch in (1, 2):
                try:
                    with sd.InputStream(samplerate=args.audio_fs, device=in_dev, blocksize=args.hop_size, channels=ch, dtype="float32") as istream:
                        while not stop_evt.is_set():
                            data, _ = istream.read(args.hop_size)
                            in_q.append(data[:, 0].copy())
                    return
                except Exception as e:
                    if ch == 2:
                        print(f"⚠️ [MIC ERROR]: {e}", flush=True)
        threading.Thread(target=_reader, daemon=True).start()

    def _sync_hw():
        if not is_lsl or not os.path.exists(HW_STATE_FILE):
            return
        try:
            mt = os.path.getmtime(HW_STATE_FILE)
            if mt != state["hw_mtime"]:
                state["hw_mtime"] = mt
                with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                    d = json.load(f)
                g, sps = float(d.get("gain", core.gain_pga)), float(d.get("sps", core.eeg_fs))
                if abs(g - core.gain_pga) > 0.1:
                    core.set_gain_pga(g)
                if abs(sps - core.eeg_fs) > 1.0:
                    core.set_eeg_fs(sps)
        except Exception:
            pass

    old_tty = None
    try:
        import termios, tty
        if sys.stdin.isatty():
            old_tty = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
    except Exception:
        old_tty = None

    mode_banner = f"SIM-EEG(Lag={args.sim_eeg_lag_ms:.0f}ms SNR={args.sim_eeg_snr:.1f} Hum={args.sim_eeg_hum:.0f}uV)" if is_sim_eeg else "LSL"
    print(
        f"🧠  [THOUSAND BRAINS TBT 2.0 + WM 2.0 + VSA ({n_params:.2f}M BF16) | {mode_banner} | Fs={core.eeg_fs:.0f}SPS | Lead={state['motor_lead_ms']:+.0f}ms]\n"
        f"   Keys: [t] Freeze | [n] Null-Shuffle | [f/F] Sim Speed | [g/G] Lead -/+20ms | [l] Auto-Lead | [m/M] R-Vol | [o] Out | [r] Reset | [s] Save",
        flush=True,
    )

    out_stream = None
    in_stream = None
    try:
        try:
            out_stream = sd.OutputStream(
                samplerate=args.audio_fs, blocksize=args.hop_size, device=out_dev,
                channels=2, dtype="float32", latency="low", callback=out_callback,
            )
            out_stream.start()
        except Exception as e:
            print(f"⚠️ [OUT CB INIT]: {e}", flush=True)
            out_stream = None

        need_real_mic = (not use_virtual_mic) and (not args.eval_only)
        if need_real_mic:
            for ch in (1, 2):
                try:
                    in_stream = sd.InputStream(
                        samplerate=args.audio_fs, blocksize=args.hop_size, device=in_dev,
                        channels=ch, dtype="float32", latency="low", callback=in_callback,
                    )
                    in_stream.start()
                    break
                except Exception:
                    in_stream = None

        time.sleep(0.45)
        if state["out_cb_hits"] == 0:
            if out_stream is not None:
                try: out_stream.stop(); out_stream.close()
                except Exception: pass
                out_stream = None
            _start_blocking_out()

        if need_real_mic and state["in_cb_hits"] == 0:
            if in_stream is not None:
                try: in_stream.stop(); in_stream.close()
                except Exception: pass
                in_stream = None
            _start_blocking_in()

        last_hops, last_t = 0, time.perf_counter()
        while True:
            time.sleep(0.4)
            _sync_hw()
            if old_tty is not None:
                while select.select([sys.stdin], [], [], 0.0)[0]:
                    ch = sys.stdin.read(1)
                    if ch in ("o", "O"):
                        state["out_enabled"] = not state["out_enabled"]
                        ws.synth_vol_gpu.fill_(float(args.synth_vol) if state["out_enabled"] else 0.0)
                    elif ch in ("r", "R"):
                        replay.clear(); ws.gpu_loss_ema.zero_()
                        print("\n🧹 Contiguous replay buffer cleared!", flush=True)
                    elif ch in ("t", "T"):
                        if state["learn_scale"] > 0.001:
                            state["saved_scale"] = state["learn_scale"]; state["learn_scale"] = 0.0
                        else:
                            state["learn_scale"] = max(0.1, state["saved_scale"])
                    elif ch in ("n", "N"):
                        state["null_shuffle"] = not state["null_shuffle"]
                        ws.null_shuffle_gpu.fill_(1.0 if state["null_shuffle"] else 0.0)
                        print(f"\n🧪 [ANTI-FAKE NULL SHUFFLE]: {'ON' if state['null_shuffle'] else 'OFF'}", flush=True)
                    elif ch == "f" and sim_wm is not None:
                        state["sim_speed"] = max(0.25, round(state["sim_speed"] / 1.5, 2))
                        sim_wm.sim_speed_gpu.fill_(state["sim_speed"])
                    elif ch == "F" and sim_wm is not None:
                        state["sim_speed"] = min(10.0, round(state["sim_speed"] * 1.5, 2))
                        sim_wm.sim_speed_gpu.fill_(state["sim_speed"])
                    elif ch in ("[", "-"):
                        state["learn_scale"] = max(0.0, round(state["learn_scale"] - 0.10, 2))
                    elif ch in ("]", "+", "="):
                        state["learn_scale"] = min(1.0, round(state["learn_scale"] + 0.10, 2))
                    elif ch in ("l", "L"):
                        state["auto_lead"] = not state["auto_lead"]
                    elif ch == "g":
                        state["auto_lead"] = False
                        state["motor_lead_ms"] = max(-350.0, state["motor_lead_ms"] - 20.0)
                        state["delay_hops"] = int(round(state["motor_lead_ms"] / hop_dt_ms))
                        ws.delay_hops_gpu.fill_(state["delay_hops"])
                    elif ch == "G":
                        state["auto_lead"] = False
                        state["motor_lead_ms"] = min(350.0, state["motor_lead_ms"] + 20.0)
                        state["delay_hops"] = int(round(state["motor_lead_ms"] / hop_dt_ms))
                        ws.delay_hops_gpu.fill_(state["delay_hops"])
                    elif ch == "m":
                        state["mic_monitor"] = max(0.0, state["mic_monitor"] - 0.05)
                        ws.mic_mon_gpu.fill_(state["mic_monitor"])
                    elif ch == "M":
                        state["mic_monitor"] = min(1.0, state["mic_monitor"] + 0.05)
                        ws.mic_mon_gpu.fill_(state["mic_monitor"])
                    elif ch in ("s", "S"):
                        torch.save(net_infer.state_dict(), args.ckpt)
                        print(f"\n💾 Saved session to {args.ckpt}", flush=True)

            now = time.perf_counter()
            hops_hz = (state["hops"] - last_hops) / max(0.05, now - last_t)
            state["hops_hz"] = hops_hz
            last_hops, last_t = state["hops"], now
            st = ws.host_stats_pin.tolist()
            pu = ws.host_pu_pin.tolist()

            pu_tag = "OVERT " if pu[0] > 0.5 else ("COVERT" if pu[1] > 0.5 else "IDLE  ")
            sim_tag = f"({SimWM7BandGPU.LABELS[int(round(st[3])) % 6]})" if use_virtual_mic else ""
            spd_tag = f" {state['sim_speed']:.1f}x" if is_sim_eeg else ""
            if is_sim_eeg:
                src_tag = f"SIM-EEG:{core.eeg_fs:.0f}Hz{spd_tag}"
            else:
                src_tag = f"LSL:{core.eeg_fs:.0f}Hz" if lsl_meta["connected"] else "WAIT_LSL"
            itr_bps = compute_wolpaw_itr_bps(st[5], 6, 2.5 * state["sim_speed"]) if use_virtual_mic else 0.0
            null_tag = " [NULL!]" if state["null_shuffle"] else ""
            rms_lbl = f"L={st[2]:.3f} R={st[1]:.3f}" if (args.stereo_demo or is_sim_eeg) else f"Mic={st[1]:.3f} Net={st[2]:.3f}"
            print(
                f"[{src_tag}] {pu_tag}(p={pu[3]:.2f}) {sim_tag:3s} | {rms_lbl} | r={st[4]:+.2f} Pk={st[7]:+.0f}ms({st[8]:+.2f}) ITR={itr_bps:4.2f}bps | "
                f"Lead={state['motor_lead_ms']:+.0f}ms | R_WM={st[6]:.1f} | St={state['steps']:4d} A={replay.act_count:4d}/I={replay.idl_count:4d} Xr={state['xruns']} Loss={st[0]:.3f}{null_tag}",
                flush=True,
            )
    except KeyboardInterrupt:
        if (not args.eval_only) and state["steps"] > 0:
            torch.save(net_infer.state_dict(), args.ckpt)
            print(f"\n💾 Session auto-saved to {args.ckpt}.")
        else:
            print("\n🛑 Playback stopped.")
    finally:
        for s in (out_stream, in_stream):
            if s is not None:
                try: s.stop(); s.close()
                except Exception: pass
        if old_tty is not None:
            try:
                import termios
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
            except Exception: pass
        stop_evt.set()
        wake_evt.set()


if __name__ == "__main__":
    main()

```

# neuro_talker_models.py
```neuro_talker_models.py
#!/usr/bin/env python3
"""
neuro_talker_models.py — Thousand Brains (TBT 2.0) Cortical Column Readout + VSA Associative Item Memory
+ Phase-Coherent 96-Atom Dictionary & 0-24 kHz RawSTFT Codec.
- Reads the Hawkins L3 Object Trace, Miller WM 2.0 Gate, 89.5 Hz Co-Ripple Gate, and Chen/Yang Orthogonal Rank Subspaces.
- Combines an analytical VSA Associative Item Memory (learns in 1-2 passes without gradient lag!) with a compact neural residual.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_wm_geometry import NUM_CHANNELS, NUM_PAIRS

TWO_PI = 2.0 * math.pi
N_FFT = 2048
HOP_DEFAULT = 512
N_BINS = N_FFT // 2 + 1  # 1025 bins
VEL_LAG = 3              # ~32 ms velocity
MID_LAG = 9              # ~96 ms syllable horizon
SLOW_LAG = 18            # ~192 ms rehearsal horizon


def build_64band_projection(audio_fs: int = 48000) -> torch.Tensor:
    freqs = torch.fft.rfftfreq(N_FFT, d=1.0 / float(audio_fs))
    edges = torch.logspace(math.log10(45.0), math.log10(float(audio_fs) * 0.49), 65)
    B = torch.zeros(64, N_BINS, dtype=torch.float32)
    for k in range(64):
        mask = (freqs >= edges[k]) & (freqs < edges[k + 1])
        if mask.any():
            B[k, mask] = 1.0 / float(mask.sum().item())
        else:
            nearest = torch.argmin((freqs - 0.5 * (edges[k] + edges[k + 1])).abs())
            B[k, nearest] = 1.0
    return B


def compute_wolpaw_itr_bps(acc: float, n_classes: int, sym_rate_hz: float) -> float:
    p = max(1.0 / n_classes, min(0.9999, float(acc)))
    bits_per_sym = math.log2(n_classes) + p * math.log2(p) + (1.0 - p) * math.log2((1.0 - p) / (n_classes - 1.0))
    return max(0.0, bits_per_sym * sym_rate_hz)


class AudioAtomEncoder(nn.Module):
    def __init__(self, n_atoms: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_BINS, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, n_atoms),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.constant_(self.net[-1].bias, -3.5)

    def forward(self, mag_BxBINS: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(torch.log1p(mag_BxBINS * 16.0)))


class ThousandBrainsWMNet(nn.Module):
    """
    Lightweight, fast-converging Cortical Column Decoder (~0.45M params + VSA Associative Item Memory):
    - Input tokens are structured directly as Cortical Column layers:
      1) Superficial L2/3 FastG + 89.5 Hz Co-Ripples + HighG
      2) Deep L5/L6 Alpha/Beta Inhibitory Gate + Theta/Delta Reference Clocks
      3) Hawkins L3 Pooled Object Trace + Chen/Yang Orthogonal Rank Subspaces (Sensory, Rank-1, Rank-2, Rank-3)
    - Includes a fast analytical VSA Associative Memory bank (`vsa_keys_64x128`, `vsa_atoms_64x96`) updated
      directly on GPU during training so new brain-sound bindings lock in within seconds!
    """

    def __init__(self, U_120x120: torch.Tensor):
        super().__init__()
        self.register_buffer("U_120x120", U_120x120.clone().contiguous())
        self.n_atoms = 96
        self.n_vsa_slots = 64

        # Structured cortical column projection into 128-D VSA hypervector space
        # Input per sample:
        #   d_7x120 (840) + dd_7x120 (840) + dmid_4x120 (480: L3 + 3 Rank subspaces)
        #   + dslow_7x120 (840) + Hodge(L3 + FastG + Ripple = 360) + ref_7x16 (112) + G_7x7 (49) + clk_8 (8) = 3529
        self.col_encoder = nn.Sequential(
            nn.LayerNorm(3529),
            nn.Linear(3529, 256),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
        )
        self.pred_top = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.wm_embed = nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64))

        # Fast VSA Associative Item Memory (64 slots in S^127 -> 96 acoustic atoms)
        self.register_buffer("vsa_keys_64x128", F.normalize(torch.randn(self.n_vsa_slots, 128), p=2, dim=-1))
        self.register_buffer("vsa_atoms_64x96", torch.zeros(self.n_vsa_slots, self.n_atoms))
        self.register_buffer("vsa_ptr", torch.tensor(0, dtype=torch.long))

        self.atom_head = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, self.n_atoms))
        self.spec_dict = nn.Parameter(torch.full((self.n_atoms, N_BINS), -4.5))
        self.spec_dpre = nn.Parameter(torch.ones((self.n_atoms, N_BINS)))
        self.spec_dpim = nn.Parameter(torch.zeros((self.n_atoms, N_BINS)))

        self.mag_resid = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, N_BINS))
        self.phase_head = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, N_BINS * 2))

        nn.init.normal_(self.atom_head[-1].weight, std=0.01)
        nn.init.constant_(self.atom_head[-1].bias, -3.5)
        nn.init.normal_(self.mag_resid[-1].weight, std=0.002)
        nn.init.constant_(self.mag_resid[-1].bias, -9.0)
        nn.init.normal_(self.phase_head[-1].weight, std=0.002)
        nn.init.zeros_(self.phase_head[-1].bias)

    @torch.no_grad()
    def update_vsa_item_memory(self, h_col_Bx128: torch.Tensor, target_atoms_Bx96: torch.Tensor):
        """Instant analytical VSA Item Memory update (1-shot associative binding without gradient lag!)."""
        k_unit = F.normalize(h_col_Bx128.detach().float(), p=2, dim=-1)
        a_det = target_atoms_Bx96.detach().float()
        sim = torch.matmul(k_unit, self.vsa_keys_64x128.T)  # [B, 64]
        best_sim, best_idx = sim.max(dim=1)
        for b in range(k_unit.shape[0]):
            if float(best_sim[b].item()) > 0.72:
                 slot = int(best_idx[b].item())
                 self.vsa_keys_64x128[slot].copy_(F.normalize(self.vsa_keys_64x128[slot].lerp(k_unit[b], 0.25), p=2, dim=-1))
                 self.vsa_atoms_64x96[slot].lerp_(a_det[b], 0.30)
            else:
                 slot = int(self.vsa_ptr.item())
                 self.vsa_ptr.copy_((self.vsa_ptr + 1) % self.n_vsa_slots)
                 self.vsa_keys_64x128[slot].copy_(k_unit[b])
                 self.vsa_atoms_64x96[slot].copy_(a_det[b])

    def decode_atoms_to_stft(self, atoms_BxK: torch.Tensor, h_col_Bx128: torch.Tensor | None = None, detach_dict: bool = False):
        dict_m = F.softplus(self.spec_dict.float())
        d_re = self.spec_dpre.float()
        d_im = self.spec_dpim.float()
        inv_d = torch.rsqrt(d_re * d_re + d_im * d_im + 1e-8)
        d_re, d_im = d_re * inv_d, d_im * inv_d

        if detach_dict:
            dict_m, d_re, d_im = dict_m.detach(), d_re.detach(), d_im.detach()

        mag = torch.matmul(atoms_BxK, dict_m)
        p_re = torch.matmul(atoms_BxK, dict_m * d_re)
        p_im = torch.matmul(atoms_BxK, dict_m * d_im)

        if h_col_Bx128 is not None:
            mag = mag + F.softplus(self.mag_resid(h_col_Bx128).float()) * 0.12
            ph_res = self.phase_head(h_col_Bx128).float()
            p_re = p_re + 0.08 * mag * ph_res[:, :N_BINS]
            p_im = p_im + 0.08 * mag * ph_res[:, N_BINS:]

        inv_p = torch.rsqrt(p_re * p_re + p_im * p_im + 1e-12)
        return mag, p_re * inv_p, p_im * inv_p

    def forward(
        self,
        d_Bx7x120: torch.Tensor,
        dd_Bx7x120: torch.Tensor,
        dmid_Bx7x120: torch.Tensor,
        dslow_Bx7x120: torch.Tensor,
        ref_Bx7x16: torch.Tensor,
        lam_Bx2x120: torch.Tensor,
        clk_Bx8: torch.Tensor,
    ):
        B = d_Bx7x120.shape[0]
        # Hodge full-120 projections of L3/FastG/Ripple + Laminar streams
        h_fastg = F.linear(d_Bx7x120[:, 4, :], self.U_120x120)
        h_rip = F.linear(d_Bx7x120[:, 5, :], self.U_120x120)
        h_l3 = F.linear(lam_Bx2x120[:, 0, :], self.U_120x120)

        u_b = F.normalize(d_Bx7x120.float(), p=2, dim=-1).to(d_Bx7x120.dtype)
        g_7 = torch.bmm(u_b, u_b.transpose(1, 2)).reshape(B, 49)

        # Combine L3 + Chen/Yang rotational horizons (dmid[:, :4, :]) + multi-band pure-phase state
        feat_3529 = torch.cat([
            d_Bx7x120.reshape(B, 840),
            dd_Bx7x120.reshape(B, 840),
            dmid_Bx7x120[:, :4, :].reshape(B, 480),
            dslow_Bx7x120.reshape(B, 840),
            h_l3, h_fastg, h_rip,
            ref_Bx7x16.reshape(B, 112),
            g_7,
            clk_Bx8,
        ], dim=-1)

        h_col = self.col_encoder(feat_3529)
        pred_h = self.pred_top(h_col)
        err_h = h_col - pred_h
        h_refined = h_col + 0.30 * err_h
        pred_loss = F.mse_loss(pred_h.float(), h_col.detach().float())

        z_wm = F.normalize(self.wm_embed(h_refined).float(), p=2, dim=-1)

        # Blend parametric neural atom head + fast VSA Associative Item Memory cleanup!
        atoms_net = F.softplus(self.atom_head(h_refined).float())
        k_unit = F.normalize(h_refined.float(), p=2, dim=-1)
        vsa_weights = F.softmax(torch.matmul(k_unit, self.vsa_keys_64x128.T) * 14.0, dim=-1)
        atoms_vsa = torch.matmul(vsa_weights, self.vsa_atoms_64x96)
        atoms = 0.65 * atoms_net + 0.35 * atoms_vsa

        mag, dp_re, dp_im = self.decode_atoms_to_stft(atoms, h_col_Bx128=h_refined, detach_dict=self.training)

        layer_norms_6 = torch.stack([
            d_Bx7x120[:, 4, :].float().pow(2).mean(dim=1).sqrt(),
            d_Bx7x120[:, 5, :].float().pow(2).mean(dim=1).sqrt(),
            err_h.float().pow(2).mean(dim=1).sqrt(),
            h_col.float().pow(2).mean(dim=1).sqrt(),
            atoms_vsa.pow(2).mean(dim=1).sqrt(),
            atoms.pow(2).mean(dim=1).sqrt(),
        ], dim=1)
        return mag, dp_re, dp_im, pred_loss, z_wm, layer_norms_6, atoms


# Alias for backward compatibility
CompositionalWMNet = ThousandBrainsWMNet


class RawSTFTCodecGPU(nn.Module):
    def __init__(self, hop_size: int = HOP_DEFAULT, device=None):
        super().__init__()
        self.hop_size = int(hop_size)
        self.device = device or torch.device("cuda:0")
        self.cola_scale = 1.5
        self.fft_norm = float(N_FFT) / 4.0

        self.register_buffer("window", torch.hann_window(N_FFT, periodic=True, device=self.device))
        self.register_buffer("prev_spec_re", torch.ones(N_BINS, device=self.device))
        self.register_buffer("prev_spec_im", torch.zeros(N_BINS, device=self.device))
        self.register_buffer("synth_re", torch.ones(N_BINS, device=self.device))
        self.register_buffer("synth_im", torch.zeros(N_BINS, device=self.device))
        self.register_buffer("ola_buf", torch.zeros(N_FFT, device=self.device))

    @torch.no_grad()
    def analyze_raw(self, frame_N: torch.Tensor):
        centered = torch.fft.fftshift(frame_N * self.window)
        X = torch.fft.rfft(centered)
        re, im = X.real, X.imag
        mag = torch.sqrt(re * re + im * im + 1e-12) * (1.0 / self.fft_norm)

        c_re = re * self.prev_spec_re + im * self.prev_spec_im
        c_im = im * self.prev_spec_re - re * self.prev_spec_im
        inv_c = torch.rsqrt(c_re * c_re + c_im * c_im + 1e-12)
        dp_re = c_re * inv_c
        dp_im = c_im * inv_c

        self.prev_spec_re.copy_(re)
        self.prev_spec_im.copy_(im)
        rms = torch.sqrt((frame_N * frame_N).mean() + 1e-12)
        return mag, dp_re, dp_im, rms

    @torch.no_grad()
    def synthesize_hop_mono(self, mag_B: torch.Tensor, dp_re_B: torch.Tensor, dp_im_B: torch.Tensor, gain_gpu: torch.Tensor) -> torch.Tensor:
        n_re = self.synth_re * dp_re_B - self.synth_im * dp_im_B
        n_im = self.synth_re * dp_im_B + self.synth_im * dp_re_B
        inv = torch.rsqrt(n_re * n_re + n_im * n_im + 1e-12)
        self.synth_re.copy_(n_re * inv)
        self.synth_im.copy_(n_im * inv)

        amp = mag_B * self.fft_norm
        spec_c = torch.complex(self.synth_re * amp, self.synth_im * amp)
        frame_rec = torch.fft.ifftshift(torch.fft.irfft(spec_c, n=N_FFT)) * (self.window / self.cola_scale)

        self.ola_buf.add_(frame_rec)
        out_mono = self.ola_buf[: self.hop_size].clone() * gain_gpu
        rolled = torch.roll(self.ola_buf, shifts=-self.hop_size, dims=0)
        self.ola_buf[:-self.hop_size].copy_(rolled[:-self.hop_size])
        self.ola_buf[-self.hop_size :].zero_()
        return out_mono


class ContiguousTimelineReplayRing:
    def __init__(self, capacity: int = 16384, act_cap: int = 12288, idl_cap: int = 4096, device=None):
        self.cap = int(capacity)
        self.act_cap = int(act_cap)
        self.idl_cap = int(idl_cap)
        self.device = device or torch.device("cuda:0")

        self.total_pushed = 0
        self.act_ptr = 0
        self.act_count = 0
        self.idl_ptr = 0
        self.idl_count = 0

        self.d = torch.zeros((self.cap, 7, NUM_PAIRS), device=self.device, dtype=torch.float16)
        self.ref = torch.zeros((self.cap, 7, NUM_CHANNELS), device=self.device, dtype=torch.float16)
        self.lam = torch.zeros((self.cap, 2, NUM_PAIRS), device=self.device, dtype=torch.float16)
        self.clk = torch.zeros((self.cap, 8), device=self.device, dtype=torch.float16)
        self.mag = torch.zeros((self.cap, N_BINS), device=self.device, dtype=torch.float16)
        self.dpre = torch.zeros((self.cap, N_BINS), device=self.device, dtype=torch.float16)
        self.dpim = torch.zeros((self.cap, N_BINS), device=self.device, dtype=torch.float16)

        self.act_steps = torch.full((self.act_cap,), -1, device=self.device, dtype=torch.long)
        self.idl_steps = torch.full((self.idl_cap,), -1, device=self.device, dtype=torch.long)

    @torch.no_grad()
    def clear(self):
        self.total_pushed = 0
        self.act_ptr = 0
        self.act_count = 0
        self.idl_ptr = 0
        self.idl_count = 0
        self.act_steps.fill_(-1)
        self.idl_steps.fill_(-1)

    @torch.no_grad()
    def push(self, d_7x120, ref_7x16, lam_2x120, clk_8, mag, dpre, dpim, pu_class: int):
        step = self.total_pushed
        i = step % self.cap
        self.d[i].copy_(d_7x120.half())
        self.ref[i].copy_(ref_7x16.half())
        self.lam[i].copy_(lam_2x120.half())
        self.clk[i].copy_(clk_8.half())
        self.mag[i].copy_(mag.half())
        self.dpre[i].copy_(dpre.half())
        self.dpim[i].copy_(dpim.half())

        if pu_class == 1:
            self.act_steps[self.act_ptr] = step
            self.act_ptr = (self.act_ptr + 1) % self.act_cap
            if self.act_count < self.act_cap:
                self.act_count += 1
        elif pu_class == 0:
            self.idl_steps[self.idl_ptr] = step
            self.idl_ptr = (self.idl_ptr + 1) % self.idl_cap
            if self.idl_count < self.idl_cap:
                self.idl_count += 1

        self.total_pushed = step + 1

    @torch.no_grad()
    def sample(self, batch_size: int, delay_hops: int = 0):
        tot = self.total_pushed
        dh = int(delay_hops)
        lo = max(0, tot - self.cap + 1) + SLOW_LAG + 2 + max(0, dh)
        hi = tot - 1 - max(0, -dh)
        if hi <= lo or self.act_count < 16:
            return None

        a_pool = self.act_steps[: self.act_count]
        a_valid = a_pool[(a_pool >= lo) & (a_pool <= hi)]
        if a_valid.numel() < 16:
            return None

        i_pool = self.idl_steps[: self.idl_count]
        i_valid = i_pool[(i_pool >= lo) & (i_pool <= hi)] if self.idl_count > 0 else i_pool[:0]

        if i_valid.numel() >= 8:
            n_idl = max(8, batch_size // 3)
            n_act = batch_size - n_idl
            sa = a_valid.index_select(0, torch.randint(0, a_valid.numel(), (n_act,), device=self.device))
            si = i_valid.index_select(0, torch.randint(0, i_valid.numel(), (n_idl,), device=self.device))
            step_aud = torch.cat([sa, si], dim=0)
            is_act = torch.cat([torch.ones(n_act, device=self.device), torch.zeros(n_idl, device=self.device)], dim=0)
        else:
            step_aud = a_valid.index_select(0, torch.randint(0, a_valid.numel(), (batch_size,), device=self.device))
            is_act = torch.ones(batch_size, device=self.device)

        t_aud = step_aud.remainder(self.cap)
        t_wm = (step_aud - dh).remainder(self.cap)
        t_prev = (step_aud - dh - VEL_LAG).remainder(self.cap)
        t_mid = (step_aud - dh - MID_LAG).remainder(self.cap)
        t_slow = (step_aud - dh - SLOW_LAG).remainder(self.cap)

        d_cur = self.d.index_select(0, t_wm).float()
        dd = d_cur - self.d.index_select(0, t_prev).float()
        d_mid = self.d.index_select(0, t_mid).float()
        d_slow = self.d.index_select(0, t_slow).float()
        return (
            d_cur,
            dd,
            d_mid,
            d_slow,
            self.ref.index_select(0, t_wm).float(),
            self.lam.index_select(0, t_wm).float(),
            self.clk.index_select(0, t_wm).float(),
            self.mag.index_select(0, t_aud).float(),
            self.dpre.index_select(0, t_aud).float(),
            self.dpim.index_select(0, t_aud).float(),
            is_act,
        )

```

# AGENTS.md
```AGENTS.md
# AGENTS.md — Working Memory Architecture, Scientific Invariants & Hard Engineering Rules

> **MANDATORY READ BEFORE TOUCHING ANY CODE.**
> Working Memory (WM) is counter-intuitive to default LLM priors. If you treat WM as a 2D cursor blob, a 4-slot table, an amplitude/power gate, a clinical N-back quiz with timers, or a "Delta=BPM / Gamma=Filter" DJ mapping, **you will break the project**. Every rule below was forged through direct neuroscience research and hardware/audio debugging on `FreeEEG16-alpha2`, `RTX 3060`, and mobile `WebGL2 / AudioWorklet`.

---

## 1. What Working Memory ACTUALLY Is (Core Mental Model)

Working Memory is **NOT** a static vector, **NOT** a 4-slot register, **NOT** a 2D spatial blob, and **NOT** a list of frequency-band powers.
Working Memory is a **universal, scale-free, heterarchical spatiotemporal compositional engine** — analogous to the **continuous composition of strokes → letters → words → sentences → narratives**:

### 1.1. High-Dimensional Conceptual Embeddings vs. 2D Spatial Blobs
- **Do NOT reduce WM to a "2D blob moving across electrodes":** A 2D moving phase blob is only a special case for 2D physical motor control (e.g., a 2D gamepad). In conceptual, linguistic, and musical spaces, a 120-dipole pure-phase pattern $\mathbf{e}(t) \in \mathbb{S}^{119}$ is a **distributed high-dimensional embedding (Sparse Distributed Representation)** that does not "look like a 2D picture".
- **Metric Geometry Is the Only Invariant:** In an embedding space, individual dipole indices have no fixed semantic meaning; **only relative angles and distances matter** ($\cos(\mathbf{e}_a, \mathbf{e}_b) \approx 1 \implies$ similar concepts/sounds; $\cos(\mathbf{e}_a, \mathbf{e}_b) \approx 0 \implies$ orthogonal, independent concepts/streams).
- **Grid-Like Reference Frames in Abstract Spaces (*Hawkins et al., 2025/2026 — TBT 2.0*; *Constantinescu et al., 2016*; *Park et al., 2021*; *Liang et al., 2024*):** Cortical columns use reference frames not only for 3D physical objects, but also to navigate high-dimensional conceptual and compositional spaces.

### 1.2. Neocortical Heterarchy & Bidirectional Predictive Routing (*Hawkins TBT 2.0, 2025/2026*; *Suzuki et al., 2023*; *Miller et al., 2018*; *Bastos et al., 2020*; *Lundqvist & Miller, 2023*)
- **Heterarchy, Not a Rigid Pyramid:** Every cortical level receives parallel sensory/thalamic driving input, generates parallel motor/output commands (L5b), and simultaneously forms Parent $\leftrightarrow$ Child compositional links with adjacent columns. **No object or musical voice is *a priori* higher than another** (a motif can be a child of a phrase, or re-anchored as the parent frame of micro-ornaments).
- **Infinite Compositional Depth on Finite $O(1)$ Hardware (*Hawkins TBT 2.0, Sec. 3.2, Fig. 7B*):** The cortex does not need 100 physical layers to represent a 100-level compositional tree; as few as 2–4 physical columns/modules can traverse arbitrarily deep compositional structures by dynamically shifting parent–child attention and relative pose.
- **Two Opposing Streams (Laminar Predictive Routing):**
  - **Top-Down ($\downarrow$ Feedback, L6a→L6a/L1; Deep Alpha/Beta):** sends **spatiotemporal pattern predictions ("stencils")** in the parent's reference frame, stabilizing maintained patterns and inhibiting predictable inputs.
  - **Bottom-Up ($\uparrow$ Feedforward, L2/3→L4; Superficial Gamma/High-Gamma):** sends **pattern anomalies** ($\mathbf{a}_{\uparrow} = \mathbf{x} - \hat{\mathbf{p}}_{\downarrow}$ — *only* what violated the top-down prediction!).
- **Surgical Local Updates:** When a live anomaly arrives, it modifies **only the specific compositional level and temporal point where the anomaly occurred** — it never wipes or resets the entire WM state on every sample.

### 1.3. Why "4 Items in Theta" Is a Behavioral Chunk Limit, NEVER an Engine Resolution Limit (*Lisman & Jensen, 2013*; *Kamiński et al., 2011*; *Chaieb & Axmacher, 2015*; *Miller et al., 2018*; *Dickey et al., 2022*)
- **Never hardcode 4 slots per Theta!** In *Lisman & Jensen (2013)*, ~4–7 items came from dividing slow 40 Hz gamma into the ~50% excitatory half-cycle of 6 Hz theta (*Han et al., 2026*), while in *Miller et al. (2018)* Cowan's ~4-item limit arises from the synaptic calcium refresh budget (~50–80 ms bursts refreshed within <1 s).
- **Arithmetic & High-Frequency Sub-Structure:** At 90 Hz gamma/ripples on 6 Hz theta, $90 / 6 = 15$ cycles; at `500 SPS` with **105–180 Hz high-gamma** (*Canolty et al., 2006*; *Polanía et al., 2012*), up to 25–30 cycles fit inside one theta period. Within each burst, fine cycle-by-cycle phase lags mediate phase selection, coincidence detection, and sub-object binding (*Dickey et al., 2022*; *Palva et al., 2010*; *Siebenhühner et al., 2016*).
- **Rule:** The WM engine MUST maintain a **high-resolution, continuous causal spatiotemporal stream (64+ continuous FIFO slots)** so it never bottlenecks the brain's fine phase sub-structure or variable $f_\gamma / f_\theta$ ratios.

### 1.4. Pure-Phase Coherence (`ciPLV` & 1-Bit `Sign-ciPLV`) Without Smearing Fast Bursts (*Bruña et al., 2018*; *Makarova et al., 2025*)
- **100% Pure Phase (`P = Z / |Z|`), Zero Amplitude:** All 120 pairwise couplings use volume-conduction-free `ciPLV` (*Bruña et al., 2018*) in either exact `float32` or **1-bit quadrant sign-matrix `ciPLV`** ($\mathbf{S} = (\operatorname{sgn}(\text{Re}) + i\operatorname{sgn}(\text{Im}))/\sqrt{2}$, computing $\mathbf{S}\mathbf{S}^H$ with zero multipliers for FPGA parity).
- **No Long Time-Averaging on Fast Bursts (60–180 Hz):** High-gamma and cortical ripple bursts last only **20–70 ms**. Never smear them with 200+ ms time windows! Use **short constant-cycle windows (3–4 cycles $\approx 15\text{–}25\text{ ms}$)**: zero-lag volume conduction ($\Delta\phi = 0 \implies \sin(\Delta\phi) = 0$) cancels instantaneously on every sample, and projecting across all 120 spatial dipoles provides spatial SNR pooling without sacrificing temporal sharpness.
- **How to Reject Noise & EMG in 100% Pure Phase (Zero Amplitudes!):**
  Because $P = Z/|Z|$ gives unit length even to white noise, naive isotropy metrics (`D_eff` Participation Ratio) get **hacked by white noise and jaw EMG**. Reject noise strictly in pure phase via:
  1. **Temporal Phase-Velocity Consistency** ($\|\text{EMA}(\Delta\mathbf{u})\|^2 / \text{EMA}(\|\Delta\mathbf{u}\|^2)$): coherent WM trajectories have smooth, autocorrelated phase velocities; random phase noise cancels out.
  2. **Pure-Phase Theta-Locking on 105–180 Hz (*Canolty et al., 2006*):** True cortical high-gamma is phase-locked to Theta (`4–8 Hz`), whereas cranial/facial EMG is uncorrelated with Theta phase.

---

## 2. Hard Architectural Boundary: Strict Amodal Separation & Continuous River

```
┌──────────────────────────────────────────────────────────────────────┐
│  LAYER 1: AMODAL WORKING MEMORY ENGINE (ZERO MUSIC / ZERO VIDEO)     │
│  • Human Brain (WMCore)  <── 100% Symmetric ──>  WM Emulator         │
│  • Handles all pure-phase ciPLV, 7 bands (up to 180 Hz @ 500 SPS),   │
│    heterarchical Prediction↓/Anomaly↑, and continuous FIFO flow.     │
│  • Output: ONE unbroken, continuous 64-slot Pure-Phase WM River      │
│    M(t) ∈ R^(64×120) + fast 20-ms transient innovation vector.       │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │  ONLY UNIFIED AMODAL WM EMBEDDING
                                   │  (FORBIDDEN: raw EEG, Delta/Theta/Beta/Gamma!)
┌──────────────────────────────────▼───────────────────────────────────┐
│  LAYER 2: GENERATIVE MODALITY ENGINE (Psytrance / MusicGen / Video)  │
│  • FORBIDDEN to import WMCore, touch EEG, or map EEG frequency bands │
│    to musical/visual parameters ("Delta=BPM", "Gamma=cutoff" = BAN!).│
│  • Reads ONLY the unified amodal WM river M(t) in real time          │
│    via a stable full-spectrum orthonormal Hodge basis + slow         │
│    baseline drift subtraction (tau ≈ 8 s).                           │
└──────────────────────────────────────────────────────────────────────┘
```

- **One Unbroken Flowing River (Never 4 Static Bricks!):** `M(t)` (`[64, 120]`) must flow continuously from `slot 63` (`NOW`) to `slot 0` (`PAST`) as a single diffusion-free spatiotemporal wave. Never partition `M(t)` into 4 disconnected static band rows that sit in place without flowing into each other.

---

## 3. Biologically Grounded Encoding, Symmetry & The Cognitive Distortion Law

### 3.1. Intrinsic Manifold Compatibility & Local Isometry (*Sadtler et al., 2014, Nature*)
- **Why arbitrary mappings fail:** *Sadtler et al. (2014)* proved that on the timescale of a single session, the brain cannot invent arbitrary out-of-manifold correlation patterns, but rapidly learns sensorimotor control when the decoder respects its natural **intrinsic manifold** and maintains **coordinate stability**.
- **Local Isometry (Zero `argmax` Cliffs on Continuous Axes):** Small shifts in the WM embedding must produce smooth, proportional shifts in sound; orthogonal embeddings must produce perceptually orthogonal sounds; returning to the same embedding must always produce the same sound. Never put a spinning Oja matrix (`lr = 0.005 @ 750 Hz`) or fast per-axis AGC (`z_var` with $\tau < 10\text{ s}$) in the live loop — a spinning steering wheel prevents the brain from learning control, and fast AGC blows up 5% capacity and resting noise to 100% output!

### 3.2. Zero Simulator Cheats & Zero Hidden-Target Penalties
- **Fatal Anti-Pattern to Avoid:** Never gate the user's musical richness by `CKA(M_brain, X_simulator_world)`! The human brain is an autonomous creative agent — penalizing it for not matching the simulator's hidden trajectory handcuffs the user (`clean -> 0.1`, muting voices and freezing melodies) while giving the simulator a free pass.
- **True `Human ↔ Simulator` Symmetry:** Both `WMCore` (Brain) and `BlindHeterarchySolver` (Simulator) output the exact same unit-sphere pure-phase river `M(t)` with matched natural scale. Sweeping `eeg_mix` (`0% → 100%`) simply blends the two rivers on $\mathbb{S}^{119}$ via per-slot SLERP (`sblend_norm_preserving`) — **anything the simulator can change in the music, the human brain can change identically**.

### 3.3. Cognitive Distortions ≠ Degraded Audio Quality (No Timers, No Quizzes!)
- **Music Must ALWAYS Be Cohesive, In-Key, Studio-Glued Psytrance:** Never punish low WM with detuned sirens, bitcrushing, or broken rhythm.
- **How Cognitive Biases Naturally Manifest Without Hardcoding or Timers:**
  Because the amodal WM river directly drives the 12-D musical space without fast AGC inflation:
  1. **Low WM Capacity / Fixation (Confirmation Bias):** The user's WM river stays trapped in a low-variance, 1-D repetitive state $\implies$ the synthesizer naturally plays a **clean, punchy, but narrow and repetitive 1-style groove** (one root, one bass pattern, minimal motif, sleeping counter-voices).
  2. **Tunnel Vision / Short Timescale ($\tau$):** Slow macro horizons of the WM river collapse $\implies$ **flat 1-bar loop** without breakdowns, pad swells, or 16/32-bar hypermeasure evolution.
  3. **High Heterarchical WM (Overcoming Biases):** As the user (or simulator at high `SimCap`) sustains multiple orthogonal trajectories across both fast and slow horizons of the WM river, the music **organically unfolds across the entire Psytrance universe**: morphing tempo (`112–170 BPM` across Psybient, Progressive, Goa, Forest, Hi-Tech), opening lush breakdown pads and slamming back into drops, switching across 4 bassline grids (Rolling 16th, Offbeat, Tribal Gallop, Syncopated), shifting root keys & 5 exotic scales (`Hijaz`, `Phrygian Dark`, `Hungarian Minor`, `Hirajoshi`, `Dorian`) **in lockstep across all instruments**, and awakening 3-way antiphonal Forest call-and-response in tempo-synced dotted-8th stereo dub space!

---

## 4. Platform, GPU, Audio & Visualizer Hard Rules

1. **100% GPU-Locked Compile-First Startup (`neuro_pedal_gpu.py`):**
   - Strictly require `cuda:0` (abort if no CUDA GPU; zero CPU fallback branches!).
   - Synchronously compile Triton (`torch.compile(..., fullgraph=True, options={"triton.cudagraphs": False, "max_autotune": False})`) + capture `torch.cuda.CUDAGraph`s + benchmark 100 GPU replays **before** starting LSL, PortAudio, or console status output.
   - **NEVER put `torch.linalg.qr` (cuSOLVER) inside a `CUDAGraph` or `torch.compile` block** (causes a 1–2 minute startup hang!).
   - **ALL live control parameters (`wet_mix_gpu`, `eeg_mix_gpu`, `sim_capacity_gpu`, `c_floor_gpu`, `sign_matrix_gpu`, `high_gamma_active_gpu`) MUST be GPU `register_buffer`s**, never Python `float`s (which bake as constants inside `CUDAGraph`).
2. **Linux PipeWire Self-Healing Audio (`_blocking_writer_fallback`):**
   - On Linux PipeWire, PortAudio callback streams (`callback=cb_out`) frequently stall with `drained == 0`, freezing `_gpu_worker` after filling `out_audio_q` (~1 second). Always keep the automatic 0.35 s self-healing fallback to direct `b_stream.write()` with pre-allocated NumPy ring buffers (no `np.concatenate` in audio callbacks).
3. **Zero-Jitter 60 FPS GPU Visualizer (`neuro_vis_gl.py`, `neuro_vis_debug.py`, `neuro_wm_visualizer.py`):**
   - Keep the visualizer modular (split into GL bridge/packer, debug scope, and window/dock).
   - When downsampling `M_agent_64x120` (`[64, 120]`) to the VRAM bus `wm_field_5x5x32x120[1, 3]` (`[32, 120]`), **always use 2-slot averaging `view(32, 2, 120).mean(dim=1)`**, never `[0::2]` striding (which strobes between odd and even slots on every 1-slot FIFO shift!).
   - **Never use `torch.argmax(diff_32)` to place the cursor on a flowing FIFO river** (causes the white cursor bar, Bezier arc, and mandala to teleport randomly across columns every frame!). Anchor `NOW` at the river head (`slot 31`) and smooth `p0, p1, p2, sparse_120` at 60 FPS.
4. **Mobile WebGL2 & Zero-GC AudioWorklet (`neuro_pedal_web`):**
   - Pack all dipole/trail arrays into a single `GL_R32F` texture sampled via `texelFetch` (`NEAREST`), keeping fragment uniforms $\le 5$ (below the 224 uniform limit on mobile Adreno/Mali GPUs) and always check `gl.LINK_STATUS`.
   - Zero heap allocations (`new Float32Array`, `slice`, uncached `subarray`) inside `AudioWorkletProcessor.process()`.
   - Ensure `.github/workflows/build-android.yml` copies all ES modules (`wm_core.js`, `wm_emulator.js`, `noise_basis.js`, `worklet.js`, `visualizer.js`, `app.js`, `index.html`) into `www/`.
5. **Full-Spectrum Hodge Basis Coverage (`U_120x120`):**
   - Any WM projection or emulator basis MUST span both low-order Gradient modes (`U[0..14]`) and higher-order Curl/vortex modes (`U[15..119]`) so that `SpectralStochasticBasis` (`P_32x120` sampling `U[15..118]`) is never orthogonal/blind to the WM state when `stochastic = 0.0`.


```

# neuro_vis_gl.py
```neuro_vis_gl.py
#!/usr/bin/env python3
"""100% GPU GLSL 330 Core Zero-Copy CUDA-OpenGL PBO Mandala & Smooth Continuous-River VRAM Packer."""

from __future__ import annotations
import ctypes
import math
import torch
import torch.nn.functional as F
from PyQt6.QtGui import QVector2D
from PyQt6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
from PyQt6.QtOpenGLWidgets import QOpenGLWidget

from neuro_vram_bus import HardwareVRAMBus
from neuro_wm_geometry import FREEEEG16_COORDS_X, FREEEEG16_COORDS_Y, NUM_CHANNELS, NUM_PAIRS

GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_RED = 0x1903
GL_R32F = 0x822E
GL_FLOAT = 0x1406
GL_NEAREST = 0x2600
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_CLAMP_TO_EDGE = 0x812F
GL_PIXEL_UNPACK_BUFFER = 0x88EC
GL_STREAM_DRAW = 0x88E0
GL_TRIANGLE_STRIP = 0x0005
GL_COLOR_BUFFER_BIT = 0x00004000
CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD = 2

DATA_W = NUM_PAIRS  # 120
DATA_H = 42
VIS_G = 4
VIS_L = 8


class _TinyCudaGLBridge:
    def __init__(self, ctx):
        self.nbytes = DATA_W * DATA_H * 4
        self.libgl = ctypes.CDLL("libGL.so.1")
        self.glGenBuffers = self._gl(ctx, "glGenBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindBuffer = self._gl(ctx, "glBindBuffer", [ctypes.c_uint, ctypes.c_uint])
        self.glBufferData = self._gl(ctx, "glBufferData", [ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint])
        self.glDeleteBuffers = self._gl(ctx, "glDeleteBuffers", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glGenTextures = self._gl(ctx, "glGenTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindTexture = self._gl(ctx, "glBindTexture", [ctypes.c_uint, ctypes.c_uint])
        self.glTexImage2D = self._gl(ctx, "glTexImage2D", [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
        self.glTexSubImage2D = self._gl(ctx, "glTexSubImage2D", [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p])
        self.glTexParameteri = self._gl(ctx, "glTexParameteri", [ctypes.c_uint, ctypes.c_uint, ctypes.c_int])
        self.glDeleteTextures = self._gl(ctx, "glDeleteTextures", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glActiveTexture = self._gl(ctx, "glActiveTexture", [ctypes.c_uint])
        self.glGenVertexArrays = self._gl(ctx, "glGenVertexArrays", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glBindVertexArray = self._gl(ctx, "glBindVertexArray", [ctypes.c_uint])
        self.glDeleteVertexArrays = self._gl(ctx, "glDeleteVertexArrays", [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        self.glViewport = self._gl(ctx, "glViewport", [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])
        self.glClearColor = self._gl(ctx, "glClearColor", [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float])
        self.glClear = self._gl(ctx, "glClear", [ctypes.c_uint])
        self.glDrawArrays = self._gl(ctx, "glDrawArrays", [ctypes.c_uint, ctypes.c_int, ctypes.c_int])

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.cuGraphicsGLRegisterBuffer = self.libcuda.cuGraphicsGLRegisterBuffer
        self.cuGraphicsGLRegisterBuffer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_uint]
        self.cuGraphicsGLRegisterBuffer.restype = ctypes.c_int
        self.cuGraphicsMapResources = self.libcuda.cuGraphicsMapResources
        self.cuGraphicsMapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsMapResources.restype = ctypes.c_int
        self.cuGraphicsResourceGetMappedPointer = self.libcuda.cuGraphicsResourceGetMappedPointer_v2
        self.cuGraphicsResourceGetMappedPointer.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p]
        self.cuGraphicsResourceGetMappedPointer.restype = ctypes.c_int
        self.cuMemcpyDtoDAsync = self.libcuda.cuMemcpyDtoDAsync_v2
        self.cuMemcpyDtoDAsync.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self.cuMemcpyDtoDAsync.restype = ctypes.c_int
        self.cuGraphicsUnmapResources = self.libcuda.cuGraphicsUnmapResources
        self.cuGraphicsUnmapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsUnmapResources.restype = ctypes.c_int
        self.cuGraphicsUnregisterResource = self.libcuda.cuGraphicsUnregisterResource
        self.cuGraphicsUnregisterResource.argtypes = [ctypes.c_void_p]
        self.cuGraphicsUnregisterResource.restype = ctypes.c_int

        vao = ctypes.c_uint(0)
        self.glGenVertexArrays(1, ctypes.byref(vao))
        self.vao_id = vao.value

        pbo = ctypes.c_uint(0)
        self.glGenBuffers(1, ctypes.byref(pbo))
        self.pbo_id = pbo.value
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glBufferData(GL_PIXEL_UNPACK_BUFFER, self.nbytes, None, GL_STREAM_DRAW)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

        self.cuda_res = ctypes.c_void_p(0)
        err = self.cuGraphicsGLRegisterBuffer(ctypes.byref(self.cuda_res), self.pbo_id, CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD)
        if err != 0:
            raise RuntimeError(f"cuGraphicsGLRegisterBuffer failed (CUDA err {err})")

        tex = ctypes.c_uint(0)
        self.glGenTextures(1, ctypes.byref(tex))
        self.tex_id = tex.value
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        self.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        self.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, DATA_W, DATA_H, 0, GL_RED, GL_FLOAT, None)
        self.glBindTexture(GL_TEXTURE_2D, 0)

        self._dev_ptr = ctypes.c_uint64(0)
        self._mapped_sz = ctypes.c_size_t(0)

    def _gl(self, ctx, name: str, argtypes, restype=None):
        addr = ctx.getProcAddress(name.encode("ascii"))
        fn_addr = int(addr) if addr is not None else 0
        if fn_addr != 0:
            return ctypes.CFUNCTYPE(restype, *argtypes)(fn_addr)
        fn = getattr(self.libgl, name)
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def upload_data_vram_to_texture(self, data_42x120_gpu: torch.Tensor, cuda_stream: torch.cuda.Stream):
        s_handle = ctypes.c_void_p(cuda_stream.cuda_stream)
        self.cuGraphicsMapResources(1, ctypes.byref(self.cuda_res), s_handle)
        self.cuGraphicsResourceGetMappedPointer(ctypes.byref(self._dev_ptr), ctypes.byref(self._mapped_sz), self.cuda_res)
        self.cuMemcpyDtoDAsync(self._dev_ptr, ctypes.c_uint64(data_42x120_gpu.data_ptr()), self.nbytes, s_handle)
        self.cuGraphicsUnmapResources(1, ctypes.byref(self.cuda_res), s_handle)
        cuda_stream.synchronize()

        self.glActiveTexture(GL_TEXTURE0)
        self.glBindTexture(GL_TEXTURE_2D, self.tex_id)
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo_id)
        self.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, DATA_W, DATA_H, GL_RED, GL_FLOAT, ctypes.c_void_p(0))
        self.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

    def release(self):
        if self.cuda_res.value:
            self.cuGraphicsUnregisterResource(self.cuda_res); self.cuda_res = ctypes.c_void_p(0)
        if self.pbo_id:
            p = ctypes.c_uint(self.pbo_id); self.glDeleteBuffers(1, ctypes.byref(p)); self.pbo_id = 0
        if self.tex_id:
            t = ctypes.c_uint(self.tex_id); self.glDeleteTextures(1, ctypes.byref(t)); self.tex_id = 0
        if self.vao_id:
            v = ctypes.c_uint(self.vao_id); self.glDeleteVertexArrays(1, ctypes.byref(v)); self.vao_id = 0


class TinyVRAMStatePacker:
    def __init__(self, device: torch.device | None = None):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for Zero-Copy GLSL Visualizer.")
        self.device = device or torch.device("cuda:0")
        scale_mm = 0.62 / 10.6
        ex = torch.tensor(FREEEEG16_COORDS_X, device=self.device, dtype=torch.float32) * scale_mm
        ey = torch.tensor(FREEEEG16_COORDS_Y, device=self.device, dtype=torch.float32) * scale_mm
        i_idx, j_idx = torch.triu_indices(NUM_CHANNELS, NUM_CHANNELS, offset=1, device=self.device)
        p2 = torch.stack([ex[j_idx] - ex[i_idx], ey[j_idx] - ey[i_idx]], dim=1)
        p2_orth, _ = torch.linalg.qr(p2, mode="reduced")
        self.proj_2x120 = (p2_orth.T * 2.8).contiguous()

        self.vis_M_32x120 = torch.zeros(32, NUM_PAIRS, device=self.device)
        self.vis_s_120 = torch.ones(NUM_PAIRS, device=self.device) / math.sqrt(float(NUM_PAIRS))
        self.vis_chord_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_sag_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_temp_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_sparse_120 = torch.zeros(NUM_PAIRS, device=self.device)
        self.vis_p0 = torch.zeros(2, device=self.device)
        self.vis_p1 = torch.zeros(2, device=self.device)
        self.vis_p2 = torch.zeros(2, device=self.device)
        self.vis_K_4x4 = torch.eye(VIS_G, device=self.device)
        self.vis_rdm_16x16 = torch.zeros(16, 16, device=self.device)
        self.vis_meta_64 = torch.zeros(64, device=self.device)
        self.vis_wave_beta = torch.zeros(2, device=self.device)
        self.vis_wave_fastg = torch.zeros(2, device=self.device)
        self.trail_32x2 = torch.zeros(32, 2, device=self.device)
        self.phase_clock_gpu = torch.zeros((), dtype=torch.float32, device=self.device)
        self.d_idx_120 = torch.arange(NUM_PAIRS, device=self.device, dtype=torch.float32)
        self.vis_fast_e = torch.tensor(0.1, device=self.device)
        self.vis_slow_e = torch.tensor(0.1, device=self.device)
        self.pack_42x120 = torch.zeros((DATA_H, DATA_W), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def step_and_pack_vram(self, bus: HardwareVRAMBus, attached: bool) -> torch.Tensor:
        self.phase_clock_gpu.add_(0.04)
        raw_32x120 = bus.wm_field_5x5x32x120[1, 3]
        has_live = (raw_32x120.abs().amax() > 1e-5) if attached else torch.tensor(False, device=self.device)

        # Smooth continuous FIFO river (no teleporting argmax cursor!)
        t = self.phase_clock_gpu
        demo_vec = torch.sin(self.d_idx_120 * 0.15 + t) * torch.cos(self.d_idx_120 * 0.07 - t * 0.6)
        demo_M = torch.roll(self.vis_M_32x120, shifts=-1, dims=0)
        demo_M[-1].copy_(demo_vec)
        # Smooth visual temporal filter (0.30) keeps river crisp yet silky at 60 FPS!
        live_M = self.vis_M_32x120 + 0.32 * (raw_32x120 - self.vis_M_32x120)
        self.vis_M_32x120.copy_(torch.where(has_live, live_M, demo_M))

        self.vis_meta_64.lerp_(torch.where(has_live, bus.meta_64, self.vis_meta_64 * 0.98), 0.20)
        demo_wb = torch.stack([torch.cos(t * 0.7), torch.sin(t * 0.7)]) * 0.15
        demo_wg = torch.stack([-torch.cos(t * 0.7 + 0.3), -torch.sin(t * 0.7 + 0.3)]) * 0.15
        self.vis_wave_beta.lerp_(torch.where(has_live, bus.meta_64[42:44], demo_wb), 0.14)
        self.vis_wave_fastg.lerp_(torch.where(has_live, bus.meta_64[46:48], demo_wg), 0.14)
        self.vis_rdm_16x16.lerp_(torch.where(has_live, bus.ripple_dag_5x16x16[1], self.vis_rdm_16x16 * 0.98), 0.18)

        # Continuous trajectory directly along the flowing 32-slot river (0=Past .. 16=Mid .. 31=NOW!)
        M = self.vis_M_32x120
        z_past = M[0:8].mean(dim=0)
        z_now  = M[12:20].mean(dim=0)
        z_fut  = M[24:32].mean(dim=0)
        cur_120 = M[28:32].mean(dim=0)

        v_chord = z_fut - z_past
        rel_mid = z_now - z_past
        proj_c = (rel_mid * v_chord).sum() / ((v_chord * v_chord).sum() + 1e-5)
        v_sag = rel_mid - proj_c * v_chord
        st_p, st_f = (z_now - z_past).abs(), (z_fut - z_now).abs()
        v_temp = (st_f - st_p) / (st_f + st_p + 1e-4)

        self.vis_chord_120.lerp_(v_chord, 0.16)
        self.vis_sag_120.lerp_(v_sag, 0.16)
        self.vis_temp_120.lerp_(v_temp, 0.16)

        s_next = self.vis_s_120 + 0.14 * self.vis_chord_120 + 0.10 * (cur_120 - self.vis_s_120)
        self.vis_s_120.copy_(s_next * torch.rsqrt((s_next * s_next).sum() + 1e-6))

        M_flat = M.view(VIS_G, VIS_L * NUM_PAIRS)
        M_norm = M_flat * torch.rsqrt((M_flat * M_flat).sum(dim=1, keepdim=True) + 1e-6)
        self.vis_K_4x4.lerp_(torch.mm(M_norm, M_norm.T), 0.15)

        # Smooth 60-FPS Bezier arc & trail (zero jitter!)
        self.vis_p0.lerp_(torch.mv(self.proj_2x120, z_past).clamp(-0.52, 0.52), 0.18)
        self.vis_p1.lerp_(torch.mv(self.proj_2x120, z_now + self.vis_sag_120 * 1.2).clamp(-0.55, 0.55), 0.18)
        self.vis_p2.lerp_(torch.mv(self.proj_2x120, z_fut).clamp(-0.52, 0.52), 0.18)
        pt_s = torch.mv(self.proj_2x120, self.vis_s_120).clamp(-0.52, 0.52)

        self.trail_32x2.copy_(torch.roll(self.trail_32x2, shifts=-1, dims=0))
        self.trail_32x2[-1].copy_(pt_s)

        amp_120 = cur_120.abs() * 0.65 + self.vis_s_120.abs() * 0.35
        rel_120 = (amp_120 / (amp_120.mean() + 1e-4)).clamp(0.0, 3.5)
        sparse_now = torch.pow(torch.relu(rel_120 - 0.85), 1.8).clamp(0.0, 2.5)
        self.vis_sparse_120.lerp_(sparse_now, 0.18)

        vis_e_now = self.vis_sparse_120.mean() + 0.5 * torch.sqrt((self.vis_p1 ** 2).sum() + (self.vis_p2 ** 2).sum() + 1e-8)
        self.vis_fast_e.lerp_(vis_e_now, 0.45)
        self.vis_slow_e.lerp_(vis_e_now, 0.04)
        if attached:
            bus.meta_64[62].copy_((self.vis_fast_e - self.vis_slow_e) / (self.vis_slow_e + 1e-3))

        P = self.pack_42x120
        P[0:32].copy_(M)
        P[32].copy_(self.vis_sparse_120); P[33].copy_(self.vis_temp_120)
        P[34].copy_(self.vis_chord_120); P[35].copy_(self.vis_sag_120); P[36].copy_(self.vis_s_120)
        P[37, 0:64].copy_(self.vis_meta_64)
        P[38, 0:16].copy_(self.vis_K_4x4.reshape(16))
        P[38, 16:18].copy_(self.vis_p0); P[38, 18:20].copy_(self.vis_p1); P[38, 20:22].copy_(self.vis_p2)
        P[38, 22].fill_(31.0)  # Live river head sits smoothly at right edge (slot 31 = NOW)!
        P[38, 23:25].copy_(self.vis_wave_beta); P[38, 25:27].copy_(self.vis_wave_fastg)
        P[38, 27].copy_(self.vis_rdm_16x16.amax() + 1e-4)
        P[38, 28:92].copy_(self.trail_32x2.reshape(64))
        rdm_flat = self.vis_rdm_16x16.reshape(256)
        P[39, 0:120].copy_(rdm_flat[0:120]); P[40, 0:120].copy_(rdm_flat[120:240]); P[41, 0:16].copy_(rdm_flat[240:256])
        return P


_VS_SRC = """
#version 330 core
void main() {
    vec2 pos[4] = vec2[4](vec2(-1.0,-1.0), vec2(1.0,-1.0), vec2(-1.0,1.0), vec2(1.0,1.0));
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
"""

_FS_SRC = """
#version 330 core
uniform sampler2D uData;
uniform vec2 uRes;
uniform int uPalette;
uniform int uShowHud;
out vec4 fragColor;

const vec2 ELEC[16] = vec2[16](
    vec2( 0.5931, -0.1591), vec2( 0.4346, -0.4346), vec2( 0.1608, -0.2790), vec2( 0.1591, -0.5937),
    vec2(-0.1591, -0.5931), vec2(-0.1608, -0.2790), vec2(-0.4340, -0.4340), vec2(-0.5931, -0.1597),
    vec2(-0.5931,  0.1591), vec2(-0.4346,  0.4346), vec2(-0.1608,  0.2784), vec2(-0.1591,  0.5931),
    vec2( 0.1591,  0.5937), vec2( 0.1608,  0.2790), vec2( 0.4340,  0.4340), vec2( 0.5931,  0.1585)
);
const vec2 REF_PIN = vec2( 0.3217, 0.0);
const vec2 GND_PIN = vec2(-0.3211, 0.0);

float fetch(int r, int c) { return texelFetch(uData, ivec2(c, r), 0).r; }
float fetchRdm(int idx) { int r = 39 + (idx / 120); return fetch(r, idx - (idx / 120) * 120); }

vec3 paletteRGB(float val, float temp) {
    float p = clamp(0.5 * (1.0 + temp), 0.0, 1.0);
    if (uPalette == 1) return vec3(val * (0.15 + 0.85 * p), val * (0.85 - 0.25 * abs(p - 0.5)), val * (0.90 - 0.65 * p + 0.35 * p * p * p));
    if (uPalette == 2) return vec3(val * (0.30 + 0.70 * pow(p, 1.5)), val * (0.20 + 0.75 * sin(3.14159265 * p)), val * (1.00 - 0.55 * p));
    return vec3(val * p, val * (0.45 + 0.45 * p), val * (1.0 - 0.65 * p));
}
float segDist2(vec2 p, vec2 a, vec2 b) { vec2 ab = b - a; float t = clamp(dot(p - a, ab) / (dot(ab, ab) + 1e-6), 0.0, 1.0); vec2 d = (p - a) - t * ab; return dot(d, d); }
float arrowGlow(vec2 uv, vec2 v) { float vn = sqrt(dot(v, v) + 1e-8); vec2 vend = (v / vn) * (0.32 * tanh(vn * 8.0) + 0.08); return max(exp(-segDist2(uv, vec2(0.0), vend) * 2600.0) * 0.85, exp(-dot(uv - vend, uv - vend) * 1600.0) * 1.25); }

vec3 wmBarColor(int idx) {
    if (idx == 0) return vec3(0.20, 0.90, 0.70); if (idx == 1) return vec3(0.20, 0.75, 1.00);
    if (idx == 2) return vec3(0.25, 1.00, 0.45); if (idx == 3) return vec3(1.00, 0.80, 0.20);
    if (idx == 4) return vec3(1.00, 0.30, 0.30); if (idx == 5) return vec3(0.30, 0.95, 1.00);
    if (idx == 6) return vec3(0.85, 0.65, 1.00); if (idx == 7) return vec3(1.00, 0.55, 0.85);
    if (idx == 8) return vec3(0.45, 0.85, 1.00); return vec3(1.00, 0.90, 0.35);
}
float wmBarVal(int idx) {
    if (idx == 0) return clamp(fetch(37, 0), 0.0, 1.0);
    if (idx == 1) return clamp(fetch(37, 1), 0.0, 1.0);
    if (idx == 2) return clamp(fetch(37, 6) / 8.0, 0.0, 1.0);
    if (idx == 3) return clamp(fetch(37, 7) / 8.0, 0.0, 1.0);
    if (idx == 4) return clamp(fetch(37, 8), 0.0, 1.0);
    if (idx == 5) return clamp(fetch(37, 11), 0.0, 1.0);
    if (idx == 6) return clamp(fetch(37, 12), 0.0, 1.0);
    if (idx == 7) return clamp(fetch(37, 13), 0.0, 1.0);
    if (idx == 8) return clamp(fetch(37, 28), 0.0, 1.0);
    return clamp(fetch(37, 29), 0.0, 1.0);
}

void main() {
    vec2 px = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);
    float S = min(uRes.y, uRes.x * 0.56);
    float xOff = (uShowHud == 0) ? 0.5 * (uRes.x - S) : 14.0;
    float yOff = 0.5 * (uRes.y - S);
    vec3 col = vec3(0.018, 0.020, 0.030);

    if (px.x >= xOff && px.x < xOff + S && px.y >= yOff && px.y < yOff + S) {
        vec2 uv = ((px - vec2(xOff, yOff)) / (0.5 * S)) - 1.0;
        float r = length(uv), theta = atan(uv.y, uv.x);
        float webInt = 0.0, webTmp = 0.0;
        if (r < 0.65) {
            int idx = 0;
            for (int i = 0; i < 16; i++) for (int j = i + 1; j < 16; j++) {
                float w = fetch(32, idx);
                if (w > 0.015) { float m = exp(-segDist2(uv, ELEC[i], ELEC[j]) * 1150.0) * w * 0.42; webInt += m; webTmp += m * fetch(33, idx); }
                idx++;
            }
            webTmp /= (webInt + 1e-4);
        }
        float crownInt = 0.0, crownTmp = 0.0;
        if (r >= 0.61 && r < 0.96) {
            for (int d = 0; d < 120; d++) {
                float da = sin(0.5 * (theta - (-3.14159265 + (6.2831853 * float(d)) / 120.0)));
                float rayLen = 0.06 + 0.24 * clamp(fetch(32, d) / 2.5, 0.0, 1.0);
                float c = exp(-(da * da) * 950.0) / (1.0 + exp(-((rayLen - (r - 0.63)) * 55.0)));
                crownInt += c; crownTmp += c * fetch(33, d);
            }
            crownTmp /= (crownInt + 1e-4);
        }
        float elGlow = 0.0;
        for (int i = 0; i < 16; i++) { vec2 de = uv - ELEC[i]; elGlow = max(elGlow, exp(-dot(de, de) * 1900.0)); }
        vec2 p0 = vec2(fetch(38, 16), fetch(38, 17)), p1 = vec2(fetch(38, 18), fetch(38, 19)), p2 = vec2(fetch(38, 20), fetch(38, 21));
        float arcGlow = 0.0, trailGlow = 0.0;
        if (r < 0.65) {
            for (int k = 0; k < 28; k++) { float t = float(k) / 27.0, omt = 1.0 - t; vec2 db = uv - (omt * omt * p0 + 2.0 * omt * t * p1 + t * t * p2); arcGlow = max(arcGlow, exp(-dot(db, db) * 2400.0)); }
            for (int k = 0; k < 32; k++) { vec2 dt = uv - vec2(fetch(38, 28 + k * 2), fetch(38, 29 + k * 2)); trailGlow += exp(-dot(dt, dt) * 3000.0); }
            trailGlow *= 0.25;
        }
        float wbGlow = (r < 0.55) ? arrowGlow(uv, vec2(fetch(38, 23), fetch(38, 24))) : 0.0;
        float wgGlow = (r < 0.55) ? arrowGlow(uv, vec2(fetch(38, 25), fetch(38, 26))) : 0.0;
        col += paletteRGB(webInt, webTmp) + paletteRGB(crownInt * 0.90, crownTmp)
             + vec3(1.0, 0.85, 0.25) * arcGlow + vec3(0.25, 0.85, 1.0) * trailGlow
             + vec3(1.2, 0.22, 0.88) * exp(-dot(uv - p2, uv - p2) * 1800.0)
             + vec3(0.12, 0.82, 1.2) * exp(-dot(uv - p0, uv - p0) * 2200.0)
             + vec3(1.0, 0.22, 0.35) * wbGlow + vec3(0.15, 0.95, 0.85) * wgGlow
             + vec3(1.0, 0.25, 0.12) * exp(-dot(uv - REF_PIN, uv - REF_PIN) * 1400.0)
             + vec3(0.15, 1.0, 0.45) * exp(-dot(uv - GND_PIN, uv - GND_PIN) * 1400.0)
             + vec3(0.78) * elGlow + vec3(0.55) * exp(-((r - 0.635) * (r - 0.635)) * 5500.0) * 0.25;
    }

    float hx0 = S + 28.0, hw = uRes.x - hx0 - 18.0;
    if (uShowHud == 1 && hw > 160.0 && px.x >= hx0 && px.x < hx0 + hw) {
        float lx = (px.x - hx0) / hw;
        float ph1 = uRes.y * 0.33, py2 = 28.0 + ph1, ph2 = uRes.y * 0.14;
        float py3 = py2 + ph2 + 12.0, ph3 = uRes.y * 0.24, py4 = py3 + ph3 + 12.0, ph4 = max(40.0, uRes.y - py4 - 16.0);
        if (px.y >= 16.0 && px.y < 16.0 + ph1) {
            float ly = (px.y - 16.0) / ph1;
            float mv = fetch(clamp(int(lx * 32.0), 0, 31), clamp(int((1.0 - ly) * 120.0), 0, 119));
            col = paletteRGB(abs(mv) * 2.2, mv);
            if (lx > 0.985) col += vec3(0.35);  // Subtle NOW highlight at right edge of river
        } else if (px.y >= py2 && px.y < py2 + ph2) {
            float ly = (px.y - py2) / ph2; int dip = clamp(int(lx * 120.0), 0, 119); float tmp = fetch(33, dip);
            float val = (ly < 0.333) ? abs(fetch(34, dip)) * 2.5 : (ly < 0.666) ? abs(fetch(35, dip)) * 3.5 : 0.5 * (1.0 + tmp);
            col = paletteRGB(val, tmp);
        } else if (px.y >= py3 && px.y < py3 + ph3) {
            float sq = min(ph3, (hw - 14.0) * 0.5), ry = (px.y - py3) / sq;
            if (ry >= 0.0 && ry < 1.0) {
                if (px.x < hx0 + sq) {
                    int rIdx = clamp(int(ry * 16.0), 0, 15) * 16 + clamp(int(((px.x - hx0) / sq) * 16.0), 0, 15);
                    float rv = clamp(fetchRdm(rIdx) / max(fetch(38, 27), 1e-4), 0.0, 1.0);
                    col = paletteRGB(rv, rv * 2.0 - 1.0);
                } else if (px.x >= hx0 + sq + 14.0 && px.x < hx0 + 2.0 * sq + 14.0) {
                    int kIdx = clamp(int(ry * 4.0), 0, 3) * 4 + clamp(int(((px.x - (hx0 + sq + 14.0)) / sq) * 4.0), 0, 3);
                    float kv = fetch(38, kIdx); col = paletteRGB(abs(kv), kv);
                }
            }
        } else if (px.y >= py4 && px.y < py4 + ph4) {
            float ly = (px.y - py4) / ph4;
            float rowF = ly * 10.0; int rowI = clamp(int(rowF), 0, 9);
            if (fract(rowF) > 0.16 && fract(rowF) < 0.84) {
                vec3 bc = wmBarColor(rowI);
                col = (lx <= wmBarVal(rowI)) ? bc * 0.92 : bc * 0.11;
            }
        }
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


class ZeroCopyGLWidget(QOpenGLWidget):
    def __init__(self, bus: HardwareVRAMBus, parent=None):
        super().__init__(parent)
        self.palette_mode = 1
        self.show_hud = True
        self.bus = bus
        self.attached = False
        self.vis_stream = torch.cuda.Stream(priority=0)
        self.packer = TinyVRAMStatePacker()
        self.bridge: _TinyCudaGLBridge | None = None
        self.gl_prog: QOpenGLShaderProgram | None = None

    def initializeGL(self):
        torch.cuda.init()
        self.bridge = _TinyCudaGLBridge(self.context())
        prog = QOpenGLShaderProgram(self)
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VS_SRC):
            raise RuntimeError(f"VS error: {prog.log()}")
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FS_SRC):
            raise RuntimeError(f"FS error: {prog.log()}")
        if not prog.link():
            raise RuntimeError(f"Link error: {prog.log()}")
        prog.bind()
        prog.setUniformValue("uData", 0)
        prog.release()
        self.gl_prog = prog

    def resizeGL(self, w: int, h: int):
        if self.bridge is not None:
            dpr = self.devicePixelRatioF()
            self.bridge.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def paintGL(self):
        if self.bridge is None or self.gl_prog is None:
            return
        with torch.cuda.stream(self.vis_stream):
            data_42x120 = self.packer.step_and_pack_vram(self.bus, self.attached)
        self.bridge.upload_data_vram_to_texture(data_42x120, self.vis_stream)
        dpr = self.devicePixelRatioF()
        rw, rh = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
        self.bridge.glViewport(0, 0, rw, rh)
        self.bridge.glClearColor(0.015, 0.015, 0.025, 1.0)
        self.bridge.glClear(GL_COLOR_BUFFER_BIT)
        self.gl_prog.bind()
        self.gl_prog.setUniformValue("uRes", QVector2D(float(rw), float(rh)))
        self.gl_prog.setUniformValue("uPalette", int(self.palette_mode))
        self.gl_prog.setUniformValue("uShowHud", 1 if self.show_hud else 0)
        self.bridge.glBindVertexArray(self.bridge.vao_id)
        self.bridge.glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        self.bridge.glBindVertexArray(0)
        self.gl_prog.release()

    def release_gl(self):
        if self.bridge is not None:
            self.makeCurrent()
            self.bridge.release()
            self.doneCurrent()

```

# neuro_wave_talker.py
```neuro_wave_talker.py
#!/usr/bin/env python3
"""
neuro_wave_talker.py — Single-Stream Eternal Continuous 5-Level Cortical Wave-Field WM
- ZERO stages / phases / warmup timers: identical continuous equations from t = 0.000 s forever!
- Supports --audio-file (any 16-bit WAV), --tts-words (espeak-ng), --use-mic, or default stream.
- Auto-saves model (`wave_cortex_5L.pt`) + 3 WAVs (`01_input_target`, `02_cortex_self`, `03_eeg_decoded`).
"""

from __future__ import annotations
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
from collections import deque
import json
import math
import select
import shutil
import subprocess
import sys
import threading
import time
import wave
import numpy as np
import torch

torch.set_float32_matmul_precision("high")

from neuro_wm_core_universal import ThousandBrainsWMCore
from neuro_wm_geometry import NUM_CHANNELS, build_hodge_26mm_basis
from neuro_talker_models import HOP_DEFAULT, N_FFT, RawSTFTCodecGPU, build_64band_projection
from neuro_talker_sim import SimWM7BandGPU
from neuro_talker_bus import TalkerVRAMBus
from neuro_wave_cortex import HeterarchicalCorticalWaveFieldGPU, ScalpHodgeWaveFrontend, WAVE_DIM
from neuro_wave_thalamus import Patch4096LeadFieldEEG, VirtualThalamusCoAdapter

HW_STATE_FILE = "/dev/shm/freeeeg_hw_state.json"


def save_wav_mono(path: str, samples_f32: np.ndarray, fs: int = 48000):
    if samples_f32.size == 0:
        return
    pcm16 = (np.clip(samples_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(fs))
        wf.writeframes(pcm16.tobytes())


def load_wav_mono_48k(path: str, target_fs: int = 48000) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        n_ch, sw, fs = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV width: {sw} bytes")
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    if fs != target_fs:
        n_new = int(round(arr.shape[0] * float(target_fs) / float(fs)))
        arr = np.interp(
            np.linspace(0.0, 1.0, n_new, dtype=np.float64),
            np.linspace(0.0, 1.0, arr.shape[0], dtype=np.float64),
            arr,
        ).astype(np.float32)
    peak = float(np.max(np.abs(arr)) + 1e-6)
    if peak > 0.05:
        arr = arr * (0.75 / peak)
    return arr.astype(np.float32)


def generate_tts_wav_if_available(words_csv: str, out_wav: str, target_fs: int = 48000) -> np.ndarray | None:
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if exe is None:
        print("⚠️ espeak-ng not found; install `sudo apt install espeak-ng` or pass `--audio-file my.wav`", flush=True)
        return None
    words = [w.strip() for w in words_csv.split(",") if w.strip()]
    parts = []
    gap = np.zeros(int(target_fs * 0.45), dtype=np.float32)
    tmp_w = out_wav + ".tmp.wav"
    lang = "ru" if any(ord(c) > 127 for c in words_csv) else "en"
    for w in words:
        subprocess.run([exe, "-v", lang, "-s", "130", "-w", tmp_w, w], check=True)
        parts.append(load_wav_mono_48k(tmp_w, target_fs))
        parts.append(gap)
    if os.path.exists(tmp_w):
        os.remove(tmp_w)
    full = np.concatenate(parts, axis=0)
    save_wav_mono(out_wav, full, target_fs)
    print(f"🗣️ Generated TTS WAV ({len(words)} words, {len(full)/target_fs:.1f}s) -> {out_wav}", flush=True)
    return full


def select_audio_devices(sd, req_in: str | None, req_out: str | None):
    devs = sd.query_devices()

    def _pick(req, ch_key: str):
        if req is not None:
            return (int(req), devs[int(req)]["name"]) if req.isdigit() else (req, req)
        for pref in ("pipewire", "pulse", "default"):
            for idx, d in enumerate(devs):
                if d.get(ch_key, 0) >= 1 and pref in d.get("name", "").lower():
                    return idx, f"#{idx} {d['name']}"
        for idx, d in enumerate(devs):
            if d.get(ch_key, 0) >= 1:
                return idx, f"#{idx} {d['name']}"
        return None, "system-default"

    return (*_pick(req_in, "max_input_channels"), *_pick(req_out, "max_output_channels"))


def start_lsl_eeg_thread(raw_float_q: deque, lsl_meta: dict, stop_evt: threading.Event):
    from pylsl import StreamInlet, resolve_streams, cf_int32

    def _loop():
        inlet = None
        last_rx_t = time.perf_counter()
        while not stop_evt.is_set():
            if inlet is None:
                try:
                    st = [s for s in resolve_streams(wait_time=0.5) if s.channel_count() == NUM_CHANNELS]
                except Exception:
                    st = []
                if st:
                    inlet = StreamInlet(st[0], max_buflen=1, max_chunklen=8, recover=True)
                    nom_sps = float(inlet.info().nominal_srate())
                    lsl_meta["is_int32"] = (inlet.info().channel_format() == cf_int32)
                    lsl_meta["sps"] = 500.0 if nom_sps > 350.0 else 250.0
                    lsl_meta["connected"] = True
                    last_rx_t = time.perf_counter()
                    print(f"📡 [LSL] Connected: {st[0].name()} @ {lsl_meta['sps']:.0f} Hz", flush=True)
                else:
                    time.sleep(0.1)
                    continue
            try:
                chunk, _ = inlet.pull_chunk(timeout=0.004, max_samples=8)
                now = time.perf_counter()
                if chunk:
                    last_rx_t = now
                    for row in chunk:
                        raw_float_q.append(row)
                elif (now - last_rx_t) > 2.0:
                    inlet = None
                    lsl_meta["connected"] = False
            except Exception:
                inlet = None
                lsl_meta["connected"] = False
                time.sleep(0.1)

    threading.Thread(target=_loop, daemon=True).start()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    parser = argparse.ArgumentParser(description="Single-Stream Continuous 5-Level Wave-Field WM (ZERO stages!)")
    parser.add_argument("--mode", type=str, default="self-train", choices=["self-train", "live"])
    parser.add_argument("--audio-file", type=str, default=None)
    parser.add_argument("--tts-words", type=str, default=None)
    parser.add_argument("--use-mic", action="store_true", default=False)
    parser.add_argument("--out-dir", type=str, default="session_out")
    parser.add_argument("--fresh", action="store_true", default=False)
    parser.add_argument("--eeg-fs", type=float, default=250.0)
    parser.add_argument("--gain", type=float, default=32.0)
    parser.add_argument("--mains-hz", type=float, default=50.0)
    parser.add_argument("--sim-snr", type=float, default=1.2)
    parser.add_argument("--sim-hum", type=float, default=18.0)
    parser.add_argument("--audio-fs", type=int, default=48000)
    parser.add_argument("--hop-size", type=int, default=HOP_DEFAULT)
    parser.add_argument("--bio-auth", type=float, default=0.45)
    parser.add_argument("--no-audio", action="store_true", default=False)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--audio-in", type=str, default=None)
    parser.add_argument("--audio-out", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "wave_cortex_5L.pt")
    device = torch.device("cuda:0")
    hop_size = int(args.hop_size)
    audio_fs = int(args.audio_fs)
    dt_hop = float(hop_size) / float(audio_fs)
    hop_dt_ms = dt_hop * 1000.0

    wav_loop_gpu = None
    wav_ptr_gpu = torch.zeros((), dtype=torch.long, device=device)
    t_idx_hop = torch.arange(hop_size, dtype=torch.long, device=device)
    if args.audio_file is not None and os.path.exists(args.audio_file):
        w_np = load_wav_mono_48k(args.audio_file, audio_fs)
        wav_loop_gpu = torch.from_numpy(w_np).to(device).contiguous()
        print(f"🎵 Loaded WAV stream: {args.audio_file} ({len(w_np)/audio_fs:.1f}s)", flush=True)
    elif args.tts_words is not None:
        w_np = generate_tts_wav_if_available(args.tts_words, os.path.join(args.out_dir, "00_tts_source.wav"), audio_fs)
        if w_np is not None:
            wav_loop_gpu = torch.from_numpy(w_np).to(device).contiguous()

    init_gain, init_fs = float(args.gain), float(args.eeg_fs)
    if args.mode == "live" and os.path.exists(HW_STATE_FILE):
        try:
            with open(HW_STATE_FILE, "r", encoding="utf-8") as f:
                hw = json.load(f)
            if time.time() - float(hw.get("ts", 0)) < 3600:
                init_gain = float(hw.get("gain", init_gain))
                init_fs = float(hw.get("sps", init_fs))
        except Exception:
            pass

    core = ThousandBrainsWMCore(eeg_fs=init_fs, gain_pga=init_gain, mains_hz=args.mains_hz, device=device)
    U_120, _ = build_hodge_26mm_basis()
    U_120 = U_120.to(device)
    B_64xBINS = build_64band_projection(audio_fs).to(device)

    frontend = ScalpHodgeWaveFrontend(U_120, wave_dim=WAVE_DIM, device=device)
    cortex = HeterarchicalCorticalWaveFieldGPU(B_64xBINS, G=32, dt=dt_hop, device=device)
    thalamus = VirtualThalamusCoAdapter(num_levels=5, wave_dim=WAVE_DIM, n_lags=41, echo_lag_hops=13, device=device)
    thalamus.bio_auth_scale.fill_(float(args.bio_auth))

    codec_an = RawSTFTCodecGPU(hop_size=hop_size, device=device)
    codec_bio = RawSTFTCodecGPU(hop_size=hop_size, device=device)
    codec_ctx = RawSTFTCodecGPU(hop_size=hop_size, device=device)

    sim_stream = None if (args.use_mic or wav_loop_gpu is not None) else SimWM7BandGPU(U_120, audio_fs=audio_fs, hop_size=hop_size, lead_ms=0.0)
    patch_eeg = Patch4096LeadFieldEEG(
        eeg_fs=init_fs, grid_n=64, lag_ms=55.0, snr=args.sim_snr, hum_uv=args.sim_hum, mains_hz=args.mains_hz, device=device
    ) if args.mode == "self-train" else None

    if (not args.fresh) and os.path.exists(ckpt_path):
        try:
            ck = torch.load(ckpt_path, map_location=device, weights_only=True)
            cortex.load_state_dict(ck["cortex"], strict=True)
            thalamus.load_state_dict(ck["thalamus"], strict=True)
            frontend.load_state_dict(ck["frontend"], strict=True)
            print(f"📂 Loaded saved wave cortex & learned sounds from {ckpt_path}", flush=True)
        except Exception as e:
            print(f"⚠️ Starting fresh ({e})", flush=True)

    sx_eeg = torch.zeros(NUM_CHANNELS, device=device)
    scale_in_gpu = torch.tensor(1.0, device=device)
    mic_hop_gpu = torch.zeros(hop_size, device=device)
    mic_ring_gpu = torch.zeros(N_FFT, device=device)
    out_stereo_gpu = torch.zeros((hop_size, 2), device=device)
    gain_one_gpu = torch.tensor(1.0, device=device)

    # Eternal uniform stream gates (NO Phase 1 / Phase 2 timers!)
    ext_drive_gate_gpu = torch.tensor(1.0, device=device)
    learn_gpu = torch.tensor(1.0, device=device)

    ring_len = 128
    hist_s64_targ = torch.zeros((ring_len, 64), device=device)
    hist_s64_self = torch.zeros((ring_len, 64), device=device)
    hist_s64_bio = torch.zeros((ring_len, 64), device=device)
    hist_code = torch.zeros(ring_len, dtype=torch.long, device=device)
    proto_eval_6x64 = torch.zeros((6, 64), device=device)
    sym_acc_6 = torch.zeros(6, device=device)
    eye_6 = torch.eye(6, device=device)
    stats_gpu = torch.zeros(16, device=device)

    host_out_pin = torch.zeros((hop_size, 2), dtype=torch.float32, pin_memory=True)
    host_targ_pin = torch.zeros(hop_size, dtype=torch.float32, pin_memory=True)
    host_stats_pin = torch.zeros(16, dtype=torch.float32, pin_memory=True)
    host_eeg_pin = torch.zeros(NUM_CHANNELS, dtype=torch.float32, pin_memory=True)
    host_eeg_np = host_eeg_pin.numpy()

    vram_bus = TalkerVRAMBus(device=device)
    vram_bus.allocate_and_publish()

    def _step_eeg_sim():
        patch_eeg.step_eeg_sample_gpu(sx_eeg)
        core.step_single_gpu(sx_eeg)

    def _step_eeg_lsl():
        core.step_single_gpu(sx_eeg * scale_in_gpu)

    def _step_hop():
        if wav_loop_gpu is not None:
            wlen = wav_loop_gpu.shape[0]
            idx_w = (wav_ptr_gpu + t_idx_hop).remainder(wlen)
            wav_ptr_gpu.copy_((wav_ptr_gpu + hop_size).remainder(wlen))
            mic_hop_gpu.copy_(wav_loop_gpu.index_select(0, idx_w))
        elif sim_stream is not None:
            sim_stream.step_mic_only(mic_hop_gpu, advance_time=True)

        mic_ring_gpu.copy_(torch.roll(mic_ring_gpu, shifts=-hop_size, dims=0))
        mic_ring_gpu[-hop_size:].copy_(mic_hop_gpu)

        # Single uniform continuous step from t = 0.000 s forever!
        t_mag, t_dpre, t_dpim, _ = codec_an.analyze_raw(mic_ring_gpu)
        z_aud_in, s64_targ = cortex.audio_map.observe_and_encode_gpu(t_mag, t_dpre, t_dpim, learn_gpu)

        x_bio_144, z_bio_24, bio_pers = frontend.extract_wave_coords_gpu(core)
        x_bio_clean, z_bio_clean, bio_votes_5xD, bio_weights_5, z_bio_l0 = thalamus.cancel_echo_and_project_votes_gpu(
            x_bio_144, z_bio_24, core.phase_consistency, bio_pers, learn_gpu
        )

        m_ctx_out, l3_5xD = cortex.step_cortex_gpu(
            z_aud_in_D=z_aud_in,
            ext_drive_gate=ext_drive_gate_gpu,
            bio_votes_5xD=bio_votes_5xD,
            bio_weights_5=bio_weights_5,
            learn_nlms=learn_gpu,
        )

        if patch_eeg is not None:
            patch_eeg.latch_cortex_sheets_gpu(cortex)

        c_mag, c_dpre, c_dpim = cortex.audio_map.decode_wave_to_stft_gpu(m_ctx_out, sharpness=18.0)
        p_bio_td = cortex.step_bio_heterarchy_prediction_gpu(z_bio_l0)
        b_mag, b_dpre, b_dpim = cortex.audio_map.decode_bio_cortical_evidence_gpu(z_bio_l0, p_bio_td, sharpness=16.0)
        ctx_mono = codec_ctx.synthesize_hop_mono(c_mag, c_dpre, c_dpim, gain_one_gpu)
        bio_mono = codec_bio.synthesize_hop_mono(b_mag, b_dpre, b_dpim, gain_one_gpu)

        out_stereo_gpu[:, 0].copy_(bio_mono.clamp(-1.0, 1.0))          # Left Ear: 100% 16-ch EEG Decoded
        out_stereo_gpu[:, 1].copy_((ctx_mono * 0.75).clamp(-1.0, 1.0)) # Right Ear: 5-Level Wave Cortex

        thalamus.update_thalamus_alignment_gpu(x_bio_clean, z_bio_clean, l3_5xD, z_aud_in, z_bio_l0, learn_gpu)

        # Post-hoc honest evaluation (NEVER fed into training!)
        s64_self = torch.log1p(torch.mv(B_64xBINS, c_mag) * 16.0)
        s64_bio = torch.log1p(torch.mv(B_64xBINS, b_mag) * 16.0)
        hist_s64_targ.copy_(torch.roll(hist_s64_targ, shifts=-1, dims=0)); hist_s64_targ[-1].copy_(s64_targ)
        hist_s64_self.copy_(torch.roll(hist_s64_self, shifts=-1, dims=0)); hist_s64_self[-1].copy_(s64_self)
        hist_s64_bio.copy_(torch.roll(hist_s64_bio, shifts=-1, dims=0)); hist_s64_bio[-1].copy_(s64_bio)

        cur_c = sim_stream.cur_code if sim_stream is not None else torch.zeros((), dtype=torch.long, device=device)
        hist_code.copy_(torch.roll(hist_code, shifts=-1, dims=0)); hist_code[-1].copy_(cur_c)

        lag_i = thalamus.best_lag_hops.round().to(torch.long).clamp(-20, 20)
        idx_t = (ring_len - 1 - lag_i.clamp(min=0)).view(1)
        idx_b = (ring_len - 1 - (-lag_i).clamp(min=0)).view(1)
        ev_targ = hist_s64_targ.index_select(0, idx_t).squeeze(0)
        ev_bio = hist_s64_bio.index_select(0, idx_b).squeeze(0)
        ev_code = hist_code.index_select(0, idx_t).squeeze(0)

        oh6 = eye_6.index_select(0, ev_code.view(1)).squeeze(0)
        proto_eval_6x64.add_((0.03 * oh6)[:, None] * (ev_targ[None, :] - proto_eval_6x64))
        pred_cls = torch.argmin(((ev_bio[None, :] - proto_eval_6x64) ** 2).sum(dim=1)).view(1)
        hit = (oh6 * eye_6.index_select(0, pred_cls).squeeze(0)).sum()
        sym_acc_6.add_(0.015 * oh6 * (hit - sym_acc_6))

        e_t, e_s = hist_s64_targ.mean(dim=1), hist_s64_self.mean(dim=1)
        vt, vs = e_t - e_t.mean(), e_s - e_s.mean()
        r_self = (vt * vs).sum() * torch.rsqrt(vt.pow(2).sum() * vs.pow(2).sum() + 1e-8)
        r_bio_spec = ((ev_targ - ev_targ.mean()) * (ev_bio - ev_bio.mean())).sum() * torch.rsqrt(
            (ev_targ - ev_targ.mean()).pow(2).sum() * (ev_bio - ev_bio.mean()).pow(2).sum() + 1e-8
        )

        stats_gpu[0].lerp_(r_self.clamp(-1.0, 1.0), 0.10)
        stats_gpu[1].lerp_(r_bio_spec.clamp(-1.0, 1.0), 0.08)
        stats_gpu[2].copy_(sym_acc_6.mean())
        stats_gpu[3].copy_(sym_acc_6.amin())
        stats_gpu[4].copy_(thalamus.best_lag_hops * hop_dt_ms)
        stats_gpu[5].copy_(thalamus.w_bio_live)
        stats_gpu[6:11].copy_(thalamus.dock_probs_5)
        stats_gpu[12].copy_(cortex.repro_mse_ema)
        stats_gpu[13].copy_((cortex.audio_map.usage > 0.004).float().sum())

        T = vram_bus.tex_128x128
        for l_i in range(4):
            ph2d = torch.atan2(cortex.levels[l_i].ca_im, cortex.levels[l_i].ca_re).view(32, 32) / math.pi
            T[0:32, l_i * 32 : (l_i + 1) * 32].copy_(ph2d)
        T[32:64, 0:32].copy_(torch.atan2(cortex.levels[4].ca_im, cortex.levels[4].ca_re).view(32, 32) / math.pi)
        T[103, 0:16].copy_(stats_gpu)

    stream = torch.cuda.Stream(device=device, priority=-1)
    stream.wait_stream(torch.cuda.current_stream())
    t0_c = time.perf_counter()
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(3):
            if patch_eeg is not None: _step_eeg_sim()
            else: _step_eeg_lsl()
            _step_hop()
    stream.synchronize()

    g_eeg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_eeg, stream=stream), torch.no_grad():
        if patch_eeg is not None: _step_eeg_sim()
        else: _step_eeg_lsl()

    g_hop = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_hop, stream=stream), torch.no_grad():
        _step_hop()
    stream.synchronize()

    tb = time.perf_counter()
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(60):
            g_eeg.replay()
            g_hop.replay()
    stream.synchronize()
    hop_us = ((time.perf_counter() - tb) / 60.0) * 1e6

    if sim_stream is not None: sim_stream.sim_time.zero_()
    if patch_eeg is not None: patch_eeg.eeg_t.zero_()
    wav_ptr_gpu.zero_()
    core.base_warmup_gpu.fill_(1.0)
    print(
        f"✅ [UNIFORM CONTINUOUS 5-LEVEL WAVE CORTEX LOCKED in {time.perf_counter()-t0_c:.2f}s] GPU: {hop_us:.0f} us\n"
        f"   ZERO stages/timers | Auto-save -> `{args.out_dir}/` | Keys: [n] Null | [f] Freeze Q | [p] Auto-Talk | [s] Save",
        flush=True,
    )

    raw_float_q = deque(maxlen=256)
    lsl_meta = {"is_int32": False, "connected": False, "sps": init_fs}
    in_q = deque(maxlen=32)
    out_q = deque(maxlen=20)
    stop_evt = threading.Event()
    wake_evt = threading.Event()

    max_rec_hops = int(30.0 / dt_hop)
    rec_targ, rec_ctx, rec_bio = deque(maxlen=max_rec_hops), deque(maxlen=max_rec_hops), deque(maxlen=max_rec_hops)

    if args.mode == "live":
        start_lsl_eeg_thread(raw_float_q, lsl_meta, stop_evt)

    st_ctl = {
        "null_shuffle": False, "freeze_q": False, "autonomous": False,
        "bio_auth": float(args.bio_auth), "t0": time.perf_counter(), "hops": 0,
    }

    def save_everything():
        torch.save(
            {"cortex": cortex.state_dict(), "thalamus": thalamus.state_dict(), "frontend": frontend.state_dict()},
            ckpt_path,
        )
        if rec_targ:
            save_wav_mono(os.path.join(args.out_dir, "01_input_target.wav"), np.concatenate(list(rec_targ)), audio_fs)
            save_wav_mono(os.path.join(args.out_dir, "02_cortex_self.wav"), np.concatenate(list(rec_ctx)), audio_fs)
            save_wav_mono(os.path.join(args.out_dir, "03_eeg_decoded.wav"), np.concatenate(list(rec_bio)), audio_fs)
        print(f"\n💾 Saved `{ckpt_path}` + 3 WAVs in `{args.out_dir}/`", flush=True)

    def _worker():
        sim_acc = 0.0
        while not stop_evt.is_set():
            if (not args.no_audio) and len(out_q) >= 14:
                wake_evt.wait(0.002); wake_evt.clear(); continue

            ext_drive_gate_gpu.fill_(0.0 if st_ctl["autonomous"] else 1.0)

            with torch.cuda.stream(stream), torch.no_grad():
                if patch_eeg is not None:
                    sim_acc += (core.eeg_fs * hop_size) / float(audio_fs)
                    while sim_acc >= 1.0:
                        sim_acc -= 1.0
                        g_eeg.replay()
                else:
                    if abs(float(lsl_meta["sps"]) - core.eeg_fs) > 1.0:
                        core.set_eeg_fs(float(lsl_meta["sps"]))
                    scale_in_gpu.fill_(core.uv_scale if lsl_meta["is_int32"] else 1.0)
                    pulled = 0
                    while pulled < 6 and raw_float_q:
                        host_eeg_np[:] = raw_float_q.popleft()
                        sx_eeg.copy_(host_eeg_pin, non_blocking=True)
                        g_eeg.replay()
                        pulled += 1

                if args.use_mic:
                    if in_q:
                        mic_hop_gpu.copy_(torch.from_numpy(in_q.popleft()), non_blocking=True)
                    else:
                        mic_hop_gpu.zero_()

                g_hop.replay()
                host_out_pin.copy_(out_stereo_gpu, non_blocking=True)
                host_targ_pin.copy_(mic_hop_gpu, non_blocking=True)
                if (st_ctl["hops"] & 7) == 0:
                    host_stats_pin.copy_(stats_gpu, non_blocking=True)
                stream.synchronize()

            out_np = host_out_pin.numpy().copy()
            rec_targ.append(host_targ_pin.numpy().copy())
            rec_bio.append(out_np[:, 0].copy())
            rec_ctx.append((out_np[:, 1] / 0.75).clip(-1.0, 1.0).copy())
            if not args.no_audio:
                out_q.append(out_np)
            st_ctl["hops"] += 1

    threading.Thread(target=_worker, daemon=True).start()

    if not args.no_audio:
        import sounddevice as sd
        in_dev, in_name, out_dev, out_name = select_audio_devices(sd, args.audio_in, args.audio_out)
        print(f"🔊 [AUDIO] Out={out_name} (L=16ch EEG Decoded | R=5-Level Wave Cortex)", flush=True)

        def _out_writer():
            zeros = np.zeros((hop_size, 2), dtype=np.float32)
            with sd.OutputStream(samplerate=audio_fs, device=out_dev, channels=2, dtype="float32", latency="low") as ostream:
                while not stop_evt.is_set():
                    blk = out_q.popleft() if out_q else zeros
                    wake_evt.set()
                    ostream.write(blk)

        threading.Thread(target=_out_writer, daemon=True).start()

        if args.use_mic:
            def _in_reader():
                with sd.InputStream(samplerate=audio_fs, device=in_dev, blocksize=hop_size, channels=1, dtype="float32") as istream:
                    while not stop_evt.is_set():
                        data, _ = istream.read(hop_size)
                        in_q.append(data[:, 0].copy())
            threading.Thread(target=_in_reader, daemon=True).start()

    old_tty = None
    try:
        import termios, tty
        if sys.stdin.isatty():
            old_tty = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
    except Exception:
        old_tty = None

    try:
        while True:
            time.sleep(0.5)
            el = time.perf_counter() - st_ctl["t0"]
            if args.duration > 0.0 and el >= args.duration:
                break

            if old_tty is not None:
                while select.select([sys.stdin], [], [], 0.0)[0]:
                    ch = sys.stdin.read(1)
                    if ch in ("n", "N"):
                        st_ctl["null_shuffle"] = not st_ctl["null_shuffle"]
                        frontend.null_shuffle_gpu.fill_(1.0 if st_ctl["null_shuffle"] else 0.0)
                        print(f"\n🧪 [NULL SHUFFLE]: {'ON' if st_ctl['null_shuffle'] else 'OFF'}", flush=True)
                    elif ch in ("f", "F"):
                        st_ctl["freeze_q"] = not st_ctl["freeze_q"]
                        thalamus.freeze_q_gpu.fill_(1.0 if st_ctl["freeze_q"] else 0.0)
                    elif ch in ("p", "P"):
                        st_ctl["autonomous"] = not st_ctl["autonomous"]
                    elif ch == "b":
                        st_ctl["bio_auth"] = max(0.0, round(st_ctl["bio_auth"] - 0.1, 2))
                        thalamus.bio_auth_scale.fill_(st_ctl["bio_auth"])
                    elif ch == "B":
                        st_ctl["bio_auth"] = min(1.0, round(st_ctl["bio_auth"] + 0.1, 2))
                        thalamus.bio_auth_scale.fill_(st_ctl["bio_auth"])
                    elif ch in ("s", "S"):
                        save_everything()

            s = host_stats_pin.tolist()
            d_p = s[6:11]
            best_lvl = int(np.argmax(d_p))
            tag = "AUTO-TALK" if st_ctl["autonomous"] else ("STREAM-SIM" if args.mode == "self-train" else "STREAM-LSL")
            null_tag = " [NULL!]" if st_ctl["null_shuffle"] else ""
            print(
                f"[{tag} {el:5.1f}s] SelfR={s[0]:+.2f} ReproMSE={s[12]:.3f} | "
                f"BioSpecR={s[1]:+.2f} Acc={s[2]*100:4.1f}% (MinCls={s[3]*100:3.0f}%) | "
                f"Dock=L{best_lvl}({d_p[best_lvl]*100:2.0f}%) Lag={s[4]:+4.0f}ms wBio={s[5]:.2f} | Protos={int(s[13]):2d}/32{null_tag}",
                flush=True,
            )
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        wake_evt.set()
        save_everything()
        if old_tty is not None:
            try:
                import termios
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
            except Exception:
                pass


if __name__ == "__main__":
    main()

```

# neuro_talker_sim.py
```neuro_talker_sim.py
#!/usr/bin/env python3
"""GPU Pure-Phase WM Simulator (`sim`) & End-to-End Biophysical 16-ch Microvolt EEG Simulator (`sim-eeg`)."""

from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn

from neuro_wm_emulator import build_holographic_orth_120
from neuro_wm_geometry import (
    FREEEEG16_COORDS_X,
    FREEEEG16_COORDS_Y,
    NUM_CHANNELS,
    NUM_PAIRS,
    REF_16_X,
    REF_16_Y,
)
from neuro_noise_basis import SpectralStochasticBasisGPU
from neuro_talker_models import HOP_DEFAULT, TWO_PI


class SimWM7BandGPU(nn.Module):
    LABELS = ("_", "А", "О", "У", "И", "Ш")

    def __init__(self, U_120x120: torch.Tensor, audio_fs: int = 48000, hop_size: int = HOP_DEFAULT, lead_ms: float = 0.0):
        super().__init__()
        self.device = U_120x120.device
        self.audio_fs = int(audio_fs)
        self.hop_size = int(hop_size)
        self.dt_hop = float(hop_size) / float(audio_fs)
        self.lead_s = float(lead_ms) / 1000.0

        noise_basis = SpectralStochasticBasisGPU(U_120x120, audio_fs=audio_fs, block_size=hop_size, device=self.device)
        self.register_buffer("noise_bands_32xL", noise_basis.noise_bands_32xL.clone())
        self.noise_len = self.noise_bands_32xL.shape[1]

        Q_120 = build_holographic_orth_120(U_120x120)
        self.register_buffer("B_6x7x120", Q_120[0:42].reshape(6, 7, NUM_PAIRS).clone().contiguous())
        gen = torch.Generator(device=self.device).manual_seed(4242)
        self.register_buffer("R_6x7x16", torch.randn(6, 7, NUM_CHANNELS, generator=gen, device=self.device) * 0.14)

        rows = [
            (1, 0.48, 730.0, 1100.0, 2450.0, 130.0, 1.0, 1.0),
            (0, 0.24, 500.0, 1500.0, 2500.0, 130.0, 0.0, 0.0),
            (2, 0.48, 500.0,  820.0, 2400.0, 145.0, 1.0, 1.0),
            (0, 0.24, 500.0, 1500.0, 2500.0, 145.0, 0.0, 0.0),
            (3, 0.48, 310.0,  780.0, 2250.0, 115.0, 1.0, 1.0),
            (0, 0.24, 500.0, 1500.0, 2500.0, 115.0, 0.0, 0.0),
            (4, 0.48, 280.0, 2250.0, 2950.0, 165.0, 1.0, 1.0),
            (0, 0.24, 500.0, 1500.0, 2500.0, 165.0, 0.0, 0.0),
            (5, 0.32, 3600.0, 4800.0, 6000.0, 130.0, 0.0, 0.65),
            (1, 0.44, 730.0, 1100.0, 2450.0, 138.0, 1.0, 1.0),
            (0, 0.60, 500.0, 1500.0, 2500.0, 130.0, 0.0, 0.0),
        ]
        end_t = np.cumsum([r[1] for r in rows]).astype(np.float32)
        self.total_dur = float(end_t[-1])
        self.n_seg = len(rows)
        self.register_buffer("ph_end_t", torch.tensor(end_t, device=self.device))
        self.register_buffer("ph_code", torch.tensor([r[0] for r in rows], dtype=torch.long, device=self.device))
        self.register_buffer("ph_f1", torch.tensor([r[2] for r in rows], dtype=torch.float32, device=self.device))
        self.register_buffer("ph_f2", torch.tensor([r[3] for r in rows], dtype=torch.float32, device=self.device))
        self.register_buffer("ph_f3", torch.tensor([r[4] for r in rows], dtype=torch.float32, device=self.device))
        self.register_buffer("ph_f0", torch.tensor([r[5] for r in rows], dtype=torch.float32, device=self.device))
        self.register_buffer("ph_vo", torch.tensor([r[6] for r in rows], dtype=torch.float32, device=self.device))
        self.register_buffer("ph_amp", torch.tensor([r[7] for r in rows], dtype=torch.float32, device=self.device))
        self.register_buffer("eye_6", torch.eye(6, device=self.device))

        self.register_buffer("sim_time", torch.tensor(0.0, device=self.device))
        self.register_buffer("sim_speed_gpu", torch.tensor(1.0, device=self.device))
        self.register_buffer("wm_state_6", torch.tensor([1.0, 0, 0, 0, 0, 0], device=self.device))
        self.register_buffer("wm_amp", torch.tensor(0.0, device=self.device))
        self.register_buffer("cur_code", torch.tensor(0, dtype=torch.long, device=self.device))

        self.register_buffer("harm_k_36", torch.arange(1, 37, device=self.device, dtype=torch.float32))
        self.register_buffer("harm_disp", torch.arange(1, 37, device=self.device, dtype=torch.float32) * 0.22)
        self.register_buffer("t_idx", torch.arange(1, hop_size + 1, device=self.device, dtype=torch.float32))
        self.register_buffer("t_idx_long", torch.arange(hop_size, device=self.device, dtype=torch.long))
        self.register_buffer("phase_acc", torch.tensor(0.0, device=self.device))
        self.register_buffer("noise_ptr", torch.tensor(0, dtype=torch.long, device=self.device))

        self.register_buffer("f1", torch.tensor(500.0, device=self.device))
        self.register_buffer("f2", torch.tensor(1500.0, device=self.device))
        self.register_buffer("f3", torch.tensor(2500.0, device=self.device))
        self.register_buffer("f0", torch.tensor(130.0, device=self.device))
        self.register_buffer("voiced", torch.tensor(0.0, device=self.device))
        self.register_buffer("amp", torch.tensor(0.0, device=self.device))
        self.register_buffer("sim_M_32x120", torch.zeros(32, NUM_PAIRS, device=self.device))
        self.to(self.device)

    @torch.no_grad()
    def step_mic_only(self, out_mic_hop: torch.Tensor, advance_time: bool = True):
        if advance_time:
            self.sim_time.add_(self.dt_hop * self.sim_speed_gpu)
        t_voice = (self.sim_time - max(0.0, self.lead_s)).remainder(self.total_dur)
        v_idx1 = torch.searchsorted(self.ph_end_t, t_voice).clamp(0, self.n_seg - 1).view(1)
        self.cur_code.copy_(self.ph_code.index_select(0, v_idx1).squeeze(0))

        sp = (0.28 * self.sim_speed_gpu).clamp(0.15, 0.85)
        self.f1.lerp_(self.ph_f1.index_select(0, v_idx1).squeeze(0), sp)
        self.f2.lerp_(self.ph_f2.index_select(0, v_idx1).squeeze(0), sp)
        self.f3.lerp_(self.ph_f3.index_select(0, v_idx1).squeeze(0), sp)
        self.f0.lerp_(self.ph_f0.index_select(0, v_idx1).squeeze(0), sp)
        self.voiced.lerp_(self.ph_vo.index_select(0, v_idx1).squeeze(0), sp)
        self.amp.lerp_(self.ph_amp.index_select(0, v_idx1).squeeze(0), sp)

        inc = self.f0 * (TWO_PI / float(self.audio_fs))
        ph = (self.phase_acc + inc * self.t_idx).remainder(TWO_PI)
        self.phase_acc.copy_(ph[-1])

        f_h = self.harm_k_36 * self.f0
        def _lorentz(fc: torch.Tensor, bw: float) -> torch.Tensor:
            r = f_h / fc
            return 1.0 / torch.sqrt((1.0 - r * r) ** 2 + (r / (fc / bw)) ** 2 + 0.025)

        form_env = _lorentz(self.f1, 95.0) + 0.70 * _lorentz(self.f2, 130.0) + 0.35 * _lorentz(self.f3, 180.0)
        amps = form_env / (self.harm_k_36 ** 1.15)
        voiced_wave = torch.mv(torch.sin(ph[:, None] * self.harm_k_36[None, :] + self.harm_disp[None, :]), amps) * 0.068

        n_idx = (self.noise_ptr + self.t_idx_long).remainder(self.noise_len)
        self.noise_ptr.copy_((self.noise_ptr + self.hop_size).remainder(self.noise_len))
        fric = self.noise_bands_32xL[4:14].index_select(1, n_idx).mean(dim=0) * 0.42

        sig = (voiced_wave * self.voiced + fric * (1.0 - self.voiced)) * self.amp
        out_mic_hop.copy_(sig)

    @torch.no_grad()
    def step_sim_wm_and_mic(self, out_d: torch.Tensor, out_ref: torch.Tensor, out_lam: torch.Tensor, out_clk: torch.Tensor, out_mic_hop: torch.Tensor):
        self.sim_time.add_(self.dt_hop * self.sim_speed_gpu)
        tm = self.sim_time.remainder(self.total_dur)
        idx1 = torch.searchsorted(self.ph_end_t, tm).clamp(0, self.n_seg - 1).view(1)
        code1 = self.ph_code.index_select(0, idx1)

        sp = (0.30 * self.sim_speed_gpu).clamp(0.15, 0.85)
        self.wm_state_6.lerp_(self.eye_6.index_select(0, code1).squeeze(0), sp)
        self.wm_amp.lerp_(self.ph_amp.index_select(0, idx1).squeeze(0), sp)
        act = self.wm_amp.clamp(0.0, 1.0)

        d_raw = torch.einsum("k,kbc->bc", self.wm_state_6, self.B_6x7x120)
        band_scale = torch.stack([
            0.18 + 0.14 * act,
            0.18 + 0.20 * act,
            0.32 * (1.0 - 0.65 * act),
            0.06 + 0.28 * act,
            0.05 + 0.32 * act,
            0.04 + 0.30 * act,
            0.04 + 0.25 * act,
        ])[:, None]
        d_7 = torch.sin(d_raw * 2.5) * band_scale
        ref_7 = torch.einsum("k,kbc->bc", self.wm_state_6, self.R_6x7x16) * (0.25 + 0.75 * act)

        pred_down = 0.35 * d_7[0] + 0.35 * d_7[1] + 0.30 * d_7[3]
        fast_burst = 0.50 * d_7[4] + 0.30 * d_7[5] + 0.20 * d_7[6] - 0.45 * pred_down
        out_d.copy_(d_7)
        out_ref.copy_(ref_7)
        out_lam[0].copy_(pred_down)
        out_lam[1].copy_(fast_burst)

        self.sim_M_32x120.copy_(torch.roll(self.sim_M_32x120, shifts=-1, dims=0))
        self.sim_M_32x120[-1].copy_(pred_down + fast_burst)

        th = (self.sim_time * (TWO_PI * 5.8)).remainder(TWO_PI)
        dl = (self.sim_time * (TWO_PI * 2.1)).remainder(TWO_PI)
        out_clk.copy_(torch.stack([
            torch.cos(dl), torch.sin(dl), torch.cos(th), torch.sin(th),
            0.4 + 0.5 * act, 0.25 + 0.65 * act, 0.2 + 0.6 * act, 0.1 + 0.6 * act,
        ]))
        self.step_mic_only(out_mic_hop, advance_time=False)


class BiophysicalEEGSymGPU(nn.Module):
    """
    100% GPU End-to-End Biophysical 16-ch Microvolt EEG Generator (--eeg-source sim-eeg):
    - Smooth mesoscopic cortical traveling waves + spiral/radial vortices across the 26-mm patch
      so spatial phase structure survives realistic skull volume conduction (sigma = 7.5 mm) & local REF!
    - 1/f^1.5 pink cortical background (~22 µV) + zero-lag EMG (~2.5 µV) + 50/100/150 Hz mains hum.
    - Beta/Gamma push-pull on pauses (_) and physiological delay (`lag_ms`, default 75ms + ~85ms filter = ~160ms).
    - Feeds DIRECTLY into CanonicalJEPAWMCore.step_single_gpu() — 100% identical pipeline to live LSL!
    """

    def __init__(
        self,
        sim_wm: SimWM7BandGPU,
        eeg_fs: float = 250.0,
        lag_ms: float = 75.0,
        snr: float = 1.0,
        hum_uv: float = 18.0,
        mains_hz: float = 50.0,
    ):
        super().__init__()
        self.device = sim_wm.device
        self.eeg_fs = float(eeg_fs)
        self.dt_eeg = 1.0 / self.eeg_fs
        self.lag_s = float(lag_ms) / 1000.0
        self.total_dur = sim_wm.total_dur
        self.n_seg = sim_wm.n_seg
        self.mains_hz = float(mains_hz)
        self.hum_uv = float(hum_uv)
        self.snr = float(snr)
        self.hg_on = 1.0 if self.eeg_fs >= 450.0 else 0.0

        self.register_buffer("ph_end_t", sim_wm.ph_end_t.clone())
        self.register_buffer("ph_code", sim_wm.ph_code.clone())
        self.register_buffer("ph_amp", sim_wm.ph_amp.clone())
        self.register_buffer("eye_6", torch.eye(6, device=self.device))

        # 17 physical pin coords (16 active + local REF at +5.5, 0 mm) -> skull volume conduction kernel
        cx = torch.tensor(list(FREEEEG16_COORDS_X) + [REF_16_X], dtype=torch.float32)
        cy = torch.tensor(list(FREEEEG16_COORDS_Y) + [REF_16_Y], dtype=torch.float32)
        d2 = (cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2
        K_vol = torch.exp(-d2 / (2.0 * 7.5 ** 2))
        K_vol = K_vol / K_vol.sum(dim=1, keepdim=True)
        L_vol = 0.65 * K_vol + 0.35 * (torch.ones(17, 17) / 17.0)
        self.register_buffer("L_vol_17x17", L_vol.to(self.device))

        f_a = torch.tensor([2.1, 5.8, 17.5, 41.5, 73.0, 89.5, 134.0], dtype=torch.float32)
        f_b = torch.tensor([2.7, 6.6, 22.0, 46.0, 82.0, 93.0, 166.0], dtype=torch.float32)
        self.register_buffer("freqs_a_7", f_a.to(self.device))
        self.register_buffer("freqs_b_7", f_b.to(self.device))

        # Smooth mesoscopic spatial phase fields (planar waves + spiral vortices across 26-mm patch!)
        # Unlike i.i.d. pin phases, mesoscopic spatial wavelengths (25-60 mm) survive skull blur L_vol!
        gen = torch.Generator().manual_seed(202607)
        phi_a = torch.zeros(6, 7, 17, dtype=torch.float32)
        phi_b = torch.zeros(6, 7, 17, dtype=torch.float32)
        for s in range(6):
            for b in range(7):
                ang_a = float(torch.empty(1).uniform_(0.0, TWO_PI, generator=gen).item())
                ang_b = float(torch.empty(1).uniform_(0.0, TWO_PI, generator=gen).item())
                k_a = float(torch.empty(1).uniform_(0.11, 0.20, generator=gen).item())
                k_b = float(torch.empty(1).uniform_(0.11, 0.20, generator=gen).item())
                spiral = 1.0 if ((s + b) % 2 == 1) else -1.0
                off_x = float(torch.empty(1).uniform_(-4.0, 4.0, generator=gen).item())
                off_y = float(torch.empty(1).uniform_(-4.0, 4.0, generator=gen).item())
                th_c = torch.atan2(cy - off_y, cx - off_x)
                r_c = torch.sqrt((cx - off_x) ** 2 + (cy - off_y) ** 2 + 1.0)
                phi_a[s, b] = k_a * (cx * math.cos(ang_a) + cy * math.sin(ang_a)) + 0.55 * spiral * th_c
                phi_b[s, b] = k_b * (cx * math.cos(ang_b) + cy * math.sin(ang_b)) + 0.14 * r_c
        self.register_buffer("phi_a_6x7x17", phi_a.to(self.device))
        self.register_buffer("phi_b_6x7x17", phi_b.to(self.device))

        hum_g = 1.0 + torch.randn(16, generator=gen) * 0.14
        self.register_buffer("hum_gain_16", hum_g.to(self.device))

        # Seamless 16384-sample periodic 1/f^1.5 pink cortical background + zero-lag EMG ring (CUDAGraph-safe!)
        L_n = 16384
        self.noise_len = L_n
        raw_p = torch.randn(17, L_n, generator=gen)
        Xp = torch.fft.rfft(raw_p, dim=-1)
        fr = torch.fft.rfftfreq(L_n, d=1.0 / self.eeg_fs)
        pink_w = torch.where(fr >= 0.5, 1.0 / (fr.clamp(min=0.5) ** 0.78), torch.zeros_like(fr))
        pink_17xL = torch.fft.irfft(Xp * pink_w[None, :], n=L_n, dim=-1)
        pink_17xL = pink_17xL / (pink_17xL.std(dim=-1, keepdim=True) + 1e-6) * 20.0

        raw_e = torch.randn(1, L_n, generator=gen)
        Xe = torch.fft.rfft(raw_e, dim=-1)
        emg_w = ((fr >= 55.0) & (fr <= 200.0)).to(torch.float32)
        emg_1xL = torch.fft.irfft(Xe * emg_w[None, :], n=L_n, dim=-1)
        emg_1xL = emg_1xL / (emg_1xL.std() + 1e-6) * 2.5
        emg_spatial = 0.85 + 0.15 * torch.randn(17, 1, generator=gen)
        bg_17xL = torch.mm(L_vol, pink_17xL) + emg_spatial * emg_1xL
        self.register_buffer("bg_noise_Lx17", bg_17xL.T.contiguous().to(self.device))

        self.register_buffer("eeg_t", torch.tensor(0.0, device=self.device))
        self.register_buffer("noise_ptr", torch.tensor(0, dtype=torch.long, device=self.device))
        self.register_buffer("wm_state_6", torch.tensor([1.0, 0, 0, 0, 0, 0], device=self.device))
        self.register_buffer("wm_act", torch.tensor(0.0, device=self.device))
        self.env_alpha = float(1.0 - math.exp(-1.0 / (0.030 * self.eeg_fs)))
        self.to(self.device)

    @torch.no_grad()
    def step_sample_gpu(self, out_x_16: torch.Tensor, sim_time_gpu: torch.Tensor):
        t_brain = (sim_time_gpu - self.lag_s).remainder(self.total_dur)
        idx1 = torch.searchsorted(self.ph_end_t, t_brain).clamp(0, self.n_seg - 1).view(1)
        code1 = self.ph_code.index_select(0, idx1)
        self.wm_state_6.lerp_(self.eye_6.index_select(0, code1).squeeze(0), self.env_alpha)
        self.wm_act.lerp_(self.ph_amp.index_select(0, idx1).squeeze(0), self.env_alpha)

        # Keep eeg_t mod 100.0 (exact integer cycles for all frequencies -> zero phase glitch & float32 precision!)
        self.eeg_t.add_(self.dt_eeg).remainder_(100.0)
        t = self.eeg_t
        act = self.wm_act.clamp(0.0, 1.0)
        th_mod = 0.45 + 0.55 * torch.cos(TWO_PI * 5.8 * t)

        # Cortical µV before skull blur (yields realistic ~4-6 µV scalp FastG/Ripple after L_vol)
        amp_7 = torch.stack([
            5.0 + 4.0 * act,
            5.0 + 6.0 * act,
            14.0 * (1.0 - 0.72 * act) + 2.0,
            (0.8 + 10.5 * act) * self.snr,
            (0.6 + 12.0 * act) * self.snr,
            (0.5 + 10.5 * act) * self.snr,
            (0.4 + 9.5 * act) * self.snr * th_mod * self.hg_on,
        ])[:, None]

        w_a = torch.cos(TWO_PI * self.freqs_a_7[None, :, None] * t + self.phi_a_6x7x17)
        w_b = torch.cos(TWO_PI * self.freqs_b_7[None, :, None] * t + self.phi_b_6x7x17)
        wave_7x17 = torch.einsum("k,kbc->bc", self.wm_state_6, 0.60 * w_a + 0.40 * w_b)
        cort_17 = (wave_7x17 * amp_7).sum(dim=0)

        self.noise_ptr.copy_((self.noise_ptr + 1).remainder(self.noise_len))
        bg_17 = self.bg_noise_Lx17.index_select(0, self.noise_ptr.view(1)).squeeze(0)
        phi_17 = torch.mv(self.L_vol_17x17, cort_17) + bg_17

        hum = self.hum_uv * (
            torch.sin(TWO_PI * self.mains_hz * t)
            + 0.25 * torch.sin(TWO_PI * (2.0 * self.mains_hz) * t + 0.6)
            + 0.35 * torch.sin(TWO_PI * (3.0 * self.mains_hz) * t + 1.2)
        )
        out_x_16.copy_((phi_17[:NUM_CHANNELS] - phi_17[NUM_CHANNELS]) + hum * self.hum_gain_16)

```

# neuro_wave_cortex.py
```neuro_wave_cortex.py
#!/usr/bin/env python3
"""
neuro_wave_cortex.py — Uniform Continuous 5-Level Cortical Wave-Field WM + L3 Evidence Integration
- Includes the (M_mag + 1e-5) phase guard fix.
- Adds unsupervised L6a sequence transition memory T_trans_KxK & Hawkins L3 evidence accumulation
  (`decode_cortical_evidence_gpu`) so 16-ch EEG decoding uses top-down predictions p↓ + L3 calcium
  to reject 10-20 ms EEG noise twitches without blurring crisp transitions!
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_wm_geometry import NUM_PAIRS
from neuro_talker_models import N_BINS

TWO_PI = 2.0 * math.pi
WAVE_COMPLEX_MODES = 12
WAVE_DIM = WAVE_COMPLEX_MODES * 2
SCALP_SPATIAL_MODES = 24
SCALP_FEAT_DIM = 6 * SCALP_SPATIAL_MODES  # 144


def polar_ns5_real(M: torch.Tensor, eye_fallback: torch.Tensor) -> torch.Tensor:
    G = torch.mm(M.T, M)
    spec_sq = G.abs().sum(dim=1).amax()
    is_tiny = (spec_sq < 1e-10).to(M.dtype)
    inv_s = torch.rsqrt(spec_sq + 1e-10)
    X = torch.where(is_tiny > 0.5, eye_fallback, M * inv_s)
    eye_c = torch.eye(M.shape[1], device=M.device, dtype=M.dtype)
    for _ in range(5):
        X = 0.5 * torch.mm(X, 3.0 * eye_c - torch.mm(X.T, X))
    return X


def build_2d_wave_motif_basis(G: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    ax = torch.linspace(-1.0, 1.0, G, dtype=torch.float64)
    gy, gx = torch.meshgrid(ax, ax, indexing="ij")
    x, y = gx.reshape(-1), gy.reshape(-1)

    modes_c = []
    for ang_i in range(6):
        ang = ang_i * (math.pi / 3.0)
        k_sp = 2.4 if (ang_i % 2 == 0) else 3.6
        ph = k_sp * (x * math.cos(ang) + y * math.sin(ang))
        modes_c.append(torch.complex(torch.cos(ph), torch.sin(ph)))

    r0 = torch.sqrt(x * x + y * y + 0.04)
    modes_c.append(torch.complex(torch.cos(4.0 * r0), torch.sin(4.0 * r0)))
    modes_c.append(torch.complex(torch.cos(-4.0 * r0), torch.sin(-4.0 * r0)))

    for (cx, cy, spin, twist) in (
        (0.0, 0.0,  1.0, 2.2),
        (0.0, 0.0, -1.0, 2.2),
        (0.32, 0.18,  1.0, 1.8),
        (-0.32, -0.18, -1.0, 1.8),
    ):
        rr = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2 + 0.04)
        tt = torch.atan2(y - cy, x - cx)
        amp = torch.tanh(rr * 3.5)
        ph = spin * tt + twist * rr
        modes_c.append(torch.complex(amp * torch.cos(ph), amp * torch.sin(ph)))

    M_mat = torch.stack(modes_c, dim=0)
    Q_list = []
    for i in range(M_mat.shape[0]):
        v = M_mat[i].clone()
        for q in Q_list:
            v = v - torch.vdot(q, v) * q
        v = v / (torch.linalg.norm(v) + 1e-12)
        Q_list.append(v)
    Q_c = torch.stack(Q_list, dim=0)
    return Q_c.real.float().contiguous(), Q_c.imag.float().contiguous()


class ScalpHodgeWaveFrontend(nn.Module):
    def __init__(self, U_hodge_120x120: torch.Tensor, wave_dim: int = WAVE_DIM, device=None):
        super().__init__()
        self.device = device or U_hodge_120x120.device
        self.wave_dim = int(wave_dim)

        U_24 = U_hodge_120x120[:SCALP_SPATIAL_MODES].clone().contiguous()
        self.register_buffer("U_24x120", U_24)
        self.register_buffer("band_w_6", torch.tensor([1.0, 1.20, 1.30, 1.20, 0.95, 1.15], dtype=torch.float32))

        gen = torch.Generator().manual_seed(202612)
        eye_fb = torch.eye(SCALP_FEAT_DIM, self.wave_dim)
        P_init = polar_ns5_real(torch.randn(SCALP_FEAT_DIM, self.wave_dim, generator=gen), eye_fb)

        self.register_buffer("feat_mu", torch.zeros(SCALP_FEAT_DIM))
        self.register_buffer("feat_var", torch.ones(SCALP_FEAT_DIM) * 0.04)
        self.register_buffer("P_144xD", P_init.contiguous())
        self.register_buffer("eye_fb_144xD", eye_fb.contiguous())
        self.register_buffer("perm_120", torch.randperm(NUM_PAIRS))
        self.register_buffer("null_shuffle_gpu", torch.tensor(0.0))
        self.register_buffer("ema_x144", torch.zeros(SCALP_FEAT_DIM))
        self.register_buffer("ema_z_bio", torch.zeros(self.wave_dim))
        self.register_buffer("prev_z_bio", torch.zeros(self.wave_dim))
        self.register_buffer("vel_ema", torch.zeros(self.wave_dim))
        self.register_buffer("vel_pow", torch.tensor(0.05))
        self.register_buffer("bio_persistence", torch.tensor(0.0))
        self.to(self.device)

    @torch.no_grad()
    def extract_wave_coords_gpu(self, core) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d5 = core.C_bands_7x120[:5] - 0.78 * core.C_base_7x120[:5]
        l3 = core.L3_object_120.unsqueeze(0)
        stack6 = torch.cat([d5, l3], dim=0)
        stack6 = torch.where(self.null_shuffle_gpu > 0.5, stack6.index_select(1, self.perm_120), stack6)

        h_6x24 = torch.mm(stack6, self.U_24x120.T) * self.band_w_6.unsqueeze(1)
        f_144 = h_6x24.reshape(SCALP_FEAT_DIM)

        self.feat_mu.lerp_(f_144, 0.001)
        xc = f_144 - self.feat_mu
        self.feat_var.lerp_(xc * xc, 0.001)
        xn = (xc * torch.rsqrt(self.feat_var.clamp(min=0.012))).clamp(-4.0, 4.0)
        self.ema_x144.lerp_(xn, 0.50)

        y_d = torch.mv(self.P_144xD.T, self.ema_x144)
        recon = torch.mv(self.P_144xD, y_d)
        self.P_144xD.add_(0.0003 * torch.outer(self.ema_x144 - recon, y_d))
        self.P_144xD.copy_(polar_ns5_real(self.P_144xD, self.eye_fb_144xD))

        z_raw = F.normalize(y_d, p=2, dim=0)
        self.ema_z_bio.lerp_(z_raw, 0.50)
        z_bio = F.normalize(self.ema_z_bio, p=2, dim=0)

        dz = z_bio - self.prev_z_bio
        self.prev_z_bio.copy_(z_bio)
        cos_vel = (dz * self.vel_ema).sum() * torch.rsqrt((dz * dz).sum() * (self.vel_ema * self.vel_ema).sum() + 1e-8)
        self.vel_ema.lerp_(dz, 0.25)
        self.vel_pow.lerp_((dz * dz).sum(), 0.08)
        coh_vel = ((self.vel_ema * self.vel_ema).sum() / (self.vel_pow + 1e-5)).clamp(0.0, 1.0)
        p_now = (0.55 * coh_vel + 0.45 * F.relu(cos_vel)).clamp(0.0, 1.0)
        self.bio_persistence.lerp_(p_now, 0.08)
        return self.ema_x144, z_bio, self.bio_persistence


class SelfOrganizingSTFTField(nn.Module):
    """
    100% Unsupervised Continuous Audio Surface with:
    - Exact 1-winner STFT templates (zero silence hardcodes, zero cross-sound blur).
    - Unsupervised L6a temporal transition graph T_trans_KxK.
    - Hawkins L3 cortical evidence integrator (bottom-up + top-down p↓ + L6a transitions -> zero twitching!).
    """

    def __init__(self, B_64xBINS: torch.Tensor, n_protos: int = 32, wave_dim: int = WAVE_DIM, device=None):
        super().__init__()
        self.device = device or B_64xBINS.device
        self.K = int(n_protos)
        self.D = int(wave_dim)
        self.register_buffer("B_64xBINS", B_64xBINS.clone().contiguous())

        gen = torch.Generator().manual_seed(30307)
        self.register_buffer("M_64", torch.randn(self.K, 64, generator=gen).abs() * 0.02)
        self.register_buffer("M_mag", torch.zeros(self.K, N_BINS))
        self.register_buffer("M_dpre", torch.ones(self.K, N_BINS))
        self.register_buffer("M_dpim", torch.zeros(self.K, N_BINS))

        R0 = F.normalize(torch.randn(self.K, self.D, generator=gen), p=2, dim=-1)
        self.register_buffer("R_KxD", R0)
        self.register_buffer("usage", torch.full((self.K,), 1.0 / self.K))
        self.register_buffer("eye_K", torch.eye(self.K))
        self.register_buffer("prev_one_K", torch.full((self.K,), 1.0 / self.K))
        # Unsupervised L6a temporal transition counts (learns persistence & natural sequence transitions!)
        self.register_buffer("T_trans_KxK", torch.eye(self.K) * 0.05 + 1e-4)
        # Persistent L3 evidence accumulators (separate for cortex self-voice and for 16-ch EEG!)
        self.register_buffer("ev_bio_K", torch.zeros(self.K))
        self.register_buffer("prob_bio_K", torch.full((self.K,), 1.0 / self.K))
        self.to(self.device)

    @torch.no_grad()
    def observe_and_encode_gpu(
        self,
        mag_B: torch.Tensor,
        dpre_B: torch.Tensor,
        dpim_B: torch.Tensor,
        learn_gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_64 = torch.log1p(torch.mv(self.B_64xBINS, mag_B) * 16.0)
        d2 = ((s_64.unsqueeze(0) - self.M_64) ** 2).mean(dim=1)
        score = -d2 * 22.0 - (self.usage - 1.0 / self.K) * 1.8
        win_idx = torch.argmax(score).view(1)
        a_one = self.eye_K.index_select(0, win_idx).squeeze(0)

        lg = learn_gate.clamp(0.0, 1.0)
        self.usage.lerp_(a_one, 0.008 * lg)
        # Learn raw temporal transition probabilities T[prev -> cur] completely unsupervised!
        self.T_trans_KxK.lerp_(torch.outer(self.prev_one_K, a_one), 0.006 * lg)
        self.prev_one_K.copy_(a_one)

        lr_m = (0.18 * lg * a_one).unsqueeze(1)
        self.M_64.add_(lr_m * (s_64.unsqueeze(0) - self.M_64))
        self.M_mag.add_(lr_m * (mag_B.unsqueeze(0) - self.M_mag))
        self.M_dpre.add_(lr_m * (dpre_B.unsqueeze(0) - self.M_dpre))
        self.M_dpim.add_(lr_m * (dpim_B.unsqueeze(0) - self.M_dpim))
        inv_ph = torch.rsqrt(self.M_dpre * self.M_dpre + self.M_dpim * self.M_dpim + 1e-8)
        self.M_dpre.mul_(inv_ph)
        self.M_dpim.mul_(inv_ph)

        dist_aud = torch.cdist(self.M_64, self.M_64)
        d_scale = dist_aud.mean().clamp(min=0.08)
        signed_w = (dist_aud - 0.25 * d_scale) / (d_scale + 1e-4)
        active_w = torch.sigmoid((self.usage - 0.004) * 350.0)
        pair_w = active_w[:, None] * active_w[None, :] * (1.0 - self.eye_K)

        diff_R = self.R_KxD.unsqueeze(1) - self.R_KxD.unsqueeze(0)
        dist_R2 = (diff_R * diff_R).sum(dim=-1, keepdim=True) + 0.16
        force_R = ((signed_w * pair_w).unsqueeze(-1) * diff_R / dist_R2).sum(dim=1)
        self.R_KxD.copy_(F.normalize(self.R_KxD + (0.020 * lg) * force_R, p=2, dim=-1))

        z_aud = self.R_KxD.index_select(0, win_idx).squeeze(0)
        return z_aud, s_64

    def _synthesize_from_weights(self, w_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mag = torch.mv(self.M_mag.T, w_k).clamp(min=0.0)
        # +1e-5 guarantees unit-circle phase advance NEVER collapses to 0 on silence frames!
        wm = w_k.unsqueeze(1) * (self.M_mag + 1e-5)
        p_re = (wm * self.M_dpre).sum(dim=0)
        p_im = (wm * self.M_dpim).sum(dim=0)
        inv_p = torch.rsqrt(p_re * p_re + p_im * p_im + 1e-12)
        return mag, p_re * inv_p, p_im * inv_p

    @torch.no_grad()
    def decode_wave_to_stft_gpu(self, m_wave_D: torch.Tensor, sharpness: float = 18.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-2 kWTA readout for the 5-level cortex self-voice."""
        m_u = F.normalize(m_wave_D, p=2, dim=0)
        alive_mask = torch.where(self.usage > 0.003, torch.zeros_like(self.usage), torch.full_like(self.usage, -10.0))
        sims = torch.mv(self.R_KxD, m_u) * sharpness + alive_mask
        top_vals, top_idx = torch.topk(sims, k=2, dim=0)
        w_k = torch.zeros_like(sims)
        w_k.scatter_(0, top_idx, F.softmax(top_vals, dim=0))
        return self._synthesize_from_weights(w_k)

    @torch.no_grad()
    def decode_bio_cortical_evidence_gpu(
        self,
        z_bio_bu_D: torch.Tensor,
        p_bio_td_D: torch.Tensor,
        sharpness: float = 16.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Hawkins TBT 2.0 + Miller WM 2.0 Cortical Evidence Readout for 16-ch EEG:
        Combines:
          1) Bottom-up 16-ch EEG evidence (dominant weight = 1.0 -> zero cheating, obeys Null-Shuffle!),
          2) Top-down prediction p↓ from the EEG's OWN 5-level wave cortex (weight = 0.28),
          3) Unsupervised L6a temporal transition prior T_trans (weight = 0.24),
        integrated in L3 synaptic calcium (tau ~ 28 ms) -> eliminates 10-20 ms EEG twitches!
        """
        zu_bu = F.normalize(z_bio_bu_D, p=2, dim=0)
        zu_td = F.normalize(p_bio_td_D, p=2, dim=0)

        sim_bu = torch.mv(self.R_KxD, zu_bu)
        sim_td = torch.mv(self.R_KxD, zu_td)

        # Row-normalized unsupervised transition probabilities P(cur | prev)
        T_prob = self.T_trans_KxK / (self.T_trans_KxK.sum(dim=1, keepdim=True) + 1e-5)
        tr_prior = torch.mv(T_prob.T, self.prob_bio_K)
        # Center transition prior so it rewards likely continuations/transitions without global bias
        tr_prior = (tr_prior - tr_prior.mean()) / (tr_prior.std(unbiased=False) + 1e-4)

        ev_now = sim_bu + 0.28 * sim_td + 0.14 * tr_prior.clamp(-2.0, 2.0)
        # Synaptic calcium L3 evidence integration (absorbs 10-20 ms EEG glitches, tracks 300ms 'Ш' crisply!)
        self.ev_bio_K.lerp_(ev_now, 0.36)

        alive_mask = torch.where(self.usage > 0.003, torch.zeros_like(self.usage), torch.full_like(self.usage, -10.0))
        logits = self.ev_bio_K * sharpness + alive_mask
        top_vals, top_idx = torch.topk(logits, k=2, dim=0)
        w_k = torch.zeros_like(logits)
        w_k.scatter_(0, top_idx, F.softmax(top_vals, dim=0))
        self.prob_bio_K.copy_(w_k)
        return self._synthesize_from_weights(w_k)


class LaminarWaveSheetLevel(nn.Module):
    def __init__(self, G, detune_sup_hz, detune_deep_hz, tau_ca, disp_c, beta_nl, damp_sup, dt, B_re, B_im, seed=1):
        super().__init__()
        self.G, self.N, self.dt = int(G), int(G) * int(G), float(dt)
        self.w_sup = TWO_PI * float(detune_sup_hz)
        self.w_deep = TWO_PI * float(detune_deep_hz)
        self.alpha_ca = float(1.0 - math.exp(-dt / max(0.010, tau_ca)))
        self.D_lat, self.c_disp, self.beta_nl, self.damp_sup = 0.24, float(disp_c), float(beta_nl), float(damp_sup)

        lap = torch.tensor([[0.05, 0.20, 0.05], [0.20, -1.0, 0.20], [0.05, 0.20, 0.05]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("lap_kern", lap)
        self.register_buffer("B_re", B_re)
        self.register_buffer("B_im", B_im)

        gen = torch.Generator().manual_seed(seed)
        self.register_buffer("sup_re", torch.randn(self.N, generator=gen) * 0.03)
        self.register_buffer("sup_im", torch.randn(self.N, generator=gen) * 0.03)
        self.register_buffer("deep_re", torch.randn(self.N, generator=gen) * 0.06)
        self.register_buffer("deep_im", torch.randn(self.N, generator=gen) * 0.06)
        self.register_buffer("ca_re", torch.zeros(self.N))
        self.register_buffer("ca_im", torch.zeros(self.N))
        self.register_buffer("surprise", torch.tensor(0.5))

    def _lap2d(self, f_N: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(f_N.view(1, 1, self.G, self.G), (1, 1, 1, 1), mode="circular"), self.lap_kern).view(self.N)

    def project_modes(self, re_N: torch.Tensor, im_N: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.mv(self.B_re, re_N) + torch.mv(self.B_im, im_N),
                          torch.mv(self.B_re, im_N) - torch.mv(self.B_im, re_N)], dim=0)

    def reconstruct_field(self, m_24: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m_re, m_im = m_24[:WAVE_COMPLEX_MODES], m_24[WAVE_COMPLEX_MODES:]
        return (torch.mv(self.B_re.T, m_re) - torch.mv(self.B_im.T, m_im),
                torch.mv(self.B_im.T, m_re) + torch.mv(self.B_re.T, m_im))

    @staticmethod
    def _step_cgl_envelope(re, im, w_det, beta_nl, damp, D_lat, c_disp, lap_r, lap_i, drv_r, drv_i, dt):
        amp2 = re * re + im * im
        ang = (w_det - beta_nl * amp2) * dt
        ca, sa = torch.cos(ang), torch.sin(ang)
        rr, ri = re * ca - im * sa, re * sa + im * ca
        nr = (1.0 - damp) * rr + dt * (D_lat * lap_r - c_disp * lap_i) + drv_r
        ni = (1.0 - damp) * ri + dt * (D_lat * lap_i + c_disp * lap_r) + drv_i
        inv_s = torch.rsqrt(1.0 + 0.45 * (nr * nr + ni * ni))
        return nr * inv_s, ni * inv_s

    @torch.no_grad()
    def step_wave_sheet(self, drive_up_24, pred_down_24, bio_wave_24, bio_weight, gate_open):
        dt = self.dt
        in_re, in_im = self.reconstruct_field(drive_up_24)
        pd_re, pd_im = self.reconstruct_field(pred_down_24)
        b_re, b_im = self.reconstruct_field(bio_wave_24)

        lap_dr, lap_di = self._lap2d(self.deep_re), self._lap2d(self.deep_im)
        ndr, ndi = self._step_cgl_envelope(
            self.deep_re, self.deep_im, self.w_deep, self.beta_nl, 0.26, self.D_lat, self.c_disp,
            lap_dr, lap_di, 0.30 * pd_re + 0.12 * self.ca_re + 0.45 * bio_weight * b_re,
            0.30 * pd_im + 0.12 * self.ca_im + 0.45 * bio_weight * b_im, dt,
        )
        self.deep_re.copy_(ndr); self.deep_im.copy_(ndi)

        lap_sr, lap_si = self._lap2d(self.sup_re), self._lap2d(self.sup_im)
        g_eff = (0.50 + 0.50 * gate_open)
        nsr, nsi = self._step_cgl_envelope(
            self.sup_re, self.sup_im, self.w_sup, self.beta_nl * 0.4, self.damp_sup, 0.28, self.c_disp * 0.5,
            lap_sr, lap_si, (0.70 * in_re + 0.35 * bio_weight * b_re + 0.12 * pd_re) * g_eff,
            (0.70 * in_im + 0.35 * bio_weight * b_im + 0.12 * pd_im) * g_eff, dt,
        )
        self.sup_re.copy_(nsr); self.sup_im.copy_(nsi)

        m_sup = self.project_modes(self.sup_re, self.sup_im)
        m_anom_up = m_sup - 0.65 * pred_down_24
        surp = (m_anom_up.norm() / (m_sup.norm() + 1e-4)).clamp(0.0, 1.4)
        self.surprise.lerp_(surp, 0.30)

        lr_ca = (self.alpha_ca * (0.65 + 0.60 * self.surprise.clamp(0.0, 1.0))).clamp(0.01, 0.92)
        self.ca_re.lerp_(0.75 * self.sup_re + 0.25 * self.deep_re, lr_ca)
        self.ca_im.lerp_(0.75 * self.sup_im + 0.25 * self.deep_im, lr_ca)
        return self.project_modes(self.ca_re, self.ca_im), m_anom_up, self.surprise


class HeterarchicalCorticalWaveFieldGPU(nn.Module):
    def __init__(self, B_64xBINS: torch.Tensor, G: int = 32, dt: float = 512.0 / 48000.0, device=None):
        super().__init__()
        self.device = device or B_64xBINS.device
        self.G, self.num_levels, self.D = int(G), 5, WAVE_DIM

        B_re, B_im = build_2d_wave_motif_basis(self.G)
        level_cfg = [
            (0.00, 0.00, 0.011, 0.06, 0.02, 0.62, 101),
            (0.04, 0.06, 0.120, 0.28, 0.18, 0.42, 202),
            (0.08, 0.15, 0.500, 0.55, 0.42, 0.36, 303),
            (0.10, 0.20, 2.000, 0.75, 0.62, 0.32, 404),
            (0.06, 0.12, 7.500, 0.85, 0.72, 0.28, 505),
        ]
        self.levels = nn.ModuleList([
            LaminarWaveSheetLevel(self.G, fs, fd, tc, dc, bn, ds, dt, B_re, B_im, seed=sd)
            for (fs, fd, tc, dc, bn, ds, sd) in level_cfg
        ])
        self.audio_map = SelfOrganizingSTFTField(B_64xBINS, n_protos=32, wave_dim=self.D, device=self.device)

        gen = torch.Generator().manual_seed(9090)
        eye24 = torch.eye(self.D)
        self.register_buffer("eye_D", eye24)
        self.W_up = nn.ParameterList([
            nn.Parameter(polar_ns5_real(torch.randn(self.D, self.D, generator=gen), eye24), requires_grad=False)
            for _ in range(self.num_levels - 1)
        ])
        self.W_down = nn.ParameterList([
            nn.Parameter(torch.zeros(self.D, self.D), requires_grad=False)
            for _ in range(self.num_levels - 1)
        ])
        self.register_buffer("W_read_L0", eye24.clone())
        self.register_buffer("W_self_0", eye24 * 0.85)
        self.register_buffer("W_self_1", eye24 * 0.85)
        self.register_buffer("prev_m0", torch.zeros(self.D))
        self.register_buffer("prev_m1", torch.zeros(self.D))
        self.register_buffer("last_l3_5xD", torch.zeros(self.num_levels, self.D))
        self.register_buffer("last_repro_err", torch.zeros(self.D))
        self.register_buffer("repro_mse_ema", torch.tensor(1.0))

        # Dedicated 5-level BIO-ONLY predictive state (driven STRICTLY by 16-ch EEG, zero teacher access!)
        self.register_buffer("bio_l3_5xD", torch.zeros(self.num_levels, self.D))
        self.register_buffer("bio_alphas_5", torch.tensor([0.55, 0.16, 0.045, 0.012, 0.004]))
        self.to(self.device)

    @torch.no_grad()
    def step_bio_heterarchy_prediction_gpu(self, z_bio_l0_D: torch.Tensor) -> torch.Tensor:
        """
        Runs the 16-ch EEG readout through its OWN 5-level cortical calcium & top-down loop
        (sharing ONLY the learned world weights W_up / W_down / W_self_0, ZERO access to target audio!).
        Returns stabilizing top-down prediction p↓_bio [24] for L0!
        """
        p0_td = 0.55 * torch.mv(self.W_down[0], self.bio_l3_5xD[1]) + 0.45 * torch.mv(self.W_self_0, self.bio_l3_5xD[0])
        # Propagate EEG bottom-up through L0 -> L1 -> L2 -> L3 -> L4 with hierarchical calcium timescales
        self.bio_l3_5xD[0].lerp_(F.normalize(0.75 * z_bio_l0_D + 0.25 * p0_td, p=2, dim=0), self.bio_alphas_5[0])
        for l in range(1, self.num_levels):
            up_drv = torch.mv(self.W_up[l - 1], self.bio_l3_5xD[l - 1])
            self.bio_l3_5xD[l].lerp_(F.normalize(up_drv, p=2, dim=0), self.bio_alphas_5[l])
        return F.normalize(torch.mv(self.W_read_L0, p0_td), p=2, dim=0)

    @torch.no_grad()
    def step_cortex_gpu(self, z_aud_in_D, ext_drive_gate, bio_votes_5xD, bio_weights_5, learn_nlms):
        preds = [None] * self.num_levels
        preds[-1] = self.last_l3_5xD[-1]
        for l in range(self.num_levels - 2, -1, -1):
            preds[l] = torch.mv(self.W_down[l], self.last_l3_5xD[l + 1])
        preds[1] = 0.50 * preds[1] + 0.50 * torch.mv(self.W_self_1, self.prev_m1)
        preds[0] = 0.45 * preds[0] + 0.55 * torch.mv(self.W_self_0, self.prev_m0)

        drv0 = ext_drive_gate * (z_aud_in_D * 1.9 + 0.65 * self.last_repro_err) + (1.0 - ext_drive_gate) * preds[0] * 1.15
        prev_l3, prev_anom = None, None
        prev_surp = torch.ones((), device=self.device)
        l3_list = []

        for l in range(self.num_levels):
            drv = drv0 if l == 0 else torch.mv(self.W_up[l - 1], 0.55 * prev_l3 + 1.15 * prev_anom)
            m_l3, m_anom, surp = self.levels[l].step_wave_sheet(
                drv, preds[l], bio_votes_5xD[l], bio_weights_5[l], prev_surp
            )
            l3_list.append(m_l3)
            prev_l3, prev_anom, prev_surp = m_l3, m_anom, surp

        l3_stack = torch.stack(l3_list, dim=0)
        m0_norm = F.normalize(l3_stack[0], p=2, dim=0)
        m_out_0 = F.normalize(torch.mv(self.W_read_L0, m0_norm), p=2, dim=0)

        err_repro = (z_aud_in_D - m_out_0) * ext_drive_gate
        self.last_repro_err.copy_(err_repro)
        self.repro_mse_ema.lerp_((err_repro * err_repro).mean(), 0.08)

        ln = learn_nlms.clamp(0.0, 1.0)
        eta_r = (0.10 * ln * ext_drive_gate) / ((m0_norm * m0_norm).sum() + 0.10)
        self.W_read_L0.add_(eta_r * torch.outer(err_repro, m0_norm))
        self.W_read_L0.copy_(polar_ns5_real(self.W_read_L0, self.eye_D))

        for l in range(self.num_levels - 1):
            src = self.last_l3_5xD[l + 1]
            err = l3_stack[l] - torch.mv(self.W_down[l], src)
            eta = (0.055 * ln) / ((src * src).sum() + 0.15)
            self.W_down[l].data.add_(eta * torch.outer(err, src))
            self.W_down[l].data.mul_(1.0 - 0.0002 * ln)

        err0 = l3_stack[0] - torch.mv(self.W_self_0, self.prev_m0)
        self.W_self_0.add_(((0.05 * ln) / ((self.prev_m0 * self.prev_m0).sum() + 0.15)) * torch.outer(err0, self.prev_m0))
        self.W_self_0.mul_(1.0 - 0.0002 * ln)

        err1 = l3_stack[1] - torch.mv(self.W_self_1, self.prev_m1)
        self.W_self_1.add_(((0.05 * ln) / ((self.prev_m1 * self.prev_m1).sum() + 0.15)) * torch.outer(err1, self.prev_m1))
        self.W_self_1.mul_(1.0 - 0.0002 * ln)

        self.prev_m0.copy_(l3_stack[0])
        self.prev_m1.copy_(l3_stack[1])
        self.last_l3_5xD.copy_(l3_stack)
        return m_out_0, l3_stack

```

# neuro_dsp_engine.py
```neuro_dsp_engine.py
#!/usr/bin/env python3
"""Holographic Full-120D x 64-Slot Working Memory Psytrance & Free-Rhythm Generator Engine (Zero Slices, Zero Fluff)."""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from neuro_wm_core_universal import CanonicalJEPAWMCore
from neuro_wm_geometry import (
    NUM_CHANNELS,
    NUM_PAIRS,
    NUM_SLOTS,
    build_1pole_lpf_matrix,
    build_hodge_26mm_basis,
    sblend_norm_preserving,
)
from neuro_style_priors import build_7octave_modal_matrices
from neuro_wm_emulator import PsytranceHeterarchyWorld, BlindHeterarchySolver, build_holographic_orth_120
from neuro_noise_basis import SpectralStochasticBasisGPU

NUM_TELEMETRY = 64
TWO_PI = 2.0 * math.pi
_build_hodge_26mm_basis = build_hodge_26mm_basis


def _sblend_preserve_radius(v_emu: torch.Tensor, v_eeg: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    n_emu = torch.sqrt((v_emu * v_emu).sum(dim=-1, keepdim=True) + 1e-8)
    n_eeg = torch.sqrt((v_eeg * v_eeg).sum(dim=-1, keepdim=True) + 1e-8)
    u_lin = (1.0 - a) * (v_emu / n_emu) + a * (v_eeg / n_eeg)
    r_blend = (1.0 - a) * n_emu + a * n_eeg
    return u_lin * torch.rsqrt((u_lin * u_lin).sum(dim=-1, keepdim=True) + 1e-8) * r_blend


class GPUCoherentNeuroPedal(nn.Module):
    """
    Holographic Full-120D Working Memory Synthesizer:
    - ZERO dipole slicing: all projections pass through dense orthonormal Q_120x120 in O(120), where EVERY
      coordinate spans ALL 120 dipoles of the 26-mm 4000-column cortical patch simultaneously.
    - ZERO hardcoded decorative fluff (no pads, no dub delay, no ringing 120-mode wash, no wavefold noise).
    - Rhythm Section & Melodies emerge directly from the 64-slot trajectory M_dyn[64, 120]:
      * Step-indexed river geometry (||m_step||, turning velocity ||m_step - m_prev||, cosine novelty)
        jointly drives Kick presence/morphology, Bass pattern & intervals, Percussion hits, and Acid/Forest voices.
      * In 'generator' mode: ZERO beat clock, ZERO 16th chopper, ZERO sidechain — sound pulses and morphs strictly
        from live holistic 120-D trajectory motion and bursts!
    """

    def __init__(
        self,
        audio_fs: int = 48000,
        block_size: int = 64,
        mode: str = "psytrance",
        eeg_mix: float = 0.0,
        sim_capacity: float = 0.70,
        auto_complexity: bool = True,
        c_floor: float = 1.5,
        stochastic: float = 0.25,
        emu_bpm: float = 138.0,
        wet_mix: float = 0.80,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.audio_fs = int(audio_fs)
        self.block_size = int(block_size)
        self.mode = str(mode).lower()

        N, M = self.block_size, NUM_PAIRS
        for k_name, t_val in build_7octave_modal_matrices(self.audio_fs, N).items():
            self.register_buffer(k_name, t_val)

        U_120, _ = build_hodge_26mm_basis()
        Q_120 = build_holographic_orth_120(U_120)
        self.register_buffer("U_120x120", U_120)
        self.register_buffer("Q_120x120", Q_120)

        self.world = PsytranceHeterarchyWorld(U_120, audio_fs=self.audio_fs, block_size=N, bpm=emu_bpm, device=self.device)
        self.solver = BlindHeterarchySolver(U_120, sim_capacity=sim_capacity, audio_fs=self.audio_fs, block_size=N, device=self.device)
        self.stoch_basis = SpectralStochasticBasisGPU(U_120, audio_fs=self.audio_fs, block_size=N, device=self.device)

        self.register_buffer("eeg_mix_gpu", torch.tensor(float(max(0.0, min(1.0, eeg_mix)))))
        self.register_buffer("stochastic_gpu", torch.tensor(float(max(0.0, min(1.0, stochastic)))))
        self.register_buffer("wet_mix_gpu", torch.tensor(float(max(0.0, min(1.0, wet_mix)))))
        self.register_buffer("auto_complexity_gpu", torch.tensor(1.0 if auto_complexity else 0.0))
        self.register_buffer("c_floor_gpu", torch.tensor(float(max(0.4, min(12.0, c_floor)))))

        self.register_buffer("complexity_c", torch.tensor(float(max(0.4, c_floor))))
        self.register_buffer("r_wm_active", torch.tensor(2.0))
        self.register_buffer("distortion_eps", torch.tensor(0.0))
        self.register_buffer("cka_fidelity", torch.tensor(0.8))
        self.register_buffer("burst_artic", torch.tensor(0.0))

        self.register_buffer("M_agent_64x120", torch.zeros(NUM_SLOTS, M))
        self.register_buffer("m_base_120", torch.zeros(M))
        self.register_buffer("fast_burst_120", torch.zeros(M))
        self.register_buffer("wm_hf_120", torch.zeros(M))
        self.register_buffer("aud_s_state", torch.ones(M) / math.sqrt(float(M)))

        # Holographic projections (every element spans ALL 120 dipoles!)
        self.register_buffer("H_macro_120", torch.zeros(M))
        self.register_buffer("H_word_120", torch.zeros(M))
        self.register_buffer("H_live_120", torch.zeros(M))
        self.register_buffer("H_burst_120", torch.zeros(M))
        self.register_buffer("z_12", torch.zeros(12))

        idx_64 = torch.arange(NUM_SLOTS, dtype=torch.float32)
        w_sent = torch.exp(-(63.0 - idx_64) / 36.0); w_sent = (w_sent / w_sent.sum()).view(NUM_SLOTS, 1)
        w_word = torch.exp(-(63.0 - idx_64) / 10.0); w_word = (w_word / w_word.sum()).view(NUM_SLOTS, 1)
        w_lett = torch.exp(-(63.0 - idx_64) / 2.2);  w_lett = (w_lett / w_lett.sum()).view(NUM_SLOTS, 1)
        self.register_buffer("w_sent_64x1", w_sent)
        self.register_buffer("w_word_64x1", w_word)
        self.register_buffer("w_lett_64x1", w_lett)

        def _ratios(semis):
            return [2.0 ** (s / 12.0) for s in semis]
        scales_5x8 = torch.tensor([
            _ratios([0, 1, 4, 5, 7, 8, 10, 12]),
            _ratios([0, 1, 3, 5, 7, 8, 10, 12]),
            _ratios([0, 2, 3, 6, 7, 8, 11, 12]),
            _ratios([0, 2, 3, 7, 8, 10, 12, 14]),
            _ratios([0, 2, 3, 5, 7, 9, 10, 12]),
        ], dtype=torch.float32)
        self.register_buffer("scales_5x8", scales_5x8)
        self.register_buffer("roots_5", torch.tensor([46.249, 48.999, 51.913, 55.000, 58.270]))
        self.register_buffer("fm2_ratios_4", torch.tensor([1.0, 1.5, 2.0, 3.0], dtype=torch.float32))
        self.register_buffer("one_f", torch.tensor(1.0))
        self.register_buffer("zero_f", torch.tensor(0.0))

        harm_12, harm_8 = torch.arange(1, 13, dtype=torch.float32), torch.arange(1, 9, dtype=torch.float32)
        self.register_buffer("harm_12", harm_12)
        self.register_buffer("saw_amp_12", ((-1.0) ** torch.arange(12, dtype=torch.float32)) / harm_12)
        self.register_buffer("odd_mask_12", (harm_12.remainder(2.0) > 0.5).to(torch.float32))
        self.register_buffer("harm_8", harm_8)
        self.register_buffer("saw_amp_8", ((-1.0) ** torch.arange(8, dtype=torch.float32)) / harm_8)

        self.register_buffer("aud_dl_bar_4", torch.tensor(0.0))
        self.register_buffer("smooth_dl_hz", torch.tensor(float(emu_bpm) / 60.0))
        self.register_buffer("f_root_smooth", torch.tensor(51.913))
        self.register_buffer("scale_idx_gpu", torch.tensor(0, dtype=torch.long))
        self.register_buffer("bass_pat_gpu", torch.tensor(0, dtype=torch.long))
        self.register_buffer("prev_step_16", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("prev_beat_4", torch.tensor(-1, dtype=torch.long))

        self.register_buffer("k_gate_lat", torch.tensor(1.0))
        self.register_buffer("k_double_lat", torch.tensor(0.0))
        self.register_buffer("k_root_lat", torch.tensor(51.913))
        self.register_buffer("k_punch_lat", torch.tensor(340.0))
        self.register_buffer("k_sweep_lat", torch.tensor(82.0))
        self.register_buffer("k_decay_lat", torch.tensor(14.5))
        self.register_buffer("k_click_lat", torch.tensor(1950.0))

        self.register_buffer("b_phase", torch.tensor(0.0))
        self.register_buffer("b_gate_lat", torch.tensor(0.0))
        self.register_buffer("b_freq_lat", torch.tensor(51.913))
        self.register_buffer("b_decay_lat", torch.tensor(15.0))
        self.register_buffer("sn_gate_lat", torch.tensor(0.0))
        self.register_buffer("sn_freq_lat", torch.tensor(185.0))
        self.register_buffer("hat_ch_lat", torch.tensor(0.0))
        self.register_buffer("hat_oh_lat", torch.tensor(0.0))
        self.register_buffer("wood_gate_lat", torch.tensor(0.0))
        self.register_buffer("wood_freq_lat", torch.tensor(311.0))

        self.register_buffer("v1_freq", torch.tensor(207.65))
        self.register_buffer("v1_gate", torch.tensor(0.0))
        self.register_buffer("v1_ratchet", torch.tensor(0.0))
        self.register_buffer("v1_decay_lat", torch.tensor(15.0))
        self.register_buffer("v1_phase", torch.tensor(0.0))
        self.register_buffer("v1_cutoff", torch.tensor(1100.0))

        self.register_buffer("v2_freq", torch.tensor(311.13))
        self.register_buffer("v2_gate", torch.tensor(0.0))
        self.register_buffer("v2_fm_ratio", torch.tensor(1.5))
        self.register_buffer("v2_phase", torch.tensor(0.0))
        self.register_buffer("v2_mod_ph", torch.tensor(0.0))
        self.register_buffer("v2_formant_f1", torch.tensor(650.0))
        self.register_buffer("v2_formant_f2", torch.tensor(1600.0))
        self.register_buffer("v2_wake", torch.tensor(0.0))
        self.register_buffer("v3_wake", torch.tensor(0.0))
        self.register_buffer("gen_burst_env", torch.tensor(0.0))

        self.register_buffer("state_re", torch.zeros(M))
        self.register_buffer("state_im", torch.zeros(M))
        self.register_buffer("g_energy_ema", torch.tensor(0.01))
        self.register_buffer("g_onset_env", torch.tensor(0.0))
        H_185, A_185 = build_1pole_lpf_matrix(185.0, float(self.audio_fs), N)
        self.register_buffer("H_lp185_NxN", H_185)
        self.register_buffer("A_lp185_N", A_185)
        self.register_buffer("high_hpf_lp_2", torch.zeros(2))
        self.register_buffer("high_rms_ema", torch.tensor(0.20))

        self.register_buffer("t_idx_0_N", torch.arange(N, dtype=torch.float32))
        self.register_buffer("t_idx_1_N", torch.arange(1, N + 1, dtype=torch.float32))
        self.register_buffer("pluck_counter_gpu", torch.zeros(1))
        self.register_buffer("static_x_aud", torch.zeros(N, dtype=torch.float32))
        self.register_buffer("static_out_stereo", torch.zeros((N, 2), dtype=torch.float32))
        self.register_buffer("static_stats_64", torch.zeros(NUM_TELEMETRY, dtype=torch.float32))
        self.register_buffer("static_ch_rms_16", torch.zeros(NUM_CHANNELS, dtype=torch.float32))

        use_pin = (self.device.type == "cuda")
        self.host_in_pin = torch.zeros(N, dtype=torch.float32, pin_memory=use_pin)
        self.host_out_pin = torch.zeros((N, 2), dtype=torch.float32, pin_memory=use_pin)
        self.host_stats_pin = torch.zeros(NUM_TELEMETRY, dtype=torch.float32, pin_memory=use_pin)
        self.host_ch_rms_pin = torch.zeros(NUM_CHANNELS, dtype=torch.float32, pin_memory=use_pin)
        self.to(self.device)

    @torch.no_grad()
    def synth_test_guitar_pluck_gpu(self) -> torch.Tensor:
        N = self.block_size
        t = (self.pluck_counter_gpu + self.t_idx_0_N) / float(self.audio_fs)
        self.pluck_counter_gpu.add_(float(N)).remainder_(float(self.audio_fs * 600))
        step = (t / 1.2).floor()
        lt = t - step * 1.2
        idx = step.remainder(4.0)
        f0 = torch.where(idx < 0.5, 82.41, torch.where(idx < 1.5, 98.0, torch.where(idx < 2.5, 110.0, 123.47)))
        return (torch.sin(TWO_PI * f0 * lt) * 0.55 + torch.sin(4.0 * math.pi * f0 * lt) * 0.30 * torch.exp(-lt * 5.0)) * torch.exp(-lt * 3.8) * 0.65

    @torch.no_grad()
    def _step_and_render_cohesive_psytrance_gpu(self, core: CanonicalJEPAWMCore, with_kick_bass: bool = True):
        N, inv_fs = self.block_size, 1.0 / float(self.audio_fs)
        a = self.eeg_mix_gpu.clamp(0.0, 1.0)

        # 1. Unified Amodal 120-D WM River Update
        self.solver.step_blind_gpu()
        self.M_agent_64x120.lerp_(_sblend_preserve_radius(self.solver.M_word_64x120, core.M_word_64x120, a), 0.45)
        self.fast_burst_120.copy_((1.0 - a) * self.solver.fast_burst_120 + a * core.fast_burst_120)
        self.wm_hf_120.copy_(self.fast_burst_120 + 0.65 * self.M_agent_64x120[-1])
        self.aud_s_state.lerp_(sblend_norm_preserving(self.solver.s_state_120, core.s_state_120, a), 0.22)

        # 2. Geodesic Radius R in [0.0, 1.0]
        phase_qual = (1.0 - a) * 1.0 + a * core.phase_consistency
        r_now = (1.0 - a) * self.solver.r_wm_sim + a * core.r_wm_brain
        self.r_wm_active.lerp_(r_now, 0.06)
        targ_c = torch.where(self.auto_complexity_gpu > 0.5, torch.maximum(self.c_floor_gpu, self.r_wm_active), self.c_floor_gpu)
        self.complexity_c.lerp_(targ_c, 0.04)
        eps_now = (torch.relu(self.complexity_c - self.r_wm_active) / self.complexity_c.clamp(min=1.0)).clamp(0.0, 1.0)
        self.distortion_eps.lerp_(eps_now, 0.06)
        self.cka_fidelity.lerp_(phase_qual, 0.06)

        rad = ((self.complexity_c - 0.50) / 7.5).clamp(0.0, 1.0)
        theta_r = rad * (math.pi * 0.46)
        c_R = torch.cos(theta_r)
        s_R = torch.sin(theta_r)
        wm_mastery = ((1.0 - 0.65 * self.distortion_eps) * (0.4 + 0.6 * phase_qual)).clamp(0.20, 1.0)

        # 3. Holographic Projection across ALL 120 dipoles via dense orthonormal Q_120x120 (ZERO dipole slicing!)
        self.m_base_120.lerp_(self.M_agent_64x120[-1], 0.00018)
        M_dyn = self.M_agent_64x120 - 0.80 * self.m_base_120.unsqueeze(0)

        s_sent = (M_dyn * self.w_sent_64x1).sum(dim=0)
        s_word = (M_dyn * self.w_word_64x1).sum(dim=0) - 0.30 * s_sent
        s_lett = (M_dyn * self.w_lett_64x1).sum(dim=0) - 0.25 * s_word
        s_strk = M_dyn[-1] + 0.95 * self.fast_burst_120 + 0.35 * s_lett

        self.H_macro_120.lerp_(2.0 * torch.tanh(torch.mv(self.Q_120x120, s_sent) * 2.0), 0.14)
        self.H_word_120.lerp_(2.0 * torch.tanh(torch.mv(self.Q_120x120, s_word) * 2.0), 0.25)
        self.H_live_120.lerp_(2.2 * torch.tanh(torch.mv(self.Q_120x120, s_strk) * 2.2), 0.55)
        self.H_burst_120.copy_(torch.mv(self.Q_120x120, self.fast_burst_120))

        Hm, Hw, Hl, Hb = self.H_macro_120, self.H_word_120, self.H_live_120, self.H_burst_120
        self.z_12.copy_(torch.cat([Hm[0:3], Hw[3:6], Hl[6:12]]))

        # Holistic 120-D trajectory motion invariants across ALL 120 dipoles
        burst_peak = (torch.sqrt((Hb * Hb).mean() + 1e-8) * 4.2).clamp(0.0, 1.5)
        self.burst_artic.copy_(burst_peak.clamp(0.0, 1.0))
        self.gen_burst_env.copy_(torch.maximum(self.gen_burst_env * 0.92, (burst_peak - 0.18).clamp(0.0, 1.0)))

        # 4. Step-Indexed Holistic Trajectory Readout from the 64-Slot River M_dyn[slot]
        dl_step = self.smooth_dl_hz * inv_fs
        bar_p4 = (self.aud_dl_bar_4 + dl_step * self.t_idx_0_N).remainder(4.0)
        self.aud_dl_bar_4.copy_((self.aud_dl_bar_4 + dl_step * float(N)).remainder(4.0))
        dl_p = bar_p4.remainder(1.0)

        beat_4 = bar_p4[0].floor().to(torch.long).remainder(4)
        is_new_beat = (beat_4 != self.prev_beat_4).to(torch.float32)
        self.prev_beat_4.copy_(beat_4)

        step_16 = (bar_p4[0] * 4.0).floor().to(torch.long).remainder(16)
        is_new_16 = (step_16 != self.prev_step_16).to(torch.float32)
        self.prev_step_16.copy_(step_16)

        slot_now = (bar_p4[0] * 16.0).floor().to(torch.long).remainder(NUM_SLOTS)
        slot_prev = (slot_now - 4).remainder(NUM_SLOTS)
        m_step = M_dyn.index_select(0, slot_now.view(1)).squeeze(0)
        m_prev_step = M_dyn.index_select(0, slot_prev.view(1)).squeeze(0)
        # Holistic speed & energy of the 120-D pattern at THIS step in the river (uses ALL 120 dipoles!)
        step_energy = torch.tanh(torch.sqrt((m_step * m_step).sum() + 1e-8) * 1.8)
        dm_step = m_step - m_prev_step
        step_motion = torch.tanh(torch.sqrt((dm_step * dm_step).sum() + 1e-8) * 2.2)
        H_step = torch.mv(self.Q_120x120, m_step)

        target_bpm = (140.0 + (4.0 * c_R + 22.0 * s_R) * torch.tanh(Hm[0] * 0.85)).clamp(124.0, 164.0)
        self.smooth_dl_hz.lerp_(target_bpm / 60.0, 0.015)

        cand_root_idx = ((0.5 + 0.49 * torch.tanh(Hw[3] * 0.95)) * 4.99).floor().to(torch.long).clamp(0, 4)
        base_root_hz = self.roots_5.index_select(0, cand_root_idx.view(1)).squeeze(0)
        targ_root = torch.where(is_new_beat > 0.5, (1.0 - 0.65 * s_R) * 51.913 + 0.65 * s_R * base_root_hz, self.f_root_smooth)
        self.f_root_smooth.lerp_(targ_root, is_new_beat * 0.45 + 0.008)

        cand_scale = ((0.5 + 0.49 * torch.tanh(Hw[4] * 0.95)) * 4.99).floor().to(torch.long).clamp(0, 4)
        self.scale_idx_gpu.copy_(torch.where(is_new_beat > 0.5, torch.where(s_R > 0.20, cand_scale, torch.zeros_like(cand_scale)), self.scale_idx_gpu))
        cur_scale_8 = self.scales_5x8.index_select(0, self.scale_idx_gpu.view(1)).squeeze(0)

        # 5. HOLISTIC RHYTHM SECTION FROM STEP-INDEXED 120-D GEOMETRY (Zero dipole slices!)
        h_kbeat = H_step.index_select(0, beat_4.view(1)).squeeze(0)
        k_anchor_b = torch.where(beat_4 == 0, self.one_f, self.one_f * 0.92)
        k_wm_b = torch.sigmoid(h_kbeat * 2.2 + step_motion * 1.4 + 0.4)
        cand_kgate = c_R * k_anchor_b + s_R * k_wm_b
        cand_kdouble = (s_R > 0.35).to(torch.float32) * (step_motion > 0.55).to(torch.float32) * ((beat_4 == 3).to(torch.float32))
        self.k_gate_lat.copy_(torch.where(is_new_beat > 0.5, (cand_kgate > 0.42).to(torch.float32) * cand_kgate, self.k_gate_lat))
        self.k_double_lat.copy_(torch.where(is_new_beat > 0.5, cand_kdouble, self.k_double_lat))
        self.k_root_lat.copy_(torch.where(is_new_beat > 0.5, self.f_root_smooth, self.k_root_lat))
        self.k_punch_lat.copy_(torch.where(is_new_beat > 0.5, 330.0 + (40.0 * c_R + 130.0 * s_R) * torch.sigmoid(H_step[6]), self.k_punch_lat))
        self.k_sweep_lat.copy_(torch.where(is_new_beat > 0.5, 78.0 + 28.0 * s_R * torch.tanh(H_step[7]), self.k_sweep_lat))
        self.k_decay_lat.copy_(torch.where(is_new_beat > 0.5, 14.0 + 4.0 * s_R * torch.tanh(H_step[8]), self.k_decay_lat))
        self.k_click_lat.copy_(torch.where(is_new_beat > 0.5, 1950.0 + 750.0 * s_R * torch.tanh(H_step[9]), self.k_click_lat))

        is_off_kick = ((step_16 & 3) != 0).to(torch.float32)
        is_off_and = ((step_16 & 3) == 2).to(torch.float32)
        b_anchor = is_off_kick * (0.94 + 0.06 * is_off_and)
        b_wm_vel = is_off_kick * torch.sigmoid(H_step[16] * 1.8 + step_energy * 1.4 + 0.5 * is_off_and)
        cand_bgate = c_R * b_anchor + s_R * torch.where(b_wm_vel > 0.36, b_wm_vel, self.zero_f)
        b_int_idx = torch.where(
            (s_R > 0.28) & (H_step[20] > 0.65), torch.tensor(4, device=self.device, dtype=torch.long),
            torch.where((s_R > 0.45) & (H_step[20] < -0.75), torch.tensor(1, device=self.device, dtype=torch.long),
                        torch.zeros((), device=self.device, dtype=torch.long))
        )
        cand_bfreq = self.f_root_smooth * cur_scale_8.index_select(0, b_int_idx.view(1)).squeeze(0)
        self.b_gate_lat.copy_(torch.where(is_new_16 > 0.5, cand_bgate, self.b_gate_lat))
        self.b_freq_lat.copy_(torch.where(is_new_16 > 0.5, cand_bfreq, self.b_freq_lat))
        self.b_decay_lat.copy_(torch.where(is_new_16 > 0.5, 16.0 - 5.0 * s_R * torch.tanh(H_step[21]), self.b_decay_lat))
        self.bass_pat_gpu.copy_(torch.argmax(torch.abs(Hw[16:20])))

        noise_L, noise_R, _, _ = self.stoch_basis.sample_step_and_synthesize_noise_gpu(
            wm_highfreq_120=self.wm_hf_120, wm_syll_g8=Hl[64:72], wm_curl_s8=Hl[72:80],
            is_new_step=is_new_16, stochastic_t=self.stochastic_gpu,
        )
        is_bb = ((step_16 == 4) | (step_16 == 12)).to(torch.float32)
        cand_ch = c_R * (0.45 * is_off_and + 0.15 * is_off_kick) + s_R * (H_step[24] > 0.05).to(torch.float32) * torch.sigmoid(H_step[24] * 2.0) * 0.55
        cand_oh = c_R * is_off_and * 0.55 + s_R * ((H_step[25] > 0.55) & (is_off_kick > 0.5)).to(torch.float32) * 0.65
        cand_sn = c_R * is_bb * 0.65 + s_R * (H_step[26] > 0.42).to(torch.float32) * torch.sigmoid(H_step[26] * 2.2) * 0.85
        cand_wd = s_R * (step_motion > 0.48).to(torch.float32) * (H_step[27] > 0.35).to(torch.float32) * (1.0 - is_bb)

        self.hat_ch_lat.copy_(torch.where(is_new_16 > 0.5, cand_ch, self.hat_ch_lat))
        self.hat_oh_lat.copy_(torch.where(is_new_16 > 0.5, cand_oh, self.hat_oh_lat))
        self.sn_gate_lat.copy_(torch.where(is_new_16 > 0.5, cand_sn, self.sn_gate_lat))
        self.sn_freq_lat.copy_(torch.where(is_new_16 > 0.5, 175.0 + 70.0 * torch.sigmoid(H_step[28]), self.sn_freq_lat))
        self.wood_gate_lat.copy_(torch.where(is_new_16 > 0.5, cand_wd, self.wood_gate_lat))
        self.wood_freq_lat.copy_(torch.where(is_new_16 > 0.5, self.f_root_smooth * 4.0 * cur_scale_8.index_select(0, ((0.5 + 0.49 * torch.tanh(H_step[29])) * 7.99).floor().to(torch.long).clamp(0, 7).view(1)).squeeze(0), self.wood_freq_lat))

        # 6. 303 ACID & FOREST COUNTER-VOICE FROM HOLOGRAPHIC COORDINATES
        deg_logits_8 = Hl[32:40] * 1.6 + 0.5 * Hw[32:40]
        deg1_idx = torch.argmax(deg_logits_8)
        scale_ratio_1 = cur_scale_8.index_select(0, deg1_idx.view(1)).squeeze(0)
        v1_oct = torch.where((Hw[40] > 0.65) & ((step_16 & 3) == 2), 8.0, 4.0)
        cand_v1_hz = (self.f_root_smooth * v1_oct * scale_ratio_1).clamp(110.0, 1650.0)

        v1_trig_cond = (Hl[41] > (0.15 - 0.35 * s_R)).to(torch.float32)
        cand_v1_gate = v1_trig_cond * (0.45 + 0.55 * torch.sigmoid(Hl[42] * 2.0))
        cand_ratchet = (s_R > 0.35).to(torch.float32) * (Hl[43] > 0.55).to(torch.float32) * (cand_v1_gate > 0.2).to(torch.float32)

        if with_kick_bass:
            self.v1_freq.copy_(torch.where(is_new_16 > 0.5, cand_v1_hz, self.v1_freq))
            self.v1_gate.copy_(torch.where(is_new_16 > 0.5, cand_v1_gate, self.v1_gate))
            self.v1_ratchet.copy_(torch.where(is_new_16 > 0.5, cand_ratchet, self.v1_ratchet))
            self.v1_decay_lat.copy_(torch.where(is_new_16 > 0.5, (19.0 - 9.0 * torch.sigmoid(Hl[44] * 1.4)).clamp(8.0, 24.0), self.v1_decay_lat))
        else:
            self.v1_freq.lerp_(cand_v1_hz, 0.25)
            self.v1_gate.lerp_(torch.maximum(cand_v1_gate * 0.65, self.gen_burst_env), 0.35)

        targ_fc1 = (320.0 + 4400.0 * torch.sigmoid(Hl[45] * 1.6 + 0.75 * Hb[45])).clamp(260.0, 5600.0)
        self.v1_cutoff.lerp_(targ_fc1, 0.45)

        stroke_e = torch.sqrt(0.5 * (Hl[46] ** 2 + Hl[47] ** 2) + 1e-8)
        v2_cap = torch.sigmoid((stroke_e - (0.30 - 0.15 * s_R)) * 5.5)
        hocket = (1.0 - (0.85 * c_R + 0.50 * s_R * wm_mastery) * (self.v1_gate > 0.2).to(torch.float32)).clamp(0.0, 1.0)
        cand_v2_gate = hocket * v2_cap * torch.sigmoid(Hl[48] * 2.2 + 0.4) * (s_R > 0.12).to(torch.float32)
        deg2_idx = torch.argmax(Hl[49:57] * 1.6 - 0.35 * deg_logits_8)
        cand_v2_hz = (self.f_root_smooth * 4.0 * cur_scale_8.index_select(0, deg2_idx.view(1)).squeeze(0)).clamp(150.0, 1750.0)
        fm2_idx = ((0.5 + 0.49 * torch.tanh(Hl[57] * 1.4)) * 3.99).floor().to(torch.long).clamp(0, 3)
        cand_fm2_r = self.fm2_ratios_4.index_select(0, fm2_idx.view(1)).squeeze(0)

        if with_kick_bass:
            self.v2_freq.copy_(torch.where(is_new_16 > 0.5, cand_v2_hz, self.v2_freq))
            self.v2_gate.copy_(torch.where(is_new_16 > 0.5, cand_v2_gate, self.v2_gate))
            self.v2_fm_ratio.copy_(torch.where(is_new_16 > 0.5, cand_fm2_r, self.v2_fm_ratio))
        else:
            self.v2_freq.lerp_(cand_v2_hz, 0.25)
            self.v2_gate.lerp_(cand_v2_gate, 0.35)
            self.v2_fm_ratio.copy_(cand_fm2_r)
        self.v2_wake.copy_(self.v2_gate)

        self.v2_formant_f1.lerp_((360.0 + 550.0 * torch.sigmoid(Hl[58] * 1.5)).clamp(320.0, 950.0), 0.45)
        self.v2_formant_f2.lerp_((850.0 + 2150.0 * torch.sigmoid(Hl[59] * 1.5 + 0.5 * Hb[59])).clamp(750.0, 3200.0), 0.45)

        # 7. CLEAN VECTORIZED AUDIO SYNTHESIS
        dl_per = 1.0 / this.smooth_dl_hz if False else 1.0 / self.smooth_dl_hz
        tk = dl_p * dl_per
        s16_p = (dl_p * 4.0).remainder(1.0)
        t16 = s16_p * (dl_per * 0.25)
        t32 = ((dl_p * 8.0).remainder(1.0)) * (dl_per * 0.125)
        sidechain_pump = (torch.sigmoid((dl_p - 0.17) * 65.0) * torch.sigmoid((0.985 - dl_p) * 85.0)) if with_kick_bass else torch.ones_like(dl_p)

        use_dbl = (step_16 == 15) & (self.k_double_lat > 0.5)
        tk_eff = torch.where(use_dbl, t16, tk)
        k_win = torch.where(use_dbl, torch.sigmoid((0.24 - s16_p) * 75.0) * 0.85, torch.sigmoid((0.25 - dl_p) * 75.0))
        phi_k = TWO_PI * (self.k_root_lat * tk_eff + (self.k_punch_lat / self.k_sweep_lat) * (1.0 - torch.exp(-self.k_sweep_lat * tk_eff)))
        k_env = (1.0 - torch.exp(-950.0 * tk_eff)) * torch.exp(-self.k_decay_lat * tk_eff) * k_win * self.k_gate_lat
        kick_N = (torch.sin(phi_k) + 0.20 * torch.sin(TWO_PI * self.k_click_lat * tk_eff) * torch.exp(-560.0 * tk_eff)) * k_env * 0.96

        b_inc = self.b_freq_lat * (TWO_PI * inv_fs)
        ph_b_cont = (self.b_phase + b_inc * self.t_idx_1_N).remainder(TWO_PI)
        self.b_phase.copy_(ph_b_cont[-1])
        ph_b = (self.b_freq_lat * t16 * TWO_PI).remainder(TWO_PI) if with_kick_bass else ph_b_cont
        fc_b = (130.0 + (500.0 + 2100.0 * torch.sigmoid(Hl[60] * 1.4)) * torch.exp(-23.0 * t16)).clamp(120.0, 2800.0) if with_kick_bass else (140.0 + 750.0 * torch.sigmoid(Hl[60]))
        rb = (self.harm_8[:, None] * self.b_freq_lat) / (fc_b[None, :] if with_kick_bass else fc_b.view(1, 1))
        b_tilt = torch.pow(self.harm_8, -0.45 * torch.tanh(Hl[61]))
        b_saw = (torch.sin(self.harm_8[:, None] * ph_b[None, :]) * ((self.saw_amp_8 * b_tilt)[:, None] / (1.0 + rb ** 4))).sum(dim=0)
        if with_kick_bass:
            b_env = (1.0 - torch.exp(-980.0 * t16)) * torch.exp(-self.b_decay_lat * t16) * sidechain_pump * self.b_gate_lat
            low_raw = kick_N + torch.tanh((b_saw * 0.65 + torch.sin(ph_b) * 0.78) * 1.22) * b_env * 0.85
        else:
            low_raw = torch.tanh((b_saw * 0.45 + torch.sin(ph_b) * 0.60) * (0.25 + 0.55 * step_energy)) * 0.55

        v1_inc = self.v1_freq * (TWO_PI * inv_fs)
        ph1 = (self.v1_phase + v1_inc * self.t_idx_1_N).remainder(TWO_PI)
        self.v1_phase.copy_(ph1[-1])
        t_acid = torch.where(self.v1_ratchet > 0.5, t32, t16)
        if with_kick_bass:
            fc1 = (self.v1_cutoff * (0.45 + 1.25 * torch.exp(-self.v1_decay_lat * t_acid))).clamp(240.0, 5600.0)
            env1 = (1.0 - torch.exp(-950.0 * t_acid)) * torch.exp(-self.v1_decay_lat * t_acid) * self.v1_gate * sidechain_pump
        else:
            fc1 = self.v1_cutoff
            env1 = self.v1_gate
        r1 = (self.harm_12[:, None] * self.v1_freq) / (fc1[None, :] if with_kick_bass else fc1.view(1, 1))
        q1 = 3.0 + (2.0 * c_R + 4.8 * s_R) * torch.sigmoid(Hl[62])
        h1 = (1.0 / torch.sqrt((1.0 - r1 * r1) ** 2 + (r1 / q1) ** 2 + 0.06)) * (1.0 / (1.0 + 0.22 * r1 * r1))
        sq_blend = torch.sigmoid(Hl[63] * 1.8) * s_R
        tilt1 = torch.pow(self.harm_12, -0.5 * torch.tanh(Hl[80]))
        w1_12 = self.saw_amp_12 * tilt1 * ((1.0 - sq_blend) + sq_blend * self.odd_mask_12 * 1.45)
        sig1 = (torch.sin(self.harm_12[:, None] * ph1[None, :]) * (w1_12[:, None] * h1)).sum(dim=0)
        sig1 = torch.tanh(sig1 * 0.85) * env1 * 0.58
        pan1 = torch.tanh(Hl[81] * 0.9) * 0.42

        v2_inc = self.v2_freq * (TWO_PI * inv_fs)
        ph2 = (self.v2_phase + v2_inc * self.t_idx_1_N).remainder(TWO_PI)
        ph2_m = (self.v2_mod_ph + (v2_inc * self.v2_fm_ratio) * self.t_idx_1_N).remainder(TWO_PI)
        self.v2_phase.copy_(ph2[-1]); self.v2_mod_ph.copy_(ph2_m[-1])
        r2_f1 = (self.harm_8[:, None] * self.v2_freq) / self.v2_formant_f1
        r2_f2 = (self.harm_8[:, None] * self.v2_freq) / self.v2_formant_f2
        h2 = 0.50 / torch.sqrt((1.0 - r2_f1 * r2_f1) ** 2 + (r2_f1 / 3.8) ** 2 + 0.06) + 0.50 / torch.sqrt((1.0 - r2_f2 * r2_f2) ** 2 + (r2_f2 / 4.2) ** 2 + 0.06)
        fm2 = 0.25 + 0.70 * torch.sigmoid(Hl[106])
        env2 = ((1.0 - torch.exp(-950.0 * t16)) * torch.exp(-21.0 * t16) * self.v2_gate * sidechain_pump) if with_kick_bass else self.v2_gate
        sig2 = (torch.sin(self.harm_8[:, None] * ph2[None, :] + (fm2 * torch.sin(ph2_m))[None, :]) * (self.saw_amp_8[:, None] * h2)).sum(dim=0)
        sig2 = torch.tanh(sig2 * 0.82) * env2 * 0.46
        pan2 = c_R * (-pan1 * 1.25) + s_R * (torch.tanh(Hl[107] * 1.1) * 0.60)

        if with_kick_bass:
            hat_env = torch.exp(-64.0 * t16) * self.hat_ch_lat * 0.20 + torch.exp(-26.0 * t16) * self.hat_oh_lat * 0.16
            hat_L, hat_R = noise_L * hat_env, noise_R * hat_env
            sn_body = torch.sin(TWO_PI * (self.sn_freq_lat * t16 + 2.0 * (1.0 - torch.exp(-110.0 * t16)))) * torch.exp(-38.0 * t16) * self.sn_gate_lat * 0.26
            sn_snap = torch.exp(-36.0 * t16) * self.sn_gate_lat * 0.28
            sn_L = (sn_body + noise_L * sn_snap) * sidechain_pump
            sn_R = (sn_body + noise_R * sn_snap) * sidechain_pump
            wood_sig = torch.sin(TWO_PI * self.wood_freq_lat * t16 + 1.5 * torch.sin(TWO_PI * self.wood_freq_lat * 1.414 * t16) * torch.exp(-90.0 * t16)) * torch.exp(-55.0 * t16) * self.wood_gate_lat * 0.24
        else:
            burst_env = self.gen_burst_env * self.gen_burst_env * 0.16
            hat_L, hat_R = noise_L * burst_env, noise_R * burst_env
            sn_L = torch.zeros_like(noise_L)
            sn_R = torch.zeros_like(noise_R)
            wood_sig = torch.zeros_like(noise_L)

        wood_pan = torch.tanh(Hl[108]) * 0.55
        xh = torch.stack([
            sig1 * 0.5 * (1.0 - pan1) + sig2 * 0.5 * (1.0 - pan2) + wood_sig * 0.5 * (1.0 - wood_pan) + sn_L + hat_L,
            sig1 * 0.5 * (1.0 + pan1) + sig2 * 0.5 * (1.0 + pan2) + wood_sig * 0.5 * (1.0 + wood_pan) + sn_R + hat_R,
        ], dim=0)
        ylp = torch.mm(xh, self.H_lp185_NxN.T) + self.high_hpf_lp_2[:, None] * self.A_lp185_N[None, :]
        self.high_hpf_lp_2.copy_(ylp[:, -1])
        h_out = xh - ylp
        self.high_rms_ema.lerp_(torch.sqrt((h_out * h_out).sum() * (0.5 / float(N)) + 1e-8), 0.04)
        return h_out[0], h_out[1], low_raw

    @torch.no_grad()
    def process_psytrance_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        hl, hr, lr = self._step_and_render_cohesive_psytrance_gpu(core, with_kick_bass=True)
        low_m = torch.tanh(lr * 1.12) * 0.82
        hg = (self.wet_mix_gpu * 1.05) * torch.rsqrt(1.0 + 1.1 * self.high_rms_ema * self.high_rms_ema)
        m = torch.stack([low_m + hl * hg, low_m + hr * hg], dim=1)
        self.static_out_stereo.copy_(m * torch.rsqrt(1.0 + 0.14 * m * m) * 0.94)
        return self.static_out_stereo

    @torch.no_grad()
    def process_generator_gpu(self, core: CanonicalJEPAWMCore) -> torch.Tensor:
        hl, hr, lr = self._step_and_render_cohesive_psytrance_gpu(core, with_kick_bass=False)
        low_m = torch.tanh(lr * 1.05) * 0.56
        hg = (self.wet_mix_gpu * 1.25) * torch.rsqrt(1.0 + 1.1 * self.high_rms_ema * self.high_rms_ema)
        m = torch.stack([low_m + hl * hg, low_m + hr * hg], dim=1)
        self.static_out_stereo.copy_(m * torch.rsqrt(1.0 + 0.14 * m * m) * 0.94)
        return self.static_out_stereo

    @torch.no_grad()
    def process_accompaniment_gpu(self, x_mono_N: torch.Tensor, core: CanonicalJEPAWMCore) -> torch.Tensor:
        N = self.block_size
        hl, hr, lr = self._step_and_render_cohesive_psytrance_gpu(core, with_kick_bass=False)
        yr = torch.mv(self.L_re, x_mono_N).view(NUM_PAIRS, N) + self.state_re[:, None] * self.A_re - self.state_im[:, None] * self.A_im
        yi = torch.mv(self.L_im, x_mono_N).view(NUM_PAIRS, N) + self.state_re[:, None] * self.A_im + self.state_im[:, None] * self.A_re
        self.state_re.copy_(yr[:, -1]); self.state_im.copy_(yi[:, -1])
        gm = torch.sqrt((yr * yr + yi * yi).sum(dim=1) * (1.0 / float(N)) + 1e-8)
        ge = torch.sqrt((gm * gm).sum() * (1.0 / float(NUM_PAIRS)) + 1e-8)
        self.g_onset_env.copy_(torch.maximum(self.g_onset_env * 0.90, torch.relu((ge - self.g_energy_ema) / (self.g_energy_ema + 5e-4)).clamp(0.0, 3.0)))
        self.g_energy_ema.lerp_(ge, 0.04)

        s120 = (0.25 + 2.0 * self.aud_s_state.abs()) * (2.2 / math.sqrt(float(NUM_PAIRS)))
        ps = (self.aud_s_state * 2.5).clamp(-0.9, 0.9)
        slr = torch.mm(torch.stack([s120 * 0.5 * (1.0 - ps), s120 * 0.5 * (1.0 + ps)], dim=0), yr)
        dw = 1.0 - self.wet_mix_gpu * 0.45
        m = torch.stack([
            x_mono_N * dw + (slr[0] * 0.45 + (hl + lr * 0.4) * (0.75 + 0.50 * self.g_onset_env)) * self.wet_mix_gpu,
            x_mono_N * dw + (slr[1] * 0.45 + (hr + lr * 0.4) * (0.75 + 0.50 * self.g_onset_env)) * self.wet_mix_gpu,
        ], dim=1)
        self.static_out_stereo.copy_(m * torch.rsqrt(1.0 + 0.16 * m * m) * 0.92)
        return self.static_out_stereo

    @torch.no_grad()
    def process_block_gpu(self, x_mono_N: torch.Tensor, core: CanonicalJEPAWMCore) -> torch.Tensor:
        if self.mode == "psytrance":
            return self.process_psytrance_gpu(core)
        if self.mode == "accompaniment":
            return self.process_accompaniment_gpu(x_mono_N, core)
        return self.process_generator_gpu(core)

    @torch.no_grad()
    def pack_telemetry_gpu(self, core: CanonicalJEPAWMCore):
        vec64 = torch.cat([
            torch.stack([
                core.R_delta, core.R_theta, core.dl_freq_hz, core.th_freq_hz,
                core.coherence_gate, core.rms_uv, self.r_wm_active, self.complexity_c,
                self.distortion_eps, self.f_root_smooth, core.aperiodic_slope, self.cka_fidelity,
                core.phase_consistency, core.hg_theta_coh, core.wm_lga_deg, core.wm_lgs,
                core.rdm_fit_r, core.wm_hrs, core.high_gamma_active_gpu, core.sign_matrix_gpu,
                self.v1_cutoff, self.v2_formant_f2, self.v1_freq, core.sat_count,
                self.solver.sim_capacity_gpu, self.auto_complexity_gpu, self.c_floor_gpu, self.wet_mix_gpu,
                self.v2_wake, self.v3_wake, self.eeg_mix_gpu, self.stochastic_gpu,
            ]),
            core.region_probs_6,
            self.z_12[:8],
            torch.stack([
                self.smooth_dl_hz, core.hum50_ratio, core.rms_raw_uv,
                core.eeg_fs_gpu, core.th_dl_ratio, self.burst_artic,
            ]),
            self.z_12[4:12],
            torch.stack([
                self.smooth_dl_hz * 60.0, self.gen_burst_env,
                self.bass_pat_gpu.to(torch.float32), self.scale_idx_gpu.to(torch.float32),
            ]),
        ])
        self.static_stats_64.copy_(vec64)
        self.static_ch_rms_16.copy_(core.ch_rms_16)

```

# AGENTS_talker.md
```AGENTS_talker.md
# AGENTS_talker.md — Thousand Brains (TBT 2.0) + Working Memory 2.0 + VSA + Binaural Corollary Discharge Rules

> **MANDATORY READ BEFORE TOUCHING ANY CODE.**
> All 15 foundational papers have been distilled into the hard mathematical and biophysical rules below.

---

## 1. Non-Negotiable Scientific & Architectural Invariants

1. **ABSOLUTE BAN ON `JEPA` & BLIND TIMER-BASED FIFO RIVERS:**
   - `JEPA` and blind timer-shifted `ciPLV` FIFOs (`32 Hz` arbitrary shift) are **BANNED**. They smear excitatory and inhibitory oscillation phases together, overwrite synaptic traces during silent maintenance, and ignore cortical phase clocks.
   - Working Memory MUST be modeled strictly as a **biophysical neocortical macrocolumn sheet (~4,000 macrocolumns beneath the 26-mm `FreeEEG16-alpha2` patch)** implementing:
     - **Hawkins Thousand Brains Theory 2.0 (2025/2026, arXiv:2507.05888v2):**
       - `L6b` + Thalamic multiplexer orientation/scale transform (egocentric sensor $\to$ allocentric object frame);
       - `L6a` Allocentric Phase Reference Frame (16 Theta phase slots addressed by the **true** cortical phase $\phi_\theta(t)$ via von-Mises kernel, plus 4 Delta macro slots $\phi_\delta(t)$);
       - `L4` (`Feature @ Location/Phase` binding $\odot$);
       - `L3` (`Object ID` temporal pooling + lateral voting consensus across the ~4,000 columns);
       - Heterarchical `L6a -> L1/L6a` top-down predictions and `L5b` motor efference copy through higher-order thalamus.
     - **Miller, Lundqvist & Bastos (2018, Neuron — Working Memory 2.0) + Han et al. (2026, Neuron):**
       - Information is written into short-term synaptic calcium traces ($\tau_{\text{syn}} \approx 240\text{–}400\text{ ms}$) during sparse `L2/3` Gamma/Ripple bursts on the excitatory phase of Theta, gated by `L5/L6` Alpha/Beta (`10–30 Hz`) disinhibition (`wm_write_gate`), and cleared by post-action Beta bursts (`wm_clear_gate`).
     - **Bieri, Bobbitt & Colgin (2014, Neuron — Slow vs. Fast Gamma Routing):**
       - **Fast Gamma (`58–94 Hz`)** coordinates **retrospective / current sensory encoding** across all Theta phases (`theta phase precession`);
       - **Slow Gamma (`31–55 Hz`)** coordinates **prospective memory retrieval / prediction** restricted to the late Theta phase.
     - **Dickey, Verzhbinsky, Halgren et al. (2022, PNAS — 89.5 Hz Cortical Co-Ripples):**
       - Widespread cortical ripples (`89.5 ± 0.7 Hz`, duration **`66.6 ± 7.2 ms`** in waking) phase-lock local pyramidal and interneuron spiking (`0` or $\pi$ lag) to bind distributed representations preceding recall (`coripple_89hz_gate` Z-score detector).
     - **Chen et al. (2024, Neuron) + Yang & Yu (2026, J. Neurosci.) + Fan, Wang, Ding & Luo (2024, Nat. Hum. Behav.):**
       - Incoming items enter a shared **Sensory Subspace** and are routed by an orthogonal-rotational operator (`R_rot_120x120` / VSA permutation $\rho^k$) into factorized, near-orthogonal **Rank-WM Subspaces (`Memory-1`, `Memory-2`, `Memory-3`)** and a **2-D (`Global Chunk Rank` $\perp$ `Local Item Rank`, $\text{LGA} \approx 90^\circ\text{–}109^\circ$) neural geometry**.
     - **Kleyko, Davies, Frady, Kanerva, Olshausen, Sommer et al. (2022, Proc. IEEE — VSA/HDC):**
       - Uses Multiply–Add–Permute (`MAP`) operations: Hadamard binding ($\odot$), superposition bundling ($+$), cyclic/orthogonal permutation ($\rho^k$), Item Memory cleanup ($\mathbf{S}\mathbf{S}^\top\mathbf{p}$), and Resonator Networks for factoring compound hypervectors.

2. **BINAURAL AUDITORY ASYMMETRY (66% Contralateral R-Ear / 33% Ipsilateral L-Ear Echo) & COROLLARY DISCHARGE (*Khalilian-Gourtani et al., PNAS 2024*):**
   - When the 26-mm patch is placed on the **Left Hemisphere (`T7 / STG`, `FC5 / vSMC`, `CP5 / SMG`)** and stereo audio is used (`Right Ear = Guide/Prompt`, `Left Ear = Decoded Neurofeedback`):
     1. **`~66–70%` of Right-Ear auditory fibers cross contralaterally** to the Left Hemisphere (`STG / T7`) with latency $\tau_R \approx 120\text{–}165\text{ ms}$.
     2. **`~30–33%` of Left-Ear neurofeedback fibers project ipsilaterally** to the **same Left Hemisphere** with latency $\tau_L = \tau_{\text{decoder}} + \tau_{\text{audio}} + \tau_{\text{ipsi}} \approx 130\text{–}180\text{ ms}$, creating a delayed re-entrant echo of whatever the neural network itself just output!
   - **Rule:** Both `neuro_wm_probe.py` and `neuro_wm_online_talker.py` (`TalkerGPUWorkspace`) MUST model this `0.67 * R_contra + 0.33 * L_ipsi_echo` binaural transfer and apply **causal Corollary Discharge echo subtraction** so the decoder never self-oscillates on its own Left-Ear feedback echo!

3. **INNER SPEECH vs. ATTEMPTED SPEECH GEOMETRY & MOTOR-INTENT DIMENSION (*Kunz, Willett et al., Cell 2025*; *Wairagkar, Stavisky et al., Nature 2025*):**
   - Inner speech, perceived speech (listening), and attempted speech share the **same representational geometry** in ventral/mid precentral gyrus (`i6v`, `55b`) and `STG`, with inner/perceived speech scaled down to `~35%–75%` of attempted speech modulation, separated by a baseline **Motor-Intent Dimension** ($\mathbf{v}_{\text{motor-intent}} = \frac{\mathbf{c}_{\text{overt}} - \mathbf{c}_{\text{inner}}}{\|\mathbf{c}_{\text{overt}} - \mathbf{c}_{\text{inner}}\|}$) and preceded by **Output-Null preparatory activity** (~350 ms before word onset).
   - Our PU-Router (`OVERT / COVERT / IDLE`) uses this shared subspace to decode silent inner speech while protecting `Buf_Idle` from erasing inner thoughts.

4. **ABSOLUTE BAN ON FAKE "DIRECT-TO-WM" SIMULATION & 2D MAZE AXES:**
   - `--eeg-source sim` MUST ALWAYS generate realistic 16-channel microvolt scalp EEG (`BiophysicalEEGSymGPU`) and pass it sample-by-sample through `ThousandBrainsWMCore.step_single_gpu()`. Never bypass the EEG core, and never collapse 120 dipoles into 2D `(x, y)` maze axes.



```

