'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Compass,
  Cpu,
  Shield,
  ShieldOff,
  Sparkles,
  Volume2,
  VolumeX,
} from 'lucide-react';
import type { ThousandBrainsSampleTelemetry } from '@/lib/freeeeg-ble';
import {
  DEFAULT_SEMANTIC_ATTRACTORS,
  GPU_COCONUT_PROFILES,
  RiemannianMeaningEngine,
  sampleEnergySurfaceGrid,
  type GpuCoconutProfileId,
  type MeaningBoundaryZone,
  type RiemannianMeaningFrame,
} from '@/lib/riemannian-meaning';
import { callSandboxEndpoint, validateSandboxUrl } from '@/lib/sandbox-bridge';

interface RiemannianMeaningPanelProps {
  wmTelemetry: ThousandBrainsSampleTelemetry;
  channelRmsUv?: number[];
  wmRadius: number;
  stochasticS: number;
  nullShuffleActive: boolean;
  streamRunning: boolean;
  sandboxUrl: string;
  sandboxBearerToken: string;
  contextText: string;
}

function zoneMeta(zone: MeaningBoundaryZone) {
  if (zone === 'OOD_WALL_CONTACT') {
    return {
      labelRu: 'OOD_WALL_CONTACT · Контакт со стеной смысла (упругий отпор)',
      badgeClass: 'border-rose-300 bg-rose-50 text-rose-800',
      dotColor: '#F43F5E',
    };
  }
  if (zone === 'VORONOI_SADDLE') {
    return {
      labelRu: 'VORONOI_SADDLE · Перевал между смыслами (зона инсайта)',
      badgeClass: 'border-sky-300 bg-sky-50 text-sky-800',
      dotColor: '#38BDF8',
    };
  }
  return {
    labelRu: 'VALLEY_FLOW · Долина смысла (устойчивый аттрактор)',
    badgeClass: 'border-emerald-300 bg-emerald-50 text-emerald-800',
    dotColor: '#10B981',
  };
}

export default function RiemannianMeaningPanel({
  wmTelemetry,
  channelRmsUv,
  wmRadius,
  stochasticS,
  nullShuffleActive,
  streamRunning,
  sandboxUrl,
  sandboxBearerToken,
  contextText,
}: RiemannianMeaningPanelProps) {
  const [profileId, setProfileId] = useState<GpuCoconutProfileId>(
    'rtx_3060_12gb_balanced'
  );
  const [riemannianWallEnabled, setRiemannianWallEnabled] = useState<boolean>(true);
  const [bowAudioEnabled, setBowAudioEnabled] = useState<boolean>(false);
  const [gpuAnchor, setGpuAnchor] = useState<{
    mode: string;
    helmholtzEnergy: number;
    fisherPullback: number;
    topAttractorLabels?: [string, string];
    latencyMs?: number;
  } | null>(null);

  const activeProfile = useMemo(
    () =>
      GPU_COCONUT_PROFILES.find((p) => p.id === profileId) ??
      GPU_COCONUT_PROFILES[1],
    [profileId]
  );

  // Precomputed 17×17 local Helmholtz free-energy relief surface
  const surfaceGrid = useMemo(
    () => sampleEnergySurfaceGrid(17, 1.25, DEFAULT_SEMANTIC_ATTRACTORS),
    []
  );

  const initialPack = useMemo(() => {
    const eng = new RiemannianMeaningEngine(DEFAULT_SEMANTIC_ATTRACTORS);
    const frame = eng.step({
      wm: wmTelemetry,
      channelRmsUv,
      wmRadius,
      stochasticS,
      riemannianWallEnabled: true,
      nullShuffleActive,
      dtSec: 1 / 60,
      profileId: 'rtx_3060_12gb_balanced',
    });
    return { eng, frame };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const engineRef = useRef<RiemannianMeaningEngine>(initialPack.eng);
  const frameRef = useRef<RiemannianMeaningFrame>(initialPack.frame);
  const [frame, setFrame] = useState<RiemannianMeaningFrame>(initialPack.frame);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Live prop refs for smooth 60 FPS animation loop without re-subscribing
  const livePropsRef = useRef({
    wmTelemetry,
    channelRmsUv,
    wmRadius,
    stochasticS,
    nullShuffleActive,
    riemannianWallEnabled,
    profileId,
    gpuAnchor,
  });

  useEffect(() => {
    livePropsRef.current = {
      wmTelemetry,
      channelRmsUv,
      wmRadius,
      stochasticS,
      nullShuffleActive,
      riemannianWallEnabled,
      profileId,
      gpuAnchor,
    };
  }, [
    wmTelemetry,
    channelRmsUv,
    wmRadius,
    stochasticS,
    nullShuffleActive,
    riemannianWallEnabled,
    profileId,
    gpuAnchor,
  ]);

  // Spatialized WebAudio "Cello Bow-Edge" Neurofeedback Synth Refs
  const audioNodesRef = useRef<{
    ctx: AudioContext;
    oscA: OscillatorNode;
    oscB: OscillatorNode;
    oscBow: OscillatorNode;
    gainA: GainNode;
    gainB: GainNode;
    gainBow: GainNode;
    panA: StereoPannerNode;
    panB: StereoPannerNode;
    panBow: StereoPannerNode;
    bowFilter: BiquadFilterNode;
    master: GainNode;
  } | null>(null);

  // Initialize / tear down WebAudio "Bow-Edge" synth cleanly
  useEffect(() => {
    if (!bowAudioEnabled) {
      if (audioNodesRef.current) {
        const nodes = audioNodesRef.current;
        const now = nodes.ctx.currentTime;
        nodes.master.gain.setTargetAtTime(0.0001, now, 0.04);
        nodes.ctx.suspend().catch(() => {});
      }
      return;
    }

    if (audioNodesRef.current) {
      const nodes = audioNodesRef.current;
      nodes.ctx.resume().catch(() => {});
      nodes.master.gain.setTargetAtTime(0.14, nodes.ctx.currentTime, 0.06);
      return;
    }

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext })
        .webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    const master = ctx.createGain();
    master.gain.value = 0.14;
    master.connect(ctx.destination);

    // Voice A (Primary Semantic Attractor — Left-leaning pure harmonic)
    const oscA = ctx.createOscillator();
    oscA.type = 'sine';
    oscA.frequency.value = 196;
    const gainA = ctx.createGain();
    gainA.gain.value = 0.45;
    const panA = ctx.createStereoPanner();
    panA.pan.value = -0.45;
    oscA.connect(gainA).connect(panA).connect(master);

    // Voice B (Competing Voronoi Saddle Attractor — Right-leaning warm triangle)
    const oscB = ctx.createOscillator();
    oscB.type = 'triangle';
    oscB.frequency.value = 246.94;
    const gainB = ctx.createGain();
    gainB.gain.value = 0.15;
    const panB = ctx.createStereoPanner();
    panB.pan.value = 0.45;
    oscB.connect(gainB).connect(panB).connect(master);

    // Bow-Edge Friction Voice (Proportional to Fisher pullback + OOD cliff pressure, panned to wall side!)
    const oscBow = ctx.createOscillator();
    oscBow.type = 'sawtooth';
    oscBow.frequency.value = 293.66;
    const bowFilter = ctx.createBiquadFilter();
    bowFilter.type = 'bandpass';
    bowFilter.frequency.value = 900;
    bowFilter.Q.value = 5.5;
    const gainBow = ctx.createGain();
    gainBow.gain.value = 0.01;
    const panBow = ctx.createStereoPanner();
    panBow.pan.value = 0;
    oscBow.connect(bowFilter).connect(gainBow).connect(panBow).connect(master);

    oscA.start();
    oscB.start();
    oscBow.start();

    audioNodesRef.current = {
      ctx,
      oscA,
      oscB,
      oscBow,
      gainA,
      gainB,
      gainBow,
      panA,
      panB,
      panBow,
      bowFilter,
      master,
    };

    return () => {
      try {
        oscA.stop();
        oscB.stop();
        oscBow.stop();
        ctx.close().catch(() => {});
      } catch {
        // ignore close errors
      }
      audioNodesRef.current = null;
    };
  }, [bowAudioEnabled]);

  // Optional live PyTorch GPU COCONUT Anchor poller (RTX 3060 / 5090 worker /v1/agent/riemannian-thought)
  useEffect(() => {
    if (!streamRunning) return;
    const check = validateSandboxUrl(sandboxUrl);
    const isLocalNoKey =
      sandboxUrl.trim() === 'internal://local-sandbox' ||
      check.normalizedUrl.startsWith('http://localhost') ||
      check.normalizedUrl.startsWith('http://127.0.0.1');
    const hasAuth = isLocalNoKey || sandboxBearerToken.trim().length > 0;
    if (!check.valid || !hasAuth) return;

    let cancelled = false;
    const id = window.setInterval(async () => {
      try {
        const p = livePropsRef.current;
        const prof =
          GPU_COCONUT_PROFILES.find((x) => x.id === p.profileId) ??
          GPU_COCONUT_PROFILES[1];
        const res = await callSandboxEndpoint({
          normalizedBaseUrl: check.normalizedUrl,
          endpoint: '/v1/agent/riemannian-thought',
          token: isLocalNoKey ? undefined : sandboxBearerToken.trim(),
          payload: {
            wm_radius: p.wmRadius,
            stochasticity_s: p.stochasticS,
            riemannian_wall_enabled: p.riemannianWallEnabled,
            coconut_tokens_k: prof.coconutTokensK,
            context_text: contextText,
          },
        });
        if (!cancelled && res.ok) {
          const data = await res.json();
          const topAttrs: Array<{ token: string; prob: number }> = Array.isArray(
            data.top_attractors
          )
            ? data.top_attractors
            : [];
          setGpuAnchor({
            mode:
              data.mode === 'pytorch_coconut_riemannian_gpu'
                ? `PyTorch COCONUT (${data.gpu_tier} · ${data.total_latent_dims}-D · ${data.latency_ms} мс)`
                : `Sandbox Surrogate (${data.total_latent_dims}-D · ${data.latency_ms} мс)`,
            helmholtzEnergy: Number(data.helmholtz_energy ?? 0.5),
            fisherPullback: Number(data.fisher_pullback ?? 0.4),
            topAttractorLabels:
              topAttrs.length >= 2
                ? [topAttrs[0].token, topAttrs[1].token]
                : undefined,
            latencyMs: Number(data.latency_ms ?? 0),
          });
        }
      } catch {
        // seamlessly stay on 60 FPS local Riemannian integrator
      }
    }, 1800);

    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [streamRunning, sandboxUrl, sandboxBearerToken, contextText]);

  // 60 FPS Riemannian Integration + Isometric 3D Relief + 16-Channel Causal Filaments + Audio Modulation
  useEffect(() => {
    let raf = 0;
    let lastPerf = performance.now();
    let lastUiSync = 0;

    const drawCanvas = (fr: RiemannianMeaningFrame) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cssW = canvas.clientWidth || 580;
      const cssH = canvas.clientHeight || 310;
      if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Deep dark scientific slate backdrop
      ctx.fillStyle = '#090F1D';
      ctx.fillRect(0, 0, cssW, cssH);

      // Isometric 3D projection helper: (u, v, energyHeight) -> screen (sx, sy)
      const cx = cssW * 0.5;
      const cy = cssH * 0.63;
      const scaleX = cssW * 0.25;
      const scaleY = cssH * 0.2;
      const elevScale = cssH * 0.23;
      const project = (u: number, v: number, e: number): [number, number] => {
        const isoX = (u - v * 0.72) * scaleX;
        const isoY = (u * 0.36 + v * 0.62) * scaleY - (e - 0.55) * elevScale;
        return [cx + isoX, cy + isoY];
      };

      // 1. Directional OOD edge refraction glow on the exact side of the viewport facing the OOD cliff!
      const wallIntensity = Math.max(0, Math.min(1, (fr.helmholtzEnergy - 0.64) * 1.45));
      if (wallIntensity > 0.03) {
        const edgeX = cx + Math.cos(fr.wallNormalAngleRad) * (cssW * 0.48);
        const edgeY = cy + Math.sin(fr.wallNormalAngleRad) * (cssH * 0.46);
        const grad = ctx.createRadialGradient(edgeX, edgeY, 12, edgeX, edgeY, cssW * 0.52);
        grad.addColorStop(
          0,
          fr.zone === 'OOD_WALL_CONTACT'
            ? `rgba(244, 63, 94, ${(0.34 * wallIntensity).toFixed(3)})`
            : `rgba(245, 158, 11, ${(0.22 * wallIntensity).toFixed(3)})`
        );
        grad.addColorStop(1, 'rgba(9, 15, 29, 0)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, cssW, cssH);
      }

      // 2. Render 17×17 3D Helmholtz Free-Energy Surface Wireframe + Shaded Energy Contours
      const { gridSize, span, heights } = surfaceGrid;
      const pt = (ix: number, iy: number): [number, number, number] => {
        const u = -span + (2 * span * ix) / (gridSize - 1);
        const v = -span + (2 * span * iy) / (gridSize - 1);
        const e = heights[iy * gridSize + ix];
        const [sx, sy] = project(u, v, e);
        return [sx, sy, e];
      };

      for (let iy = 0; iy < gridSize - 1; iy++) {
        for (let ix = 0; ix < gridSize - 1; ix++) {
          const p00 = pt(ix, iy);
          const p10 = pt(ix + 1, iy);
          const p11 = pt(ix + 1, iy + 1);
          const p01 = pt(ix, iy + 1);
          const avgE = (p00[2] + p10[2] + p11[2] + p01[2]) * 0.25;

          let fillStyle = 'rgba(16, 185, 129, 0.08)';
          let strokeStyle = 'rgba(56, 189, 248, 0.14)';
          if (avgE > 1.05) {
            fillStyle = 'rgba(244, 63, 94, 0.14)';
            strokeStyle = 'rgba(251, 113, 133, 0.26)';
          } else if (avgE > 0.72) {
            fillStyle = 'rgba(245, 158, 11, 0.09)';
            strokeStyle = 'rgba(251, 191, 36, 0.19)';
          } else if (avgE < 0.42) {
            fillStyle = 'rgba(16, 185, 129, 0.14)';
            strokeStyle = 'rgba(52, 211, 153, 0.22)';
          }

          ctx.beginPath();
          ctx.moveTo(p00[0], p00[1]);
          ctx.lineTo(p10[0], p10[1]);
          ctx.lineTo(p11[0], p11[1]);
          ctx.lineTo(p01[0], p01[1]);
          ctx.closePath();
          ctx.fillStyle = fillStyle;
          ctx.fill();
          ctx.strokeStyle = strokeStyle;
          ctx.lineWidth = 0.7;
          ctx.stroke();
        }
      }

      // 3. Draw 5 Semantic Attractor Valleys + Dual Voronoi Saddle Cross-Morph Halo
      const attrs = engineRef.current.getAttractors();
      for (let i = 0; i < attrs.length; i++) {
        const a = attrs[i];
        const isPrimary = a.id === fr.primaryAttractor.id;
        const isSecondary = a.id === fr.secondaryAttractor.id && fr.voronoiSaddleScore > 0.3;
        const [ax, ay] = project(a.u, a.v, 0.22);

        ctx.beginPath();
        ctx.arc(ax, ay, isPrimary ? 11 : isSecondary ? 9 : 6, 0, Math.PI * 2);
        ctx.strokeStyle = isPrimary
          ? '#34D399'
          : isSecondary
            ? '#38BDF8'
            : 'rgba(148, 163, 184, 0.45)';
        ctx.lineWidth = isPrimary ? 2.1 : isSecondary ? 1.6 : 1;
        ctx.stroke();

        ctx.fillStyle = isPrimary
          ? '#ECFDF5'
          : isSecondary
            ? '#E0F2FE'
            : 'rgba(203, 213, 225, 0.65)';
        ctx.font = `${isPrimary || isSecondary ? '600 11px' : '500 10px'} ui-monospace, SFMono-Regular, monospace`;
        ctx.textAlign = 'center';
        ctx.fillText(a.labelRu, ax, ay + 20);
      }

      // 4. Draw 3-5 Second Causal Geodesic Trail Ribbon with Miller Write / 89.5 Hz Co-Ripple markers
      if (fr.trail.length >= 2) {
        for (let i = 1; i < fr.trail.length; i++) {
          const prev = fr.trail[i - 1];
          const cur = fr.trail[i];
          const [x0, y0] = project(prev.u, prev.v, prev.energy);
          const [x1, y1] = project(cur.u, cur.v, cur.energy);
          const alpha = 0.14 + 0.82 * (i / fr.trail.length);
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.strokeStyle =
            cur.zone === 'OOD_WALL_CONTACT'
              ? `rgba(244, 63, 94, ${alpha.toFixed(2)})`
              : cur.zone === 'VORONOI_SADDLE'
                ? `rgba(56, 189, 248, ${alpha.toFixed(2)})`
                : `rgba(16, 185, 129, ${alpha.toFixed(2)})`;
          ctx.lineWidth = 1.6 + 1.4 * (i / fr.trail.length);
          ctx.stroke();

          // Highlight 89.5 Hz Co-Ripple / Miller Write Gate spikes along causal history!
          if (i % 7 === 0 && (cur.corippleGate > 0.52 || cur.writeGate > 0.58)) {
            ctx.beginPath();
            ctx.arc(x1, y1, 2.7, 0, Math.PI * 2);
            ctx.fillStyle = cur.corippleGate > 0.52 ? '#FDE047' : '#38BDF8';
            ctx.fill();
          }
        }
      }

      // 5. Draw 16 Topographic Cortical Causal Filaments radiating from H_t
      // Green/Cyan = laminar flow along valley tangent; Rose/Amber = pressing into OOD cliff!
      const [hx, hy] = project(fr.u, fr.v, fr.helmholtzEnergy);
      for (let ch = 0; ch < fr.filaments16.length; ch++) {
        const fil = fr.filaments16[ch];
        const tipU = fr.u + fil.du * 0.58;
        const tipV = fr.v + fil.dv * 0.58;
        const tipE = Math.min(1.65, fr.helmholtzEnergy + fil.cliffPush * 0.28);
        const [tx, ty] = project(tipU, tipV, tipE);

        const isCliff = fil.cliffPush > fil.tangentFlow * 0.72 && fil.cliffPush > 0.22;
        ctx.beginPath();
        ctx.moveTo(hx, hy);
        ctx.lineTo(tx, ty);
        ctx.strokeStyle = isCliff
          ? `rgba(251, 113, 133, ${(0.45 + 0.55 * fil.cliffPush).toFixed(2)})`
          : `rgba(56, 189, 248, ${(0.35 + 0.55 * fil.tangentFlow).toFixed(2)})`;
        ctx.lineWidth = isCliff ? 2.0 : 1.25;
        ctx.stroke();

        // Spark at exact contact tip when cortical channel presses against the OOD cliff
        if (isCliff) {
          ctx.beginPath();
          ctx.arc(tx, ty, 2.4, 0, Math.PI * 2);
          ctx.fillStyle = '#FB7185';
          ctx.fill();
        }
      }

      // 6. Elastic Riemannian Restoring Vector Arrow (visible when wall pushes back!)
      if (fr.riemannianWallEnabled && fr.restoringForceMag > 0.25) {
        const backAngle = fr.wallNormalAngleRad + Math.PI;
        const len = Math.min(0.45, fr.restoringForceMag * 0.16);
        const [rx, ry] = project(
          fr.u + Math.cos(backAngle) * len,
          fr.v + Math.sin(backAngle) * len,
          Math.max(0.18, fr.helmholtzEnergy - 0.14)
        );
        ctx.beginPath();
        ctx.moveTo(hx, hy);
        ctx.lineTo(rx, ry);
        ctx.strokeStyle = '#FDE047';
        ctx.lineWidth = 2.4;
        ctx.stroke();
      }

      // 7. Current Continuous Thought Core H_t (with chromatic split when pressing OOD wall!)
      if (fr.zone === 'OOD_WALL_CONTACT') {
        ctx.beginPath();
        ctx.arc(hx - 3, hy, 7, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(244, 63, 94, 0.55)';
        ctx.fill();
        ctx.beginPath();
        ctx.arc(hx + 3, hy, 7, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(56, 189, 248, 0.55)';
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(hx, hy, 7.5, 0, Math.PI * 2);
      ctx.fillStyle =
        fr.zone === 'OOD_WALL_CONTACT'
          ? '#F43F5E'
          : fr.zone === 'VORONOI_SADDLE'
            ? '#38BDF8'
            : '#10B981';
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Compact HUD Legend inside top-left & top-right of dark canvas
      ctx.fillStyle = 'rgba(241, 245, 249, 0.9)';
      ctx.font = '600 11px ui-monospace, SFMono-Regular, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(
        `H_t ∈ ℝ^${fr.activeLatentDims} · ‖H‖=${fr.latentNorm.toFixed(2)} (GeoSteer)`,
        12,
        20
      );
      ctx.fillStyle = 'rgba(148, 163, 184, 0.85)';
      ctx.font = '500 10px ui-monospace, SFMono-Regular, monospace';
      ctx.fillText(
        `Нити 16ch: голубой = русло смысла · розовый = давление в OOD · жёлтый = упругий отпор`,
        12,
        35
      );
      ctx.textAlign = 'right';
      ctx.fillStyle = 'rgba(226, 232, 240, 0.9)';
      ctx.fillText(
        `E(H)=${fr.helmholtzEnergy.toFixed(2)} · Fisher=${fr.fisherPullback.toFixed(2)} · Перевал=${Math.round(fr.voronoiSaddleScore * 100)}%`,
        cssW - 12,
        20
      );
    };

    const tick = (now: number) => {
      const dtSec = Math.min(0.05, Math.max(0.008, (now - lastPerf) / 1000));
      lastPerf = now;

      if (streamRunning) {
        const p = livePropsRef.current;
        const nextFrame = engineRef.current.step({
          wm: p.wmTelemetry,
          channelRmsUv: p.channelRmsUv,
          wmRadius: p.wmRadius,
          stochasticS: p.stochasticS,
          riemannianWallEnabled: p.riemannianWallEnabled,
          nullShuffleActive: p.nullShuffleActive,
          dtSec,
          profileId: p.profileId,
          gpuAnchor: p.gpuAnchor,
        });
        frameRef.current = nextFrame;

        // Smoothly modulate spatialized "Cello Bow-Edge" WebAudio synth at 60 FPS!
        const audio = audioNodesRef.current;
        if (audio && audio.ctx.state === 'running') {
          const t = audio.ctx.currentTime;
          const cues = nextFrame.audioCues;
          audio.oscA.frequency.setTargetAtTime(cues.attractorAFreqHz, t, 0.04);
          audio.oscB.frequency.setTargetAtTime(cues.attractorBFreqHz, t, 0.04);
          audio.gainA.gain.setTargetAtTime(0.32 + 0.25 * cues.consonance, t, 0.05);
          audio.gainB.gain.setTargetAtTime(0.08 + 0.42 * cues.saddleBeatMix, t, 0.05);

          // Bow-edge harmonic grit increases with Fisher pullback & OOD wall pressure
          audio.oscBow.frequency.setTargetAtTime(
            cues.attractorAFreqHz * (1.498 + 0.14 * cues.bowEdgeGrit),
            t,
            0.03
          );
          audio.bowFilter.frequency.setTargetAtTime(
            550 + 1850 * cues.bowEdgeGrit,
            t,
            0.04
          );
          audio.gainBow.gain.setTargetAtTime(
            0.005 + 0.38 * cues.bowEdgeGrit * cues.bowEdgeGrit,
            t,
            0.03
          );
          audio.panBow.pan.setTargetAtTime(cues.wallDirectionPan * 0.85, t, 0.04);
        }

        if (now - lastUiSync >= 90) {
          lastUiSync = now;
          setFrame(nextFrame);
        }
      }

      drawCanvas(frameRef.current);
      if (streamRunning) {
        raf = window.requestAnimationFrame(tick);
      }
    };

    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  }, [streamRunning, surfaceGrid]);

  const zMeta = zoneMeta(frame.zone);

  return (
    <section
      data-testid="riemannian-meaning-panel"
      className="bg-white border border-slate-200 rounded-lg p-5 space-y-4"
    >
      {/* Header + Live Zone Status + GPU Profile Switcher */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Compass className="w-4 h-4 text-blue-600 shrink-0" />
            <h2 className="text-base font-semibold text-slate-900">
              Риманова граница смысла (COCONUT · GeoSteer · 60 FPS Нейрофидбек)
            </h2>
          </div>
          <p className="text-xs text-slate-600 max-w-2xl">
            Без снижения размерности: вся рабочая память (16 ch · 120 ciPLV · 7 полос) толкает
            непрерывный блок мысли{' '}
            <span className="font-mono text-slate-800">
              H_t ∈ ℝ^{activeProfile.totalLatentDims}
            </span>{' '}
            по рельефу энергии Гельмгольца{' '}
            <span className="font-mono text-slate-800">E(H)</span>. Ты видишь и слышишь, какие
            именно ритмы ведут в перевал смысла, а какие давят в упругую стену OOD.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            data-testid="riemannian-wall-toggle"
            onClick={() => setRiemannianWallEnabled((v) => !v)}
            className={`px-3 py-1.5 rounded-md border text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
              riemannianWallEnabled
                ? 'bg-emerald-50 border-emerald-300 text-emerald-800 hover:bg-emerald-100'
                : 'bg-rose-50 border-rose-300 text-rose-800 hover:bg-rose-100'
            }`}
          >
            {riemannianWallEnabled ? (
              <>
                <Shield className="w-3.5 h-3.5" />
                Упругая стена Римана: ВКЛ
              </>
            ) : (
              <>
                <ShieldOff className="w-3.5 h-3.5" />
                Слепой сдвиг (Euclidean OOD)
              </>
            )}
          </button>

          <button
            type="button"
            data-testid="riemannian-audio-toggle"
            onClick={() => setBowAudioEnabled((v) => !v)}
            className={`px-3 py-1.5 rounded-md border text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
              bowAudioEnabled
                ? 'bg-blue-600 border-blue-600 text-white hover:bg-blue-700'
                : 'bg-white border-slate-300 text-slate-700 hover:bg-slate-50'
            }`}
          >
            {bowAudioEnabled ? (
              <>
                <Volume2 className="w-3.5 h-3.5" />
                Звук края смычка: ВКЛ
              </>
            ) : (
              <>
                <VolumeX className="w-3.5 h-3.5" />
                Звук границы смысла
              </>
            )}
          </button>
        </div>
      </div>

      {/* Live Zone Badge + Hardware Profile Selector (RTX 3060 vs RTX 5090) */}
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div
          data-testid="riemannian-zone-badge"
          className={`inline-flex items-center gap-2 px-3 py-1 rounded-md border text-xs font-mono font-medium ${zMeta.badgeClass}`}
        >
          <span
            className="w-2 h-2 rounded-full"
            style={{ backgroundColor: zMeta.dotColor }}
          />
          {zMeta.labelRu}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <Cpu className="w-3.5 h-3.5 text-slate-500" />
          {GPU_COCONUT_PROFILES.map((prof) => {
            const active = prof.id === profileId;
            return (
              <button
                key={prof.id}
                type="button"
                data-testid={`gpu-profile-${prof.id}`}
                onClick={() => setProfileId(prof.id)}
                className={`px-2.5 py-1 rounded-md border text-[11px] font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-slate-900 text-white border-slate-900'
                    : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                }`}
              >
                {prof.labelRu}
              </button>
            );
          })}
        </div>
      </div>

      {/* Main Split: 3D Riemannian Relief Canvas (left 7 cols) + Causal Telemetry (right 5 cols) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <div className="xl:col-span-7 space-y-2.5">
          <div className="relative rounded-lg overflow-hidden border border-slate-800 bg-[#090F1D]">
            <canvas
              ref={canvasRef}
              data-testid="riemannian-relief-canvas"
              className="w-full h-[310px] block"
              aria-label="3D Риманов рельеф энергии смысла и 16 причинных нитей рабочей памяти"
            />
          </div>

          {/* Active GPU COCONUT Anchor & Spec Strip */}
          <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-md bg-slate-50 border border-slate-200 text-[11px] font-mono text-slate-600 tabular-nums">
            <span>
              <strong className="text-slate-900">{activeProfile.hfModelId}</strong> ·{' '}
              {activeProfile.dtype.toUpperCase()} · K={activeProfile.coconutTokensK}×
              {activeProfile.hiddenDimD} = {activeProfile.totalLatentDims}-D · ~
              {activeProfile.vramGb} ГБ VRAM
            </span>
            <span className="text-blue-700">
              {activeProfile.expectedPassMs} ({activeProfile.expectedHz}) ·{' '}
              {frame.gpuAnchorMode}
            </span>
          </div>
        </div>

        {/* Right 5 cols: Boundary Physics KPIs + Competing Voronoi Attractors + Per-Band Causal Attribution */}
        <div className="xl:col-span-5 space-y-3">
          {/* 4 Physical Meaning-Boundary Metrics */}
          <div className="grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
            <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
              <div className="font-sans text-[10px] text-slate-500">
                Энергия Гельмгольца E(H)
              </div>
              <div
                data-testid="riemannian-energy-val"
                className={`text-base font-semibold mt-0.5 ${
                  frame.helmholtzEnergy >= 0.96
                    ? 'text-rose-700'
                    : frame.helmholtzEnergy >= 0.68
                      ? 'text-amber-700'
                      : 'text-emerald-700'
                }`}
              >
                {frame.helmholtzEnergy.toFixed(3)}
              </div>
            </div>

            <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
              <div className="font-sans text-[10px] text-slate-500">
                Пулбэк Фишера (F_pull)
              </div>
              <div
                data-testid="riemannian-fisher-val"
                className="text-base font-semibold text-blue-700 mt-0.5"
              >
                {frame.fisherPullback.toFixed(3)}
              </div>
            </div>

            <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
              <div className="font-sans text-[10px] text-slate-500">
                Перевал Вороного (Инсайт)
              </div>
              <div className="text-base font-semibold text-sky-700 mt-0.5">
                {Math.round(frame.voronoiSaddleScore * 100)}%
              </div>
            </div>

            <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
              <div className="font-sans text-[10px] text-slate-500">
                Упругий отпор / Эхо F_cd
              </div>
              <div className="text-base font-semibold text-slate-900 mt-0.5">
                {frame.restoringForceMag.toFixed(2)}{' '}
                <span className="text-[10px] font-normal text-slate-500">
                  / -{frame.echoCancelledNorm.toFixed(2)}
                </span>
              </div>
            </div>
          </div>

          {/* Competing Voronoi Attractors (Stereo L/R Cross-Morph) */}
          <div className="p-3 rounded-md bg-slate-50 border border-slate-200 space-y-2">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-semibold text-slate-800 inline-flex items-center gap-1">
                <Sparkles className="w-3.5 h-3.5 text-sky-600" />
                Баланс аттракторов (Стерео L ⇄ R)
              </span>
              <span className="font-mono text-slate-500 tabular-nums">
                Трение края: {Math.round(frame.audioCues.bowEdgeGrit * 100)}%
              </span>
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs font-mono tabular-nums">
              <div className="px-2.5 py-1.5 rounded bg-white border border-emerald-200 flex items-center justify-between">
                <span className="font-sans font-medium text-slate-800 truncate">
                  L · {frame.primaryAttractor.labelRu}
                </span>
                <span className="text-emerald-700 font-semibold">
                  {Math.round(frame.primaryAttractor.weight * 100)}%
                </span>
              </div>
              <div className="px-2.5 py-1.5 rounded bg-white border border-sky-200 flex items-center justify-between">
                <span className="font-sans font-medium text-slate-800 truncate">
                  R · {frame.secondaryAttractor.labelRu}
                </span>
                <span className="text-sky-700 font-semibold">
                  {Math.round(frame.secondaryAttractor.weight * 100)}%
                </span>
              </div>
            </div>
          </div>

          {/* Per-Band Causal Attribution: WHAT leads toward the boundary right now */}
          <div
            data-testid="riemannian-causal-bands"
            className="p-3 rounded-md bg-slate-50 border border-slate-200 space-y-2"
          >
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="font-semibold text-slate-800">
                Причинные полосы WM
              </span>
              <span className="font-mono text-[10px] text-slate-500 whitespace-nowrap shrink-0">
                Русло / Склон OOD
              </span>
            </div>
            <div className="space-y-1.5">
              {frame.bandAttributions.map((band) => (
                <div key={band.id} className="space-y-0.5">
                  <div className="flex items-center justify-between text-[11px] font-mono tabular-nums">
                    <span className="font-sans text-slate-700">{band.labelRu}</span>
                    <span>
                      <span className="text-sky-700">{band.valleyFlowPct}%</span>
                      <span className="text-slate-400"> / </span>
                      <span
                        className={
                          band.cliffPressurePct >= 55
                            ? 'text-rose-700 font-semibold'
                            : 'text-slate-600'
                        }
                      >
                        {band.cliffPressurePct}%
                      </span>
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-200 overflow-hidden flex">
                    <div
                      className="bg-sky-500 h-full transition-all duration-100"
                      style={{ width: `${band.valleyFlowPct}%` }}
                    />
                    <div
                      className="bg-rose-500 h-full transition-all duration-100"
                      style={{ width: `${band.cliffPressurePct}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
