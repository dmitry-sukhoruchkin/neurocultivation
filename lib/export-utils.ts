import { TrialObservation, WMState } from './wm-types';

export function buildSessionJsonExport(
  wmState: WMState,
  observations: TrialObservation[]
): string {
  return JSON.stringify(
    {
      schemaVersion: 'neurocultivation-v0.2',
      exportedAt: new Date().toISOString(),
      epistemicNote:
        'Behavioural model estimates include posterior uncertainty (sd) and are not direct brain measurements.',
      wmState,
      observations,
    },
    null,
    2
  );
}

export function buildObservationsCsvExport(
  observations: TrialObservation[]
): string {
  const headers = [
    'id',
    'timestamp_iso',
    'source',
    'task_family',
    'difficulty',
    'accuracy',
    'rt_ms',
    'error_category',
    'hierarchical_error',
    'continuous_error',
    'revisions',
    'backtracks',
    'need_domain',
    'scope',
    'framing',
    'arousal',
    'distraction',
  ];

  const rows = observations.map((o) =>
    [
      o.id,
      new Date(o.timestamp).toISOString(),
      o.source,
      o.taskFamily,
      o.difficulty,
      o.accuracy.toFixed(3),
      Math.round(o.rtMs),
      o.errorCategory,
      o.hierarchicalError ? '1' : '0',
      o.continuousError ? '1' : '0',
      o.revisions,
      o.backtracks,
      o.needDomain ?? '',
      o.scope ?? '',
      o.framing ?? '',
      o.context.arousal,
      o.context.distraction,
    ].join(',')
  );

  return [headers.join(','), ...rows].join('\n');
}

export function triggerTextDownload(
  content: string,
  filename: string,
  mimeType: string
): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
