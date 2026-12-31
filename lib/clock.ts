let obsSequence = 1;

export function currentEpochMs(): number {
  return Date.now();
}

export function currentPerfMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

export function nextObservationId(prefix: string): string {
  const seq = obsSequence++;
  return `${prefix}_${Date.now()}_${seq}`;
}
