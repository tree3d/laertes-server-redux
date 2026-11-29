/** Provider lifecycle reports (BFL polling stages). */
export interface GenerationProgressEvent {
  provider: string;
  index: number; // Original option index, zero-based, including failed options.
  total: number;
  jobId: string;
  stage: string;
  elapsedMs: number; // Since this option's submission began.
  progress: number | null; // Raw provider value; no assumed percentage scale.
}
