"use client";
import { useState, useRef, useCallback } from "react";
import { JobStatus, TaskType } from "@/lib/types";
import { submitExplainJob, getJobStatus, cancelExplainJob } from "@/lib/api";

const POLL_INTERVAL = 1000;
const MAX_POLL_TIME = 5 * 60 * 1000;
// HPO runs tune every explainer first, so they can take much longer.
const MAX_POLL_TIME_HPO = 60 * 60 * 1000;

export function useExplainJob() {
  const [job, setJob] = useState<JobStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const startTimeRef = useRef<number>(0);
  const maxPollTimeRef = useRef<number>(MAX_POLL_TIME);
  // Bumped on every startJob/attachToJob/reset call. Any in-flight poll from an
  // older call checks its captured value against this ref before touching state
  // or installing an interval — so a stale call can never clobber a newer one,
  // even if their async steps (submit, first poll) resolve out of order.
  const generationRef = useRef(0);
  const jobIdRef = useRef<string | null>(null);
  // Cancel clicked while the job is still being submitted: there is no id to cancel yet,
  // so remember it and cancel as soon as the submit returns one.
  const cancelPendingRef = useRef(false);

  const stopPolling = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const startJob = useCallback(
    async (task: TaskType, file: File | Blob, modelName: string, explainerNames: string[], rankingMetric: string, dataName?: string, tsWindowIndex?: number, useHpo: boolean = false, tsTargetStep?: number) => {
      const myGeneration = ++generationRef.current;
      // Clear the previous job's id, or a cancel during submit would go to that one.
      jobIdRef.current = null;
      cancelPendingRef.current = false;
      setLoading(true);
      setError(null);
      setJob(null);
      stopPolling();

      try {
        const jobId = await submitExplainJob(task, file, modelName, explainerNames, rankingMetric, dataName, tsWindowIndex, useHpo, tsTargetStep);
        if (myGeneration !== generationRef.current) return;
        jobIdRef.current = jobId;
        if (cancelPendingRef.current) {
          cancelPendingRef.current = false;
          cancelExplainJob(jobId).catch(() => {});
        }
        startTimeRef.current = Date.now();
        maxPollTimeRef.current = useHpo ? MAX_POLL_TIME_HPO : MAX_POLL_TIME;

        const poll = async () => {
          if (myGeneration !== generationRef.current) return false;
          try {
            const status = await getJobStatus(jobId);
            if (myGeneration !== generationRef.current) return false;
            setJob(status);

            if (status.status === "completed" || status.status === "failed" || status.status === "cancelled") {
              stopPolling();
              setLoading(false);
              if (status.status === "failed") {
                setError(status.error_message || "Job failed.");
              }
              return false;
            }

            if (Date.now() - startTimeRef.current > maxPollTimeRef.current) {
              stopPolling();
              setLoading(false);
              setError(`Job timed out after ${maxPollTimeRef.current / 60000} minutes.`);
              return false;
            }
          } catch { /* retry silently */ }
          return true;
        };

        const keepPolling = await poll();
        if (!keepPolling || myGeneration !== generationRef.current) return;
        timerRef.current = setInterval(poll, POLL_INTERVAL);
      } catch (e) {
        if (myGeneration !== generationRef.current) return;
        setError(e instanceof Error ? e.message : "Failed to start job");
        setLoading(false);
      }
    },
    [stopPolling],
  );

  const attachToJob = useCallback(
    async (jobId: string) => {
      const myGeneration = ++generationRef.current;
      jobIdRef.current = jobId;
      setLoading(true);
      setError(null);
      setJob(null);
      stopPolling();
      startTimeRef.current = Date.now();
      // An attached job may be an HPO run — allow the longer limit.
      maxPollTimeRef.current = MAX_POLL_TIME_HPO;

      // First poll — if job doesn't exist (404), stop immediately
      try {
        const status = await getJobStatus(jobId);
        if (myGeneration !== generationRef.current) return;
        setJob(status);
        if (status.status === "completed" || status.status === "failed" || status.status === "cancelled") {
          setLoading(false);
          if (status.status === "failed") setError(status.error_message || "Job failed.");
          return;
        }
      } catch {
        if (myGeneration !== generationRef.current) return;
        // Job not found (server restarted) — stop silently
        setLoading(false);
        return;
      }

      const poll = async () => {
        if (myGeneration !== generationRef.current) return;
        try {
          const status = await getJobStatus(jobId);
          if (myGeneration !== generationRef.current) return;
          setJob(status);
          if (status.status === "completed" || status.status === "failed" || status.status === "cancelled") {
            stopPolling();
            setLoading(false);
            if (status.status === "failed") setError(status.error_message || "Job failed.");
          }
          if (Date.now() - startTimeRef.current > maxPollTimeRef.current) {
            stopPolling();
            setLoading(false);
            setError(`Job timed out after ${maxPollTimeRef.current / 60000} minutes.`);
          }
        } catch {
          if (myGeneration !== generationRef.current) return;
          // Job disappeared — stop polling
          stopPolling();
          setLoading(false);
        }
      };

      if (myGeneration !== generationRef.current) return;
      timerRef.current = setInterval(poll, POLL_INTERVAL);
    },
    [stopPolling],
  );

  const reset = useCallback(() => {
    generationRef.current++;
    jobIdRef.current = null;
    stopPolling();
    setJob(null);
    setLoading(false);
    setError(null);
  }, [stopPolling]);

  // Requests cancellation; the job keeps running the explainer currently in flight,
  // then stops. The next poll (already ticking on POLL_INTERVAL) picks up the
  // "cancelled" status and results gathered so far — no local state to reconcile here.
  const cancelJob = useCallback(async () => {
    if (!jobIdRef.current) {
      cancelPendingRef.current = true;
      return;
    }
    try {
      await cancelExplainJob(jobIdRef.current);
    } catch { /* best effort — next poll will still show whatever the job reaches */ }
  }, []);

  return { job, loading, error, startJob, attachToJob, reset, cancelJob };
}
