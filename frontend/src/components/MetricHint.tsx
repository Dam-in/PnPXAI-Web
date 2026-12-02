"use client";

import { useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { TaskType } from "@/lib/types";
import { metricDescription, type MetricMode } from "@/lib/metric-info";

export default function MetricHint({ task, metricKey, mode, extra }: {
  task: TaskType | "";
  metricKey: string;
  mode?: MetricMode;
  extra?: string;
}) {
  const description = metricDescription(task, metricKey, mode);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const tooltipRef = useRef<HTMLSpanElement>(null);
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState<{ left: number; top: number; bottom: number } | null>(null);
  const [above, setAbove] = useState(true);

  const show = () => {
    const rect = buttonRef.current?.getBoundingClientRect();
    if (!rect) return;
    setPosition({ left: Math.max(8, rect.left - 8), top: rect.top, bottom: rect.bottom });
    setOpen(true);
  };

  useLayoutEffect(() => {
    if (!open || !tooltipRef.current || !buttonRef.current) return;
    const tip = tooltipRef.current.getBoundingClientRect();
    const button = buttonRef.current.getBoundingClientRect();
    const left = Math.max(8, Math.min(button.left - 8, window.innerWidth - tip.width - 8));
    setPosition((current) => current && Math.abs(current.left - left) < 1
      ? current
      : { left, top: button.top, bottom: button.bottom });
    setAbove(button.top - tip.height - 8 >= 8);
  }, [open, description, extra]);

  return (
    <>
      <button ref={buttonRef} type="button" aria-label={`${metricKey} 설명`} aria-expanded={open}
        onMouseEnter={show} onMouseLeave={() => setOpen(false)} onFocus={show} onBlur={() => setOpen(false)}
        className="inline-flex shrink-0 cursor-help items-center justify-center border-0 bg-transparent p-0 text-[0.75em] font-semibold leading-none text-slate-400 hover:text-slate-700 focus:outline-none">
        ⓘ
      </button>
      {open && position && createPortal(
        <span ref={tooltipRef} role="tooltip"
          className="pointer-events-none fixed z-[9999] w-max max-w-[min(32rem,calc(100vw-16px))] whitespace-normal rounded-lg bg-slate-900 px-3 py-2.5 text-left text-sm font-normal leading-relaxed text-white shadow-xl"
          style={{ left: position.left, top: above ? position.top - 8 : position.bottom + 8, transform: above ? "translateY(-100%)" : undefined }}>
          {description}
          {extra && <span className="mt-1 block text-slate-300">{extra}</span>}
        </span>,
        document.body,
      )}
    </>
  );
}
