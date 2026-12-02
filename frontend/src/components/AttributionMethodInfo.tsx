"use client";

import { useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { TaskType } from "@/lib/types";

type Details = { meaning: string; positive?: string; negative?: string; note?: string };

function methodDetails(task: "image" | "text", method: string): Details {
  const unit = task === "image" ? "픽셀·영역" : "토큰";
  const target = "설명 대상 클래스 점수";
  if (method === "Gradient") return {
    meaning: `${unit} 값의 작은 변화에 모델 출력이 얼마나 민감한지 나타냅니다.`,
    positive: `${unit} 값을 높이면 ${target}가 오르는 방향입니다.`,
    negative: `${unit} 값을 높이면 ${target}가 내리는 방향입니다.`,
    note: "민감도이며, 해당 입력 자체의 기여도를 뜻하지는 않습니다.",
  };
  if (method === "SmoothGrad") return {
    meaning: `입력에 작은 잡음을 더해 여러 번 구한 ${unit}별 기울기를 평균합니다.`,
    positive: `${unit} 값을 높이면 ${target}가 오르는 평균 민감도입니다.`,
    negative: `${unit} 값을 높이면 ${target}가 내리는 평균 민감도입니다.`,
    note: "민감도이며, 해당 입력 자체의 기여도를 뜻하지는 않습니다.",
  };
  if (method === "VarGrad") return {
    meaning: `작은 잡음에 따라 ${unit}별 기울기가 얼마나 달라지는지 나타냅니다.`,
    note: "분산은 부호가 없는 값이라 양수·음수 방향은 해석하지 않습니다.",
  };
  if (method === "GradientXInput") return {
    meaning: `${unit} 입력값과 기울기를 곱해 기준 입력 대비 1차 근사 기여도를 구합니다.`,
    positive: `0 입력 기준 근사에서 ${target}를 높이는 방향입니다.`,
    negative: `0 입력 기준 근사에서 ${target}를 낮추는 방향입니다.`,
    note: "기준 입력과 곱셈 방식에 따라 값이 달라질 수 있습니다.",
  };
  if (method === "IntegratedGradients") return {
    meaning: `기준 입력에서 실제 입력까지 이동할 때의 출력 변화를 ${unit}별로 나눕니다.`,
    positive: `기준 입력보다 ${target}를 높이는 기여입니다.`,
    negative: `기준 입력보다 ${target}를 낮추는 기여입니다.`,
  };
  if (method === "Lime" || method === "KernelShap") return {
    meaning: `${unit}를 가리거나 바꾼 입력들로 주변 모델 출력을 근사해 기여도를 추정합니다.`,
    positive: `사용한 기준·마스킹 설정에 비해 ${target}를 높이는 기여입니다.`,
    negative: `사용한 기준·마스킹 설정에 비해 ${target}를 낮추는 기여입니다.`,
  };
  if (method === "TextFeatureAblation" || method === "TextOcclusion") return {
    meaning: `토큰을 마스킹했을 때의 출력 변화를 비교합니다${method === "TextOcclusion" ? " (Occlusion은 인접 토큰 묶음도 평가)" : ""}.`,
    positive: `토큰이 있을 때 대상 클래스 점수가 마스킹했을 때보다 높습니다.`,
    negative: `토큰이 있을 때 대상 클래스 점수가 마스킹했을 때보다 낮습니다.`,
    note: "마스크 토큰을 기준으로 한 비교입니다.",
  };
  if (method === "GradCam" || method === "GuidedGradCam") return {
    meaning: "합성곱 특징 맵으로 대상 클래스와 관련된 이미지 위치를 강조합니다.",
    note: "표시 맵은 보통 비음수 강도이므로 양수·음수 방향은 해석하지 않습니다.",
  };
  if (method === "AttentionRollout") return {
    meaning: "Transformer 층의 attention을 연결해 입력 토큰이 출력에 전달되는 경로를 추정합니다.",
    note: "attention 강도이며, 양수·음수 기여도 방향은 제공하지 않습니다.",
  };
  if (["LRP", "LRPUniformEpsilon", "RAP", "Gfgp", "TransformerAttribution"].includes(method)) return {
    meaning: `${unit}별 관련성 점수로 모델의 ${target}를 입력에 배분합니다.`,
    positive: `${target}를 지지하는 관련성 방향입니다.`,
    negative: `${target}에 반대하는 관련성 방향입니다.`,
    note: "관련성의 부호이며 확률 변화량 자체는 아닙니다.",
  };
  return {
    meaning: `${unit}별 점수로 입력이 설명 대상 출력에 미친 영향을 나타냅니다.`,
    positive: "양수는 점수가 정의한 기준에서 출력 증가 방향입니다.",
    negative: "음수는 점수가 정의한 기준에서 출력 감소 방향입니다.",
    note: "기법의 기준 입력 및 점수 정의에 따라 부호 해석이 달라질 수 있습니다.",
  };
}

export default function AttributionMethodInfo({ task, method }: { task: TaskType; method: string }) {
  const details = methodDetails(task as "image" | "text", method);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const tooltipRef = useRef<HTMLSpanElement>(null);
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState<{ left: number; top: number; bottom: number } | null>(null);
  const [above, setAbove] = useState(true);

  const show = () => {
    const rect = buttonRef.current?.getBoundingClientRect();
    if (!rect) return;
    setPosition({ left: Math.max(8, rect.right - 320), top: rect.top, bottom: rect.bottom });
    setOpen(true);
  };

  useLayoutEffect(() => {
    if (!open || !tooltipRef.current || !buttonRef.current) return;
    const tip = tooltipRef.current.getBoundingClientRect();
    const button = buttonRef.current.getBoundingClientRect();
    const left = Math.max(8, Math.min(button.right - tip.width, window.innerWidth - tip.width - 8));
    setPosition((old) => old && Math.abs(old.left - left) < 1 ? old : { left, top: button.top, bottom: button.bottom });
    setAbove(button.top - tip.height - 8 >= 8);
  }, [open, task, method]);

  return (
    <>
      <button ref={buttonRef} type="button" className="shrink-0 cursor-help text-xs font-semibold text-slate-400"
        aria-label="기여도 해석 설명" aria-expanded={open}
        onMouseEnter={show} onMouseLeave={() => setOpen(false)} onFocus={show} onBlur={() => setOpen(false)}>
        ⓘ
      </button>
      {open && position && createPortal(
      <span ref={tooltipRef} role="tooltip" className="pointer-events-none fixed z-[9999] w-max max-w-[calc(100vw-16px)] overflow-x-auto whitespace-nowrap rounded-md bg-slate-900 px-3 py-2.5 text-left text-sm font-normal leading-relaxed text-white shadow-lg"
          style={{ left: position.left, top: above ? position.top - 8 : position.bottom + 8, transform: above ? "translateY(-100%)" : undefined }}>
          <span className="block">{details.meaning}</span>
          {details.positive && <span className="mt-1 block"><strong>양수 의미:</strong> {details.positive}</span>}
          {details.negative && <span className="mt-1 block"><strong>음수 의미:</strong> {details.negative}</span>}
          {details.note && <span className="mt-1 block text-slate-300">{details.note}</span>}
        </span>,
        document.body,
      )}
    </>
  );
}
