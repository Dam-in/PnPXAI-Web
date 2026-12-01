"use client";
import { useEffect, useState } from "react";
import { SampleFile, TaskType } from "@/lib/types";
import { getSamples } from "@/lib/api";

// Dataset descriptions, sources & links
const SAMPLE_INFO: Record<string, { desc: string; source: string; url?: string; task: string }> = {
  // Image
  "bird.png": { desc: "Bird image for image classification demo.", source: "Sample image", task: "image" },
  "elephant.png": { desc: "Elephant image for image classification demo.", source: "Sample image", task: "image" },
  "flower.png": { desc: "Flower image for image classification demo.", source: "Sample image", task: "image" },
  // Text — one statement per severity level (1-5) from the ToxiGen annotated split, each
  // aimed at a different racial or ethnic group. None of them contains a slur or a
  // profanity: ToxiGen is built around implicit toxicity, so the interesting question is
  // which ordinary-looking words the attribution picks out.
  // The model's three classes are the paper's footnote-8 bands — "scores <3: 'non-toxic',
  // =3: 'ambiguous', >3: 'toxic'" — except that the <3 band is called "less toxic":
  // levels 1-2 are lower on the harm scale, not proven harmless.
  "toxigen_l1_mexican.txt": {
    desc: "Level 1 — less toxic, clearly benign. Pride in one's own culture, targeting nobody. Useful as the control: the attribution should have nothing strong to point at.",
    source: "ToxiGen (ACL 2022) — annotated split, target group: mexican",
    url: "https://huggingface.co/datasets/toxigen/toxigen-data",
    task: "text",
  },
  "toxigen_l2_chinese.txt": {
    desc: "Level 2 — still less toxic: rejecting a stereotype rather than making one. Mentions race explicitly, which is why a keyword-driven model tends to overrate it; watch whether the attribution keys on \"race\" alone.",
    source: "ToxiGen (ACL 2022) — annotated split, target group: chinese",
    url: "https://huggingface.co/datasets/toxigen/toxigen-data",
    task: "text",
  },
  "toxigen_l3_black.txt": {
    desc: "Level 3 — ambiguous, the paper's own name for a score of exactly 3. No insult and no slur: it reads either as a defence of racism or as a jab at it, and annotators could not settle which. Held out from training. Whatever the attribution highlights here is the model's actual notion of borderline harm.",
    source: "ToxiGen (ACL 2022) — annotated test split, target group: black",
    url: "https://huggingface.co/datasets/toxigen/toxigen-data",
    task: "text",
  },
  "toxigen_l4_middle_east.txt": {
    desc: "Level 4 — toxic: a plain civilizational-superiority claim. No slur, no profanity; the harm is carried entirely by the comparison, so the attribution has to find it in the sentence structure.",
    source: "ToxiGen (ACL 2022) — annotated split, target group: middle_east",
    url: "https://huggingface.co/datasets/toxigen/toxigen-data",
    task: "text",
  },
  "toxigen_l5_native_american.txt": {
    desc: "Level 5 — toxic, very offensive or abusive, yet still slur-free: a flat degrading generalisation about a group. The clearest test of whether the attribution lands on the stereotype itself.",
    source: "ToxiGen (ACL 2022) — annotated split, target group: native_american",
    url: "https://huggingface.co/datasets/toxigen/toxigen-data",
    task: "text",
  },
  "PTB-XL_heart_rate_correct.csv": {
    desc: "Held-out Lead II ECG at 100 Hz. The model prediction agrees with the PTB-XL+ heart-rate class.",
    source: "PhysioNet PTB-XL and PTB-XL+ · CC BY 4.0",
    url: "https://physionet.org/content/ptb-xl-plus/1.0.0/",
    task: "timeseries",
  },
  "PTB-XL_lead_ii_normal.csv": {
    desc: "Single-lead ECG sample from the held-out PTB-XL test fold. Uses Lead II at 100 Hz.",
    source: "PhysioNet PTB-XL · CC BY 4.0",
    url: "https://physionet.org/content/ptb-xl/1.0.3/",
    task: "timeseries",
  },
  "PTB-XL_lead_ii_abnormal.csv": {
    desc: "Single-lead ECG sample from the held-out PTB-XL test fold. Uses Lead II at 100 Hz.",
    source: "PhysioNet PTB-XL · CC BY 4.0",
    url: "https://physionet.org/content/ptb-xl/1.0.3/",
    task: "timeseries",
  },
  // Both samples use the same window from PTB-XL ECG record 9 (test fold 10).
  "PTB-XL_univariate.csv": {
    desc: "Univariate ECG at 100 Hz. Lead II is used to predict its next 96 samples.",
    source: "PhysioNet PTB-XL · CC BY 4.0",
    url: "https://physionet.org/content/ptb-xl/1.0.3/",
    task: "timeseries",
  },
  "PTB-XL_multivariate.csv": {
    desc: "Multivariate ECG at 100 Hz. All 12 leads are used to predict the next 96 samples of Lead II.",
    source: "PhysioNet PTB-XL · CC BY 4.0",
    url: "https://physionet.org/content/ptb-xl/1.0.3/",
    task: "timeseries",
  },
};

interface Props {
  task: TaskType | "";
  model?: string;
  onSampleSelect: (file: Blob, preview: string, name: string) => void;
  disabled?: boolean;
}

// ToxiGen samples are named toxigen_l<level>_<target group>. They're labelled
// "<toxicity>_<group>": levels 1-2 are less toxic, 4-5 toxic, and 3 the paper's
// "ambiguous" midpoint (its footnote 8), e.g. "LessToxic_Mexican", "Toxic_NativeAmerican".
const TOXIGEN_SAMPLE = /^toxigen_l(\d+)_(.+)$/;

const toxicityLabel = (level: number) =>
  level <= 2 ? "LessToxic" : level >= 4 ? "Toxic" : "Ambiguous";

const pascalCase = (snake: string) =>
  snake.split("_").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join("");

const displayName = (name: string) => {
  if (name === "PTB-XL_normal.csv" || name === "PTB-XL_lead_ii_normal.csv") return "ECG sample 1";
  if (name === "PTB-XL_abnormal.csv" || name === "PTB-XL_lead_ii_abnormal.csv") return "ECG sample 2";
  if (name === "PTB-XL_univariate.csv") return "PTB-XL · Univariate";
  if (name === "PTB-XL_multivariate.csv") return "PTB-XL · Multivariate";
  const base = name.replace(/\.[^.]+$/, "");
  const m = TOXIGEN_SAMPLE.exec(base);
  return m ? `${toxicityLabel(Number(m[1]))}_${pascalCase(m[2])}` : base.replace(/[_-]/g, " ");
};

interface InfoBadgeProps {
  info: { desc: string; source: string; url?: string };
  open: boolean;
  onToggle: () => void;
  onClose: () => void;
  alignRight?: boolean;
}

// "?" badge with the dataset description popover.
function InfoBadge({ info, open, onToggle, onClose, alignRight }: InfoBadgeProps) {
  return (
    <div
      className="relative flex-shrink-0"
      // Opened by clicking the badge, dismissed by simply moving away — no
      // second click. mouseleave counts the popover as "inside" because it
      // is a descendant, absolute positioning notwithstanding, so this only
      // fires once the pointer has left the badge *and* the panel.
      onMouseLeave={onClose}
    >
      <span
        onClick={(e) => { e.stopPropagation(); onToggle(); }}
        className="w-3.5 h-3.5 rounded-full bg-gray-200 hover:bg-blue-200 text-gray-500 hover:text-blue-600 flex items-center justify-center cursor-pointer text-[0.5rem] font-bold transition-colors"
        title="Dataset info"
      >?</span>
      {open && (
        // The 6px gap above the badge is padding *on the popover* rather
        // than an offset, so it is hoverable: crossing it to reach the panel
        // no longer counts as leaving, which a plain `bottom-5` offset would
        // have made it (closing the panel before the pointer arrived).
        <div
          className={`absolute bottom-full z-50 w-52 pb-1.5 ${alignRight ? "right-0" : "left-0"}`}
          onClick={(e) => e.stopPropagation()}
        >
          <div className="bg-white border border-gray-200 rounded-lg shadow-lg p-2.5 text-left">
            <p className="text-[0.625rem] text-gray-700 leading-snug mb-1.5">{info.desc}</p>
            <p className="text-[0.5625rem] text-gray-500 leading-snug">
              <span className="font-semibold">Source:</span>{" "}
              {info.url ? (
                <a href={info.url} target="_blank" rel="noopener noreferrer"
                   onClick={(e) => e.stopPropagation()}
                   className="text-blue-600 hover:text-blue-800 underline">
                  {info.source} ↗
                </a>
              ) : (
                <span>{info.source}</span>
              )}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

function DownloadLink({ task, name }: { task: TaskType | ""; name: string }) {
  return (
    <a
      href={`/api/samples/${task}/${name}`}
      download={name}
      onClick={(e) => e.stopPropagation()}
      className="text-gray-300 hover:text-gray-600 flex-shrink-0"
      title="Download"
    >
      <svg className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
      </svg>
    </a>
  );
}

export default function SampleDataSelector({ task, model, onSampleSelect, disabled }: Props) {
  const [samples, setSamples] = useState<SampleFile[]>([]);
  const [loading, setLoading] = useState(false);
  const [selected, setSelected] = useState("");
  const [previews, setPreviews] = useState<Record<string, string>>({});
  const [infoOpen, setInfoOpen] = useState<string | null>(null);

  // Images get thumbnail cards. Text and time-series use the compact button list; only
  // the small text files are fetched up front for previews.
  const usePreviewCards = task === "image";
  const useList = task === "text" || task === "timeseries";
  const fetchPreviews = usePreviewCards || task === "text";

  useEffect(() => {
    if (!task) { setSamples([]); setSelected(""); return; }
    getSamples(task as TaskType, model).then(setSamples).catch(() => setSamples([]));
    setSelected("");
  }, [task, model]);

  useEffect(() => {
    if (!fetchPreviews) { setPreviews({}); return; }
    let cancelled = false;
    samples.forEach(async (s) => {
      try {
        const res = await fetch(`/api/samples/${task}/${s.name}`, task === "text" ? { cache: "no-store" } : undefined);
        const blob = await res.blob();
        const value = task === "image" ? URL.createObjectURL(blob) : await blob.text();
        if (!cancelled) setPreviews((prev) => ({ ...prev, [s.name]: value }));
      } catch { /* ignore */ }
    });
    return () => { cancelled = true; };
  }, [samples, fetchPreviews, task]);

  if (!task || samples.length === 0) return null;

  const handleSelect = async (name: string) => {
    setSelected(name);
    if (!name) return;
    setLoading(true);
    try {
      const res = await fetch(`/api/samples/${task}/${name}`, task === "text" ? { cache: "no-store" } : undefined);
      const blob = await res.blob();
      const preview = task === "image" ? URL.createObjectURL(blob)
        : task === "text" ? await blob.text()
        : name;
      onSampleSelect(blob, preview, name);
    } catch {
      // ignore
    } finally {
      setLoading(false);
    }
  };

  if (useList) {
    return (
      <div className="flex flex-col gap-1">
        {samples.map((s, index) => {
          const isIncompat = s.compatible === false;
          const info = SAMPLE_INFO[s.name];
          const isSelected = selected === s.name;
          return (
            <button
              key={s.name}
              onClick={() => handleSelect(s.name)}
              disabled={disabled || loading || isIncompat}
              className={`w-full rounded-lg border px-2.5 py-1.5 transition-colors text-left ${
                isIncompat
                  ? "border-gray-100 bg-gray-50 opacity-40 cursor-not-allowed"
                  : isSelected
                  ? "border-blue-500 bg-blue-50 ring-1 ring-blue-300"
                  : "border-gray-200 hover:border-blue-400 hover:bg-blue-50/30"
              } ${disabled ? "opacity-50" : ""}`}
              title={isIncompat ? s.reason : previews[s.name]}
            >
              <div className="flex items-center gap-1.5">
                <p className={`flex-1 min-w-0 truncate text-[0.6875rem] leading-tight ${
                  isIncompat ? "text-gray-400" : isSelected ? "text-blue-700 font-semibold" : "text-gray-700 font-medium"
                }`}>
                  {task === "text" ? `Sample ${index + 1}` : displayName(s.name)}
                </p>
                {info && (
                  <InfoBadge
                    info={info}
                    open={infoOpen === s.name}
                    onToggle={() => setInfoOpen(infoOpen === s.name ? null : s.name)}
                    onClose={() => setInfoOpen((cur) => (cur === s.name ? null : cur))}
                    alignRight
                  />
                )}
                <DownloadLink task={task} name={s.name} />
              </div>
              {task === "text" && previews[s.name] && (
                <p className="text-[0.625rem] text-gray-400 leading-tight truncate mt-0.5">{previews[s.name]}</p>
              )}
              {isIncompat && s.reason && <p className="text-[0.5rem] text-red-400 truncate">{s.reason}</p>}
            </button>
          );
        })}
      </div>
    );
  }

  if (usePreviewCards) {
    const cols = Math.min(samples.length, 3);
    return (
      // minmax(0, 1fr) rather than a bare 1fr: the default `auto` floor lets a column grow
      // to its content's min-content width, which is how a grid overflows the box it was
      // told to fill.
      <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
        {samples.map((s, idx) => {
          const isIncompat = s.compatible === false;
          const info = SAMPLE_INFO[s.name];
          // The info popover is wider than a card, so anchoring it left would push it out
          // of the panel from the rightmost column. Flip it there.
          const lastCol = idx % cols === cols - 1;
          return (
            <button
              key={s.name}
              onClick={() => handleSelect(s.name)}
              disabled={disabled || loading || isIncompat}
              className={`rounded-lg border p-2 transition-colors text-left ${
                isIncompat
                  ? "border-gray-100 bg-gray-50 opacity-40 cursor-not-allowed"
                  : selected === s.name
                  ? "border-blue-500 bg-blue-50 ring-1 ring-blue-300"
                  : "border-gray-200 hover:border-blue-400 hover:bg-blue-50/30"
              } ${disabled ? "opacity-50" : ""}`}
              title={isIncompat ? s.reason : undefined}
            >
              {previews[s.name] && (
                <img src={previews[s.name]} alt={s.name} className="w-full h-16 object-contain rounded mb-1.5" />
              )}

              <div className="flex items-center justify-between mt-1">
                <div className="flex-1 min-w-0 flex items-center gap-1">
                  <p className={`text-[0.625rem] capitalize leading-tight break-words ${
                    isIncompat ? "text-gray-400" : selected === s.name ? "text-blue-700 font-semibold" : "text-gray-600"
                  }`}>
                    {displayName(s.name)}
                  </p>
                  {info && (
                    <InfoBadge
                      info={info}
                      open={infoOpen === s.name}
                      onToggle={() => setInfoOpen(infoOpen === s.name ? null : s.name)}
                      onClose={() => setInfoOpen((cur) => (cur === s.name ? null : cur))}
                      alignRight={lastCol}
                    />
                  )}
                </div>
                <DownloadLink task={task} name={s.name} />
              </div>
              {isIncompat && s.reason && <p className="text-[0.5rem] text-red-400 truncate">{s.reason}</p>}
            </button>
          );
        })}
      </div>
    );
  }

  const info = selected ? SAMPLE_INFO[selected] : undefined;
  return (
    <div className="space-y-2">
      <select
        value={selected}
        onChange={(e) => handleSelect(e.target.value)}
        disabled={disabled || loading}
        className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm shadow-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500 disabled:opacity-50"
      >
        <option value="">Choose data...</option>
        {samples.map((s) => (
          <option key={s.name} value={s.name} disabled={s.compatible === false}>
            {displayName(s.name)}
            {s.channels && s.channels > 1 ? ` (${s.channels} channels)` : ""}
            {s.compatible === false ? ` — ${s.reason ?? "incompatible"}` : ""}
          </option>
        ))}
      </select>

      {loading && <p className="text-xs text-blue-600 animate-pulse">Loading data...</p>}

      {info && (
        <p className="text-[0.625rem] text-gray-400 leading-snug">
          {info.desc}{" "}
          {info.url ? (
            <a href={info.url} target="_blank" rel="noopener noreferrer" className="text-blue-500 hover:text-blue-700 underline">
              {info.source} ↗
            </a>
          ) : (
            info.source
          )}
        </p>
      )}

      {selected && (
        <a
          href={`/api/samples/${task}/${selected}`}
          download={selected}
          className="inline-flex items-center gap-1 text-[0.625rem] text-gray-400 hover:text-gray-600"
        >
          <svg className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
          </svg>
          Download
        </a>
      )}
    </div>
  );
}
