"use client";

export default function NavBar({ contentClassName = "max-w-[1600px] px-6" }: { contentClassName?: string }) {
  return (
    <header className="bg-white border-b border-gray-200 py-0">
      <div className={`mx-auto flex flex-wrap items-center justify-start ${contentClassName}`}>
        {/* Brand */}
        {/* items-baseline: a replaced element's baseline is its bottom edge, so the logo's
            bottom lands exactly on the title's baseline — both read as sitting on one line. */}
        <div className="flex min-w-0 items-baseline gap-3 py-4">
          {/* 78x41 native, so h-8 only downscales — it stays crisp */}
          <img
            src="/logo.png"
            alt="PnPXAI logo"
            className="h-8 w-auto shrink-0 select-none"
            draggable={false}
          />
          <h1 className="text-xl font-bold text-gray-900">
            PnPXAI: Plug-and-Play Explainable AI
          </h1>
        </div>

      </div>
    </header>
  );
}
