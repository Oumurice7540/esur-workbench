import { useRef } from "react";
import { paneLimits, type Pane } from "../shared/preferences";
export type { Pane } from "../shared/preferences";

const panes = {
  nav: { label: "調整導航欄寬度", selector: ".sidebar", initial: 192, direction: 1 },
  assistant: { label: "調整助理欄寬度", selector: "#assistant-panel", initial: 360, direction: 1 },
  preview: { label: "調整預覽欄寬度", selector: "#dataset-preview", initial: 420, direction: -1 },
};

export function PaneDivider({ pane, value, resize, commit }: {
  pane: Pane; value?: number; resize(pane: Pane, width: number): void;
  commit(pane: Pane, width: number): void;
}) {
  const config = panes[pane];
  const [minimum, maximum] = paneLimits[pane];
  const drag = useRef<{ startX: number; initialWidth: number; width?: number } | null>(null);
  const actualWidth = () => document.querySelector(config.selector)?.getBoundingClientRect().width ?? config.initial;
  const fit = (width: number) => Math.round(Math.min(maximum, Math.max(minimum, width)));
  return <div className={`pane-divider divider-${pane}`} role="separator" tabIndex={0}
    aria-label={config.label} title={`${config.label}（可拖拉或使用左右鍵）`}
    aria-orientation="vertical" aria-valuemin={minimum} aria-valuemax={maximum}
    aria-valuenow={Math.round(value ?? config.initial)}
    onPointerDown={event => {
      if (event.button !== 0) return;
      drag.current = { startX: event.clientX, initialWidth: actualWidth() };
      event.currentTarget.setPointerCapture(event.pointerId);
    }}
    onPointerMove={event => {
      if (!drag.current) return;
      drag.current.width = fit(drag.current.initialWidth + (event.clientX - drag.current.startX) * config.direction);
      resize(pane, drag.current.width);
    }}
    onLostPointerCapture={() => {
      if (drag.current?.width !== undefined) commit(pane, drag.current.width);
      drag.current = null;
    }}
    onKeyDown={event => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      const width = fit(actualWidth() + (event.key === "ArrowRight" ? 24 : -24) * config.direction);
      resize(pane, width);
      commit(pane, width);
    }} />;
}
