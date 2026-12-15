import { useLayoutEffect, useRef } from "react";
import { MousePointer2 } from "lucide-react";
import type { UnifiedDesktopAction, Page } from "../shared/api";

export function guidePage(target: string): Page {
  if (["feature-catalog", "inspect-training-button", "stop-training-button"].includes(target)) return "train";
  return target === "ranking" ? "models" : "predict";
}

export function pointerTarget(action: UnifiedDesktopAction): { ids: string[]; page?: Page } | undefined {
  switch (action.name) {
    case "navigate": return { ids: [`nav-${action.page}`], page: action.page };
    case "open_data": return { ids: ["import-file-button", "desktop-menu-file"] };
    case "open_workspace_file": return { ids: ["import-file-button"], page: "predict" };
    case "load_sample": return { ids: ["import-sample-button", "desktop-menu-file"], page: "predict" };
    case "select_row": return { ids: ["record-picker", "import"], page: "predict" };
    case "predict": return { ids: ["predict-button", "import"], page: "predict" };
    case "highlight": return { ids: [action.target], page: guidePage(action.target) };
    case "select_preset": return { ids: [`preset-${action.preset}`, "feature-catalog"], page: "train" };
    case "compare_models": return { ids: ["ranking"], page: "models" };
    case "inspect_training": return { ids: ["inspect-training-button"], page: "train" };
    case "stop_training": return { ids: ["stop-training-button"], page: "train" };
  }
}

export function AssistantPointer({ ids }: { ids: string[] | null }) {
  const pointer = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const layer = pointer.current;
    if (!layer) return;
    const destination = ids?.map(id => document.getElementById(id)).find(node => node?.getClientRects().length);
    if (!destination) {
      layer.removeAttribute("data-pointing");
      layer.removeAttribute("data-target");
      return;
    }
    const motion = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    destination.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "instant" });
    const place = () => {
      if (!destination.isConnected) {
        layer.removeAttribute("data-pointing");
        return;
      }
      const { left, top, width, height } = destination.getBoundingClientRect();
      const x = Math.min(window.innerWidth - 26, Math.max(0, left + Math.min(width * .5, 28)));
      const y = Math.min(window.innerHeight - 26, Math.max(0, top + Math.min(height * .5, 18)));
      const viewport = destination.closest(".workspace")?.getBoundingClientRect();
      layer.style.visibility = viewport && (x < viewport.left || x > viewport.right || y < viewport.top || y > viewport.bottom)
        ? "hidden" : "";
      layer.style.transform = `translate3d(${x}px,${y}px,0)`;
    };
    if (!layer.hasAttribute("data-pointing") && motion) {
      const origin = document.getElementById("assistant-composer-action")?.getBoundingClientRect();
      if (origin) {
        layer.style.transform = `translate3d(${origin.left}px,${origin.top}px,0)`;
        layer.getBoundingClientRect();
      }
    }
    layer.setAttribute("data-pointing", "");
    layer.setAttribute("data-target", destination.id);
    place();
    const ring = layer.firstElementChild;
    const pulse = motion ? ring?.animate([
      { scale: .4, opacity: 0 }, { scale: .7, opacity: 1, offset: .35 }, { scale: 1.8, opacity: 0 },
    ], { duration: 480, delay: 160 }) : undefined;
    window.addEventListener("scroll", place, true);
    window.addEventListener("resize", place);
    const hide = () => {
      layer.removeAttribute("data-pointing");
      layer.removeAttribute("data-target");
    };
    const timer = window.setTimeout(hide, 1800);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("scroll", place, true);
      window.removeEventListener("resize", place);
      pulse?.cancel();
    };
  }, [ids]);

  return <span ref={pointer} className="assistant-pointer" aria-hidden="true">
    <span className="assistant-pointer-pulse" />
    <MousePointer2 size={25} fill="currentColor" strokeWidth={1.7} />
  </span>;
}
