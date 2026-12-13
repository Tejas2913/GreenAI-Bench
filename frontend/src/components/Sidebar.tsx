import {
  Activity,
  BarChart3,
  Cpu,
  Gauge,
  GitCompareArrows,
  HardDriveDownload,
  Layers,
  LayoutDashboard,
  Leaf,
  Microchip,
  Radio,
  CheckCircle2,
  AlertTriangle,
} from "lucide-react";
import type { HealthResponse, PageId } from "@/types";
import { cn } from "@/lib/utils";

interface SidebarProps {
  activePage: PageId;
  onSelectPage: (page: PageId) => void;
  health: HealthResponse | null;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_GROUPS: Array<{
  heading: string;
  items: Array<{ id: PageId; label: string; icon: typeof LayoutDashboard }>;
}> = [
  {
    heading: "BENCHMARK OVERVIEW",
    items: [
      { id: "overview", label: "Overview Dashboard", icon: LayoutDashboard },
      { id: "comparison", label: "Model Comparison", icon: BarChart3 },
    ],
  },
  {
    heading: "INTERACTIVE INFERENCE",
    items: [
      { id: "live", label: "Live Model Prediction", icon: Activity },
      { id: "side-by-side", label: "Side-by-Side Prediction", icon: GitCompareArrows },
    ],
  },
  {
    heading: "TINYML EXPERIMENTS",
    items: [
      { id: "efficiency", label: "Efficiency & Memory", icon: Gauge },
      { id: "deployment", label: "Deployment Compatibility", icon: HardDriveDownload },
      { id: "batching", label: "Batch Benchmarking", icon: Layers },
      { id: "streaming", label: "Streaming Inference", icon: Radio },
      { id: "tflm", label: "TFLite Micro Simulation", icon: Microchip },
    ],
  },
  {
    heading: "EFFICIENCY AND CLIMATE",
    items: [
      { id: "sdg13", label: "Green AI & SDG 13", icon: Leaf },
    ],
  },
];

export function Sidebar({
  activePage,
  onSelectPage,
  health,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/60 backdrop-blur-sm lg:hidden"
          onClick={onCloseMobile}
        />
      )}
      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-40 flex w-72 flex-col border-r border-slate-800/80 bg-[#0b1016] transition-transform duration-200 lg:static lg:translate-x-0",
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        )}
      >
        <div className="border-b border-slate-800/80 px-5 py-5">
          <div className="flex items-center gap-3">
            <img
              src="/favicon.svg"
              alt="GreenAI Bench logo"
              className="h-10 w-10 shrink-0 rounded-xl shadow-lg shadow-emerald-950/50"
            />
            <div>
              <h1 className="text-base font-bold tracking-tight text-white">
                GreenAI Bench
              </h1>
              <p className="text-xs font-medium text-emerald-400">
                SDG 13 · TinyML Study
              </p>
            </div>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-slate-400">
            How much accuracy does reducing numeric precision cost? Comparing FP32, FP16 &amp; INT8 on UCI HAR.
          </p>
        </div>

        <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4">
          {NAV_GROUPS.map((group) => (
            <div key={group.heading}>
              <div className="mb-1.5 px-3 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                {group.heading}
              </div>
              <div className="space-y-1">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const active = activePage === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => {
                        onSelectPage(item.id);
                        onCloseMobile();
                      }}
                      className={cn(
                        "flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-sm font-medium transition-all",
                        active
                          ? "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/35"
                          : "text-slate-300 hover:bg-slate-800/70 hover:text-white"
                      )}
                    >
                      <Icon
                        className={cn(
                          "h-4 w-4 shrink-0",
                          active ? "text-emerald-400" : "text-slate-400"
                        )}
                      />
                      <span>{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className="border-t border-slate-800/80 p-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 text-xs">
            <div className="mb-2 flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-semibold text-slate-300">
                <Cpu className="h-3.5 w-3.5 text-teal-400" />
                FastAPI Runtime
              </span>
              {health?.all_models_ready ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" /> Ready
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-300">
                  <AlertTriangle className="h-3 w-3" /> Offline
                </span>
              )}
            </div>
            <div className="space-y-1 text-slate-400">
              <div className="flex justify-between">
                <span>TFLite Models</span>
                <span className="font-mono text-slate-200">
                  {health ? health.models_loaded.join(" · ") : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Test Samples</span>
                <span className="font-mono text-slate-200">
                  {health?.test_dataset_available
                    ? `${health.test_samples_count.toLocaleString()} local`
                    : "Unavailable"}
                </span>
              </div>
            </div>
          </div>
        </div>
      </aside>
    </>
  );
}
