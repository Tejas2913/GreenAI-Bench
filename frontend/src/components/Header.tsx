import { cn } from "@/lib/utils";

interface HeaderProps {
  title: string;
  subtitle: string;
  badges?: string[];
  className?: string;
}

export function Header({ title, subtitle, badges = [], className }: HeaderProps) {
  return (
    <div
      className={cn(
        "ga-hero-surface rounded-2xl p-6 shadow-xl shadow-black/25 sm:p-7",
        className
      )}
    >
      {badges.length > 0 && (
        <div className="mb-3 flex flex-wrap gap-2">
          {badges.map((badge) => (
            <span
              key={badge}
              className="inline-flex items-center rounded-full border border-emerald-400/30 bg-emerald-500/10 px-3 py-1 text-xs font-semibold text-emerald-200"
            >
              {badge}
            </span>
          ))}
        </div>
      )}
      <h2 className="text-2xl font-extrabold tracking-tight text-white sm:text-3xl">
        {title}
      </h2>
      <p className="mt-1.5 max-w-3xl text-sm leading-relaxed text-slate-300 sm:text-base">
        {subtitle}
      </p>
    </div>
  );
}
