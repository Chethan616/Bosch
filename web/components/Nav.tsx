"use client";
import { get } from "../lib/api";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

const TABS = [["/", "Monitor"], ["/models", "Models & metrics"], ["/architecture", "Architecture"]];

export default function Nav() {
  const p = usePathname();
  const [llm, setLlm] = useState<string>("");
  useEffect(() => {
    get<{ llm: boolean; model?: string; static?: boolean }>("/health")
      .then(h => setLlm(h.static ? "Static demo · Advisor: offline mode" : h.llm ? `Advisor: Claude (${h.model})` : "Advisor: offline mode"))
      .catch(() => setLlm("API offline"));
  }, []);
  return (
    <>
      <nav className="tabs">
        {TABS.map(([href, label]) => <Link key={href} href={href} className={p === href ? "active" : ""}>{label}</Link>)}
      </nav>
      <div className="status-pill">{llm}</div>
    </>
  );
}
