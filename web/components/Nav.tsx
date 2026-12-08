"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

const TABS = [["/", "Monitor"], ["/models", "Models & metrics"], ["/architecture", "Architecture"]];

export default function Nav() {
  const p = usePathname();
  const [llm, setLlm] = useState<string>("");
  useEffect(() => {
    fetch("/api/health").then(r => r.json()).then(h => setLlm(h.llm ? `Advisor: Claude (${h.model})` : "Advisor: offline mode")).catch(() => setLlm("API offline"));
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
