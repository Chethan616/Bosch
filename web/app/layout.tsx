import "./globals.css";
import type { Metadata } from "next";
import Nav from "@/components/Nav";

export const metadata: Metadata = { title: "LogPulse - Predictive Incident Intelligence" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="supergraphic" />
        <header className="top">
          <div className="top-inner">
            <div className="brand">LogPulse<span>Predictive incident intelligence</span></div>
            <Nav />
          </div>
        </header>
        <main>{children}</main>
      </body>
    </html>
  );
}
