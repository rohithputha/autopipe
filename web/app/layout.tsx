import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "AutoPipe",
  description: "Turn a plain-English multimodal task plus sample data into a tested pipeline.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="topbar">
          <Link href="/">AutoPipe</Link>
          <span className="sub">task + sample data → tested pipeline</span>
        </header>
        <main className="container">{children}</main>
      </body>
    </html>
  );
}
