import type { Metadata } from "next";
import Link from "next/link";
import ChatGPTAccount from "@/components/ChatGPTAccount";
import ClaudeAccount from "@/components/ClaudeAccount";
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
          <span className="spacer" />
          <ChatGPTAccount />
          <ClaudeAccount />
        </header>
        <main className="container">{children}</main>
      </body>
    </html>
  );
}
