import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Customer Support Agent",
  description: "Customer support AI agent with chat, voice, RAG grounding and tool orchestration",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
