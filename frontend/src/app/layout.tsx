import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Enterprise Retail Demand Intelligence | Forecasting & Inventory Console",
  description:
    "Multi-store retail demand forecasting, PySpark/Delta Medallion data governance, MLflow model lifecycle, and stochastic inventory simulation platform.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900">{children}</body>
    </html>
  );
}
