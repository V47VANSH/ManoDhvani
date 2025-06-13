"use client";
import React, { useEffect, useState } from "react";
import Link from "next/link";
import ReportSummaryCard from "../../components/ReportSummaryCard";

export default function HistoryPage() {
  const [reports, setReports] = useState<any[]>([]);

  useEffect(() => {
    fetch("http://localhost:8000/api/call-reports")
      .then((res) => res.json())
      .then((data) => setReports(data.reports))
      .catch(console.error);
  }, []);

  return (
    <main>
      <h1>All Call Reports</h1>
      <div style={{ display: "grid", gap: 16 }}>
        {reports.map((r) => (
          <Link key={r.call_sid} href={`/report/${encodeURIComponent(r.call_sid)}`}>
            <ReportSummaryCard report={r} />
          </Link>
        ))}
      </div>
    </main>
  );
}