"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";

import ReportSummaryCard from "@/components/ReportSummaryCard";
import { api, type ReportSummary } from "@/services/api";

export default function HistoryPage() {
  const [reports, setReports] = useState<ReportSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    // Triaged rather than raw chronological: unattended and most urgent first,
    // which is the order a dispatcher works the queue in.
    api
      .listTriaged()
      .then(setReports)
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  return (
    <main>
      <h1>All Call Reports</h1>

      {loading && <p>Loading reports...</p>}
      {error && <p role="alert">Could not load reports: {error}</p>}
      {!loading && !error && reports.length === 0 && <p>No reports yet.</p>}

      <div style={{ display: "grid", gap: 16 }}>
        {reports.map((report) => (
          <Link
            key={report.call_sid}
            href={`/report/${encodeURIComponent(report.call_sid)}`}
          >
            <ReportSummaryCard report={report} />
          </Link>
        ))}
      </div>
    </main>
  );
}
