import React from "react";

interface Props {
  report: {
    call_sid: string;
    name: string;
    urgency: string;
    category: string;
    status: string;
    timestamp: string;
  };
}

export default function ReportSummaryCard({ report }: Props) {
  return (
    <div
      style={{
        border: "1px solid #ccc",
        borderRadius: 4,
        padding: 16,
        width: 300,
        background: "#fafafa",
      }}
    >
      <p><strong>Call ID:</strong> {report.call_sid}</p>
      <p><strong>Name:</strong> {report.name}</p>
      <p><strong>Urgency:</strong> {report.urgency}</p>
      <p><strong>Category:</strong> {report.category}</p>
      <p><strong>Status:</strong> {report.status}</p>
      <p><strong>Time:</strong> {new Date(report.timestamp).toLocaleString()}</p>
    </div>
  );
}