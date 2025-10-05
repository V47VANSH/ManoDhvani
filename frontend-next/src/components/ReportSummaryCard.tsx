import React from "react";

import type { ReportSummary } from "@/services/api";

interface Props {
  report: ReportSummary;
}

// Keys must match URGENCIES in manodhvani/pipeline/classification.py. The old
// map keyed off "high"/"medium"/"low" and so never matched "critical",
// "moderate" or "non_emergency".
const URGENCY_COLORS: Record<string, string> = {
  critical: "#dc2626",
  high: "#ef4444",
  moderate: "#f59e0b",
  low: "#10b981",
  non_emergency: "#6b7280",
};

// Matches STATUS_PENDING / STATUS_ATTENDED in manodhvani/storage/schema.py.
const STATUS_COLORS: Record<string, string> = {
  pending: "#f59e0b",
  attended: "#10b981",
};

function humanise(value: string | null | undefined): string {
  if (!value) return "Unknown";
  const spaced = value.replace(/_/g, " ");
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

export default function ReportSummaryCard({ report }: Props) {
  const getUrgencyColor = (urgency: string | null | undefined) =>
    URGENCY_COLORS[(urgency ?? "").toLowerCase()] ?? "#6b7280";

  const getStatusColor = (status: string | null | undefined) =>
    STATUS_COLORS[(status ?? "").toLowerCase()] ?? "#6b7280";  return (
    <div
      style={{
        border: "1px solid #e5e7eb",
        borderRadius: 24,
        padding: 32,
        width: "80%",
        maxWidth: "1200px",
        minHeight: 200,
        background: "linear-gradient(135deg, #ffffff 0%, #f8fafc 50%, #f1f5f9 100%)",
        boxShadow: "0 25px 50px -12px rgba(0, 0, 0, 0.1), 0 0 0 1px rgba(255, 255, 255, 0.1)",
        transition: "all 0.4s cubic-bezier(0.4, 0, 0.2, 1)",
        cursor: "pointer",
        fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        position: "relative",
        overflow: "hidden",
      }}      onMouseEnter={(e) => {
        e.currentTarget.style.transform = "translateY(-8px) scale(1.03)";
        e.currentTarget.style.boxShadow = "0 35px 60px -12px rgba(0, 0, 0, 0.3), 0 0 0 1px rgba(255, 255, 255, 0.2)";
        e.currentTarget.style.filter = "brightness(1.1)";
      }}
      onMouseLeave={(e) => {
        e.currentTarget.style.transform = "translateY(0) scale(1)";
        e.currentTarget.style.boxShadow = "0 25px 50px -12px rgba(0, 0, 0, 0.1), 0 0 0 1px rgba(255, 255, 255, 0.1)";
        e.currentTarget.style.filter = "brightness(1)";
      }}
    >
      <div style={{ 
        position: "relative", 
        zIndex: 1,
        background: "rgba(255, 255, 255, 0.95)",
        borderRadius: 16,
        padding: 24,
        backdropFilter: "blur(10px)",
        boxShadow: "inset 0 1px 0 rgba(255, 255, 255, 0.1)"
      }}>
        <div style={{ 
          marginBottom: 20, 
          borderBottom: "2px solid rgba(255, 255, 255, 0.3)", 
          paddingBottom: 16 
        }}>
          <p style={{ 
            margin: 0, 
            fontSize: 15, 
            color: "#1f2937", 
            fontWeight: 600,
            letterSpacing: "0.5px"
          }}>
            <strong style={{ color: "#4f46e5" }}>Call ID:</strong> 
            <span style={{ 
              color: "#6366f1", 
              marginLeft: 12, 
              fontFamily: "JetBrains Mono, Monaco, monospace",
              backgroundColor: "rgba(99, 102, 241, 0.1)",
              padding: "4px 8px",
              borderRadius: 6,
              fontSize: 13
            }}>
              {report.call_sid}
            </span>
          </p>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <p style={{ 
            margin: 0, 
            fontSize: 20, 
            fontWeight: 700, 
            color: "#111827",
            textShadow: "0 1px 2px rgba(0,0,0,0.1)"
          }}>
            {report.name}
          </p>
          
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "center" }}>
            <span style={{
              backgroundColor: getUrgencyColor(report.urgency),
              color: "white",
              padding: "8px 16px",
              borderRadius: 12,
              fontSize: 13,
              fontWeight: 700,
              textTransform: "uppercase",
              letterSpacing: "0.5px",
              boxShadow: `0 4px 12px ${getUrgencyColor(report.urgency)}40`,
              border: "2px solid rgba(255,255,255,0.2)"
            }}>
              {humanise(report.urgency)}
            </span>
            
            <span style={{
              backgroundColor: getStatusColor(report.status),
              color: "white",
              padding: "8px 16px",
              borderRadius: 12,
              fontSize: 13,
              fontWeight: 700,
              boxShadow: `0 4px 12px ${getStatusColor(report.status)}40`,
              border: "2px solid rgba(255,255,255,0.2)"
            }}>
              {humanise(report.status)}
            </span>
          </div>

          <p style={{ 
            margin: 0, 
            fontSize: 16, 
            color: "#374151",
            fontWeight: 500
          }}>
            <strong style={{ color: "#1f2937" }}>Category:</strong> 
            <span style={{ 
              marginLeft: 12, 
              color: "#6366f1",
              fontWeight: 600
            }}>
              {humanise(report.category)}
            </span>
          </p>
          
          <p style={{ 
            margin: 0, 
            fontSize: 14, 
            color: "#6b7280", 
            fontStyle: "italic",
            fontWeight: 500,
            opacity: 0.8
          }}>
            📅 {report.timestamp ? new Date(report.timestamp).toLocaleString() : "Unknown time"}
          </p>        </div>
      </div>
    </div>
  );
}