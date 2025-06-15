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
  const getUrgencyColor = (urgency: string) => {
    switch (urgency.toLowerCase()) {
      case 'high': return '#ef4444';
      case 'medium': return '#f59e0b';
      case 'low': return '#10b981';
      default: return '#6b7280';
    }
  };

  const getStatusColor = (status: string) => {
    switch (status.toLowerCase()) {
      case 'resolved': return '#10b981';
      case 'in progress': return '#3b82f6';
      case 'pending': return '#f59e0b';
      default: return '#6b7280';
    }
  };

  return (
    <div
      style={{
        border: "1px solid #e5e7eb",
        borderRadius: 12,
        padding: 20,
        width: 320,
        background: "linear-gradient(135deg, #ffffff 0%, #f9fafb 100%)",
        boxShadow: "0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06)",
        transition: "all 0.3s ease",
        cursor: "pointer",
        fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
      }}
      onMouseEnter={(e) => {
        e.currentTarget.style.transform = "translateY(-2px)";
        e.currentTarget.style.boxShadow = "0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05)";
      }}
      onMouseLeave={(e) => {
        e.currentTarget.style.transform = "translateY(0)";
        e.currentTarget.style.boxShadow = "0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06)";
      }}
    >
      <div style={{ marginBottom: 16, borderBottom: "1px solid #e5e7eb", paddingBottom: 12 }}>
        <p style={{ margin: 0, fontSize: 14, color: "#6b7280", fontWeight: 500 }}>
          <strong>Call ID:</strong> 
          <span style={{ color: "#374151", marginLeft: 8, fontFamily: "monospace" }}>
            {report.call_sid}
          </span>
        </p>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <p style={{ margin: 0, fontSize: 16, fontWeight: 600, color: "#111827" }}>
          {report.name}
        </p>
        
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <span style={{
            backgroundColor: getUrgencyColor(report.urgency),
            color: "white",
            padding: "4px 8px",
            borderRadius: 6,
            fontSize: 12,
            fontWeight: 600,
            textTransform: "uppercase"
          }}>
            {report.urgency}
          </span>
          
          <span style={{
            backgroundColor: getStatusColor(report.status),
            color: "white",
            padding: "4px 8px",
            borderRadius: 6,
            fontSize: 12,
            fontWeight: 600
          }}>
            {report.status}
          </span>
        </div>

        <p style={{ margin: 0, fontSize: 14, color: "#4b5563" }}>
          <strong>Category:</strong> 
          <span style={{ marginLeft: 8, color: "#6b7280" }}>{report.category}</span>
        </p>
        
        <p style={{ margin: 0, fontSize: 13, color: "#9ca3af", fontStyle: "italic" }}>
          {new Date(report.timestamp).toLocaleString()}
        </p>
      </div>
    </div>
  );
}