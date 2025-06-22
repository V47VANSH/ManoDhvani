import React from "react";
import EmergencyCallReport from "@/components/Emergency_report";

interface Params {
  params: { sid: string };
}

export default async function ReportPage(props: Params) {
  // await props to access params per Next.js dynamic-async requirement
  const { params } = await props;
  const sid = decodeURIComponent(params.sid);
  // fallback if env var is undefined – force IPv4 localhost
  const baseUrl =
    process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";
  const res = await fetch(
    `${baseUrl}/api/call-reports/${sid}/full`,
    { cache: "no-store" }
  );
  if (!res.ok) throw new Error("Report not found");
  const report = await res.json();

  return (
    <main>
      <EmergencyCallReport
        call_sid={report.call_sid}
        timestamp={report.timestamp}
        name={report.name}
        transcript={report.transcript}
        majorEmotion={report["Major emotion"] || report.emotion}
        emotionProbs={report.emotion_probs}
        confidence={report.confidence}
        category={report.category}
        urgency={report.urgency}
        status={report.status}
        audioUrl={report.audioUrl}
        waveformUrl={report.waveformUrl}
        spectrogramUrl={report.spectrogramUrl}
        attendedBy={report.attended_by}
      />
    </main>
  );
}