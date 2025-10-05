import React from "react";

import EmergencyCallReport from "@/components/Emergency_report";
import { api } from "@/services/api";

interface Params {
  params: Promise<{ sid: string }>;
}

export default async function ReportPage({ params }: Params) {
  const { sid } = await params;
  const report = await api.getReport(decodeURIComponent(sid));

  return (
    <main>
      <EmergencyCallReport
        call_sid={report.call_sid}
        timestamp={report.timestamp}
        name={report.name}
        transcript={report.transcript}
        majorEmotion={report.emotion}
        emotionProbs={report.emotion_probs}
        confidence={report.emotion_confidence}
        category={report.category}
        urgency={report.urgency}
        status={report.status}
        audioUrl={report.media?.audio ?? null}
        waveformUrl={report.media?.waveform ?? null}
        spectrogramUrl={report.media?.spectrogram ?? null}
        attendedBy={report.attended_by}
        segments={report.segments}
        summary={report.summary}
        warnings={report.warnings}
      />
    </main>
  );
}
