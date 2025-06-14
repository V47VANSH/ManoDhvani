"use client";

import React from "react";
import Image from "next/image";
import {
  Box,
  Typography,
  Paper,
  Button,
  Divider,
  Chip,
  Avatar,
  Grid,
} from "@mui/material";
import { BarChart } from "@mui/x-charts/BarChart";
import PictureAsPdfIcon from "@mui/icons-material/PictureAsPdf";
import AudioFileIcon from "@mui/icons-material/AudioFile";
import ImageIcon from "@mui/icons-material/Image";
import jsPDF from "jspdf";
import autoTable from "jspdf-autotable";

// Props interface
interface EmergencyCallReportProps {
  call_sid: string;
  timestamp: string;
  name: string;
  transcript: string;
  majorEmotion: string;
  emotionProbs: Record<string, number>;
  confidence: number;
  category: string;
  urgency: string;
  status: string;
  audioUrl: string;
  waveformUrl: string;
  spectrogramUrl: string;
  attendedBy?: string | null;
}

const emotionColors: Record<string, string> = {
  Angry: "#d32f2f",
  Disgust: "#388e3c",
  Fear: "#1976d2",
  Happy: "#ffd600",
  Neutral: "#90a4ae",
  Sad: "#7b1fa2",
  Surprise: "#ff9800",
  Calm: "#00897b",
};

const EmergencyCallReport: React.FC<EmergencyCallReportProps> = ({
  call_sid,
  timestamp,
  name,
  transcript,
  majorEmotion,
  emotionProbs,
  confidence,
  category,
  urgency,
  status,
  audioUrl,
  waveformUrl,
  spectrogramUrl,
  attendedBy,
}) => {
  // Prepare bar chart data
  const audioSrc = "data:audio/wav;base64," + audioUrl;
  const waveformImgSrc = "data:image/png;base64," + waveformUrl;
  const spectrogramImgSrc = "data:image/png;base64," + spectrogramUrl;
  const emotionNames = Object.keys(emotionProbs);
  const emotionValues = emotionNames.map((e) =>
    Number((emotionProbs[e] * 100).toFixed(2))
  
  );

  // Download PDF logic
  const handleDownloadPDF = () => {
    const doc = new jsPDF();
    doc.setFontSize(18);
    doc.text("Emergency Call Report", 14, 18);
    doc.setFontSize(12);
    autoTable(doc, {
      margin: { top: 28 },
      body: [
        ["Call ID", call_sid],
        ["Timestamp", timestamp],
        ["Caller Name", name],
        ["Category", category],
        ["Urgency", urgency],
        ["Status", status],
        ["Major Emotion", majorEmotion],
        ["Emotion Confidence", `${(confidence * 100).toFixed(2)}%`],
        ["Attended By", attendedBy ? attendedBy : "N/A"],
      ],
      theme: "grid",
      styles: { cellPadding: 2 },
    });
    doc.text("Transcript:", 14, doc.lastAutoTable.finalY + 8);
    doc.setFont("helvetica", "normal");
    doc.text(transcript, 14, doc.lastAutoTable.finalY + 16, { maxWidth: 182 });
    doc.save(`${call_sid}_report.pdf`);
  };

  return (
    <Paper elevation={4} sx={{ p: 4, borderRadius: 4, background: "#fafcff" }}>
      <Box display="flex" alignItems="center" gap={2} mb={2}>
        <Avatar sx={{ bgcolor: "#1976d2" }}>
          <AudioFileIcon />
        </Avatar>
        <Typography variant="h5" fontWeight={700}>
          Emergency Call Report
        </Typography>
        {category && (
          <Chip
            label={category.toUpperCase()}
            color="error"
            variant="filled"
            sx={{ ml: 2, fontWeight: 600 }}
          />
        )}
        {urgency && (
          <Chip
            label={urgency.toUpperCase()}
            color={urgency === "urgent" ? "error" : "warning"}
            variant="outlined"
            sx={{ fontWeight: 600 }}
          />
        )}
        {status && <Chip label={status.toUpperCase()} sx={{ fontWeight: 600 }} />}
      </Box>

      <Divider sx={{ mb: 2 }} />

      <Grid container spacing={2}>
        <Grid item xs={12} md={6}>
          <Box mb={2}>
            <Typography variant="subtitle1" color="text.secondary">
              Call Details
            </Typography>
            <Box mt={1}>
              {call_sid && (
                <Typography>
                  <b>Call ID:</b> {call_sid}
                </Typography>
              )}
              {timestamp && (
                <Typography>
                  <b>Time:</b> {timestamp}
                </Typography>
              )}
              {name && (
                <Typography>
                  <b>Caller:</b> {name}
                </Typography>
              )}
              <Typography>
                <b>Attended By:</b> {attendedBy || "N/A"}
              </Typography>
            </Box>
          </Box>

          {(audioSrc || waveformImgSrc || spectrogramImgSrc) && (
            <Box mb={2}>
              <Typography variant="subtitle1" color="text.secondary">
                Audio and Visuals
              </Typography>
              <Box display="flex" flexDirection="column" gap={1} mt={1}>
                {audioSrc && audioSrc !== "N/A" && (
                  <audio controls src={audioSrc} style={{ width: "100%" }}>
                    Your browser does not support the audio element.
                  </audio>
                )}
                <Box display="flex" gap={2} alignItems="center">
                  {/* Waveform */}
                  {typeof waveformUrl === "string" &&
                   waveformUrl !== "N/A" &&
                   ((waveformUrl.startsWith("http") ||
                     waveformUrl.startsWith("/") ||
                     waveformUrl.startsWith("data:"))) && (
                    <Box>
                      <ImageIcon sx={{ verticalAlign: "middle", mr: 1 }} />
                      {waveformUrl.startsWith("data:") ? (
                        <Image
                          src={waveformUrl}
                          alt="Waveform"
                          width={180}
                          height={90}
                          unoptimized
                          style={{
                            display: "block",
                            marginTop: 4,
                            borderRadius: 4,
                            border: "1px solid #ddd",
                          }}
                        />
                      ) : (
                        <Image
                          src={waveformUrl}
                          alt="Waveform"
                          width={180}
                          height={90}
                          unoptimized
                          style={{
                            display: "block",
                            marginTop: 4,
                            borderRadius: 4,
                            border: "1px solid #ddd",
                          }}
                        />
                      )}
                    </Box>
                  )}

                  {/* Spectrogram */}
                  {typeof spectrogramUrl === "string" &&
                   spectrogramUrl !== "N/A" &&
                   ((spectrogramUrl.startsWith("http") ||
                     spectrogramUrl.startsWith("/") ||
                     spectrogramUrl.startsWith("data:"))) && (
                    <Box>
                      <ImageIcon sx={{ verticalAlign: "middle", mr: 1 }} />
                      {spectrogramUrl.startsWith("data:") ? (
                        <Image
                          src={spectrogramUrl}
                          alt="Spectrogram"
                          width={180}
                          height={90}
                          unoptimized
                          style={{
                            display: "block",
                            marginTop: 4,
                            borderRadius: 4,
                            border: "1px solid #ddd",
                          }}
                        />
                      ) : (
                        <Image
                          src={spectrogramUrl}
                          alt="Spectrogram"
                          width={180}
                          height={90}
                          unoptimized
                          style={{
                            display: "block",
                            marginTop: 4,
                            borderRadius: 4,
                            border: "1px solid #ddd",
                          }}
                        />
                      )}
                    </Box>
                  )}
                </Box>
              </Box>
            </Box>
          )}
        </Grid>

        {emotionProbs && Object.keys(emotionProbs).length > 0 && (
          <Grid item xs={12} md={6}>
            <Box mb={2}>
              <Typography variant="subtitle1" color="text.secondary">
                Emotion Probabilities
              </Typography>
              <Box mt={1} sx={{ height: 260 }}>
                <BarChart
                  xAxis={[
                    {
                      id: "emotions",
                      data: emotionNames,
                      scaleType: "band",
                      label: "Emotion",
                    },
                  ]}
                  series={[
                    {
                      data: emotionValues,
                      label: "Probability (%)",
                      color: "#1976d2",
                    },
                  ]}
                  yAxis={[
                    {
                      label: "Probability (%)",
                      min: 0,
                      max: 100,
                    },
                  ]}
                  width={360}
                  height={220}
                  margin={{ left: 40, right: 10, top: 24, bottom: 40 }}
                  sx={{ background: "#fff", borderRadius: 2 }}
                />
              </Box>
              <Box display="flex" flexWrap="wrap" gap={1} mt={1}>
                {emotionNames.map((emotion) => (
                  <Chip
                    key={emotion}
                    label={`${emotion}: ${(emotionProbs[emotion] * 100).toFixed(1)}%`}
                    style={{
                      background: emotionColors[emotion] || "#90caf9",
                      color: "#fff",
                    }}
                    size="small"
                  />
                ))}
              </Box>
              {majorEmotion && (
                <Typography mt={1}>
                  <b>Major emotion:</b> {majorEmotion}
                  {confidence && ` (${(confidence * 100).toFixed(2)}% confidence)`}
                </Typography>
              )}
            </Box>
          </Grid>
        )}
      </Grid>

      {transcript && (
        <>
          <Divider sx={{ mt: 2, mb: 2 }} />
          <Box mb={2}>
            <Typography variant="subtitle1" color="text.secondary">
              Call Transcript
            </Typography>
            <Paper
              elevation={0}
              sx={{
                background: "#f5f5f5",
                borderRadius: 2,
                p: 2,
                mt: 1,
                whiteSpace: "pre-line",
                fontFamily: "monospace",
                fontSize: 15,
                color: "#333",
              }}
            >
              {transcript}
            </Paper>
          </Box>
        </>
      )}

      <Box textAlign="right" mt={2}>
        <Button
          variant="contained"
          color="primary"
          size="large"
          startIcon={<PictureAsPdfIcon />}
          onClick={handleDownloadPDF}
        >
          Download Report as PDF
        </Button>
      </Box>
    </Paper>
  );
};

export default EmergencyCallReport;