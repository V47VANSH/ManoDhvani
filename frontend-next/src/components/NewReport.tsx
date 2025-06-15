import React from "react";
import { Box, Typography, Paper, Chip, Divider } from "@mui/material";

interface Segment {
  speaker: string;
  transcript: string;
  confidences: { emotion: string; confidence: number }[];
}

interface NewReportProps {
  call_sid: string;
  timestamp?: string;
  from_no?: string;
  segments: Segment[];
  events?: any[];
}

const NewReport: React.FC<NewReportProps> = ({
  call_sid,
  timestamp,
  from_no,
  segments,
  events,
}) => {
  return (
    <Paper elevation={3} sx={{ p: 3, borderRadius: 2 }}>
      <Typography variant="h6" gutterBottom>
        Multi-Speaker Call Analysis
      </Typography>
      <Typography><b>Call ID:</b> {call_sid}</Typography>
      {timestamp && <Typography><b>Time:</b> {timestamp}</Typography>}
      {from_no && <Typography><b>From:</b> {from_no}</Typography>}

      <Divider sx={{ my: 2 }} />

      {events && events.length > 0 && (
        <Box mb={2}>
          <Typography variant="subtitle1">Detected Events</Typography>
          {events.map((ev, i) => (
            <Typography key={i} variant="body2">
              {JSON.stringify(ev)}
            </Typography>
          ))}
          <Divider sx={{ my: 2 }} />
        </Box>
      )}

      {segments.map((seg, idx) => (
        <Box key={idx} mb={2}>
          <Typography variant="subtitle2">
            <b>Speaker:</b> {seg.speaker}
          </Typography>
          <Paper elevation={1} sx={{ p: 1, my: 1 }}>
            <Typography
              sx={{
                whiteSpace: "pre-line",
                fontFamily: "monospace",
                fontSize: 14,
              }}
            >
              {seg.transcript}
            </Typography>
          </Paper>
          <Box display="flex" gap={1} flexWrap="wrap">
            {seg.confidences.map((c, i) => (
              <Chip
                key={i}
                label={`${c.emotion}: ${(c.confidence * 100).toFixed(1)}%`}
                size="small"
              />
            ))}
          </Box>
        </Box>
      ))}
    </Paper>
  );
};

export default NewReport;
