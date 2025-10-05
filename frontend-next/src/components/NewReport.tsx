import React from "react";
import { Box, Typography, Paper, Chip, Divider } from "@mui/material";

// Mirrors Segment in manodhvani/storage/schema.py. The old shape carried a
// list of per-subchunk confidences; the pipeline now reports one emotion per
// speaker turn, with the timestamps the turn actually covers.
interface Segment {
  speaker: string;
  start: number;
  end: number;
  transcript: string;
  emotion: string;
  confidence: number;
}

// Background sounds from YAMNet, when the dashboard pipeline produced any.
interface BackgroundEvent {
  label: string;
  confidence: number;
  start_time?: number;
}

interface NewReportProps {
  call_sid: string;
  timestamp?: string;
  from_no?: string;
  segments: Segment[];
  events?: BackgroundEvent[];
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
          {events.map((event, i) => (
            <Typography key={i} variant="body2">
              {event.label} ({(event.confidence * 100).toFixed(0)}%)
              {event.start_time !== undefined && ` at ${event.start_time.toFixed(1)}s`}
            </Typography>
          ))}
          <Divider sx={{ my: 2 }} />
        </Box>
      )}

      {segments.map((seg, idx) => (
        <Box key={idx} mb={2}>
          <Typography variant="subtitle2">
            <b>Speaker:</b> {seg.speaker}{" "}
            <Typography component="span" variant="caption" color="text.secondary">
              [{seg.start.toFixed(1)}s - {seg.end.toFixed(1)}s]
            </Typography>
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
            <Chip
              label={`${seg.emotion}: ${(seg.confidence * 100).toFixed(1)}%`}
              size="small"
            />
          </Box>
        </Box>
      ))}
    </Paper>
  );
};

export default NewReport;
