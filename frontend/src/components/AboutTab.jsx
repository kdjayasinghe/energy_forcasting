
import React from 'react'
import {
  Box, Typography, Paper, Stack, Divider,
} from '@mui/material'
import { tokens } from '../theme.js'

export default function AboutTab({ references }) {
  return (
    <Box>
      {/* Section header */}
      <Typography variant="overline" sx={{ color: tokens.cyan, letterSpacing: 1.5 }}>
        About &amp; References
      </Typography>
      <Typography variant="h4" sx={{ mt: 0.5, mb: 1 }}>
        Project context
      </Typography>
      <Typography variant="body1" color="text.secondary" sx={{ maxWidth: 780, mb: 3, lineHeight: 1.75 }}>
        This dashboard is the practical implementation component of the MSc Computer Science
        dissertation submitted to York St.John University London Campus. It demonstrates the full
        research pipeline — from raw data cleaning to feature engineering, model training,
        and SHAP-based explainability — in an interactive, reproducible web application.
      </Typography>

    
      <Paper sx={{ p: 3, mb: 3 }}>
        <Typography variant="subtitle2" sx={{ mb: 1.5 }}>Project metadata</Typography>
        <Stack spacing={0.85}>
          <Row
            label="Project title"
            value="The Impact of Novel Time-Series Feature Engineering on the Prediction of 
            National-Level Energy Consumption: A Case Study of the Spanish Electricity Grid"
          />
          <Row label="Module"     value="COM7040M — MSc Dissertation" />
          <Row label="Supervisor" value="Dr.Kamran Ali" />
          <Row label="University" value="York St.John University London Campus" />
          <Row label="Dataset"
            value="Spain Energy Consumption, Generation, Prices and Weather (Kaggle, 2019) —
              hourly smart meter data, 2015–2018, 35,062 rows after cleaning" />
        </Stack>
      </Paper>

      {/* Technology stack */}
      <Paper sx={{ p: 3, mb: 3 }}>
        <Typography variant="subtitle2" sx={{ mb: 1.5 }}>Technology stack</Typography>
        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={3}>
          <Box sx={{ flex: 1 }}>
            <Typography variant="body2" sx={{ fontWeight: 600, mb: 0.75, color: tokens.textSecondary }}>
              Frontend
            </Typography>
            <Stack spacing={0.5}>
              <BulletRow text="React 18 (Vite build)" />
              <BulletRow text="Material UI (MUI) v5 — component library" />
              <BulletRow text="Recharts — interactive charting" />
              <BulletRow text="index.css — separated global stylesheet" />
              <BulletRow text="One component per .jsx file" />
            </Stack>
          </Box>
          <Box sx={{ flex: 1 }}>
            <Typography variant="body2" sx={{ fontWeight: 600, mb: 0.75, color: tokens.textSecondary }}>
              Backend
            </Typography>
            <Stack spacing={0.5}>
              <BulletRow text="Python 3.11 + FastAPI" />
              <BulletRow text="pandas, numpy — data processing" />
              <BulletRow text="scikit-learn — preprocessing, Linear Regression" />
              <BulletRow text="XGBoost " />
              <BulletRow text="LightGBM " />
              <BulletRow text="SHAP — feature attribution " />
            </Stack>
          </Box>
        </Stack>
      </Paper>

      {/* How to run */}
      <Paper sx={{ p: 3, mb: 3, bgcolor: tokens.cyanDim, border: `1px solid ${tokens.cyan}33` }}>
        <Typography variant="subtitle2" sx={{ mb: 1.5 }}>How to run this application</Typography>
        <Typography variant="body2" sx={{ lineHeight: 1.75, mb: 1 }}>
          <strong>Step 1 — Backend:</strong>
        </Typography>
        <Box
          component="pre"
          sx={{
            fontFamily: 'JetBrains Mono, monospace',
            fontSize: '0.78rem',
            background: tokens.navy,
            color: '#A5F3A0',
            borderRadius: 2,
            p: 1.5,
            overflowX: 'auto',
            mb: 1.5,
          }}
        >
{`cd backend
python3 -m venv venv
source venv/bin/activate          # Windows: venv\\Scripts\\activate
pip install -r requirements.txt

# Run the offline ML pipeline once to generate artifacts/results.json
python pipeline.py

# Start the API server
uvicorn main:app --reload --port 8000`}
        </Box>
        <Typography variant="body2" sx={{ lineHeight: 1.75, mb: 1 }}>
          <strong>Step 2 — Frontend:</strong>
        </Typography>
        <Box
          component="pre"
          sx={{
            fontFamily: 'JetBrains Mono, monospace',
            fontSize: '0.78rem',
            background: tokens.navy,
            color: '#A5F3A0',
            borderRadius: 2,
            p: 1.5,
            overflowX: 'auto',
          }}
        >
{`cd frontend
npm install
npm run dev
# Open http://localhost:5173`}
        </Box>
      </Paper>

      
      <Typography variant="subtitle1" sx={{ fontWeight: 600, mb: 1.5 }}>
        Reference list — Harvard style (2015–2025)
      </Typography>
      <Paper sx={{ p: 3 }}>
        <Typography variant="body2" color="text.secondary" sx={{ mb: 2, lineHeight: 1.65 }}>
          All sources listed below are published between 2015 and 2025 and formatted using
          the Harvard referencing style as required by York St.John University London Campus.
          In-text citations throughout the application follow the format (Author, Year).
        </Typography>
        <Stack divider={<Divider />} spacing={0}>
          {references.map((r, i) => (
            <Box key={i} className="reference-item">
              <Typography variant="body2" sx={{ lineHeight: 1.7 }}>
                {r.citation}
              </Typography>
            </Box>
          ))}
        </Stack>
      </Paper>
    </Box>
  )
}

function Row({ label, value }) {
  return (
    <Box sx={{ display: 'flex', gap: 2 }}>
      <Typography
        variant="body2"
        color="text.secondary"
        sx={{ minWidth: 130, flexShrink: 0 }}
      >
        {label}
      </Typography>
      <Typography variant="body2" sx={{ fontWeight: 500, lineHeight: 1.6 }}>
        {value}
      </Typography>
    </Box>
  )
}

function BulletRow({ text }) {
  return (
    <Box sx={{ display: 'flex', alignItems: 'flex-start', gap: 1 }}>
      <Typography variant="body2" sx={{ color: tokens.amber, mt: 0.1, lineHeight: 1.5 }}>
        ›
      </Typography>
      <Typography variant="body2" color="text.secondary" sx={{ lineHeight: 1.6 }}>
        {text}
      </Typography>
    </Box>
  )
}
