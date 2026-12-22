
import React, { useEffect, useState } from 'react'
import {
  Box, Stack, Typography, CircularProgress, Alert, Chip,
} from '@mui/material'
import { tokens } from './theme.js'
import { api } from './api.js'

import OverviewTab          from './components/OverviewTab.jsx'
import FeatureEngineeringTab from './components/FeatureEngineeringTab.jsx'
import ForecastResultsTab   from './components/ForecastResultsTab.jsx'
import FeatureImportanceTab from './components/FeatureImportanceTab.jsx'
import AboutTab             from './components/AboutTab.jsx'

// ── Navigation items ────────────────────────────────────────────────────────
const NAV_ITEMS = [
  { id: 'overview',    num: '01', label: 'Overview'             },
  { id: 'features',   num: '02', label: 'Feature Engineering'  },
  { id: 'results',    num: '03', label: 'Forecast Results'      },
  { id: 'importance', num: '04', label: 'Feature Importance'    },
  { id: 'about',      num: '05', label: 'About & References'    },
]

// ── Animated signal mark (sidebar brand) ────────────────────────────────────
function SignalMark() {
  return (
    <svg width="34" height="34" viewBox="0 0 34 34" fill="none" className="signal-trace">
      <path
        d="M2 20 L8 20 L11 8 L15 28 L18 14 L21 20 L32 20"
        stroke={tokens.amber}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}

// ── Sidebar ──────────────────────────────────────────────────────────────────
function Sidebar({ active, onSelect, overview }) {
  return (
    <Box
      component="nav"
      sx={{
        width:       264,
        flexShrink:  0,
        bgcolor:     tokens.navy,
        color:       tokens.textOnNavy,
        height:      '100vh',
        position:    'sticky',
        top:         0,
        display:     'flex',
        flexDirection: 'column',
        px: 2.5,
        py: 3,
        overflowY: 'auto',
      }}
    >
      {/* Brand */}
      <Stack direction="row" spacing={1.25} alignItems="center" sx={{ mb: 0.5 }}>
        <SignalMark />
        <Box>
          <Typography variant="subtitle2" className="mono"
            sx={{ letterSpacing: 1.5, lineHeight: 1.1, color: tokens.textOnNavy }}>
            LOAD/FORECAST
          </Typography>
          <Typography variant="caption" sx={{ color: tokens.textOnNavyDim }}>
            MSc Dissertation · COM7040M
          </Typography>
        </Box>
      </Stack>

      {/* Navigation links */}
      <Box sx={{ mt: 4, display: 'flex', flexDirection: 'column', gap: 0.5 }}>
        {NAV_ITEMS.map((item) => {
          const isActive = active === item.id
          return (
            <Box
              key={item.id}
              className="nav-item"
              role="button"
              tabIndex={0}
              onClick={() => onSelect(item.id)}
              onKeyDown={(e) => { if (e.key === 'Enter') onSelect(item.id) }}
              sx={{
                cursor:       'pointer',
                borderRadius: 2,
                px:           1.5,
                py:           1.1,
                display:      'flex',
                alignItems:   'center',
                gap:          1.25,
                bgcolor:      isActive ? tokens.navyRaised : 'transparent',
                borderLeft:   isActive
                  ? `3px solid ${tokens.amber}`
                  : '3px solid transparent',
                '&:hover': { bgcolor: tokens.navyRaised },
              }}
            >
              <Typography
                className="mono"
                variant="caption"
                sx={{ color: isActive ? tokens.amber : tokens.textOnNavyDim, minWidth: 20 }}
              >
                {item.num}
              </Typography>
              <Typography
                variant="body2"
                sx={{
                  fontWeight: isActive ? 600 : 500,
                  color:      isActive ? tokens.textOnNavy : tokens.textOnNavyDim,
                }}
              >
                {item.label}
              </Typography>
            </Box>
          )
        })}
      </Box>

      {/* Dataset info at bottom */}
      <Box sx={{ mt: 'auto', pt: 3, borderTop: `1px solid #1E2A47` }}>
        <Typography variant="caption" sx={{ color: tokens.textOnNavyDim, display: 'block', mb: 0.75 }}>
          Dataset
        </Typography>
        <Typography variant="body2" sx={{ color: tokens.textOnNavy, fontSize: 12.5, lineHeight: 1.45 }}>
          Spain Energy Consumption, Generation, Prices &amp; Weather (Kaggle, 2019)
        </Typography>
        {overview && (
          <Stack spacing={0.6} sx={{ mt: 1.5 }}>
            <Chip
              size="small"
              label={`${overview.n_rows.toLocaleString()} hourly rows`}
              sx={{
                bgcolor: tokens.amberDim, color: tokens.amber,
                border: `1px solid ${tokens.amber}55`, fontSize: 11,
              }}
            />
            <Chip
              size="small"
              label={`${overview.n_baseline_features} → ${overview.n_enriched_features} features`}
              sx={{
                bgcolor: tokens.cyanDim, color: tokens.cyan,
                border: `1px solid ${tokens.cyan}44`, fontSize: 11,
              }}
            />
          </Stack>
        )}
      </Box>
    </Box>
  )
}

// ── App ──────────────────────────────────────────────────────────────────────
export default function App() {
  const [active,  setActive]  = useState('overview')
  const [data,    setData]    = useState(null)
  const [error,   setError]   = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api.dashboard()
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  return (
    <Box sx={{ display: 'flex', minHeight: '100vh' }}>
      <Sidebar active={active} onSelect={setActive} overview={data?.overview} />

      <Box
        component="main"
        sx={{
          flexGrow: 1,
          p:        { xs: 2.5, md: 5 },
          maxWidth: 1200,
          mx:       'auto',
          width:    '100%',
        }}
      >
        {/* Loading state */}
        {loading && (
          <Stack alignItems="center" justifyContent="center"
            sx={{ height: '60vh' }} spacing={2}>
            <CircularProgress sx={{ color: tokens.amber }} />
            <Typography variant="body2" color="text.secondary">
              Loading pipeline results…
            </Typography>
          </Stack>
        )}

        {/* Error state */}
        {error && (
          <Alert severity="error" sx={{ mb: 3 }}>
            <strong>Could not reach the API — {error}</strong>
            <br />
            Make sure the FastAPI backend is running:
            <code style={{ marginLeft: 6 }}>
              cd backend &amp;&amp; uvicorn main:app --reload
            </code>
            <br />
            Also ensure <code>pipeline.py</code> has been run at least once to generate{' '}
            <code>artifacts/results.json</code>.
          </Alert>
        )}

        {/* Main content */}
        {!loading && !error && data && (
          <Box key={active} className="tab-panel-enter">
            {active === 'overview' && (
              <OverviewTab overview={data.overview} />
            )}
            {active === 'features' && (
              <FeatureEngineeringTab
                groups={data.feature_engineering}
                overview={data.overview}
              />
            )}
            {active === 'results' && (
              <ForecastResultsTab
                results={data.results}
                improvement={data.improvement_summary}
                chart={data.forecast_chart}
              />
            )}
            {active === 'importance' && (
              <FeatureImportanceTab importance={data.shap_importance} />
            )}
            {active === 'about' && (
              <AboutTab references={data.references} />
            )}
          </Box>
        )}
      </Box>
    </Box>
  )
}
