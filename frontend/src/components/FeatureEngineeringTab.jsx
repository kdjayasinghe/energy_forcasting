
import React from 'react'
import { Box, Typography, Paper, Stack, Chip, LinearProgress } from '@mui/material'
import { tokens } from '../theme.js'

// Colour coding for each feature class
const CLASS_COLOURS = [
  tokens.amber,
  tokens.cyan,
  '#8B5CF6',
  '#EC4899',
  '#10B981',
]

export default function FeatureEngineeringTab({ groups, overview }) {
  return (
    <Box>
      {/* Section header */}
      <Typography variant="overline" sx={{ color: tokens.cyan, letterSpacing: 1.5 }}>
        Feature Engineering
      </Typography>
      <Typography variant="h4" sx={{ mt: 0.5, mb: 1 }}>
        Five classes of novel time-series features
      </Typography>
      <Typography variant="body1" color="text.secondary" sx={{ maxWidth: 780, mb: 3, lineHeight: 1.75 }}>
        The baseline feature set uses only three calendar fields and two simple lags,
        representing the minimal approach that is common in prior sub-building forecasting
        studies (Haben et al., 2021). The enriched pipeline adds five feature classes on
        top of the same raw time series. The progress bar below compares the number of
        features in each condition.
      </Typography>

      {/* Baseline vs enriched feature count bar */}
      <Paper sx={{ p: 2.5, mb: 3 }}>
        <Stack direction="row" justifyContent="space-between" sx={{ mb: 1 }}>
          <Typography variant="body2" color="text.secondary">
            Baseline ({overview.n_baseline_features} features)
          </Typography>
          <Typography variant="body2" color="text.secondary">
            Enriched (Novel) — {overview.n_enriched_features} features
          </Typography>
        </Stack>
        <LinearProgress
          variant="determinate"
          value={(overview.n_baseline_features / overview.n_enriched_features) * 100}
          sx={{
            height: 10,
            borderRadius: 5,
            bgcolor: tokens.cyanDim,
            '& .MuiLinearProgress-bar': { bgcolor: tokens.amber, borderRadius: 5 },
          }}
        />
        <Typography variant="caption" color="text.secondary" sx={{ mt: 0.75, display: 'block' }}>
          The enriched pipeline increases the feature count by a factor of{' '}
          {(overview.n_enriched_features / overview.n_baseline_features).toFixed(1)}×.
          Each additional feature class is academically justified below.
        </Typography>
      </Paper>

      {/* Feature class cards */}
      <Stack spacing={2}>
        {groups.map((g, i) => (
          <Paper key={g.class_name} sx={{ p: 3 }}>
            <Stack direction="row" spacing={1.5} alignItems="flex-start">
              {/* Number badge */}
              <Typography
                className="mono"
                variant="body2"
                sx={{ color: CLASS_COLOURS[i % CLASS_COLOURS.length], mt: 0.3, minWidth: 24 }}
              >
                {String(i + 1).padStart(2, '0')}
              </Typography>

              <Box sx={{ flex: 1 }}>
                {/* Class name + citation chip */}
                <Stack direction="row" alignItems="center" spacing={1.5} sx={{ mb: 0.6 }}>
                  <Typography variant="subtitle1" sx={{ fontWeight: 600 }}>
                    {g.class_name}
                  </Typography>
                  {g.citation && (
                    <Chip
                      size="small"
                      label={g.citation}
                      sx={{
                        bgcolor: tokens.amberDim,
                        color: tokens.amberStrong,
                        border: `1px solid ${tokens.amber}44`,
                        fontSize: '0.7rem',
                      }}
                    />
                  )}
                </Stack>

                {/* Description with in-text citation */}
                <Typography
                  variant="body2"
                  color="text.secondary"
                  sx={{ mb: 1.5, lineHeight: 1.75 }}
                >
                  {g.description}
                </Typography>

                {/* Feature name chips */}
                <Stack direction="row" flexWrap="wrap" gap={0.75}>
                  {g.features.map((f) => (
                    <Chip
                      key={f}
                      label={f}
                      size="small"
                      className="feature-chip"
                      sx={{
                        bgcolor: tokens.surface,
                        border: `1px solid ${tokens.border}`,
                        color: tokens.textPrimary,
                      }}
                    />
                  ))}
                </Stack>
              </Box>
            </Stack>
          </Paper>
        ))}
      </Stack>

      {/* Academic justification note */}
      <Paper
        sx={{
          p: 2.5, mt: 2.5,
          bgcolor: tokens.amberDim,
          border: `1px solid ${tokens.amber}44`,
        }}
      >
        <Typography variant="body2" sx={{ lineHeight: 1.75 }}>
          <strong>Academic justification:</strong> Makridakis, Spiliotis and Assimakopoulos
          (2018), in their analysis of the M4 Forecasting Competition covering 100,000 time
          series, confirmed that the quality of input feature representations consistently
          had a greater impact on forecast accuracy than the choice of model architecture
          alone. This finding directly motivates the feature-centric experimental design of
          this dissertation, where model architectures are held constant and only the feature
          set varies between the baseline and enriched conditions.
        </Typography>
      </Paper>
    </Box>
  )
}
