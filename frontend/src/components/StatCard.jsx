/**
 * StatCard.jsx — Reusable metric display card
 * =============================================
 * Shows a single labelled numeric value with an optional unit.
 * Used on the Overview tab for dataset statistics.
 */
import React from 'react'
import { Paper, Typography, Box } from '@mui/material'
import { tokens } from '../theme.js'

export default function StatCard({ label, value, unit, accent = tokens.amber }) {
  return (
    <Paper sx={{ p: 2.25, flex: 1, minWidth: 140 }}>
      <Typography
        variant="caption"
        color="text.secondary"
        sx={{ display: 'block', mb: 0.75, fontWeight: 500 }}
      >
        {label}
      </Typography>
      <Box sx={{ display: 'flex', alignItems: 'baseline', gap: 0.5 }}>
        <Typography
          className="mono"
          variant="h5"
          sx={{ color: accent, fontWeight: 600 }}
        >
          {value}
        </Typography>
        {unit && (
          <Typography variant="caption" color="text.secondary">
            {unit}
          </Typography>
        )}
      </Box>
    </Paper>
  )
}
