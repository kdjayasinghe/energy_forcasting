/**
 * OverviewTab.jsx — Dataset summary and research context
 * =======================================================
 * Tab 01 of the dissertation dashboard.
 *
 * Shows dataset statistics, the research hypothesis, and an explanation
 * of the study design for the supervisor and examiners.
 *
 * In-text citations (Harvard, 2015–2025):
 *   Haben et al. (2021), Hong, Fan and Xiao (2020),
 *   Makridakis, Spiliotis and Assimakopoulos (2018),
 *   Chen and Guestrin (2016), Ke et al. (2017)
 */
import React from 'react'
import { Box, Typography, Stack, Paper, Divider } from '@mui/material'
import StatCard from './StatCard.jsx'
import { tokens } from '../theme.js'

export default function OverviewTab({ overview }) {
  return (
    <Box>
      {/* Section header */}
      <Typography variant="overline" sx={{ color: tokens.cyan, letterSpacing: 1.5 }}>
        Overview
      </Typography>
      <Typography variant="h4" sx={{ mt: 0.5, mb: 1 }}>
        The Impact of Novel Time-Series Feature Engineering on the Prediction of National-Level Energy Consumption
      </Typography>
      <Typography variant="body1" color="text.secondary" sx={{ maxWidth: 780, mb: 4, lineHeight: 1.75 }}>
        This dashboard shows the end-to-end research pipeline built for this dissertation.
        Real hourly electricity data from Spain (Kaggle, 2019) is cleaned, enriched with a
        novel multi-resolution feature engineering pipeline, and then used to train and
        compare three supervised learning models. SHAP values (Lundberg and Lee, 2017) are
        used to explain which features contribute most to the improvement in forecast
        accuracy.
      </Typography>

      {/* Stat cards */}
      <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} sx={{ mb: 4, flexWrap: 'wrap' }}>
        <StatCard
          label="Hourly observations"
          value={overview.n_rows.toLocaleString()}
        />
        <StatCard
          label="Mean load"
          value={overview.target_mean.toLocaleString()}
          unit="MW"
          accent={tokens.cyan}
        />
        <StatCard
          label="Std. deviation"
          value={overview.target_std.toLocaleString()}
          unit="MW"
        />
        <StatCard
          label="Baseline features"
          value={overview.n_baseline_features}
          accent={tokens.cyan}
        />
        <StatCard
          label="Enriched features"
          value={overview.n_enriched_features}
          accent={tokens.amber}
        />
      </Stack>

      {/* Two information panels */}
      <Stack direction={{ xs: 'column', md: 'row' }} spacing={2.5} sx={{ mb: 3 }}>

        {/* Dataset panel */}
        <Paper sx={{ p: 3, flex: 1 }}>
          <Typography variant="subtitle2" sx={{ mb: 1.2 }}>Dataset</Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5, lineHeight: 1.7 }}>
            {overview.dataset_name}
          </Typography>
          <Divider sx={{ my: 1.5 }} />
          <Stack spacing={0.8}>
            <Row label="Coverage"        value={`${fmtDate(overview.date_start)} – ${fmtDate(overview.date_end)}`} />
            <Row label="Resolution"      value="Hourly (one reading per hour)" />
            <Row label="Target variable" value="Total system load — actual demand (MW)" />
            <Row
              label="Range"
              value={`${overview.target_min.toLocaleString()} – ${overview.target_max.toLocaleString()} MW`}
            />
          </Stack>
        </Paper>

        {/* Hypothesis and design panel */}
        <Paper sx={{ p: 3, flex: 1 }}>
          <Typography variant="subtitle2" sx={{ mb: 1.2 }}>Research Hypothesis</Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 2, lineHeight: 1.75 }}>
            Domain-specific time-series feature engineering — covering multi-resolution
            autoregressive lags, rolling statistical moments, Fourier periodicity terms,
            temporal interaction features, and exogenous covariates — produces a measurable
            and statistically significant reduction in forecast error compared with a minimal
            baseline feature set. The size of this improvement is expected to differ across
            model families, with gradient-boosted tree models (Chen and Guestrin, 2016;
            Ke et al., 2017) benefiting more than linear models because they are structurally
            more sensitive to the information content of their input features
            (Makridakis, Spiliotis and Assimakopoulos, 2018).
          </Typography>
          <Divider sx={{ my: 1.5 }} />
          <Typography variant="subtitle2" sx={{ mb: 1 }}>Evaluated Models</Typography>
          <Typography variant="body2" color="text.secondary" sx={{ lineHeight: 1.7 }}>
            Linear Regression (interpretable baseline learner), XGBoost
            (Chen and Guestrin, 2016), and LightGBM (Ke et al., 2017) — each trained once
            on the baseline feature set and once on the enriched feature set, using an
            identical chronological 70 / 15 / 15 train / validation / test split. Random
            shuffling is not used, as future information must never appear in the training
            set (Hong, Fan and Xiao, 2020).
          </Typography>
        </Paper>
      </Stack>

      {/* Methodology note */}
      <Paper sx={{ p: 2.5, bgcolor: tokens.cyanDim, border: `1px solid ${tokens.cyan}33` }}>
        <Typography variant="body2" sx={{ color: tokens.textPrimary, lineHeight: 1.75 }}>
          <strong>Note on methodology:</strong> The grid operator&apos;s own
          <em> total_load_forecast</em> column is deliberately excluded from all modelling
          features (both baseline and enriched) because it is effectively a look-ahead proxy
          for the target variable and would mask the genuine contribution of feature
          engineering — the central focus of this dissertation (Haben et al., 2021).
        </Typography>
      </Paper>
    </Box>
  )
}

function Row({ label, value }) {
  return (
    <Box sx={{ display: 'flex', justifyContent: 'space-between', gap: 2 }}>
      <Typography variant="body2" color="text.secondary">{label}</Typography>
      <Typography variant="body2" sx={{ fontWeight: 500, textAlign: 'right' }}>{value}</Typography>
    </Box>
  )
}

function fmtDate(iso) {
  return new Date(iso).toLocaleDateString('en-GB', {
    day: '2-digit', month: 'short', year: 'numeric',
  })
}
