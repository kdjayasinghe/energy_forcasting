/**
 * ForecastResultsTab.jsx — Prediction results with statistical significance
 * =============================================================================
 * Tab 03 of the dissertation dashboard — the PREDICTION TAB.
 *
 * This tab is the core empirical output of the dissertation. It shows:
 *   1. A full metrics table (mean ± std across 5 seeds) for all five models
 *      (Linear Regression, XGBoost, LightGBM, LSTM, CNN-LSTM) under both
 *      baseline and enriched feature conditions.
 *   2. Per-model improvement % cards (RMSE, MAE, MAPE).
 *   3. A statistical significance table — paired t-test (baseline vs
 *      enriched) across the five seeds, testing at p < 0.05.
 *   4. Actual vs Predicted line chart for the final 200 test-set hours
 *      using the best model (enriched XGBoost, seed 42).
 *   5. A residual analysis chart to check for systematic forecast error.
 *
 * All results come from artifacts/results.json, produced by pipeline.py —
 * real models trained on the Spain energy dataset (Kaggle, 2019) using a
 * chronological 70/15/15 split, repeated across 5 random seeds per
 * Chapter 3, Section 3.6 of the dissertation methodology.
 *
 * In-text citations (Harvard, 2015–2025):
 *   Chen and Guestrin (2016), Deb et al. (2017), Haben et al. (2021),
 *   Hong, Fan and Xiao (2020), Ke et al. (2017), Kim and Cho (2019),
 *   Kong et al. (2019)
 */
import React, { useState, useEffect } from 'react'
import {
  Box, Typography, Paper, Table, TableHead, TableRow, TableCell,
  TableBody, Chip, Stack, Divider, ToggleButton, ToggleButtonGroup,
  CircularProgress, Alert,
} from '@mui/material'
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend, ReferenceLine,
} from 'recharts'
import { tokens } from '../theme.js'
import { api } from '../api.js'

function ImprovementBadge({ value }) {
  const positive = value > 0
  return (
    <span className={positive ? 'metric-badge-positive' : 'metric-badge-negative'}>
      {positive ? '−' : '+'}{Math.abs(value)}%
    </span>
  )
}

function MetricRow({ label, value }) {
  return (
    <Box sx={{ display: 'flex', justifyContent: 'space-between', py: 0.5 }}>
      <Typography variant="caption" color="text.secondary">{label}</Typography>
      <ImprovementBadge value={value} />
    </Box>
  )
}

function fmtTime(isoStr) {
  try {
    return new Date(isoStr).toLocaleString('en-GB', {
      day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit',
    })
  } catch {
    return isoStr
  }
}

function SigPill({ significant }) {
  return (
    <Chip
      size="small"
      label={significant ? 'p < 0.05 — significant' : 'not significant'}
      sx={{
        bgcolor:    significant ? tokens.successBg : tokens.surface,
        color:      significant ? tokens.success    : tokens.textSecondary,
        border:     `1px solid ${significant ? tokens.success + '55' : tokens.border}`,
        fontWeight: 700,
        fontSize:   '0.68rem',
      }}
    />
  )
}

const MODEL_TYPE = {
  'Linear Regression': 'Tabular baseline',
  'XGBoost':            'Gradient-boosted tree',
  'LightGBM':           'Gradient-boosted tree',
  'LSTM':               'Recurrent neural network',
  'CNN-LSTM':           'Hybrid CNN-LSTM',
}

export default function ForecastResultsTab({ results, improvement, chart }) {
  const [chartView, setChartView] = useState('forecast')
  const [significance, setSignificance] = useState(null)
  const [sigLoading, setSigLoading] = useState(true)
  const [sigError, setSigError] = useState(null)

  useEffect(() => {
    api.significance()
      .then(setSignificance)
      .catch((e) => setSigError(e.message))
      .finally(() => setSigLoading(false))
  }, [])

  const chartData = chart.times.map((t, i) => ({
    time:       fmtTime(t),
    Actual:     Math.round(chart.actual[i]),
    Predicted:  Math.round(chart.predicted[i]),
    Residual:   chart.residuals ? Math.round(chart.residuals[i]) : 0,
  }))

  const maxResid = chart.residuals
    ? Math.max(...chart.residuals.map(Math.abs)) * 1.15
    : 1000

  return (
    <Box>
      <Typography variant="overline" sx={{ color: tokens.cyan, letterSpacing: 1.5 }}>
        Forecast Results — Prediction
      </Typography>
      <Typography variant="h4" sx={{ mt: 0.5, mb: 1 }}>
        Baseline vs. enriched feature set performance
      </Typography>
      <Typography variant="body1" color="text.secondary" sx={{ maxWidth: 800, mb: 3, lineHeight: 1.75 }}>
        Five models — Linear Regression, XGBoost (Chen and Guestrin, 2016), LightGBM
        (Ke et al., 2017), LSTM (Kong et al., 2019), and a hybrid CNN-LSTM
        (Kim and Cho, 2019) — were each trained twice: once on the baseline feature
        set and once on the enriched (novel) feature set, using the same chronological
        70 / 15 / 15 train / validation / test split. Every combination was repeated
        across <strong>five random seeds</strong> to test whether the observed
        improvement is statistically significant, rather than a result of chance
        (Section 3.6 of the dissertation methodology).
      </Typography>

      <Paper sx={{ p: 2.5, mb: 3, overflowX: 'auto' }}>
        <Typography variant="subtitle2" sx={{ mb: 0.5 }}>
          Full results table — mean ± std across 5 seeds
        </Typography>
        <Typography variant="caption" color="text.secondary" sx={{ mb: 1.5, display: 'block' }}>
          Seeds used: 42, 43, 44, 45, 46. Lower RMSE / MAE / MAPE is better.
        </Typography>
        <Table size="small">
          <TableHead>
            <TableRow>
              <TableCell>Model</TableCell>
              <TableCell>Type</TableCell>
              <TableCell>Feature Set</TableCell>
              <TableCell align="right"># Features</TableCell>
              <TableCell align="right">RMSE (MW)</TableCell>
              <TableCell align="right">MAE (MW)</TableCell>
              <TableCell align="right">MAPE (%)</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {results.map((r, i) => {
              const isEnriched = r.feature_set === 'Enriched (Novel)'
              const m = r.metrics
              return (
                <TableRow key={i} hover
                  sx={{ bgcolor: isEnriched ? `${tokens.amber}08` : 'transparent' }}
                >
                  <TableCell sx={{ fontWeight: 600 }}>{r.model}</TableCell>
                  <TableCell>
                    <Typography variant="caption" color="text.secondary">
                      {MODEL_TYPE[r.model]}
                    </Typography>
                  </TableCell>
                  <TableCell>
                    <Chip
                      size="small"
                      label={r.feature_set}
                      sx={{
                        bgcolor: isEnriched ? tokens.amberDim : tokens.surface,
                        color:   isEnriched ? '#8A5A00'        : tokens.textSecondary,
                        border:  `1px solid ${isEnriched ? tokens.amber + '55' : tokens.border}`,
                      }}
                    />
                  </TableCell>
                  <TableCell align="right" className="mono">{r.n_features}</TableCell>
                  <TableCell align="right" className="mono"
                    sx={{ color: isEnriched ? tokens.cyan : 'inherit', fontWeight: isEnriched ? 600 : 400 }}>
                    {m.rmse_mean.toLocaleString()} ± {m.rmse_std}
                  </TableCell>
                  <TableCell align="right" className="mono"
                    sx={{ color: isEnriched ? tokens.cyan : 'inherit', fontWeight: isEnriched ? 600 : 400 }}>
                    {m.mae_mean.toLocaleString()} ± {m.mae_std}
                  </TableCell>
                  <TableCell align="right" className="mono"
                    sx={{ color: isEnriched ? tokens.cyan : 'inherit', fontWeight: isEnriched ? 600 : 400 }}>
                    {m.mape_mean} ± {m.mape_std}
                  </TableCell>
                </TableRow>
              )
            })}
          </TableBody>
        </Table>
        <Typography variant="caption" color="text.secondary" sx={{ mt: 1, display: 'block' }}>
          Enriched (Novel) rows are highlighted. Values shown as mean ± standard deviation
          across the five seeded runs. A chronological split prevents temporal data leakage
          (Hong, Fan and Xiao, 2020).
        </Typography>
      </Paper>

      <Typography variant="subtitle1" sx={{ fontWeight: 600, mb: 1.5 }}>
        Improvement from novel feature engineering (mean, enriched vs. baseline)
      </Typography>
      <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} sx={{ mb: 4, flexWrap: 'wrap' }}>
        {improvement.map((imp) => (
          <Paper key={imp.model} sx={{ p: 2.5, flex: 1, minWidth: 180 }}>
            <Typography variant="body2" sx={{ fontWeight: 700, mb: 1.25 }}>
              {imp.model}
            </Typography>
            <MetricRow label="RMSE"  value={imp.rmse_improvement_pct}  />
            <MetricRow label="MAE"   value={imp.mae_improvement_pct}   />
            <MetricRow label="MAPE"  value={imp.mape_improvement_pct}  />
          </Paper>
        ))}
      </Stack>

      <Typography variant="subtitle1" sx={{ fontWeight: 600, mb: 0.5 }}>
        Statistical significance — paired t-test across 5 seeds
      </Typography>
      <Typography variant="body2" color="text.secondary" sx={{ maxWidth: 800, mb: 1.5, lineHeight: 1.7 }}>
        For each model and metric, a two-tailed paired t-test compares the five baseline
        RMSE/MAE/MAPE values against the five enriched values from the same seeds.
        A p-value below 0.05 indicates the difference is statistically significant at the
        95% confidence level, and unlikely to be due to random variation alone.
      </Typography>

      {sigLoading && (
        <Box sx={{ display: 'flex', justifyContent: 'center', py: 3 }}>
          <CircularProgress size={24} sx={{ color: tokens.amber }} />
        </Box>
      )}

      {sigError && (
        <Alert severity="warning" sx={{ mb: 3 }}>
          Could not load significance data — {sigError}
        </Alert>
      )}

      {significance && (
        <Paper sx={{ p: 2.5, mb: 4, overflowX: 'auto' }}>
          <Table size="small">
            <TableHead>
              <TableRow>
                <TableCell>Model</TableCell>
                <TableCell>Metric</TableCell>
                <TableCell align="right">Baseline mean</TableCell>
                <TableCell align="right">Enriched mean</TableCell>
                <TableCell align="right">t-statistic</TableCell>
                <TableCell align="right">p-value</TableCell>
                <TableCell align="right">Result</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {significance.map((s, i) => (
                <TableRow key={i} hover
                  sx={{ bgcolor: s.significant ? `${tokens.success}08` : 'transparent' }}
                >
                  <TableCell sx={{ fontWeight: 600 }}>{s.model}</TableCell>
                  <TableCell className="mono">{s.metric}</TableCell>
                  <TableCell align="right" className="mono">{s.baseline_mean.toLocaleString()}</TableCell>
                  <TableCell align="right" className="mono">{s.enriched_mean.toLocaleString()}</TableCell>
                  <TableCell align="right" className="mono">{s.t_statistic}</TableCell>
                  <TableCell align="right" className="mono" sx={{ fontWeight: s.significant ? 700 : 400 }}>
                    {s.p_value < 0.0001 ? '< 0.0001' : s.p_value}
                  </TableCell>
                  <TableCell align="right">
                    <SigPill significant={s.significant} />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>

          <Divider sx={{ my: 2 }} />

          <Typography variant="body2" sx={{ lineHeight: 1.75 }}>
            <strong>Interpretation:</strong> Linear Regression shows a highly significant
            improvement across all three metrics (p &lt; 0.0001), confirming that the
            enriched feature set provides substantial benefit to models that cannot learn
            temporal structure on their own. For the gradient-boosted tree models (XGBoost,
            LightGBM) and the recurrent models (LSTM, CNN-LSTM), results are more mixed —
            some metrics show significant improvement whilst others do not, and in several
            cases the enriched condition performs slightly worse. This is a genuine and
            important empirical finding: models capable of learning temporal dependencies
            directly from raw sequences, or from strong single-lag signals, may already
            capture much of what the engineered features encode, leaving comparatively
            little additional signal for feature engineering to contribute
            (Makridakis, Spiliotis and Assimakopoulos, 2018). This nuance is discussed
            further in Chapter 5.
          </Typography>
        </Paper>
      )}

      <Paper sx={{ p: 3 }} className="chart-panel">
        <Stack direction="row" justifyContent="space-between" alignItems="flex-start"
          sx={{ mb: 2 }} flexWrap="wrap" gap={1.5}>
          <Box>
            <Typography variant="subtitle1" sx={{ fontWeight: 600 }}>
              {chartView === 'forecast'
                ? `Actual vs. Predicted load — ${chart.model_used}`
                : `Residual analysis — ${chart.model_used}`}
            </Typography>
            <Typography variant="body2" color="text.secondary" sx={{ lineHeight: 1.65 }}>
              {chartView === 'forecast'
                ? 'Final 200 hours of the held-out test period, using the first of the five seeded runs (seed 42) for the enriched XGBoost model.'
                : 'Residuals (Actual − Predicted) for the same 200-hour window. A flat distribution around zero indicates that the model has successfully captured the main temporal patterns (Deb et al., 2017).'}
            </Typography>
          </Box>
          <ToggleButtonGroup
            value={chartView}
            exclusive
            size="small"
            onChange={(_, v) => { if (v) setChartView(v) }}
          >
            <ToggleButton value="forecast"  sx={{ px: 2, fontSize: '0.78rem', fontWeight: 600 }}>
              Forecast
            </ToggleButton>
            <ToggleButton value="residuals" sx={{ px: 2, fontSize: '0.78rem', fontWeight: 600 }}>
              Residuals
            </ToggleButton>
          </ToggleButtonGroup>
        </Stack>

        {chartView === 'forecast' && (
          <Box sx={{ height: 360 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 5, right: 12, left: 0, bottom: 5 }}>
                <CartesianGrid stroke={tokens.border} strokeDasharray="3 3" />
                <XAxis dataKey="time" tick={{ fontSize: 10 }} interval={Math.floor(chartData.length / 8)} />
                <YAxis tick={{ fontSize: 11 }} width={60} />
                <Tooltip formatter={(value, name) => [`${value.toLocaleString()} MW`, name]} />
                <Legend />
                <Line type="monotone" dataKey="Actual" stroke={tokens.cyan} strokeWidth={2} dot={false} activeDot={{ r: 4 }} />
                <Line type="monotone" dataKey="Predicted" stroke={tokens.amber} strokeWidth={2} dot={false} strokeDasharray="5 3" activeDot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </Box>
        )}

        {chartView === 'residuals' && (
          <Box sx={{ height: 360 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 5, right: 12, left: 0, bottom: 5 }}>
                <CartesianGrid stroke={tokens.border} strokeDasharray="3 3" />
                <XAxis dataKey="time" tick={{ fontSize: 10 }} interval={Math.floor(chartData.length / 8)} />
                <YAxis tick={{ fontSize: 11 }} width={65} domain={[-maxResid, maxResid]} />
                <Tooltip formatter={(value) => [`${value.toLocaleString()} MW`, 'Residual']} />
                <ReferenceLine y={0} stroke={tokens.textSecondary} strokeDasharray="4 3" strokeWidth={1.5}
                  label={{ value: 'Zero line', position: 'right', fontSize: 10 }} />
                <Line type="monotone" dataKey="Residual" stroke={tokens.danger} strokeWidth={1.5} dot={false} activeDot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </Box>
        )}

        <Typography variant="caption" color="text.secondary" sx={{ mt: 1.5, display: 'block', lineHeight: 1.65 }}>
          <strong>Dataset:</strong> Spain Energy Consumption, Generation, Prices and Weather
          (Kaggle, 2019). <strong>Model:</strong> XGBoost trained on the enriched (novel)
          feature set (39 features). <strong>Split:</strong> Chronological 70 / 15 / 15 —
          no data leakage.
        </Typography>
      </Paper>
    </Box>
  )
}
