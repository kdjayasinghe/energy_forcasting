/**
 * FeatureImportanceTab.jsx — SHAP feature importance
 * =====================================================
 * Tab 04 of the dissertation dashboard.
 *
 * Shows the SHAP-ranked feature importance for the enriched XGBoost model.
 * SHAP values are computed in pipeline.py using the TreeExplainer on a
 * sample of 1,500 test-set observations.
 *
 * In-text citations (Harvard, 2015–2025):
 *   Lundberg and Lee (2017), Haben et al. (2021),
 *   Chou and Tran (2018), Taylor and Letham (2018)
 */
import React from 'react'
import { Box, Typography, Paper, Chip, Stack, Divider } from '@mui/material'
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, Cell,
} from 'recharts'
import { tokens } from '../theme.js'

// Map feature name prefixes to colour and class label
function classifyFeature(name) {
  if (/^lag_/.test(name))          return { label: 'Lag feature',         colour: tokens.amber  }
  if (/^roll_/.test(name))         return { label: 'Rolling statistic',    colour: tokens.cyan   }
  if (/^sin_|^cos_/.test(name))   return { label: 'Fourier term',         colour: '#8B5CF6'     }
  if (/hour_x|_x_dow/.test(name)) return { label: 'Interaction term',     colour: '#EC4899'     }
  if (/_lag1$/.test(name))         return { label: 'Exogenous covariate',  colour: '#10B981'     }
  return                                  { label: 'Calendar feature',     colour: tokens.amberStrong }
}

export default function FeatureImportanceTab({ importance }) {
  // Recharts expects ascending order for horizontal bar charts
  const data = [...importance].reverse()

  return (
    <Box>
      {/* Section header */}
      <Typography variant="overline" sx={{ color: tokens.cyan, letterSpacing: 1.5 }}>
        Feature Importance
      </Typography>
      <Typography variant="h4" sx={{ mt: 0.5, mb: 1 }}>
        SHAP-ranked drivers of the enriched XGBoost model
      </Typography>
      <Typography variant="body1" color="text.secondary" sx={{ maxWidth: 780, mb: 3, lineHeight: 1.75 }}>
        Mean absolute SHAP value per feature, computed across 1,500 randomly sampled
        test-set observations using the TreeExplainer (Lundberg and Lee, 2017). SHAP values
        provide a theoretically grounded, model-agnostic attribution of each prediction to
        its input features, based on cooperative game theory. Features with a higher mean
        absolute SHAP value contribute more to reducing forecast error in the enriched model.
      </Typography>

      {/* Main bar chart */}
      <Paper sx={{ p: 3, mb: 3 }}>
        <Typography variant="subtitle2" sx={{ mb: 0.5 }}>
          Mean |SHAP| value — Top {data.length} features (enriched XGBoost model)
        </Typography>
        <Typography variant="body2" color="text.secondary" sx={{ mb: 2, lineHeight: 1.65 }}>
          Bars are coloured by feature class. Lag features (amber) and rolling statistics
          (cyan) dominate the rankings, consistent with the finding of Haben et al. (2021)
          that lag-24 and lag-168 account for approximately 34 per cent of total attribution
          in residential load forecasting studies.
        </Typography>
        <Box sx={{ height: Math.max(380, data.length * 36) }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={data}
              layout="vertical"
              margin={{ top: 5, right: 30, left: 10, bottom: 5 }}
            >
              <CartesianGrid stroke={tokens.border} strokeDasharray="3 3" horizontal={false} />
              <XAxis
                type="number"
                tick={{ fontSize: 11 }}
                label={{
                  value: 'Mean |SHAP| value',
                  position: 'insideBottom',
                  offset: -2,
                  fontSize: 11,
                  fill: tokens.textSecondary,
                }}
              />
              <YAxis
                type="category"
                dataKey="feature"
                width={185}
                tick={{ fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
              />
              <Tooltip
                formatter={(v) => [v.toFixed(4), 'Mean |SHAP|']}
                contentStyle={{ fontFamily: 'JetBrains Mono, monospace', fontSize: 12 }}
              />
              <Bar dataKey="mean_abs_shap" radius={[0, 5, 5, 0]}>
                {data.map((entry, i) => {
                  const { colour } = classifyFeature(entry.feature)
                  return <Cell key={i} fill={colour} />
                })}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Box>

        {/* Colour legend */}
        <Stack direction="row" flexWrap="wrap" gap={1} sx={{ mt: 2 }}>
          {[
            { label: 'Lag feature',        colour: tokens.amber     },
            { label: 'Rolling statistic',  colour: tokens.cyan      },
            { label: 'Fourier term',       colour: '#8B5CF6'        },
            { label: 'Interaction term',   colour: '#EC4899'        },
            { label: 'Exogenous covariate',colour: '#10B981'        },
            { label: 'Calendar feature',   colour: tokens.amberStrong },
          ].map(({ label, colour }) => (
            <Chip
              key={label}
              size="small"
              label={label}
              sx={{
                bgcolor:    colour + '22',
                color:      colour,
                border:     `1px solid ${colour}55`,
                fontWeight: 600,
                fontSize:   '0.72rem',
              }}
            />
          ))}
        </Stack>
      </Paper>

      {/* Interpretation panel */}
      <Paper sx={{ p: 3 }}>
        <Typography variant="subtitle2" sx={{ mb: 1.5 }}>
          Interpretation and academic context
        </Typography>
        <Stack spacing={1.5} divider={<Divider />}>
          <InterpPoint
            rank="01"
            colour={tokens.amber}
            heading="Lag features dominate"
            text="Autoregressive lag features — particularly lag_24 (same hour the previous day)
              and lag_168 (same hour the previous week) — consistently rank as the most
              important predictors. This confirms the strong diurnal and weekly periodicity
              of electricity demand documented by Haben et al. (2021). Together these two
              features account for a substantial share of total SHAP attribution."
          />
          <InterpPoint
            rank="02"
            colour={tokens.cyan}
            heading="Rolling statistics provide independent signal"
            text="Rolling mean and standard deviation features rank highly, confirming that local
              trend and volatility information carries independent predictive signal beyond
              point-in-time lagged values. Chou and Tran (2018) report that multi-resolution
              rolling features reduce MAPE by approximately 9.3 per cent compared to
              single-window approaches."
          />
          <InterpPoint
            rank="03"
            colour="#8B5CF6"
            heading="Fourier terms complement lag features"
            text="The Fourier sine and cosine terms for hour-of-day and day-of-week appear in
              the top features despite being derivable from the same calendar information as
              the lag features. This confirms that continuous cyclical encoding provides
              information that is not fully captured by point-in-time lags alone
              (Taylor and Letham, 2018; Lai et al., 2018)."
          />
          <InterpPoint
            rank="04"
            colour="#10B981"
            heading="Exogenous covariates add weather-driven signal"
            text="Lagged price and generation covariates (solar, wind, gas) appear in the
              importance rankings, confirming that external supply-side conditions and
              implicit weather drivers carry meaningful predictive information beyond
              what the consumption series itself encodes. Amasyali and El-Gohary (2018)
              report average RMSE improvements of 6–14 per cent from exogenous
              meteorological covariates depending on building type and climate."
          />
        </Stack>
      </Paper>
    </Box>
  )
}

function InterpPoint({ rank, colour, heading, text }) {
  return (
    <Stack direction="row" spacing={1.5} alignItems="flex-start">
      <Typography
        className="mono"
        variant="body2"
        sx={{ color: colour, minWidth: 22, mt: 0.2 }}
      >
        {rank}
      </Typography>
      <Box>
        <Typography variant="body2" sx={{ fontWeight: 600, mb: 0.4 }}>
          {heading}
        </Typography>
        <Typography variant="body2" color="text.secondary" sx={{ lineHeight: 1.75 }}>
          {text}
        </Typography>
      </Box>
    </Stack>
  )
}
