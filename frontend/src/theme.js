/**
 * theme.js — MUI theme and design tokens
 * ========================================
 * EnergyIQ dissertation dashboard.
 *
 * Palette: "control room" — deep navy sidebar against a clean analysis
 * surface, with electric amber (consumption signal) and grid-cyan
 * (forecast/model signal) as the two data accents.
 */
import { createTheme } from '@mui/material/styles'

// ── Design tokens ───────────────────────────────────────────────────────────
export const tokens = {
  navy:           '#0B1220',
  navyRaised:     '#111C33',
  surface:        '#F5F7FB',
  card:           '#FFFFFF',
  border:         '#E3E8F0',
  amber:          '#F5A623',
  amberDim:       '#F5A62320',
  amberStrong:    '#D4880A',
  cyan:           '#19B7B0',
  cyanDim:        '#19B7B018',
  cyanStrong:     '#0E9089',
  textPrimary:    '#0F172A',
  textSecondary:  '#64748B',
  textOnNavy:     '#E7ECF7',
  textOnNavyDim:  '#8E9BC0',
  danger:         '#E5533D',
  success:        '#0B7A4F',
  successBg:      '#E6F4EE',
}

// ── MUI theme ───────────────────────────────────────────────────────────────
const theme = createTheme({
  palette: {
    mode: 'light',
    primary:    { main: tokens.amber,    contrastText: tokens.navy },
    secondary:  { main: tokens.cyan,     contrastText: '#ffffff'   },
    background: { default: tokens.surface, paper: tokens.card       },
    text:       { primary: tokens.textPrimary, secondary: tokens.textSecondary },
    error:      { main: tokens.danger },
    success:    { main: tokens.success },
  },
  shape: { borderRadius: 10 },
  typography: {
    fontFamily: '"Inter", "Helvetica Neue", Arial, sans-serif',
    h1: { fontFamily: '"Space Grotesk", sans-serif', fontWeight: 700 },
    h2: { fontFamily: '"Space Grotesk", sans-serif', fontWeight: 700 },
    h3: { fontFamily: '"Space Grotesk", sans-serif', fontWeight: 600 },
    h4: { fontFamily: '"Space Grotesk", sans-serif', fontWeight: 600 },
    h5: { fontFamily: '"Space Grotesk", sans-serif', fontWeight: 600 },
    h6: { fontFamily: '"Space Grotesk", sans-serif', fontWeight: 600 },
    button: {
      fontFamily: '"Inter", sans-serif',
      fontWeight: 600,
      textTransform: 'none',
    },
    overline: { letterSpacing: '0.12em', fontWeight: 700 },
  },
  components: {
    MuiPaper: {
      styleOverrides: {
        root: {
          border: `1px solid ${tokens.border}`,
          boxShadow: 'none',
          backgroundImage: 'none',
        },
      },
    },
    MuiButton: {
      styleOverrides: {
        root: { borderRadius: 8 },
      },
    },
    MuiChip: {
      styleOverrides: {
        root: {
          fontFamily: '"JetBrains Mono", monospace',
          fontWeight: 500,
          fontSize: '0.72rem',
        },
      },
    },
    MuiTableCell: {
      styleOverrides: {
        head: {
          fontWeight: 700,
          fontSize: '0.78rem',
          color: tokens.textSecondary,
          backgroundColor: tokens.surface,
          textTransform: 'uppercase',
          letterSpacing: '0.05em',
        },
      },
    },
    MuiAlert: {
      styleOverrides: {
        root: { borderRadius: 10 },
      },
    },
  },
})

export default theme
