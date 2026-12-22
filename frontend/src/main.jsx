/**
 * main.jsx — React 18 entry point
 * =================================
 * Wraps the App in MUI ThemeProvider and CssBaseline.
 * index.css (the separated global stylesheet) is imported here once.
 */
import React from 'react'
import ReactDOM from 'react-dom/client'
import { ThemeProvider, CssBaseline } from '@mui/material'
import theme from './theme.js'
import App from './App.jsx'
import './index.css'

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <App />
    </ThemeProvider>
  </React.StrictMode>,
)
