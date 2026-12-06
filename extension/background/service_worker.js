// Gnani AI Student Tutor - Background Service Worker (Manifest V3)

chrome.runtime.onInstalled.addListener((details) => {
  console.log("[AI Tutor Extension] Extension installed/updated:", details.reason);
  console.log("[AI Tutor Extension] Verified Extension ID:", chrome.runtime.id);
});

// Explicitly do NOT enable openPanelOnActionClick so toolbar click reliably opens popup/index.html
