// Cache window ID synchronously before user click to guarantee valid user gesture
let currentWindowId = null;

const btn = document.getElementById("open-sidepanel-btn");
const statusText = document.getElementById("status-text");

function init() {
  if (typeof chrome !== "undefined" && chrome.windows && chrome.windows.getCurrent) {
    chrome.windows.getCurrent({ populate: false })
      .then((win) => {
        if (win && typeof win.id === "number") {
          currentWindowId = win.id;
          btn.disabled = false;
          statusText.textContent = `Attached to Window #${currentWindowId}. Ready to open.`;
        } else {
          statusText.textContent = "Could not resolve current window ID.";
        }
      })
      .catch((err) => {
        statusText.textContent = `Window query error: ${err.message}`;
      });
  } else {
    statusText.textContent = "Running outside Chrome extension runtime.";
  }
}

btn.addEventListener("click", () => {
  if (currentWindowId !== null && typeof chrome !== "undefined" && chrome.sidePanel) {
    // Synchronous call within the direct user gesture
    chrome.sidePanel.open({ windowId: currentWindowId })
      .then(() => {
        window.close();
      })
      .catch((err) => {
        statusText.textContent = `Open failed: ${err.message}`;
      });
  }
});

document.addEventListener("DOMContentLoaded", init);
