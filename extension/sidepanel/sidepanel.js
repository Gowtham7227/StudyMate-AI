document.addEventListener("DOMContentLoaded", () => {
  const extIdEl = document.getElementById("ext-id");
  const storageEl = document.getElementById("storage-support");

  if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.id) {
    extIdEl.textContent = chrome.runtime.id;
  } else {
    extIdEl.textContent = "N/A (Outside extension runtime)";
  }

  if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.session) {
    storageEl.textContent = "Available (In-Memory RAM)";
  } else {
    storageEl.textContent = "Not Available";
  }
});
