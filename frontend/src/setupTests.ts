import '@testing-library/jest-dom';

// Polyfill window.URL.createObjectURL and revokeObjectURL
if (typeof window.URL.createObjectURL === 'undefined') {
  window.URL.createObjectURL = () => 'blob:mock-audio-url';
  window.URL.revokeObjectURL = () => {};
}

// Polyfill HTMLMediaElement.prototype.play and pause for jsdom
window.HTMLMediaElement.prototype.play = async () => {};
window.HTMLMediaElement.prototype.pause = () => {};
window.HTMLMediaElement.prototype.load = () => {};
