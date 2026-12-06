import React from 'react';
import ReactDOM from 'react-dom/client';
import 'katex/dist/katex.min.css';
import './styles.css';
import { ExtensionSidePanelApp } from './extension/ExtensionSidePanelApp';

const rootEl = document.getElementById('root');
if (rootEl) {
  ReactDOM.createRoot(rootEl).render(
    <React.StrictMode>
      <ExtensionSidePanelApp />
    </React.StrictMode>
  );
}
