import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import { shouldRegisterServiceWorker } from './services/platform';
import './index.css';

export function registerAppServiceWorker(): void {
  if (!shouldRegisterServiceWorker()) return;
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js').catch(() => {});
  });
}

registerAppServiceWorker();

const rootEl = typeof document !== 'undefined' ? document.getElementById('root') : null;
if (rootEl) {
  createRoot(rootEl).render(
    <StrictMode>
      <App />
    </StrictMode>
  );
}
