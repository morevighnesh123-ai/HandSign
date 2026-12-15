import type { CapacitorConfig } from '@capacitor/cli';

const config: CapacitorConfig = {
  appId: 'ai.handsign.studio',
  appName: 'HandSign',
  webDir: 'dist',
  server: {
    // Secure origin inside Android WebView enables WebRTC getUserMedia camera capture.
    androidScheme: 'https',
    // Allow LAN development traffic to the user's Windows Python server over Wi-Fi.
    cleartext: true,
  },
  android: {
    // Required so https://localhost WebView can reach local Wi-Fi http://192.168.x.x:8000 endpoints.
    allowMixedContent: true,
  },
};

export default config;
