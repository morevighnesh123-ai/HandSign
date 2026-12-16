; Pre-install and pre-uninstall NSIS hooks for clean Python backend sidecar upgrades/removal.
!macro NSIS_HOOK_PREINSTALL
  DetailPrint "Stopping running HandSign backend sidecar processes..."
  nsExec::Exec 'taskkill /F /IM handsign-backend.exe /T'
  Sleep 800
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  DetailPrint "Stopping running HandSign processes before uninstall..."
  nsExec::Exec 'taskkill /F /IM handsign-backend.exe /T'
  Sleep 800
!macroend
