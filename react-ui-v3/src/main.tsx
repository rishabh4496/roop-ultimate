import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClientProvider } from '@tanstack/react-query';
import { bridge } from '@desktop/bridge';
import { setFailureToast } from '@engine/failureLog';
import { startMotionGovernor } from '@motion3d/motionGovernor';
import { queryClient } from '@state/queryClient';
import { notify, type NoticeType } from '@state/notices';
import App from './App';
import { useStudio } from './engine/studio';
import { setDropHandlers } from './shell/DropOverlay';
import { paintChassis } from './shell/shellStore';
import './styles/app.css';

startMotionGovernor();
paintChassis();
// 1.0's shared modules report their failures here ("warning" is their word for a warning).
setFailureToast((message: string, type: string) => notify(message, type === 'warning' ? 'warn' : (type as NoticeType)));
const { addSources, addTargets, addTargetPaths, refresh } = useStudio.getState();
// The desktop check reads it here.
Object.assign(window, { __ROOP_DESKTOP_BRIDGE__: bridge });
setDropHandlers({
  onSourceFiles: addSources,
  onTargetFiles: addTargets,
  onTargetPaths: addTargetPaths,
  // The engine has read these already, when the desktop window handed their paths over.
  onSourcePaths: async () => { await refresh(); },
});
createRoot(document.getElementById('root')!).render(
  <StrictMode><QueryClientProvider client={queryClient}><App /></QueryClientProvider></StrictMode>,
);
