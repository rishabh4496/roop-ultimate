import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { setFailureToast } from '@engine/failureLog';
import { startMotionGovernor } from '@motion3d/motionGovernor';
import { notify, type NoticeType } from '@state/notices';
import App from './App';
import { paintChassis } from './shell/shellStore';
import './styles/app.css';

startMotionGovernor();
paintChassis();
// 1.0's shared modules report their failures here ("warning" is their word for a warning).
setFailureToast((message: string, type: string) => notify(message, type === 'warning' ? 'warn' : (type as NoticeType)));
createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);
