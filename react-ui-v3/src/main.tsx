import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { startMotionGovernor } from '@motion3d/motionGovernor';
import App from './App';
import './styles/app.css';

startMotionGovernor();
createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);
