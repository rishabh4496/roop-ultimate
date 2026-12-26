import type { ReactNode } from 'react';
import { useStudioPrefs } from '@state/studioPrefs';
import { Section } from '../ui';

/** An inspector section: opening one closes the last, so the column stays short. */
export function One({ id, title, aside, children }: { id: string; title: string; aside?: ReactNode; children: ReactNode }) {
  const open = useStudioPrefs((s) => s.section === id);
  return <Section title={title} aside={aside} open={open} onOpenChange={(now) => useStudioPrefs.getState().setSection(now ? id : null)}>{children}</Section>;
}
export const openSection = (id: string): void => useStudioPrefs.getState().setSection(id);
