import { useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { notify } from '@state/notices';
import { queries } from '@state/queries';
import { messageOf } from '../engine';
import { useStudio } from '../engine/studio';
import type { SettingsPatch } from '../engine';

/** Sets model settings, and says so only once the engine took them. */
export function useApply() {
  const client = useQueryClient();
  const [saving, setSaving] = useState(false);
  const apply = async (patch: SettingsPatch, said: string) => {
    setSaving(true);
    try {
      await useStudio.getState().setSettings(patch, { confirm: true });
      notify(said);
      // The engine works out again which provider this GPU may use.
      if ('provider' in patch) await client.fetchQuery({ ...queries.meta(), staleTime: 0 });
    } catch (e) { notify(messageOf(e), 'error'); }
    setSaving(false);
  };
  return { saving, apply };
}
