// The faces loaded in the Studio now. Pick the one to swap with, drop one, or save one to the library.
import { useState } from 'react';
import { Save, UserX } from 'lucide-react';
import { sourceNameAt } from '../engine/payload';
import { useStudio } from '../engine/studio';
import type { Library } from '../engine/useLibrary';
import { hrefOf } from '../shell/router';
import { Button, FrameImg, IconButton, Pane, TextInput, useMediaQuery } from '../ui';
import { bareName } from './files';

export function SourceGallery({ lib }: { lib: Library }) {
  const studio = useStudio();
  const { sources, sourcesInfo, selectedSource } = studio;
  const [name, setName] = useState('');
  const [saving, setSaving] = useState(false);
  const roomy = useMediaQuery('(min-width: 1101px)');
  const own = bareName(sourceNameAt(studio, selectedSource));
  const save = async () => {
    setSaving(true);
    try { if (await lib.save(name.trim() || own, selectedSource)) setName(''); } finally { setSaving(false); }
  };
  return (
    <Pane title="In the Studio" padded={false} collapsible={!roomy} defaultOpen={false} className="gallery" actions={<span className="count pr-2">{sources.length}</span>}>
      {!sources.length && <p className="note p-3">No source face is loaded. Load a faceset from the library, or <a className="link" href={hrefOf('studio')}>add a picture in the Studio</a>.</p>}
      <ul className="gallery-faces" aria-label="Source faces">
        {sources.map((src, i) => {
          const label = bareName(sourceNameAt(studio, i)) || `Face ${i + 1}`;
          const info = sourcesInfo[i];
          return (
            <li key={info?.id ?? i} className="roll-row" data-open={i === selectedSource || undefined}>
              <FrameImg src={src} alt="" className="size-10 rounded-control" />
              <button type="button" className="roll-open" aria-pressed={i === selectedSource} onClick={() => { void studio.selectSource(i); }}>
                <span>{label}</span>
                <span>{i === selectedSource ? 'Selected' : ''}{info?.count ? `${i === selectedSource ? ', ' : ''}${info.count} face${info.count === 1 ? '' : 's'}` : ''}</span>
              </button>
              <IconButton icon={UserX} size="sm" label={`Take ${label} out of the Studio`} onClick={() => { void studio.removeSource(i); }} />
            </li>
          );
        })}
      </ul>
      {sources.length > 0 && (
        <form className="grid gap-2 p-3" onSubmit={(e) => { e.preventDefault(); void save(); }}>
          <TextInput label="Save the selected face as" value={name} placeholder={own} maxLength={80} onChange={setName} />
          <Button type="submit" icon={Save} busy={saving} disabled={!own && !name.trim()} why="Type a name first">Save to library</Button>
        </form>
      )}
    </Pane>
  );
}
