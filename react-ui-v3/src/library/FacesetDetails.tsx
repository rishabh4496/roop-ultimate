// One saved faceset: its angles, its faces with their scores, its name and tags, and what can be done with the file.
import { useState } from 'react';
import { Copy, Download, FolderOpen, RefreshCw, Tag, Trash2, UserPlus, X } from 'lucide-react';
import type { FacesetEntry } from '../engine';
import { ago, bytes, when } from '../engine/models/format';
import { copyText } from '../engine/models/outputActions';
import { useFacesetMembers } from '../engine/useFacesetMembers';
import type { FacesetTags, Library } from '../engine/useLibrary';
import { openFolderOf } from '../outputs/files';
import { Facts } from '../screens/desk';
import { Button, FrameImg, IconButton, Section, Skeleton, TextInput } from '../ui';
import { exportHref } from './files';
import { Portfolio } from './Portfolio';

export function TagForm({ label, all, onAdd }: { label: string; all: readonly string[]; onAdd: (tag: string) => void }) {
  const [tag, setTag] = useState('');
  return (
    <form className="flex items-center gap-1" onSubmit={(e) => { e.preventDefault(); if (tag.trim()) onAdd(tag); setTag(''); }}>
      <TextInput label={label} hideLabel className="w-36" placeholder={label} list="library-tags" value={tag} maxLength={24} onChange={setTag} />
      <datalist id="library-tags">{all.map((t) => <option key={t} value={t}>{t}</option>)}</datalist>
      <Button type="submit" icon={Tag} disabled={!tag.trim()} why="Type a tag first">Tag</Button>
    </form>
  );
}

export function FacesetDetails({ entry, lib, tags, onRename, onDelete }: { entry: FacesetEntry; lib: Library; tags: FacesetTags; onRename: (name: string) => void; onDelete: () => void }) {
  const { loading, error, data } = useFacesetMembers(entry);
  const [busy, setBusy] = useState('');
  const mine = tags.of(entry.filename);
  const during = async (what: string, act: () => Promise<unknown>) => { setBusy(what); try { await act(); } finally { setBusy(''); } };
  return (
    <>
      <div className="grid gap-3 border-b border-line p-3">
        <div className="flex items-center gap-3">
          <FrameImg src={entry.thumb || null} alt="" className="size-16 flex-none rounded-control" />
          <TextInput className="min-w-0 flex-1" label="Name" value={entry.name} onCommit={(v) => { if (v.trim() && v.trim() !== entry.name) onRename(v.trim()); }} />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="key" icon={UserPlus} busy={busy === 'load'} onClick={() => { void during('load', () => lib.loadInto(entry)); }}>Load into Studio</Button>
          <a className="push" data-variant="plain" href={exportHref(entry)} download={entry.filename}><Download aria-hidden="true" />Export</a>
          <IconButton icon={FolderOpen} label="Show in its folder" onClick={() => { void openFolderOf(entry.path); }} />
          <IconButton icon={RefreshCw} label="Pick the thumbnail again" busy={busy === 'thumb'} onClick={() => { void during('thumb', () => lib.rebuildThumb(entry)); }} />
          <IconButton icon={Copy} label="Copy the path" onClick={() => { void copyText(entry.path, 'Path copied'); }} />
          <span className="flex-1" />
          <Button variant="danger" icon={Trash2} onClick={onDelete}>Delete</Button>
        </div>
      </div>
      <Section title="Angles">
        {loading ? <Skeleton lines={3} height={48} gap={4} label="Reading the saved faces" /> : error ? <p className="wrong" role="alert">The faces could not be read: {error}</p>
          : data && (data.members.length ? <Portfolio data={data} /> : <p className="note">This file holds no face pictures</p>)}
      </Section>
      {!!data?.members.length && (
        <Section title="Faces" aside={<span className="count">{data.summary.total}</span>}>
          <ul className="m-0 grid list-none grid-cols-4 gap-2 p-0">
            {data.members.map((m) => (
              <li key={m.name}>
                <img src={m.url} alt={`Saved face ${m.name}`} className="aspect-square w-full rounded-control object-cover" />
                <span className="count">{m.score == null ? 'no score' : m.score.toFixed(2)}</span>
              </li>
            ))}
          </ul>
          {data.summary.total > data.members.length && <p className="note">The first {data.members.length} of {data.summary.total}</p>}
        </Section>
      )}
      <Section title="Tags" aside={<span className="note">Kept in this browser</span>}>
        {mine.length > 0 && <div className="flex flex-wrap gap-1">{mine.map((t) => <Button key={t} size="sm" tip="Remove the tag" aria-label={`Remove the tag ${t}`} onClick={() => tags.remove(entry.filename, t)}>{t}<X aria-hidden="true" /></Button>)}</div>}
        <TagForm label="Add a tag" all={tags.all} onAdd={(t) => tags.add([entry.filename], t)} />
      </Section>
      <Section title="File">
        <Facts rows={[
          ['Faces', <span key="f" className="figures">{entry.faces ?? 'not counted'}</span>],
          ['Average quality', data?.summary.average != null ? <span className="figures">{data.summary.average.toFixed(2)}</span> : null],
          ['Left out when built', data?.summary.rejected ? <span className="figures">{data.summary.rejected}</span> : null],
          ['Built from', data?.summary.sourceName], ['Size', <span key="s" className="figures">{bytes(entry.size)}</span>],
          ['Saved', `${when(entry.mtime)} (${ago(entry.mtime)})`], ['Path', <span key="p" className="figures">{entry.path}</span>],
        ]} />
      </Section>
    </>
  );
}
