// The angle portfolio: a contact sheet of the best saved face for every way the head can turn. An empty frame is an angle the
// swap has no reference for.
import type { FacesetContents } from '../engine/models/facesetFile';
import { portfolioOf, TILTS, TURNS } from './angles';

export function Portfolio({ data }: { data: FacesetContents }) {
  const { cells, unknown, missing } = portfolioOf(data.members);
  const { total } = data.summary;
  if (unknown === data.members.length) return <p className="note">This file does not say which way its faces look. It was saved in an older format.</p>;
  return (
    <>
      <table className="portfolio">
        <caption className="sr-only">Saved faces by the way they look</caption>
        <thead><tr><th scope="col"><span className="sr-only">Tilt</span></th>{TURNS.map((t) => <th key={t} scope="col">{t}</th>)}</tr></thead>
        <tbody>
          {TILTS.map((tilt, r) => (
            <tr key={tilt}>
              <th scope="row">{tilt}</th>
              {cells.filter((c) => c.tilt === r).map((c) => (
                <td key={c.turn} data-tip={c.best ? `${c.name}: ${c.count} face${c.count === 1 ? '' : 's'}${c.best.score != null ? `, best quality ${c.best.score.toFixed(2)}` : ''}` : `${c.name}: none`}>
                  {c.best && <img src={c.best.url} alt="" />}
                  <span className="figures">{c.count || <span className="sr-only">none</span>}</span>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        {missing.length ? `No face from the ${missing.map((m) => m.toLowerCase()).join(', ').replace(/, ([^,]*)$/, ' or $1')}. Shots from there lean on the nearest angle.` : 'Every turn of the head is covered.'}
        {unknown > 0 && ` ${unknown} face${unknown === 1 ? ' has' : 's have'} no angle in the file.`}
        {total > data.members.length && ` Counted over the first ${data.members.length} of ${total} faces.`}
      </p>
    </>
  );
}
