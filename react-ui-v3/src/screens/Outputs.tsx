// Finished files: look, compare, check, use again, and go through what a render left open.
import { useReviews } from '@state/queries';
import { Gallery } from '../outputs/Gallery';
import { ReviewDesk } from '../outputs/ReviewDesk';
import { go, useRoute } from '../shell/router';
import { Tabs } from '../ui';
import '../outputs/outputs.css';

export default function Outputs() {
  const { query } = useRoute();
  const { data: reviews } = useReviews();
  const tab = query.tab === 'review' ? 'review' : 'files';
  const open = reviews?.filter((r) => r.open > 0).length;
  return (
    <div className="flex h-full min-h-0 flex-col bg-panel">
      <h1 className="sr-only">Outputs</h1>
      <Tabs label="Outputs" className="flex-1 [&>[role=tabpanel]]:@container [&>[role=tabpanel]]:flex [&>[role=tabpanel]]:flex-col" value={tab} onChange={(id) => go('outputs', id === 'files' ? {} : { tab: id })}
        tabs={[{ id: 'files', label: 'Files' }, { id: 'review', label: 'Review', count: open || undefined }]}>
        {tab === 'files' ? <Gallery /> : <ReviewDesk open={query.review} />}
      </Tabs>
    </div>
  );
}
