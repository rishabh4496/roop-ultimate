// The engine restarted, so it no longer knows the preview permission this window holds: previews must come back without a reload.
import { answerWith, ok, pretendEngine } from './unit-engine-env';

export default async function () {
  const { authorizePreview, dropRefusedAuthorization, forgetAuthorizations, revokePreviewAuthorization } = await import('../src/engine/consent');
  const { postJSON } = await import('../src/engine/api');
  const { requestKey } = await import('../src/engine/payload');
  await revokePreviewAuthorization().catch(() => {});
  forgetAuthorizations();
  let given = 0;
  let known = '';
  pretendEngine((path, body) => {
    if (path === '/api/preview/authorize') { known = `token-${++given}`; return { preview_consent_id: known }; }
    if (path === '/api/preview/consent/revoke') return body.preview_consent_id === known ? {} : { httpStatus: 404, message: 'preview authorization not found' };
    return body.preview_consent_id === known ? { image: 'x' } : { httpStatus: 403, message: 'preview authorization is unavailable or revoked', consent_required: true };
  });
  const off = answerWith(() => true);
  const studio = { sources: [], targets: [] } as never;
  const scope = { target_media_id: 'restart-clip', selected_source_id: 'a' };
  const first = await authorizePreview(scope, studio);
  known = ''; // the restart
  ok('the dead permission is used once more and refused', await authorizePreview(scope, studio) === first);
  await postJSON('/api/preview', { preview_consent_id: first }).then(() => ok('refused', false), dropRefusedAuthorization);
  ok('then a new one is fetched', await authorizePreview(scope, studio) === 'token-2');
  known = '';
  await revokePreviewAuthorization();
  ok('giving back a permission the engine forgot does not block the next', await authorizePreview(scope, studio) === 'token-3');
  await revokePreviewAuthorization();
  off();

  const body = (request_id: string, blend: number) => ({ blend, preview_consent_id: request_id, processing_selection: { request_id } });
  ok('the same picture has the same cache key, whatever the request ids', requestKey(body('a', 1)) === requestKey(body('b', 1)) && requestKey(body('a', 1)) !== requestKey(body('a', 2)));
}
