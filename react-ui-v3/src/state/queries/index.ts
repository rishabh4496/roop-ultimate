// Server-owned lists. Read: `useOutputs()` or `useQuery(queries.outputs())`. Write: `useMutation(writes.deleteOutput)`.
// A finished write marks the lists it changed by itself (queryClient.ts), whoever sent it.
import { clipQueries, clipWrites } from './clip';
import { fileQueries, fileWrites } from './files';
import { machineQueries, machineWrites } from './machine';
import { tuningQueries, tuningWrites } from './tuning';

export const queries = { ...fileQueries, ...machineQueries, ...tuningQueries, ...clipQueries };
export const writes = { ...fileWrites, ...machineWrites, ...tuningWrites, ...clipWrites };

export * from './clip';
export * from './files';
export * from './keys';
export * from './machine';
export * from './tuning';
