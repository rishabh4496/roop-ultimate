import Models from './Models';

// Model Center is the Readiness tab of Models now. The route (#/model-center, the M key) still lands here, so it
// keeps working; the readiness content itself lives in Models.jsx, with one source for the model lists and readiness.
export default function ModelCenter() {
  return <Models initialTab="readiness" />;
}
