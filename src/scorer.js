// Logistic-regression scorer. The weights come from training/train.mjs and are
// exported to model.json; nothing here is fitted at runtime.

import { FEATURE_NAMES, featurize } from './features.js';

export function loadModel(json) {
  if (json.feature_names.join('|') !== FEATURE_NAMES.join('|')) {
    throw new Error('model feature order does not match features.js');
  }
  return json;
}

export function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

export function scoreRaw(model, raw) {
  let z = model.bias;
  for (let i = 0; i < raw.length; i++) {
    z += model.weights[i] * ((raw[i] - model.mean[i]) / (model.std[i] || 1));
  }
  return { p: sigmoid(z), z };
}

export function scoreCandidate(model, input) {
  const raw = featurize(input);
  const { z, p } = scoreRaw(model, raw);
  return { z, p, raw };
}
