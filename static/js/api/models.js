/**
 * API service for model CRUD operations: list, pull, create, delete, and copy.
 */
(function () {
  "use strict";


const client = new OllamaApiClient();

/**
 * Get list of downloaded models (alias for getTags).
 * @returns {Promise<Array>}
 */
async function listModels() {
  return client.get('/api/tags');
}

/**
 * Pull a model from the Ollama library.
 * @param {string} model - Model name (e.g., "llama3.2", "mistral")
 * @returns {Promise<object>} Pull status with status field
 */
async function pullModel(model) {
  return client.post('/api/pull', { name: model });
}

/**
 * Create a new model from a Modelfile.
 * @param {object} params
 * @param {string} params.model - Model name to create
 * @param {string} params.modelfile - Modelfile content
 * @returns {Promise<object>}
 */
async function createModel({ model, modelfile }) {
  return client.post('/api/create', {
    model,
    modelfile,
  });
}

/**
 * Delete a model.
 * @param {string} model - Model name to delete
 * @returns {Promise<void>}
 */
async function deleteModel(model) {
  await client.delete(`/api/delete?model=${encodeURIComponent(model)}`);
}

/**
 * Copy/duplicate a model.
 * @param {object} params
 * @param {string} params.source - Source model name
 * @param {string} params.destination - Destination model name
 * @returns {Promise<object>}
 */
async function copyModel({ source, destination }) {
  return client.post('/api/copy', { source, destination });
}

/**
 * Check if a model exists locally.
 * @param {string} model - Model name
 * @returns {Promise<boolean>}
 */
async function modelExists(model) {
  const tags = await listModels();
  if (!tags || !tags.models) return false;
  return tags.models.some(
    (m) => m.name === model || m.name.startsWith(`${model}:`)
  );
}

// Export for use in other modules
if (typeof window !== 'undefined') {
  window.apiModels = {
    listModels,
    pullModel,
    createModel,
    deleteModel,
    copyModel,
    modelExists,
  };
}

})();
