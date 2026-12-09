/**
 * API service for system-level endpoints: health, config, tags, and info.
 */
(function () {
  "use strict";


const client = new OllamaApiClient();

/**
 * Check if the Ollama server is reachable.
 * @returns {Promise<boolean>}
 */
async function checkHealth() {
  try {
    const data = await client.get('/api/health');
    return data?.loaded === true || data?.alive === true;
  } catch (error) {
    return false;
  }
}

/**
 * Get full health status object.
 * @returns {Promise<object>}
 */
async function getHealthStatus() {
  return client.get('/api/health');
}

/**
 * Get Ollama server configuration (version, port, etc.).
 * @returns {Promise<object>}
 */
async function getServerInfo() {
  return client.get('/api/info');
}

/**
 * Get Ollama tags (list of downloaded models).
 * @returns {Promise<Array>} Array of model tag objects
 */
async function getTags() {
  return client.get('/api/tags');
}

/**
 * Get server system info (CPU, RAM, GPU, disk).
 * @returns {Promise<object>}
 */
async function getSystemInfo() {
  return client.get('/api/system');
}

// Export for use in other modules
if (typeof window !== 'undefined') {
  window.apiSystem = {
    checkHealth,
    getHealthStatus,
    getServerInfo,
    getTags,
    getSystemInfo,
  };
}

})();
