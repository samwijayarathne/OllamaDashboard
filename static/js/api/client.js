/**
 * Centralized API client for Ollama Dashboard.
 * Provides a standardized fetch wrapper with unified error handling,
 * Ollama base URL configuration, and request/response interceptors.
 */

const OLLAMA_BASE_URL = window.__OLLAMA_BASE_URL__ || '/api';

/**
 * API client class wrapping fetch with error handling and interceptors.
 */
class OllamaApiClient {
  constructor(baseUrl = OLLAMA_BASE_URL) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
    this._interceptors = {
      request: [],
      response: [],
    };
  }

  /**
   * Register request/response interceptors.
   */
  addInterceptor(type, interceptor) {
    this._interceptors[type].push(interceptor);
  }

  /**
   * Execute interceptors of a given type sequentially.
   */
  async _runInterceptors(type, initialInput) {
    let result = initialInput;
    for (const interceptor of this._interceptors[type]) {
      result = await interceptor(result);
    }
    return result;
  }

  /**
   * Build the full URL for an endpoint.
   */
  _url(endpoint) {
    if (endpoint.startsWith('http')) return endpoint;
    return `${this.baseUrl}${endpoint}`;
  }

  /**
   * Core fetch method with interceptors and error handling.
   */
  async _fetch(endpoint, options = {}) {
    const url = this._url(endpoint);
    let requestInit = { ...options };

    // Run request interceptors
    requestInit = await this._runInterceptors('request', requestInit);

    let response;
    try {
      response = await fetch(url, requestInit);
    } catch (error) {
      throw new ApiError('Network error: unable to reach the Ollama server.', {
        original: error,
        endpoint,
      });
    }

    // Run response interceptors
    response = await this._runInterceptors('response', response);

    if (!response.ok) {
      let errorBody;
      try {
        errorBody = await response.json();
      } catch {
        errorBody = null;
      }

      const message =
        errorBody?.error ||
        `API error: ${response.status} ${response.statusText}`;

      throw new ApiError(message, {
        status: response.status,
        statusText: response.statusText,
        endpoint,
        method: requestInit.method || 'GET',
        body: errorBody,
      });
    }

    // Handle 204 No Content and streaming responses
    if (response.status === 204 || response.headers.get('content-type')?.includes('text/event-stream')) {
      return response;
    }

    return response.json();
  }

  /**
   * GET request.
   */
  async get(endpoint, options = {}) {
    return this._fetch(endpoint, { ...options, method: 'GET' });
  }

  /**
   * POST request with JSON body.
   */
  async post(endpoint, body = null, options = {}) {
    const headers = { 'Content-Type': 'application/json', ...(options.headers || {}) };
    return this._fetch(endpoint, {
      ...options,
      method: 'POST',
      headers,
      body: body !== null ? JSON.stringify(body) : undefined,
    });
  }

  /**
   * DELETE request.
   */
  async delete(endpoint, options = {}) {
    return this._fetch(endpoint, { ...options, method: 'DELETE' });
  }

  /**
   * GET request that returns raw Response (for streaming).
   */
  async getRaw(endpoint, options = {}) {
    const url = this._url(endpoint);
    let requestInit = { ...options, method: 'GET' };
    requestInit = await this._runInterceptors('request', requestInit);

    const response = await fetch(url, requestInit);
    return await this._runInterceptors('response', response);
  }

  /**
   * POST request that returns raw Response (for streaming).
   */
  async postRaw(endpoint, body = null, options = {}) {
    const url = this._url(endpoint);
    const headers = { 'Content-Type': 'application/json', ...(options.headers || {}) };
    let requestInit = {
      ...options,
      method: 'POST',
      headers,
      body: body !== null ? JSON.stringify(body) : undefined,
    };
    requestInit = await this._runInterceptors('request', requestInit);

    const response = await fetch(url, requestInit);
    return await this._runInterceptors('response', response);
  }
}

/**
 * Custom API error class with metadata.
 */
class ApiError extends Error {
  constructor(message, meta = {}) {
    super(message);
    this.name = 'ApiError';
    this.meta = meta;
  }
}

// Export for use in other modules (works with <script> tags)
if (typeof window !== 'undefined') {
  window.OllamaApiClient = OllamaApiClient;
  window.ApiError = ApiError;
}
