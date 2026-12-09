/**
 * API service for chat completions and message history.
 */
(function () {
  "use strict";


const client = new OllamaApiClient();

/**
 * Send a chat completion request with streaming support.
 * @param {object} params
 * @param {string} params.model - Model name
 * @param {Array} params.messages - Array of message objects
 * @param {object} [params.options] - Model options (temperature, etc.)
 * @param {boolean} [params.stream=true] - Whether to stream responses
 * @param {function} [params.onChunk] - Callback for each streamed chunk
 * @param {function} [params.onDone] - Callback when stream completes
 * @param {function} [params.onError] - Callback on error
 * @returns {Promise<object|null>} Non-streamed response or null
 */
async function chatCompletion({
  model,
  messages,
  options,
  stream = true,
  onChunk = null,
  onDone = null,
  onError = null,
}) {
  const body = {
    model,
    messages,
    stream: stream ? true : false,
  };
  if (options) {
    body.options = options;
  }

  if (!stream) {
    return client.post('/api/chat', body);
  }

  // Streaming path
  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      const apiError = new ApiError(
        errData.error || `HTTP ${response.status}`,
        response.status,
        '/api/chat',
        'POST'
      );
      if (onError) onError(apiError);
      throw apiError;
    }

    if (!response.body) {
      const err = new ApiError('Streaming not supported', 500, '/api/chat', 'POST');
      if (onError) onError(err);
      throw err;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let fullContent = '';
    let done = false;

    while (!done) {
      const { value, done: readerDone } = await reader.read();
      if (readerDone) {
        done = true;
        break;
      }

      const chunk = decoder.decode(value, { stream: true });
      const lines = chunk.split('\n');

      for (const line of lines) {
        if (!line.trim()) continue;
        try {
          const parsed = JSON.parse(line);
          if (parsed.done) {
            if (onDone) onDone(parsed);
            continue;
          }
          if (parsed.message?.content) {
            fullContent += parsed.message.content;
            if (onChunk) onChunk(parsed.message.content, parsed);
          }
        } catch (parseErr) {
          // Skip unparseable lines
        }
      }
    }

    return { content: fullContent };
  } catch (error) {
    if (onError) onError(error);
    throw error;
  }
}

/**
 * Send a simple prompt (non-chat, single message).
 * @param {object} params
 * @param {string} params.model - Model name
 * @param {string} params.prompt - Prompt text
 * @param {boolean} [params.stream=true]
 * @param {function} [params.onChunk]
 * @param {function} [params.onDone]
 * @param {function} [params.onError]
 * @returns {Promise<object|null>}
 */
async function generate({
  model,
  prompt,
  stream = true,
  onChunk = null,
  onDone = null,
  onError = null,
}) {
  const body = { model, prompt, stream };

  if (!stream) {
    return client.post('/api/generate', body);
  }

  try {
    const response = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      const apiError = new ApiError(
        errData.error || `HTTP ${response.status}`,
        response.status,
        '/api/generate',
        'POST'
      );
      if (onError) onError(apiError);
      throw apiError;
    }

    if (!response.body) {
      const err = new ApiError('Streaming not supported', 500, '/api/generate', 'POST');
      if (onError) onError(err);
      throw err;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let fullContent = '';
    let done = false;

    while (!done) {
      const { value, done: readerDone } = await reader.read();
      if (readerDone) {
        done = true;
        break;
      }

      const chunk = decoder.decode(value, { stream: true });
      const lines = chunk.split('\n');

      for (const line of lines) {
        if (!line.trim()) continue;
        try {
          const parsed = JSON.parse(line);
          if (parsed.done) {
            if (onDone) onDone(parsed);
            continue;
          }
          if (parsed.response) {
            fullContent += parsed.response;
            if (onChunk) onChunk(parsed.response, parsed);
          }
        } catch (parseErr) {
          // Skip unparseable lines
        }
      }
    }

    return { response: fullContent };
  } catch (error) {
    if (onError) onError(error);
    throw error;
  }
}

// Export for use in other modules
if (typeof window !== 'undefined') {
  window.apiChat = {
    chatCompletion,
    generate,
  };
}

})();
