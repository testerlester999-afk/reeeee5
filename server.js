// server.js - OpenAI to NVIDIA NIM API Proxy
const express = require('express');
const cors = require('cors');
const axios = require('axios');

const app = express();
const PORT = process.env.PORT || 3000;

// Middleware
app.use(cors());
app.use(express.json({ limit: '20mb' }));

// NVIDIA NIM API configuration
const NIM_API_BASE = process.env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1';
const NIM_API_KEY = process.env.NIM_API_KEY;

// 🔥 REASONING DISPLAY TOGGLE - Shows/hides reasoning in output
const SHOW_REASONING = true; // Set to true to show reasoning with <think> tags

// 🔥 THINKING MODE TOGGLE (master switch) - Enables thinking for the models listed in
// THINKING_MODELS below. Does NOT control DeepSeek V4 or Kimi K3/K3.1 - those use their own
// dedicated toggles since they need different payload shapes.
const ENABLE_THINKING_MODE = true;

// Models that receive the generic thinking parameters when ENABLE_THINKING_MODE is true.
// Matched as a substring of the resolved NIM model id. Models NOT in this list get no
// extra thinking params, which avoids 400 errors on models that don't support them.
const THINKING_MODELS = [
  'qwen3-next-80b-a3b-thinking',
  'nemotron-3-ultra',
  'nemotron-3-nano', // also matches nemotron-3-nano-omni
  'glm-5'
];

// Models where thinking is explicitly switched OFF (faster replies, no <think> block).
// Applies regardless of ENABLE_THINKING_MODE. Remove a model from this list if you want it
// to think. Only use this for models that support the `enable_thinking` switch.
const THINKING_OFF_MODELS = [
  'nemotron-3.5-lightning'
];

// 🔥 PREFILL HANDLING
// "Prefill" in Janitor/Lorebary adds an assistant message at the END of the messages array.
// Most NIM chat templates can't continue a half-finished assistant turn, so the model ends
// its turn immediately and you get an empty reply.
// true  = convert the prefill into an instruction on the last user message (recommended)
// false = send messages untouched (only if you know the model supports real prefill)
const CONVERT_PREFILL = true;

// 🔥 DEEPSEEK V4 REASONING EFFORT - 'none' | 'high' | 'max'
// none = fastest, no extended reasoning (best for snappy roleplay replies)
// high = balanced reasoning (default recommended)
// max  = deepest reasoning, slowest & most tokens (best for hard logic/coding, not RP)
const DEEPSEEK_REASONING_EFFORT = 'high';

// 🔥 KIMI K3 / K3.1 PRO REASONING EFFORT - 'low' | 'high' | 'max'
// IMPORTANT: unlike other models, thinking is ALWAYS ON for Kimi K3 - it cannot
// be disabled. This only controls how DEEP the reasoning goes. 'low' is closest
// to a "fast" mode, but expect it to still be slower than non-thinking models.
// Applies to every model id containing "kimi-k3" (K3 and K3.1 Pro).
const KIMI_K3_REASONING_EFFORT = 'low';

// Model mapping (adjust based on available NIM models)
const MODEL_MAPPING = {
  'gpt-3.5-turbo': 'nvidia/llama-3.1-nemotron-ultra-253b-v1',
  'gpt-4': 'qwen/qwen3-coder-480b-a35b-instruct',
  'gpt-4-turbo': 'moonshotai/kimi-k2-instruct-0905',
  'deepseek-v3.1': 'deepseek-ai/deepseek-v3.1',
  'gpt-oss-120b': 'openai/gpt-oss-120b',
  'gpt-oss-20b': 'openai/gpt-oss-20b',
  'gemini-pro': 'qwen/qwen3-next-80b-a3b-thinking',
  'gemma-4-31b-it': 'google/gemma-4-31b-it',
  'nemotron-3-ultra-550b-a55b': 'nvidia/nemotron-3-ultra-550b-a55b',
  'mistral-medium-3.5-128b': 'mistralai/mistral-medium-3.5-128b',
  'gemma-3n-e4b-it': 'google/gemma-3n-e4b-it',
  'glm-5.2': 'z-ai/glm-5.2',
  'deepseek-v4-pro': 'deepseek-ai/deepseek-v4-pro',
  'deepseek-v4-flash-0731': 'deepseek-ai/deepseek-v4-flash-0731',
  'deepseek-v4-pro-0813': 'deepseek-ai/deepseek-v4-pro-0813',
  'kimi-k3': 'moonshotai/kimi-k3',
  'glm-5.3-flash': 'z-ai/glm-5.3-flash',
  'deepseek-v4.1-flash': 'deepseek-ai/deepseek-v4.1-flash',

  // Kimi K3.1 Pro (id confirmed from NVIDIA's own API sample)
  'kimi-k3.1-pro': 'moonshotai/kimi-k3.1-pro',

  // Nemotron (ids confirmed from NVIDIA docs / catalog)
  'nemotron-3.5-lightning': 'nvidia/nemotron-3.5-lightning-30b-a3b',
  'nemotron-3-nano-omni': 'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning',

  // NOTE: this id was taken from the page URL, NOT from the code sample. Open the model
  // page on build.nvidia.com, check the `model` line in the sample, and fix it if it differs.
  'mistral-large-4': 'mistralai/mistral-large-4-1t-a52b'
};

// Cache for unmapped model names so we only probe NVIDIA once per name
const modelCache = new Map();

const has = (v) => v !== undefined && v !== null;

// Health check endpoint
app.get('/health', (req, res) => {
  res.json({
    status: 'ok',
    service: 'OpenAI to NVIDIA NIM Proxy',
    reasoning_display: SHOW_REASONING,
    thinking_mode: ENABLE_THINKING_MODE,
    convert_prefill: CONVERT_PREFILL,
    deepseek_v4_reasoning_effort: DEEPSEEK_REASONING_EFFORT,
    kimi_k3_reasoning_effort: KIMI_K3_REASONING_EFFORT
  });
});

// List models endpoint (OpenAI compatible)
app.get('/v1/models', (req, res) => {
  const models = Object.keys(MODEL_MAPPING).map(model => ({
    id: model,
    object: 'model',
    created: Date.now(),
    owned_by: 'nvidia-nim-proxy'
  }));

  res.json({
    object: 'list',
    data: models
  });
});

// Helper: resolve the requested model name to a real NIM model id.
// 1) mapped name  2) real NIM id that NVIDIA accepts (cached)  3) size-based fallback
// Only definitive answers are cached (success or "model not found"), so a temporary
// rate limit or network error can't lock a name onto the fallback model forever.
async function resolveModel(requested) {
  if (MODEL_MAPPING[requested]) return MODEL_MAPPING[requested];
  if (modelCache.has(requested)) return modelCache.get(requested);

  let resolved = null;
  let cacheable = false;

  try {
    const probe = await axios.post(`${NIM_API_BASE}/chat/completions`, {
      model: requested,
      messages: [{ role: 'user', content: 'test' }],
      max_tokens: 1
    }, {
      headers: { 'Authorization': `Bearer ${NIM_API_KEY}`, 'Content-Type': 'application/json' },
      validateStatus: (status) => status < 500,
      timeout: 15000
    });

    if (probe.status >= 200 && probe.status < 300) {
      resolved = requested;
      cacheable = true;
    } else if (probe.status === 404) {
      cacheable = true; // NVIDIA says this model doesn't exist
    }
  } catch (e) {
    // network error / timeout: use the fallback below, but don't cache it
  }

  if (!resolved) {
    const modelLower = String(requested || '').toLowerCase();
    if (modelLower.includes('gpt-4') || modelLower.includes('claude-opus') || modelLower.includes('405b')) {
      resolved = 'meta/llama-3.1-405b-instruct';
    } else if (modelLower.includes('claude') || modelLower.includes('gemini') || modelLower.includes('70b')) {
      resolved = 'meta/llama-3.1-70b-instruct';
    } else {
      resolved = 'meta/llama-3.1-8b-instruct';
    }
  }

  if (cacheable) modelCache.set(requested, resolved);
  return resolved;
}

// Helper: convert a trailing assistant "prefill" message into an instruction on the
// last user message. Returns { messages, converted }.
function handlePrefill(messages) {
  if (!CONVERT_PREFILL || messages.length === 0) return { messages, converted: false };

  const last = messages[messages.length - 1];
  if (!last || last.role !== 'assistant' || typeof last.content !== 'string' || !last.content.trim()) {
    return { messages, converted: false };
  }

  // Copy so we never mutate req.body
  const msgs = messages.slice(0, -1).map(m => ({ ...m }));
  const instruction =
    '[Continue your reply directly from the opening text below. ' +
    'Do not repeat the opening text and do not mention this instruction. Opening text:]\n' +
    last.content;

  const prev = msgs[msgs.length - 1];
  if (prev && prev.role === 'user' && typeof prev.content === 'string') {
    prev.content += '\n\n' + instruction;
  } else {
    msgs.push({ role: 'user', content: instruction });
  }

  return { messages: msgs, converted: true };
}

// Helper: build the correct reasoning/thinking params for a given resolved NIM model.
// Different model families expect different payload shapes, so this branches per family
// instead of applying one generic toggle to everything.
function buildReasoningParams(nimModel) {
  const isDeepseekV4 = nimModel.includes('deepseek-v4');
  const isKimiK3 = nimModel.includes('kimi-k3'); // matches K3 and K3.1 Pro

  if (isDeepseekV4) {
    if (DEEPSEEK_REASONING_EFFORT === 'none') {
      return {}; // No extra params, fastest mode
    }
    // DeepSeek V4 on NIM needs both fields set at the payload root to
    // reliably trigger reasoning - some deployments hang without both.
    return {
      chat_template_kwargs: { enable_thinking: true, thinking: true },
      reasoning_effort: DEEPSEEK_REASONING_EFFORT // 'high' or 'max'
    };
  }

  if (isKimiK3) {
    // Thinking can't be turned off for K3 - only the effort level is configurable,
    // sent as a plain top-level field (no chat_template_kwargs wrapper needed).
    return {
      reasoning_effort: KIMI_K3_REASONING_EFFORT // 'low' | 'high' | 'max'
    };
  }

  // Explicitly switch thinking off for models in THINKING_OFF_MODELS
  if (THINKING_OFF_MODELS.some(m => nimModel.includes(m))) {
    return {
      chat_template_kwargs: { enable_thinking: false }
    };
  }

  if (ENABLE_THINKING_MODE && THINKING_MODELS.some(m => nimModel.includes(m))) {
    return {
      chat_template_kwargs: { thinking: true, enable_thinking: true }
    };
  }

  return {};
}

// Helper: read NVIDIA's real error body. For streaming requests axios gives the error
// body as a stream, so it has to be collected before it can be parsed.
async function extractNimError(error) {
  const data = error.response?.data;
  if (!data) return null;

  if (typeof data.on === 'function') {
    try {
      const raw = await new Promise((resolve, reject) => {
        let s = '';
        data.on('data', (c) => { s += c.toString(); });
        data.on('end', () => resolve(s));
        data.on('error', reject);
      });
      try { return JSON.parse(raw); } catch (e) { return { message: raw }; }
    } catch (e) {
      return null;
    }
  }
  return data;
}

// Chat completions endpoint (main proxy)
app.post('/v1/chat/completions', async (req, res) => {
  try {
    const {
      model, messages, temperature, max_tokens, stream,
      top_p, top_k, frequency_penalty, presence_penalty, stop
    } = req.body;

    if (!Array.isArray(messages)) {
      return res.status(400).json({
        error: { message: '`messages` must be an array', type: 'invalid_request_error', code: 400 }
      });
    }

    const nimModel = await resolveModel(model);
    const prefill = handlePrefill(messages);

    // Transform OpenAI request to NIM format
    const nimRequest = {
      model: nimModel,
      messages: prefill.messages,
      temperature: temperature ?? 0.6,
      max_tokens: max_tokens || 9024,
      ...(has(top_p) && { top_p }),
      ...(has(top_k) && { top_k }),
      ...(has(frequency_penalty) && { frequency_penalty }),
      ...(has(presence_penalty) && { presence_penalty }),
      ...(has(stop) && { stop }),
      ...buildReasoningParams(nimModel),
      stream: stream || false
    };

    console.log(
      `[req] ${model} -> ${nimModel} | stream=${!!stream} | msgs=${nimRequest.messages.length}` +
      ` | prefill_converted=${prefill.converted} | max_tokens=${nimRequest.max_tokens}`
    );

    // Make request to NVIDIA NIM API
    const response = await axios.post(`${NIM_API_BASE}/chat/completions`, nimRequest, {
      headers: {
        'Authorization': `Bearer ${NIM_API_KEY}`,
        'Content-Type': 'application/json'
      },
      responseType: stream ? 'stream' : 'json'
    });

    if (stream) {
      // Handle streaming response with reasoning
      res.setHeader('Content-Type', 'text/event-stream');
      res.setHeader('Cache-Control', 'no-cache');
      res.setHeader('Connection', 'keep-alive');
      res.setHeader('X-Accel-Buffering', 'no');
      if (res.flushHeaders) res.flushHeaders();

      let buffer = '';
      let reasoningStarted = false;
      let contentChars = 0;
      let reasoningChars = 0;
      let finishReason = null;

      // Stop the upstream request if the client disconnects early (saves credits)
      res.on('close', () => {
        if (!res.writableEnded) response.data.destroy();
      });

      const handleLine = (line) => {
        if (!line.startsWith('data:')) return;
        const payload = line.slice(5).trim();

        if (payload === '[DONE]') {
          res.write('data: [DONE]\n\n');
          return;
        }

        try {
          const data = JSON.parse(payload);
          const choice = data.choices?.[0];

          if (choice?.delta) {
            // Newer servers may name this field `reasoning` instead of `reasoning_content`
            const reasoning = choice.delta.reasoning_content ?? choice.delta.reasoning;
            const content = choice.delta.content;

            if (reasoning) reasoningChars += reasoning.length;
            if (content) contentChars += content.length;
            if (choice.finish_reason) finishReason = choice.finish_reason;

            let out = '';

            if (SHOW_REASONING) {
              if (reasoning) {
                out += reasoningStarted ? reasoning : '<think>\n' + reasoning;
                reasoningStarted = true;
              }
              if (content) {
                if (reasoningStarted) {
                  out += '\n</think>\n\n';
                  reasoningStarted = false;
                }
                out += content;
              }
              // Model finished while still "thinking" (no final answer): close the tag
              // so the client doesn't hide the whole message.
              if (choice.finish_reason && reasoningStarted) {
                out += '\n</think>';
                reasoningStarted = false;
              }
            } else if (content) {
              out = content;
            }

            choice.delta.content = out;
            delete choice.delta.reasoning_content;
            delete choice.delta.reasoning;
          }

          res.write(`data: ${JSON.stringify(data)}\n\n`);
        } catch (e) {
          res.write(line + '\n\n');
        }
      };

      response.data.on('data', (chunk) => {
        buffer += chunk.toString();
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        lines.forEach(handleLine);
      });

      response.data.on('end', () => {
        if (buffer.trim()) handleLine(buffer);

        if (contentChars === 0) {
          console.warn(
            `[empty reply] ${nimModel} | reasoning_chars=${reasoningChars} | finish_reason=${finishReason}` +
            ` | prefill_converted=${prefill.converted} | If finish_reason is "length", raise max_tokens.`
          );
        }
        res.end();
      });

      response.data.on('error', (err) => {
        console.error('Stream error:', err);
        res.end();
      });
    } else {
      // Transform NIM response to OpenAI format with reasoning
      const openaiResponse = {
        id: `chatcmpl-${Date.now()}`,
        object: 'chat.completion',
        created: Math.floor(Date.now() / 1000),
        model: model,
        choices: response.data.choices.map(choice => {
          let fullContent = choice.message?.content || '';
          const reasoning = choice.message?.reasoning_content ?? choice.message?.reasoning;

          if (!fullContent) {
            console.warn(
              `[empty reply] ${nimModel} | finish_reason=${choice.finish_reason}` +
              ` | has_reasoning=${!!reasoning} | prefill_converted=${prefill.converted}`
            );
          }

          if (SHOW_REASONING && reasoning) {
            fullContent = '<think>\n' + reasoning + '\n</think>\n\n' + fullContent;
          }

          return {
            index: choice.index,
            message: {
              role: choice.message.role,
              content: fullContent
            },
            finish_reason: choice.finish_reason
          };
        }),
        usage: response.data.usage || {
          prompt_tokens: 0,
          completion_tokens: 0,
          total_tokens: 0
        }
      };

      res.json(openaiResponse);
    }

  } catch (error) {
    // Read NVIDIA's real error body (works for both normal and streaming requests)
    const nimBody = await extractNimError(error);
    const nimError = nimBody?.error || nimBody;

    console.error('Proxy error:', error.message);
    if (error.response) {
      console.error('NIM API status:', error.response.status);
      console.error('NIM API response:', JSON.stringify(nimBody, null, 2));
    }

    if (res.headersSent) return res.end();

    res.status(error.response?.status || 500).json({
      error: {
        message: nimError?.message || nimError?.detail || error.message || 'Internal server error',
        type: nimError?.type || 'invalid_request_error',
        code: error.response?.status || 500,
        details: nimError || null
      }
    });
  }
});

// Catch-all for unsupported endpoints
app.all('*', (req, res) => {
  res.status(404).json({
    error: {
      message: `Endpoint ${req.path} not found`,
      type: 'invalid_request_error',
      code: 404
    }
  });
});

// Error handler: return JSON instead of Express's default HTML page
// (e.g. when a request body is too large or malformed)
app.use((err, req, res, next) => {
  console.error('Express error:', err.message);
  if (res.headersSent) return next(err);
  res.status(err.status || 400).json({
    error: {
      message: err.message || 'Bad request',
      type: err.type || 'invalid_request_error',
      code: err.status || 400
    }
  });
});

app.listen(PORT, () => {
  console.log(`OpenAI to NVIDIA NIM Proxy running on port ${PORT}`);
  console.log(`Health check: http://localhost:${PORT}/health`);
  console.log(`Reasoning display: ${SHOW_REASONING ? 'ENABLED' : 'DISABLED'}`);
  console.log(`Thinking mode (generic): ${ENABLE_THINKING_MODE ? 'ENABLED' : 'DISABLED'}`);
  console.log(`Prefill conversion: ${CONVERT_PREFILL ? 'ENABLED' : 'DISABLED'}`);
  console.log(`DeepSeek V4 reasoning effort: ${DEEPSEEK_REASONING_EFFORT}`);
  console.log(`Kimi K3 reasoning effort: ${KIMI_K3_REASONING_EFFORT}`);
});
