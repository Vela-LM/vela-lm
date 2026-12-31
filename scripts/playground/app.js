const $ = selector => document.querySelector(selector);
const els = ['checkpoint', 'tokenizer', 'penalty', 'temperature', 'topK', 'topP', 'maxTokens', 'topN', 'greedy', 'live', 'probabilities', 'debug'].reduce((all, name) => {
  all[name] = $(`#${name}`);
  return all;
}, {});
const answer = $('#answer');
const status = $('#status');
const generation = $('#generation');
const tokens = $('#tokens');
const debugPanel = $('#debugPanel');
const esc = value => (value ?? '').toString().replace(/[&<>]/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[char]));
const pct = number => `${(number * 100).toFixed(2)}%`;

function fill(element, items, value) {
  element.innerHTML = items.map(item => `<option${item === value ? ' selected' : ''}>${esc(item)}</option>`).join('');
}

fetch('/api/config').then(response => response.json()).then(config => {
  fill(els.checkpoint, config.checkpoints, config.checkpoint);
  fill(els.tokenizer, config.tokenizers, config.tokenizer);
  els.penalty.value = config.penalty;
  els.temperature.value = config.temperature;
  els.topK.value = config.topK;
  els.topP.value = config.topP;
  els.maxTokens.value = config.maxNewTokens;
  status.textContent = `${config.device} ready`;
});

document.querySelectorAll('.tab').forEach(button => {
  button.onclick = () => {
    document.querySelectorAll('.tab,.panel').forEach(element => element.classList.remove('active'));
    button.classList.add('active');
    $(`#${button.dataset.tab}`).classList.add('active');
  };
});

$('#send').onclick = async () => {
  const question = $('#question').value.trim();
  if (!question) return;
  $('#send').disabled = true;
  answer.textContent = '';
  generation.innerHTML = '';
  tokens.innerHTML = '';
  debugPanel.innerHTML = '';
  status.textContent = 'Generating...';
  const body = {question, checkpoint: els.checkpoint.value, tokenizer: els.tokenizer.value, penalty: +els.penalty.value, temperature: +els.temperature.value, top_k: +els.topK.value, top_p: +els.topP.value, max_new_tokens: +els.maxTokens.value, top_n: +els.topN.value, greedy: els.greedy.checked, live_visualization: els.live.checked, probability_visualization: els.probabilities.checked, debug_metadata: els.debug.checked};
  try {
    const response = await fetch('/api/generate', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    if (!response.ok) throw Error((await response.json()).detail);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let type = '';
    for (;;) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), {stream: !done});
      let index;
      while ((index = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, index);
        buffer = buffer.slice(index + 2);
        block.split('\n').forEach(line => {
          if (line.startsWith('event:')) type = line.slice(6).trim();
          if (line.startsWith('data:')) render(type, JSON.parse(line.slice(5)));
        });
      }
      if (done) break;
    }
  } catch (error) {
    status.textContent = `Lỗi: ${error.message}`;
  } finally {
    $('#send').disabled = false;
  }
};

function render(type, data) {
  if (type === 'start') {
    tokens.innerHTML = `<table class="token-table"><tr><th>Position</th><th>ID</th><th>Token</th><th>Text</th></tr>${data.prompt.map(token => `<tr><td>${token.position}</td><td>${token.token_id}</td><td>${esc(token.token)}</td><td>${esc(token.text)}</td></tr>`).join('')}</table>`;
    debugPanel.innerHTML = `<p><b>Prompt -> chat template -> token IDs</b></p><pre>${esc(JSON.stringify(data.settings, null, 2))}</pre>`;
  }
  if (type === 'step') {
    answer.textContent = data.generated_text;
    if (els.live.checked) {
      const ranks = data.top_tokens.map(token => `<div class="rank"><span class="${token.selected ? 'selected' : ''}">${esc(token.token)}${token.selected ? ' <- selected' : ''}</span><span class="bar"><i style="width:${Math.min(token.probability * 100, 100)}%"></i></span><span>${pct(token.probability)}</span></div>`).join('');
      generation.insertAdjacentHTML('beforeend', `<article class="step"><b>STEP ${data.step}</b> · <span class="selected">ID ${data.token_id}: ${esc(data.token)}</span> · ${pct(data.probability)}${data.eos ? ' · EOS' : ''}${els.probabilities.checked ? `<div>${ranks}</div>` : ''}</article>`);
    }
    if (data.context) debugPanel.insertAdjacentHTML('beforeend', `<details><summary>Step ${data.step}: ${esc(data.pipeline.filter(Boolean).join(' -> '))}</summary><pre>${esc(JSON.stringify(data.context, null, 2))}</pre></details>`);
  }
  if (type === 'done') status.textContent = 'Complete';
}
