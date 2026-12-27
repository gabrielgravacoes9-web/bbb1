import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';

const context = { window: {} };
vm.runInNewContext(fs.readFileSync('config.js', 'utf8'), context);
const { supabaseUrl, supabaseKey } = context.window.CONTEST_CONFIG;
const token = process.env.TEXTURE_FREE_TOKEN;
if (!supabaseUrl || !supabaseKey || !token) throw new Error('Configuração ausente.');
async function rpc(name, body) {
  const response = await fetch(supabaseUrl + '/rest/v1/rpc/' + name, {
    method: 'POST',
    headers: { apikey: supabaseKey, 'Content-Type': 'application/json' },
    body: JSON.stringify({ p_token: token, ...body }),
    signal: AbortSignal.timeout(30000)
  });
  if (!response.ok) throw new Error('Falha no banco: HTTP ' + response.status);
  const raw = await response.text();
  return raw ? JSON.parse(raw) : null;
}
const entries = await rpc('texture_free_batch', {});
if (!entries?.length) { console.log('Nenhuma inscrição pendente.'); process.exit(0); }

const { pipeline, RawImage, env } = await import('@huggingface/transformers');
env.cacheDir = path.resolve('.model-cache');
const classify = await pipeline('image-classification', 'onnx-community/nsfw_image_detection-ONNX', {
  dtype: 'fp32'
});
let count = 0;
for (const entry of entries) {
  try {
    const bytes = Buffer.from(entry.image.replace(/^data:image\/png;base64,/, ''), 'base64');
    const image = await RawImage.fromBlob(new Blob([bytes], { type: 'image/png' }));
    const predictions = await classify(image, { top_k: 2 });
    const normal = predictions.find(p => p.label.toLowerCase() === 'normal');
    const nsfw = predictions.find(p => p.label.toLowerCase() === 'nsfw');
    if (!normal || !nsfw) throw new Error('Rótulos inesperados');
    const safe = normal.score >= 0.98 && nsfw.score <= 0.02;
    await rpc('texture_free_finish', { p_id: entry.id, p_safe: safe });
    count++;
  } catch {
    // Mantém a inscrição oculta e tenta novamente na próxima execução.
    console.log('Uma inscrição não pôde ser analisada nesta execução.');
  }
}
console.log('Inscrições processadas: ' + count);
