// The ruler: the same reading as `./mq.sh probe front Z` (kit/mq/ref.py runs()), on the same drawing.
const $ = s => document.querySelector(s), SVG = (t, a, txt) => { const e = document.createElementNS('http://www.w3.org/2000/svg', t); for (const k in a) e.setAttribute(k, a[k]); if (txt !== undefined) e.textContent = txt; return e }
const sheet = $('#sheet'), drawing = $('#drawing'), ruler = $('#ruler'), out = $('#probe'), W = 922, H = 1357
const X = px => (px / W - .5) * .72, Z = py => 1.03 - py / H * 1.06, f3 = v => (v < 0 ? '-' : '+') + Math.abs(v).toFixed(3)
let data
function runs(y) {
  const at = i => { const o = (y * W + i) * 4; return data[o + 3] < 128 ? null : [data[o], data[o + 1], data[o + 2]] }, R = []
  for (let i = 1, s = 0; i <= W; i++) {
    const p = at(i - 1), q = i < W ? at(i) : 0
    if (q === 0 || !p !== !q || (p && Math.max(...p.map((v, k) => Math.abs(v - q[k]))) > 14)) {
      if (i - s >= 2 && p) { const m = [0, 0, 0]; for (let j = s; j < i; j++) at(j).forEach((v, k) => m[k] += v / (i - s)); R.push([s, i - 1, '#' + m.map(v => Math.floor(v).toString(16).padStart(2, '0')).join('')]) }
      s = i
    }
  }
  return R
}
function probe(y) {
  if (!data) return
  y = Math.min(H - 1, Math.max(0, Math.round(y))); const R = runs(y), left = R.filter(r => r[1] > W / 2)
  ruler.replaceChildren(SVG('line', { x1: 0, x2: W, y1: y, y2: y, stroke: '#b23a2c', 'stroke-width': 2.5 }), ...R.map(r => SVG('path', { d: `M${r[0]} ${y - 13}V${y + 13}`, stroke: '#b23a2c', 'stroke-width': 2 })))
  out.innerHTML = `<b>probe front ${Z(y).toFixed(3)}</b><br>` + (left.length ? left.map(r => `<span><i style="background:${r[2]}"></i>${f3(Math.max(0, X(r[0])))}..${f3(X(r[1]))} ${r[2]}</span>`).join('') + '<br><em>her left half; the other is nearly its mirror</em>' : 'nothing on this line')
}
function ready() { const c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(drawing, 0, 0, W, H); try { data = g.getImageData(0, 0, W, H).data } catch { out.textContent = 'This browser does not let the page read its own picture.'; return } probe((1.03 - .722) / 1.06 * H) }
drawing.complete && drawing.naturalWidth ? ready() : drawing.addEventListener('load', ready)
const move = e => { const b = sheet.getBoundingClientRect(); probe((e.clientY - b.top) / b.height * H) }
sheet.addEventListener('pointermove', move); sheet.addEventListener('pointerdown', move)

// The wipe
const wipe = $('#wipe'), set = () => sheet.style.setProperty('--w', wipe.value + '%')
wipe.addEventListener('input', set); set()
document.querySelectorAll('[name=layer]').forEach(r => r.addEventListener('change', () => { $('#over').src = `img/${r.value}.webp`; $('#tagr').textContent = { tex: 'model', clay: 'clay', wire: 'wire' }[r.value] }))

// The profile: measured range (kit/mq/gates.json, chibi) and Kaede's own line (her model.py)
{
  const s = $('#profile'), band = [[.1, .13, .32], [.2, .07, .26], [.4, 0, .18], [.8, 0, .22], [1, .04, .24], [1.2, .04, .24], [1.4, 0, .24], [1.6, -.03, .21], [1.8, -.03, .18]]
  const me = [[0, .349], [.058, .286], [.164, .217], [.27, .148], [.376, .094], [.481, .063], [.587, .048], [.677, .049], [.799, .106], [.905, .125], [1.011, .125], [1.116, .11], [1.222, .09], [1.328, .065], [1.476, .04], [1.688, .024], [1.9, .028]]
  const x = d => 130 + d * 700, y = h => 372 - h * 190, P = a => a.map(p => p.map(v => v.toFixed(1)).join(' ')).join('L')
  s.append(SVG('path', { d: 'M' + P([...band.map(b => [x(b[1]), y(b[0])]), ...band.slice().reverse().map(b => [x(b[2]), y(b[0])])]) + 'Z', fill: '#93aa9b', opacity: .55 }), SVG('path', { d: 'M' + P(me.map(p => [x(p[1]), y(p[0])])), fill: 'none', stroke: '#1a5b47', 'stroke-width': 4, 'stroke-linejoin': 'round' }))
  for (const [h, t] of [[0, 'chin'], [.3, 'mouth'], [.62, 'nose tip'], [1, 'eyes'], [1.7, 'forehead']]) s.append(SVG('text', { x: 92, y: y(h) + 5, 'text-anchor': 'end' }, t), SVG('path', { d: `M98 ${y(h)}H108`, stroke: '#46574e' }))
  s.append(SVG('text', { x: x(.36), y: y(1.45) }, 'professionals'), SVG('path', { d: `M${x(.35)} ${y(1.45) - 5}H${x(.22)}`, stroke: '#46574e' }), SVG('text', { x: x(.36), y: y(.28), style: 'fill:#1a5b47;font-weight:600' }, 'Kaede'), SVG('path', { d: `M${x(.35)} ${y(.28) - 5}H${x(.16)}`, stroke: '#1a5b47' }))
}

// The expressions
{
  const img = $('#faceimg'), box = $('#keys'), N = ['neutral', 'blink', 'blinkLeft', 'happy', 'angry', 'sad', 'deadpan', 'relaxed', 'surprised', 'aa', 'ih', 'ou', 'ee', 'oh', 'lookUp', 'lookDown', 'lookLeft', 'lookRight']
  for (const n of N) { const b = document.createElement('button'); b.type = 'button'; b.textContent = n; b.setAttribute('aria-pressed', n === 'neutral'); b.onclick = () => { img.src = `img/face_${n}.webp`; img.alt = `Kaede's face, ${n}, from the front and at three-quarter`; box.querySelectorAll('button').forEach(o => o.setAttribute('aria-pressed', o === b)) }; box.append(b) }
  new IntersectionObserver((e, o) => { if (e[0].isIntersecting) { N.forEach(n => { new Image().src = `img/face_${n}.webp` }); o.disconnect() } }, { rootMargin: '600px' }).observe(img)
}

// Clips play while they are in sight, unless the visitor asked for less motion (then they get controls)
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches
document.querySelectorAll('.loops video, .bodies video, .cards video').forEach(v => { if (calm) { v.controls = true; v.preload = 'metadata'; return } new IntersectionObserver(e => e[0].isIntersecting ? v.play().catch(() => { v.controls = true }) : v.pause(), { threshold: .3 }).observe(v) })

$('#copy').addEventListener('click', async e => { const b = e.currentTarget; try { await navigator.clipboard.writeText($('#say').textContent); b.textContent = 'Copied' } catch { getSelection().selectAllChildren($('#say')); b.textContent = 'Selected' } setTimeout(() => { b.textContent = 'Copy' }, 1800) })
