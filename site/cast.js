// Clips play while they are in sight, unless the visitor asked for less motion (then they get controls)
const $ = s => document.querySelector(s), calm = matchMedia('(prefers-reduced-motion: reduce)').matches
document.querySelectorAll('figure video').forEach(v => { if (calm) { v.controls = true; return } new IntersectionObserver(e => e[0].isIntersecting ? v.play().catch(() => { v.controls = true }) : v.pause(), { threshold: .2 }).observe(v) })

// The film of the builds: plays in sight, a click stops it, the bar goes anywhere; on a phone its words stand under it, large enough to read
const film = $('#grow'), seek = $('#seek'), cap = $('#cap'); let stopped = calm
new IntersectionObserver(e => e[0].isIntersecting && !stopped ? film.play().catch(() => {}) : film.pause(), { threshold: .35 }).observe(film)
film.onclick = () => { stopped = !film.paused; stopped ? film.pause() : film.play() }
seek.oninput = () => { film.pause(); const go = () => { film.currentTime = seek.value / 1000 * film.duration }; film.readyState ? go() : (film.onloadedmetadata = go, film.load()) }
seek.onchange = () => { stopped = false; film.play() }
film.ontimeupdate = () => { if (!film.paused) seek.value = 1000 * film.currentTime / (film.duration || 1); const m = MARKS.filter(x => x[0] <= film.currentTime).pop(); if (m && cap.textContent !== m[1]) cap.textContent = m[1] }

// A picture opens large
document.querySelectorAll('.step img, .reading img').forEach(i => { i.onclick = () => i.classList.toggle('z') })
addEventListener('keydown', e => e.key === 'Escape' && document.querySelectorAll('.z').forEach(i => i.classList.remove('z')))
