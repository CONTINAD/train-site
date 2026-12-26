// Runs before the page's own script, on the first screen that stands in index.html
(function (d, w) {
  if (/^#(s=|g=|play$)/.test(location.hash)) d.documentElement.classList.add('linked')   // someone's shared line or ten words are coming: do not show the other words first
  // one picture of the room is enough: the list above only fetches the one for this screen, this puts it to use before anything is drawn
  d.querySelectorAll('link[as=style][media]').forEach(function (l) { if (w.matchMedia(l.media).matches) d.write('<link rel="stylesheet" href="' + l.getAttribute('href') + '">') })
  function live() {
    if (!w.TRAIN || !w.TRAIN.contract) return
    var b = d.querySelector('.shell-bar .end .btn'), p = d.querySelector('.shell .talk-say p'); if (b) b.textContent = 'Buy $TRAIN'; if (p) p.textContent = p.textContent.replace('will pay', 'pay')
  }
  d.addEventListener('submit', function (e) { if (d.querySelector('.shell')) { e.preventDefault(); w.__go = true } }, true)
  d.addEventListener('click', function (e) { var t = e.target.closest && e.target.closest('.shell .tools button'); if (t) d.getElementById('start').value = t.textContent }, true)
  d.addEventListener('readystatechange', live)
})(document, window)
