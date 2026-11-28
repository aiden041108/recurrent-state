(() => {
  'use strict';
  function revealResearchQuestion() {
    let id;
    try { id = decodeURIComponent(window.location.hash.slice(1)); }
    catch { return; }
    const target = id && document.getElementById(id);
    if (target instanceof HTMLDetailsElement && target.classList.contains('research-card')) {
      target.open = true;
      target.scrollIntoView({ block: 'start' });
    }
  }
  window.addEventListener('hashchange', revealResearchQuestion);
  document.addEventListener('click', event => {
    const link = event.target.closest && event.target.closest('a[href^="#"]');
    if (link && link.hash === window.location.hash) revealResearchQuestion();
  });
  revealResearchQuestion();
})();
