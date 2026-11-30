// FIXED animations.js - No more [object Object] bug
// Old bug: slicing innerHTML that contains <span> tags breaks HTML
// New: uses textContent and skips typing if HTML tags present

document.addEventListener('DOMContentLoaded', () => {
  // Only animate if element exists and is plain text (no HTML tags)
  const codeEl = document.getElementById('typed-code');
  if (codeEl) {
    const raw = codeEl.textContent || '';
    // Skip typing effect if it contains HTML - keeps static to avoid bug
    if (raw.length > 0 && !codeEl.innerHTML.includes('<span')) {
      let i = 0;
      const full = raw;
      codeEl.textContent = '';
      function type() {
        if (i < full.length) {
          codeEl.textContent = full.slice(0, i) + '|';
          i += Math.random() > 0.7 ? 3 : 1;
          setTimeout(type, 15);
        } else {
          codeEl.textContent = full;
        }
      }
      setTimeout(type, 500);
    }
  }

  // Waveform bars - safe
  const waveform = document.querySelector('.waveform-bar');
  if (waveform) {
    waveform.innerHTML = '';
    for (let j = 0; j < 30; j++) {
      const bar = document.createElement('div');
      bar.className = 'bar';
      bar.style.height = `${4 + Math.random() * 20}px`;
      bar.style.animationDelay = `${j * 0.05}s`;
      waveform.appendChild(bar);
    }
  }
});

const style = document.createElement('style');
style.textContent = `
  .waveform-bar{display:flex!important;gap:3px!important;align-items:center!important;height:40px;}
  .waveform-bar .bar{width:3px;background:#2a2a2e;border-radius:100px;animation:barPulse 0.8s ease-in-out infinite alternate;}
  .waveform-bar .bar:nth-child(odd){background:#3a3a3e;}
  @keyframes barPulse{from{height:4px;opacity:0.4}to{height:24px;opacity:1}}
`;
document.head.appendChild(style);
